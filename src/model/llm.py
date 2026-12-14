"""
Zero-shot baseline with a local open-weight LLM (Ollama). The model reads each
article with DécadréE's coding table of the 12 criteria (criteria.py, word for
word) and answers in JSON, for each criterion, a short quote from the article
and then the label (-1/0/1). Nothing is trained. Ollama runs on this machine
and listens on localhost only: no article leaves it.

    ollama pull qwen3.5:9b-q8_0                               # once
    python src/model/llm.py --split val --limit 10            # timing and a look at the answers
    python src/model/llm.py                                   # whole test set, ~10 s per article -> runs/llm_qwen3.5-9b-q8_0/
    python src/model/llm.py --think true                      # reasons first, ~2.5 min per article -> runs/llm_qwen3.5-9b-q8_0_think/

The answers (with the quotes, and the reasoning with --think) are cached in
data/predictions/<run>_answers.jsonl: an interrupted run resumes where it
stopped, so a long run can be done in several sessions. When every article
already has an answer (e.g. the answers of decadree_models.zip), Ollama is not
needed: the scores are recomputed from the cache. A complete split writes
runs/<run>/metrics.json (report.py), and for test the predictions read by
report.py --bootstrap.
"""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # src/ (paths, criteria...)

import numpy as np
import requests
from tqdm import tqdm

from criteria import CRITERIA, LABEL_TO_IDX
from metrics import print_table, results_table, save_predictions, summarize
from paths import PREDICTIONS_DIR, PROCESSED_DIR, RUNS_DIR

OLLAMA = "http://localhost:11434"
# Room for the prompt (~1 600 tokens), a long article and, with --think, the
# reasoning (up to ~7 000 tokens measured). 32k takes 10 GB of GPU memory.
NUM_CTX = 32768
# Longer texts are cut. So far only one: a whole newspaper issue extracted by
# mistake (val). The longest test article has 15 000 characters.
MAX_CHARS = 40_000

SYSTEM = ("Tu analyses des articles de presse romands sur les violences sexistes et sexuelles "
          "selon une grille de codage de 12 critères. Tu réponds uniquement en JSON.")


def criterion_text(c: dict) -> str:
    """One criterion of the coding table, with the extra columns the coders fill for some criteria."""
    lines = [f"{c['key']} ({c['name']})"] + [f"   {label} : {text}" for label, text in c["codebook"].items()]
    if c.get("sub_criteria"):
        lines.append("   La grille relève aussi : " + " ; ".join(c["sub_criteria"]))
    return "\n".join(lines)


CODEBOOK = "\n".join(criterion_text(c) for c in CRITERIA)
INSTRUCTIONS = """Lis l'article ci-dessous et note-le selon chacun des 12 critères de la grille. Pour chaque critère :
- recopie d'abord une courte citation de l'article (15 mots au plus) sur laquelle tu fondes ta note, ou "" si l'article ne contient rien à ce sujet ;
- puis donne la note 1, 0 ou -1, selon les définitions de la grille.

Grille de codage :
{codebook}

<article>
{text}
</article>"""
# The quote comes before the note: the model finds its evidence before deciding.
SCHEMA = {
    "type": "object",
    "properties": {c["key"]: {"type": "object",
                              "properties": {"citation": {"type": "string"},
                                             "note": {"type": "integer", "enum": [-1, 0, 1]}},
                              "required": ["citation", "note"]}
                   for c in CRITERIA},
    "required": [c["key"] for c in CRITERIA],
}


def ask(session: requests.Session, model: str, think, prompt: str) -> dict:
    """One article -> Ollama's reply (the JSON answer is in message.content). Temperature 0: reproducible."""
    reply = session.post(f"{OLLAMA}/api/chat", timeout=1800, json={
        "model": model, "stream": False, "think": think, "format": SCHEMA,
        "options": {"temperature": 0, "seed": 0, "num_ctx": NUM_CTX},
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
    }).json()
    if "error" in reply:
        raise SystemExit(f"Ollama: {reply['error']}")
    return reply


def labels_from(answer: str) -> tuple[list[int], int]:
    """Class index per criterion, and the number of criteria without a valid note (counted as 1, the most frequent label)."""
    try:
        parsed = json.loads(answer)
    except json.JSONDecodeError:
        parsed = {}
    pred, n_invalid = [], 0
    for c in CRITERIA:
        item = parsed.get(c["key"]) if isinstance(parsed, dict) else None
        note = item.get("note") if isinstance(item, dict) else None
        if note not in LABEL_TO_IDX:
            note, n_invalid = 1, n_invalid + 1
        pred.append(LABEL_TO_IDX[note])
    return pred, n_invalid


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="qwen3.5:9b-q8_0", help="Ollama model tag (ollama pull <model> first)")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--limit", type=int, default=None,
                        help="only the first N articles of the split (timing, checks): nothing is saved in runs/")
    parser.add_argument("--think", default="false", choices=["false", "true", "low", "medium", "high"],
                        help="reasoning before answering: off by default (much faster); gpt-oss needs low/medium/high")
    args = parser.parse_args()
    think = {"false": False, "true": True}.get(args.think, args.think)
    # qwen3.5:9b-q8_0 -> llm_qwen3.5-9b-q8_0, and llm_qwen3.5-9b-q8_0_think with --think true
    run = "llm_" + re.sub(r"[^\w.-]+", "-", args.model) + {"false": "", "true": "_think"}.get(args.think, f"_think-{args.think}")

    articles = [a for a in json.loads((PROCESSED_DIR / "dataset.json").read_text(encoding="utf-8"))
                if a["split"] == args.split][:args.limit]

    # cached answers of this model, prompt and settings (a change of prompt starts again from scratch)
    prompt_id = hashlib.md5(json.dumps([SYSTEM, INSTRUCTIONS, CODEBOOK, SCHEMA, think, NUM_CTX]).encode()).hexdigest()[:10]
    cache_path = PREDICTIONS_DIR / f"{run}_answers.jsonl"
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["prompt_id"] == prompt_id:
                cache[record["uid"]] = record

    todo = [a for a in articles if a["uid"] not in cache]
    print(f"{args.model} | {len(articles)} {args.split} articles, {len(articles) - len(todo)} already answered")
    session = requests.Session()
    if todo:   # with every answer cached (e.g. from the data archive), the scores are recomputed without Ollama
        try:
            pulled = [m["name"] for m in session.get(f"{OLLAMA}/api/tags", timeout=10).json()["models"]]
        except requests.ConnectionError:
            raise SystemExit("Ollama is not running: sudo systemctl start ollama")
        if args.model not in pulled and f"{args.model}:latest" not in pulled:
            raise SystemExit(f"{args.model} is not pulled (ollama pull {args.model}); pulled: {pulled}")
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "a", encoding="utf-8") as f:
        for a in tqdm(todo, unit="article"):
            if len(a["text"]) > MAX_CHARS:
                tqdm.write(f"{a['uid']}: {len(a['text'])} characters, cut to {MAX_CHARS}")
            prompt = INSTRUCTIONS.format(codebook=CODEBOOK, text=a["text"][:MAX_CHARS])
            start = time.time()
            reply = ask(session, args.model, think, prompt)
            record = {"uid": a["uid"], "prompt_id": prompt_id, "seconds": round(time.time() - start, 1),
                      "output_tokens": reply.get("eval_count"), "answer": reply["message"]["content"]}
            if reply["message"].get("thinking"):
                record["thinking"] = reply["message"]["thinking"]
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            cache[a["uid"]] = record

    y_true = np.array([a["labels"] for a in articles])
    parsed = [labels_from(cache[a["uid"]]["answer"]) for a in articles]
    y_pred = np.array([pred for pred, _ in parsed])
    n_invalid = sum(n for _, n in parsed)
    seconds = float(np.mean([cache[a["uid"]]["seconds"] for a in articles]))
    summary = summarize(y_true, y_pred)
    print(f"\n===== {args.split.upper()} ({len(articles)} articles) | {seconds:.1f} s per article | "
          f"{n_invalid} notes missing or invalid (counted as 1) =====")
    print_table(*results_table({run: [summary]}))
    if args.limit is not None:
        print("\n(--limit: nothing saved in runs/)")
        return

    path = RUNS_DIR / run / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    metrics.update({
        "train_size": {"articles": 0, "gold": 0, "gold_frac": 1.0, "silver_weight": 0.0},     # nothing trained
        "config": {"model": args.model, "think": think, "temperature": 0, "num_ctx": NUM_CTX, "prompt_id": prompt_id},
        args.split: summary,
        f"{args.split}_answers": {"seconds_per_article": round(seconds, 1), "invalid_notes": n_invalid},
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.split == "test":
        save_predictions(PREDICTIONS_DIR / f"test_{run}.jsonl", [a["uid"] for a in articles], y_true, y_pred)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
