"""
Analyse one article with a trained MIL model (CPU is enough): JSON report + highlighted HTML.

    python src/model/predict.py --uid 2023_r0044         # article of dataset.json (also shows the true labels)
    python src/model/predict.py --text-file article.txt
    python src/model/predict.py --uid 2023_r0044 --checkpoint runs/nolex_seed1/model.pt

Writes <name>.json and <name>.html in data/predictions/ (outside git: they contain the article).
"""

import argparse
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # src/ (paths, criteria, prepare_data...)

import numpy as np
import torch

from criteria import CRITERIA, FINAL_CLASSES, IDX_TO_LABEL, IGNORE_INDEX, N_CLASSES, final_class
from embed import SentenceEncoder
from lexicon import Lexicon
from mil_model import AdditiveMIL, sentence_evidence
from paths import PREDICTIONS_DIR, PROCESSED_DIR, RUNS_DIR
from text_utils import split_sentences, strip_paywall


class Analyzer:
    def __init__(self, checkpoint: Path, device: str = "cpu"):
        ckpt = torch.load(checkpoint, map_location="cpu")
        self.model = AdditiveMIL(**ckpt["model_config"])
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.use_lexicon = ckpt["use_lexicon"]
        self.lexicon = Lexicon(ckpt["lexicon"])
        self.feature_criterion = {f["name"]: f["criterion"] for f in self.lexicon.features}
        self.encoder = SentenceEncoder(ckpt["encoder"], device=device)

    @torch.no_grad()
    def sentence_scores(self, text: str, max_sentences: int = 200) -> dict:
        """
        Run the model on one article. Returns its sentences, the lexicon matches of each
        sentence, probs (C, K) and pred (C,) class indices, and two (S, C) tensors from
        mil_model.sentence_evidence: support (> 0: the sentence supports the predicted label)
        and towards_bad (> 0: it pushes towards -1 rather than 1).
        """
        sentences = split_sentences(strip_paywall(text)[0], max_sentences=max_sentences)
        if not sentences:
            raise ValueError("Empty article")
        emb = self.encoder.encode(sentences)
        counts, lex_matches = zip(*(self.lexicon.analyze(s) for s in sentences))
        lex = torch.from_numpy(np.stack(counts)) if self.use_lexicon else torch.zeros(len(sentences), len(self.lexicon))
        logits, att, contrib = self.model(emb[None], lex[None], torch.ones(1, len(sentences), dtype=torch.bool))
        probs = torch.softmax(logits[0], -1)
        pred = probs.argmax(-1)
        support, towards_bad = sentence_evidence(contrib[0], att[0], pred)
        return {"sentences": sentences, "lex_matches": lex_matches, "probs": probs, "pred": pred,
                "support": support, "towards_bad": towards_bad}

    def analyze(self, text: str, top_k: int = 3, max_sentences: int = 200) -> dict:
        """Report on one article: label, probabilities and key passages per criterion, final class."""
        scored = self.sentence_scores(text, max_sentences)
        sentences, lex_matches, probs, pred = scored["sentences"], scored["lex_matches"], scored["probs"], scored["pred"]
        support, towards_bad = scored["support"], scored["towards_bad"]

        criteria_out = []
        sentence_flags = [[] for _ in sentences]
        for c, crit in enumerate(CRITERIA):
            label = IDX_TO_LABEL[int(pred[c])]
            # see criteria.HIGHLIGHT: what lowers the score, what supports it, or nothing (absence)
            problem_mode = label in crit["problem_labels"]
            evidence_mode = label in crit["evidence_labels"]
            scores = towards_bad[:, c] if problem_mode else support[:, c]
            passages = []
            top = torch.argsort(scores, descending=True)[:top_k].tolist() if problem_mode or evidence_mode else []
            for s in top:
                if scores[s] <= 0:
                    continue
                keywords = sorted({m for f, ms in lex_matches[s].items() if self.feature_criterion[f] == crit["key"]
                                   for m in ms})
                passages.append({"index": s, "phrase": sentences[s], "score": round(float(scores[s]), 4),
                                 "mots_cles": keywords})
                sentence_flags[s].append({"critere": crit["name"], "type": "problème" if problem_mode else "appui"})
            criteria_out.append({
                "critere": crit["name"],
                "label": label,
                "probas": {str(IDX_TO_LABEL[k]): round(float(probs[c, k]), 3) for k in range(N_CLASSES)},
                "definition_label": crit["codebook"][label],
                "role_passages": ("passages problématiques" if problem_mode
                                  else "passages justificatifs" if evidence_mode
                                  else "rien à signaler" if label == 1
                                  else "élément absent du texte"),
                "passages": passages,
                "suggestion": None if label == 1 else f"Objectif : {crit['codebook'][1]}",
            })

        mean_score = float(np.mean([c["label"] for c in criteria_out]))
        klass = final_class(mean_score)
        return {
            "classement": klass,
            "classement_description": FINAL_CLASSES[klass],
            "score_moyen": round(mean_score, 3),
            "criteres": criteria_out,
            "phrases": [{"index": i, "phrase": s, "signalements": sentence_flags[i]} for i, s in enumerate(sentences)],
        }


# ------------------------------------------------------------------
# HTML rendering
# ------------------------------------------------------------------

_CSS = """
body{font-family:system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;line-height:1.55;color:#1d1d1f;background:#fff}
h1{font-size:1.4rem} table{border-collapse:collapse;width:100%;font-size:.9rem;margin:1rem 0}
td,th{border-bottom:1px solid #ddd;padding:.4rem .5rem;text-align:left;vertical-align:top}
.b{display:inline-block;min-width:1.8rem;text-align:center;border-radius:.3rem;padding:0 .3rem;font-weight:600;color:#fff}
.l1{background:#2e7d32}.l0{background:#ef8f00}.lm1{background:#c62828}
.prob{background:#fde2e1;border-bottom:2px solid #c62828}
.sup{background:#e3f1e4;border-bottom:2px solid #2e7d32}
.article p{margin:.2rem 0} small{color:#666}
"""


def _badge(label):
    cls = {1: "l1", 0: "l0", -1: "lm1"}[label]
    return f'<span class="b {cls}">{label:+d}</span>' if label else f'<span class="b {cls}">0</span>'


def render_html(report: dict, title: str = "Analyse", true_labels: list | None = None) -> str:
    rows = []
    for i, c in enumerate(report["criteres"]):
        truth = ""
        if true_labels is not None:
            t = true_labels[i]
            truth = f"<td>{_badge(t) if t is not None else '–'}</td>"
        passages = "<br>".join(
            f"« {html.escape(p['phrase'][:160])}{'…' if len(p['phrase']) > 160 else ''} »"
            + (f" <small>[{html.escape(', '.join(p['mots_cles']))}]</small>" if p["mots_cles"] else "")
            for p in c["passages"]
        )
        rows.append(
            f"<tr><td>{html.escape(c['critere'])}</td>"
            f"<td>{_badge(c['label'])} <small>{max(c['probas'].values()):.0%}</small></td>{truth}"
            f"<td>{html.escape(c['definition_label'])}"
            + (f"<br><small>{html.escape(c['suggestion'])}</small>" if c["suggestion"] else "")
            + (f"<br><small><b>{c['role_passages']} :</b></small><br><small>{passages}</small>" if passages else "")
            + "</td></tr>"
        )
    sentences = []
    for s in report["phrases"]:
        flags = s["signalements"]
        cls = "prob" if any(f["type"] == "problème" for f in flags) else "sup" if flags else ""
        tip = html.escape("; ".join(f"{f['critere']} ({f['type']})" for f in flags))
        sentences.append(f'<span class="{cls}" title="{tip}">{html.escape(s["phrase"])}</span>' if cls
                         else html.escape(s["phrase"]))
    truth_head = "<th>vrai</th>" if true_labels is not None else ""
    return f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>{_CSS}</style></head><body>
<h1>{html.escape(title)}</h1>
<p><b>Classement {report['classement']}/4</b> (score moyen {report['score_moyen']:+.2f}) : {html.escape(report['classement_description'])}</p>
<p><small>Surlignage rouge : phrase qui fait baisser un critère. Vert : phrase qui appuie un critère positif.
Survoler une phrase pour voir les critères concernés. Prédictions automatiques, à vérifier.</small></p>
<table><tr><th>critère</th><th>prédit</th>{truth_head}<th>détail</th></tr>{''.join(rows)}</table>
<h2>Article</h2><div class="article"><p>{' '.join(sentences)}</p></div>
</body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=RUNS_DIR / "mil_seed1" / "model.pt")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text-file", type=Path)
    group.add_argument("--uid", help="article uid from data/processed/dataset.json")
    args = parser.parse_args()

    true_labels = None
    if args.text_file:
        text, title = args.text_file.read_text(encoding="utf-8"), args.text_file.stem
    else:
        articles = json.loads((PROCESSED_DIR / "dataset.json").read_text(encoding="utf-8"))
        article = next(a for a in articles if a["uid"] == args.uid)
        text, title = article["text"], f"{args.uid} ({article['split']})"
        true_labels = [IDX_TO_LABEL.get(y) if y != IGNORE_INDEX else None for y in article["labels"]]

    report = Analyzer(args.checkpoint).analyze(text)
    if true_labels is not None:
        report["labels_humains"] = true_labels
    out = PREDICTIONS_DIR / (args.uid or args.text_file.stem)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{out}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(f"{out}.html").write_text(render_html(report, title, true_labels), encoding="utf-8")

    print(f"Classement {report['classement']}/4 | score moyen {report['score_moyen']:+.2f}")
    for i, c in enumerate(report["criteres"]):
        truth = "" if true_labels is None else f"  (vrai {true_labels[i]})"
        print(f"  {c['label']:+d}  {c['critere']}{truth}")
    print(f"\n{out}.json\n{out}.html")


if __name__ == "__main__":
    main()
