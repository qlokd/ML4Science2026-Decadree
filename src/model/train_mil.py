"""
Train the multi-criterion MIL model. Each run first encodes every sentence of
dataset.json with the frozen encoder (embed.py): under a minute on a GPU, much
longer on a CPU.

    python src/model/train_mil.py --seed 1                    # -> runs/mil_seed1/
    python src/model/train_mil.py --gold-frac 0.25 --seed 1   # learning curve -> runs/mil_f25_seed1/
    python src/model/train_mil.py --seed 1 --no-lexicon --out-dir runs/nolex_seed1   # without the lexicon input

Outputs:
    runs/<run>/model.pt                 checkpoint used by predict.py
    runs/<run>/metrics.json             val/test metrics, read by report.py
    data/predictions/test_<run>.jsonl   labels and probabilities per test article, for error analysis (outside git like all article data)
"""

import argparse
import copy
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # src/ (paths, criteria, prepare_data...)

import numpy as np
import torch
from torch.utils.data import DataLoader

from criteria import IGNORE_INDEX, N_CLASSES, N_CRITERIA
from embed import DEFAULT_ENCODER, encode_articles, pick_device
from lexicon import Lexicon
from metrics import print_table, results_table, save_predictions, summarize
from mil_model import AdditiveMIL, multitask_loss
from paths import PREDICTIONS_DIR, PROCESSED_DIR, RUNS_DIR
from prepare_data import gold_subsample

# Hyperparameters that the experiments do not vary (saved in metrics.json)
CONFIG: dict[str, Any] = dict(hidden=256, dropout=0.2, lr=3e-4, weight_decay=1e-2, batch_size=32, patience=10)


# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------

def sentences_fingerprint(articles) -> str:
    """
    Hash of every uid and sentence. A cleaning fix changes the sentences but not
    the uids: comparing uids only would silently pair old lexicon features with
    new sentences.
    """
    h = hashlib.md5()
    for a in articles:
        h.update(a["uid"].encode() + b"\x00")
        for s in a["sentences"]:
            h.update(s.encode() + b"\x01")
    return h.hexdigest()


def load_lexicon_features(articles, lexicon: Lexicon):
    """
    Lexicon counts for every sentence, cached on disk (the regex matching is slow
    and a GPU does not help): recomputed when the lexicon or the sentences change.
    """
    fingerprint = sentences_fingerprint(articles)
    key = hashlib.md5(json.dumps(lexicon.features, sort_keys=True).encode()).hexdigest()[:10]
    path = PROCESSED_DIR / f"lexicon_features_{key}.pt"
    uids = [a["uid"] for a in articles]
    if path.exists():
        cached = torch.load(path)
        if cached["uids"] == uids and cached.get("fingerprint") == fingerprint:
            return cached["features"]
    print("Computing lexicon features...")
    features = [torch.from_numpy(lexicon.analyze_article(a["sentences"])) for a in articles]
    torch.save({"uids": uids, "fingerprint": fingerprint, "features": features}, path)
    return features


class Bag(NamedTuple):
    """One article: its sentence embeddings and lexicon counts, labels and loss weight."""
    uid: str
    emb: torch.Tensor
    lex: torch.Tensor
    labels: list[int]
    weight: float


def collate(bags: list[Bag]):
    S = max(len(b.emb) for b in bags)
    B, D, L = len(bags), bags[0].emb.shape[1], bags[0].lex.shape[1]
    emb = torch.zeros(B, S, D)
    lex = torch.zeros(B, S, L)
    mask = torch.zeros(B, S, dtype=torch.bool)
    for i, b in enumerate(bags):
        n = len(b.emb)
        emb[i, :n] = b.emb.float()
        lex[i, :n] = b.lex
        mask[i, :n] = True
    labels = torch.tensor([b.labels for b in bags], dtype=torch.long)
    weights = torch.tensor([b.weight for b in bags], dtype=torch.float)
    return emb, lex, mask, labels, weights


def class_weights_from(bags: list[Bag], power: float) -> torch.Tensor:
    """(C, K) inverse-frequency weights ** power, normalised to mean 1 per criterion."""
    counts = np.ones((N_CRITERIA, N_CLASSES))
    for b in bags:
        for c, y in enumerate(b.labels):
            if y != IGNORE_INDEX:
                counts[c, y] += b.weight
    w = (counts.sum(1, keepdims=True) / counts) ** power
    w = w / w.mean(1, keepdims=True)
    return torch.tensor(w, dtype=torch.float)


@torch.no_grad()
def predict_bags(model, bags, device, batch_size=64):
    """Predicted class indices (N, C) and probabilities (N, C, K)."""
    model.eval()
    probs = []
    for start in range(0, len(bags), batch_size):
        emb, lex, mask, _, _ = collate(bags[start:start + batch_size])
        logits, _, _ = model(emb.to(device), lex.to(device), mask.to(device))
        probs.append(torch.softmax(logits, -1).cpu())
    probs = torch.cat(probs).numpy()
    return probs.argmax(-1), probs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="default: runs/mil_seed<seed> (runs/mil_f<pct>_seed<seed> with --gold-frac)")
    parser.add_argument("--encoder", default=DEFAULT_ENCODER, help="frozen sentence encoder (Hugging Face name)")
    parser.add_argument("--silver-weight", type=float, default=0.0,
                        help="loss weight of the silver (GPT-labelled) articles; 0 = gold only")
    parser.add_argument("--gold-frac", type=float, default=1.0,
                        help="keep this fraction of the gold training articles (learning curve; "
                             "drawn from --seed, nested across fractions)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--class-weight-power", type=float, default=0.5,
                        help="loss weight of each label = (1 / its frequency) ** power: 0 = none, 1 = fully balanced")
    parser.add_argument("--no-lexicon", action="store_true", help="zero the lexicon features")
    args = parser.parse_args()
    if args.out_dir is None:
        frac = f"_f{round(args.gold_frac * 100)}" if args.gold_frac < 1 else ""
        args.out_dir = RUNS_DIR / f"mil{frac}_seed{args.seed}"

    device = pick_device()
    print("Device:", device)

    articles = json.loads((PROCESSED_DIR / "dataset.json").read_text(encoding="utf-8"))
    emb_all, offsets = encode_articles(articles, args.encoder)
    lexicon = Lexicon.build()
    lex_all = load_lexicon_features(articles, lexicon)
    print(f"Lexicon: {len(lexicon)} features")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    kept_groups = gold_subsample(articles, args.gold_frac, args.seed)
    splits = {"train": [], "val": [], "test": []}
    n_gold_train = 0
    for i, a in enumerate(articles):
        if a["split"] not in splits or not a["sentences"]:
            continue
        weight = args.silver_weight if a["silver"] else 1.0
        if weight <= 0:
            continue
        if kept_groups is not None and a["split"] == "train" and not a["silver"] and a["group"] not in kept_groups:
            continue
        lex = torch.zeros_like(lex_all[i]) if args.no_lexicon else lex_all[i]
        splits[a["split"]].append(Bag(a["uid"], emb_all[offsets[i]:offsets[i + 1]], lex, a["labels"], weight))
        n_gold_train += a["split"] == "train" and not a["silver"]
    print(" | ".join(f"{k}: {len(v)}" for k, v in splits.items()) + f" articles ({n_gold_train} gold in train)")

    model = AdditiveMIL(emb_dim=emb_all.shape[1], n_lex=len(lexicon), hidden=CONFIG["hidden"],
                        dropout=CONFIG["dropout"]).to(device)
    class_weights = class_weights_from(splits["train"], args.class_weight_power).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    loader = DataLoader(splits["train"], batch_size=CONFIG["batch_size"],  # pyright: ignore[reportArgumentType]
                        shuffle=True, collate_fn=collate)
    y_val = np.array([b.labels for b in splits["val"]])

    best_score, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for emb, lex, mask, labels, weights in loader:
            logits, _, _ = model(emb.to(device), lex.to(device), mask.to(device))
            loss = multitask_loss(logits, labels.to(device), class_weights, weights.to(device), IGNORE_INDEX)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(labels)
            n += len(labels)

        val = summarize(y_val, predict_bags(model, splits["val"], device)[0])
        print(f"epoch {epoch:03d} | train loss {total / n:.4f} | val macro-F1 {val['mean_macro_f1']:.4f} "
              f"| val κ {val['mean_kappa']:.3f}")
        if val["mean_macro_f1"] > best_score + 1e-4:
            best_score, best_state, best_epoch = val["mean_macro_f1"], copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= CONFIG["patience"]:
            print("Early stopping")
            break

    assert best_state is not None, "no epoch was run (--epochs must be at least 1)"
    model.load_state_dict(best_state)
    print(f"\nBest epoch {best_epoch} (val macro-F1 {best_score:.4f})")

    # ---------------- evaluation and saving ----------------
    results = {
        "train_size": {"articles": len(splits["train"]), "gold": n_gold_train,
                       "gold_frac": args.gold_frac, "silver_weight": args.silver_weight},
        "config": {**CONFIG, "class_weight_power": args.class_weight_power, "encoder": args.encoder,
                   "lexicon": not args.no_lexicon, "seed": args.seed, "best_epoch": best_epoch},
    }
    for split in ("val", "test"):
        y = np.array([b.labels for b in splits[split]])
        pred, probs = predict_bags(model, splits[split], device)
        results[split] = summarize(y, pred)
        print(f"\n===== {split.upper()} ({len(y)} articles) =====")
        print_table(*results_table({"MIL": [results[split]]}))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_config": model.config,
        "encoder": args.encoder,
        "lexicon": lexicon.features,
        "use_lexicon": not args.no_lexicon,
    }, args.out_dir / "model.pt")
    (args.out_dir / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # y, pred and probs are those of the last split evaluated: test
    predictions_path = PREDICTIONS_DIR / f"test_{args.out_dir.name}.jsonl"
    save_predictions(predictions_path, [b.uid for b in splits["test"]], y, pred, probs)
    print(f"\nSaved model and metrics to {args.out_dir}, test predictions to {predictions_path}")


if __name__ == "__main__":
    main()
