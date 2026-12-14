"""
Article-level baselines, one 3-class classifier per criterion:
  - majority class
  - lexicon counts (dictionaries of the existing tool + extra cues) + logistic regression
  - TF-IDF (word 1-2 grams) + logistic regression
  - e5: mean of the article's sentence embeddings (same frozen encoder as the MIL,
    embed.py) + logistic regression. The MIL without its sentence-level attention.

    python src/model/baselines.py                            # gold training data -> runs/baselines.json
    python src/model/baselines.py --with-silver              # + GPT-labelled articles -> runs/baselines_silver.json
    python src/model/baselines.py --gold-frac 0.25 --seed 1  # learning curve -> runs/baselines_f25_seed1.json

Also writes the test predictions of each method (not for --gold-frac), for
report.py --bootstrap: data/predictions/test_baselines[_silver]_<method>.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # src/ (paths, criteria, prepare_data...)

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from criteria import IGNORE_INDEX, N_CRITERIA
from embed import encode_articles
from lexicon import Lexicon
from metrics import majority_predictions, print_table, results_table, save_predictions, summarize
from paths import PREDICTIONS_DIR, PROCESSED_DIR, RUNS_DIR
from prepare_data import gold_subsample


def fit_predict_per_criterion(X_train, Y_train, X_eval, C=1.0):
    """
    One logistic regression per criterion: fit on the training articles that have
    a label for it, predict a class index for every article of X_eval.

    X_* are article features (n, d), Y_train is (n, N_CRITERIA) class indices
    with IGNORE_INDEX for a missing label. Class weights are balanced, because
    some labels are rare. A criterion with a single class in training predicts
    that class. Returns (n_eval, N_CRITERIA) class indices.
    """
    pred = np.zeros((X_eval.shape[0], N_CRITERIA), dtype=int)
    for c in range(N_CRITERIA):
        valid = Y_train[:, c] != IGNORE_INDEX
        y = Y_train[valid, c]
        if len(set(y)) < 2:
            pred[:, c] = y[0]
            continue
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
        clf.fit(X_train[valid], y)
        pred[:, c] = clf.predict(X_eval)
    return pred


def lexicon_article_features(articles, lexicon):
    rows = []
    for a in articles:
        m = lexicon.analyze_article(a["sentences"])
        lead = m[:2].sum(0)                   # title + lead (hiérarchisation)
        rows.append(np.concatenate([np.log1p(m.sum(0)), (m > 0).mean(0), np.log1p(lead),
                                    [np.log1p(len(a["sentences"]))]]))
    return np.array(rows)


def embedding_article_features(articles) -> dict[str, np.ndarray]:
    """Mean of the sentence embeddings of each article, by uid."""
    emb, offsets = encode_articles(articles)
    emb = emb.float().numpy()
    return {a["uid"]: emb[offsets[i]:offsets[i + 1]].mean(0) for i, a in enumerate(articles)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--with-silver", action="store_true", help="also train on the silver (GPT-labelled) articles")
    parser.add_argument("--gold-frac", type=float, default=1.0,
                        help="keep this fraction of the gold training articles (same draw as train_mil.py)")
    parser.add_argument("--seed", type=int, default=1, help="draw of --gold-frac")
    args = parser.parse_args()
    name = ("baselines" + ("_silver" if args.with_silver else "")
            + (f"_f{round(args.gold_frac * 100)}_seed{args.seed}" if args.gold_frac < 1 else ""))

    articles = json.loads((PROCESSED_DIR / "dataset.json").read_text(encoding="utf-8"))
    kept_groups = gold_subsample(articles, args.gold_frac, args.seed)
    train = [a for a in articles if a["split"] == "train" and (args.with_silver or not a["silver"])
             and (kept_groups is None or a["silver"] or a["group"] in kept_groups)]
    evals = {s: [a for a in articles if a["split"] == s] for s in ("val", "test")}
    Y_train = np.array([a["labels"] for a in train])
    print(f"train {len(train)} | val {len(evals['val'])} | test {len(evals['test'])}")

    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True, max_features=100_000)
    Xt_train = tfidf.fit_transform(a["text"] for a in train)

    lexicon = Lexicon.build()
    lex_scaler = StandardScaler()
    Xl_train = lex_scaler.fit_transform(lexicon_article_features(train, lexicon))

    article_emb = embedding_article_features(articles)
    emb_scaler = StandardScaler()
    Xe_train = emb_scaler.fit_transform(np.stack([article_emb[a["uid"]] for a in train]))

    gold_train = np.array([a["labels"] for a in train if not a["silver"]])
    all_results = {"train_size": {"articles": len(train), "gold": len(gold_train), "gold_frac": args.gold_frac,
                                  "silver_weight": 1.0 if args.with_silver else 0.0}}
    for split, items in evals.items():
        Y = np.array([a["labels"] for a in items])
        Xt = tfidf.transform(a["text"] for a in items)
        Xl = lex_scaler.transform(lexicon_article_features(items, lexicon))
        Xe = emb_scaler.transform(np.stack([article_emb[a["uid"]] for a in items]))
        # C of each logistic regression: best val macro-F1 over a log grid (gold training data)
        preds = {
            "majorité": majority_predictions(gold_train, len(Y)),
            "lexique+LR": fit_predict_per_criterion(Xl_train, Y_train, Xl, C=0.001),
            "TF-IDF+LR": fit_predict_per_criterion(Xt_train, Y_train, Xt, C=1.0),
            "e5+LR": fit_predict_per_criterion(Xe_train, Y_train, Xe, C=0.003),
        }
        results = {method: summarize(Y, p) for method, p in preds.items()}
        print(f"\n===== {split.upper()} ({len(Y)} articles) =====")
        print_table(*results_table({m: [s] for m, s in results.items()}))
        all_results[split] = results
        if split == "test" and args.gold_frac >= 1:
            for method, p in preds.items():
                save_predictions(PREDICTIONS_DIR / f"test_{name}_{method}.jsonl", [a["uid"] for a in items], Y, p)

    out = RUNS_DIR / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
