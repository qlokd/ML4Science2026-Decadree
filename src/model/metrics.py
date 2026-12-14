"""
Evaluation, result tables and test prediction files shared by baselines.py,
train_mil.py and report.py.

Per criterion:
  macro_f1         macro-F1 over the classes PRESENT in the evaluation set. On a
                   test set without any -1 (e.g. "validité" in 2023-24), the
                   3-class macro-F1 would count that class as 0 and cap the score
                   at 0.67, which says nothing about the model.
  kappa_linear     Cohen's kappa with linear weights (respects -1 < 0 < 1)
  f1_non_conforme  binary F1 of "label < 1" (problem or missing element): what
                   an extension would flag
  support          number of articles per true label (-1, 0, 1)
Plus the accuracy of the 4-level final classification ("classement final").
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score

from criteria import CRITERION_NAMES, IDX_TO_LABEL, IGNORE_INDEX, LABEL_TO_IDX, final_class

CONFORME = 2   # class index of label 1
SUMMARY_ROWS = [
    ("mean_macro_f1", "moyenne macro-F1"),
    ("mean_kappa", "moyenne κ linéaire"),
    ("mean_f1_non_conforme", "moyenne F1 non conforme"),
    ("final_class_accuracy", "classement final (accuracy)"),
]


def per_criterion_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """y_true, y_pred: (N, C) class indices; y_true may contain IGNORE_INDEX."""
    results = {}
    for c, name in enumerate(CRITERION_NAMES):
        valid = y_true[:, c] != IGNORE_INDEX
        t, p = y_true[valid, c], y_pred[valid, c]
        if len(t) == 0:
            continue
        results[name] = {
            "support": {str(IDX_TO_LABEL[k]): int((t == k).sum()) for k in range(3)},
            "macro_f1": float(f1_score(t, p, labels=sorted(set(t.tolist())), average="macro", zero_division=0)),
            "kappa_linear": float(cohen_kappa_score(t, p, labels=[0, 1, 2], weights="linear"))
            if len(set(t)) > 1 or len(set(p)) > 1 else 0.0,
            "f1_non_conforme": float(f1_score(t != CONFORME, p != CONFORME, zero_division=0)),
        }
    return results


def final_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    """Accuracy of the 4-level final classification (only fully labelled articles)."""
    complete = (y_true != IGNORE_INDEX).all(axis=1)
    if not complete.any():
        return None
    to_label = np.vectorize(IDX_TO_LABEL.get)
    t = [final_class(m) for m in to_label(y_true[complete]).mean(axis=1)]
    p = [final_class(m) for m in to_label(y_pred[complete]).mean(axis=1)]
    return float(np.mean(np.array(t) == np.array(p)))


def summarize(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    per = per_criterion_metrics(y_true, y_pred)
    return {
        "mean_macro_f1": float(np.mean([m["macro_f1"] for m in per.values()])),
        "mean_kappa": float(np.mean([m["kappa_linear"] for m in per.values()])),
        "mean_f1_non_conforme": float(np.mean([m["f1_non_conforme"] for m in per.values()])),
        "final_class_accuracy": final_class_accuracy(y_true, y_pred),
        "per_criterion": per,
    }


def flag_precision(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Per criterion, how often a "non conforme" flag (predicted label < 1) is right: the
    share of flagged articles whose human label is also < 1. A wrong flag tells a
    journalist that a correct article has a problem. Also returns the number of flags,
    of articles that really are non conforme, and of labelled articles (the precision of
    flagging every article = problems / articles). Precision is None without any flag.
    """
    results = {}
    for c, name in enumerate(CRITERION_NAMES):
        valid = y_true[:, c] != IGNORE_INDEX
        problem, flagged = y_true[valid, c] != CONFORME, y_pred[valid, c] != CONFORME
        results[name] = {
            "flags": int(flagged.sum()),
            "correct_flags": int((flagged & problem).sum()),
            "problems": int(problem.sum()),
            "articles": int(valid.sum()),
            "precision": float((flagged & problem).sum() / flagged.sum()) if flagged.any() else None,
        }
    return results


def majority_predictions(y_train: np.ndarray, n: int) -> np.ndarray:
    pred = np.zeros((n, y_train.shape[1]), dtype=int)
    for c in range(y_train.shape[1]):
        col = y_train[:, c]
        pred[:, c] = np.bincount(col[col != IGNORE_INDEX], minlength=3).argmax()
    return pred


# ------------------------------------------------------------------
# Test predictions: data/predictions/test_<run>.jsonl (error analysis, report.py --bootstrap)
# ------------------------------------------------------------------

def save_predictions(path: Path, uids: list[str], y_true: np.ndarray, y_pred: np.ndarray, probs=None):
    """One JSON line per article: uid, true and predicted labels (-1/0/1, None = missing), probabilities."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i, uid in enumerate(uids):
            row = {"uid": uid, "true": [IDX_TO_LABEL.get(int(y)) for y in y_true[i]],
                   "pred": [IDX_TO_LABEL[int(k)] for k in y_pred[i]]}
            if probs is not None:
                row["probs"] = np.round(probs[i], 3).tolist()
            f.write(json.dumps(row) + "\n")


def _to_indices(labels: list) -> list[int]:
    return [IGNORE_INDEX if v is None else LABEL_TO_IDX[v] for v in labels]


def load_predictions(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """uids, y_true, y_pred (class indices, IGNORE_INDEX = missing), sorted by uid."""
    rows = sorted((json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()), key=lambda r: r["uid"])
    return ([r["uid"] for r in rows], np.array([_to_indices(r["true"]) for r in rows]),
            np.array([_to_indices(r["pred"]) for r in rows]))


# ------------------------------------------------------------------
# Tables
# ------------------------------------------------------------------

def mean_std(values) -> str:
    """'0.512' for one value, '0.512 ± 0.010' for several (seeds), '–' for none."""
    values = [v for v in values if v is not None]
    if not values:
        return "–"
    return f"{values[0]:.3f}" if len(values) == 1 else f"{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}"


def results_table(columns: dict[str, list[dict]]) -> tuple[list[str], list[list[str]]]:
    """
    columns: {method or run group: [summarize() of each seed]}
    -> header, rows: macro-F1 per criterion, then the summary rows (mean ± std over seeds).
    """
    first = next(iter(columns.values()))[0]["per_criterion"]
    header = ["critère", "n −1/0/1"] + [f"{name} (n={len(runs)})" if len(runs) > 1 else name
                                        for name, runs in columns.items()]
    rows = []
    for crit in CRITERION_NAMES:
        s = first.get(crit, {}).get("support")
        rows.append([crit, f"{s['-1']}/{s['0']}/{s['1']}" if s else "–"]
                    + [mean_std([r["per_criterion"].get(crit, {}).get("macro_f1") for r in runs])
                       for runs in columns.values()])
    for key, label in SUMMARY_ROWS:
        rows.append([label, ""] + [mean_std([r[key] for r in runs]) for runs in columns.values()])
    return header, rows


def print_table(header: list[str], rows: list[list[str]]):
    widths = [max(len(r[i]) for r in [header] + rows) for i in range(len(header))]
    widths[0] = min(widths[0], 40)
    rule = "-" * (sum(widths) + 2 * (len(widths) - 1))
    for i, row in enumerate([header] + rows):
        if i in (1, len(CRITERION_NAMES) + 1):
            print(rule)
        print("  ".join(f"{v[:widths[0]]:{widths[0]}}" if j == 0 else f"{v:>{widths[j]}}" for j, v in enumerate(row)))


def to_markdown(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"
