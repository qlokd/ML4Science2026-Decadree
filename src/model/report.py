"""
Result tables for the report, from runs/*/metrics.json (train_mil.py) and
runs/baselines*.json (baselines.py).

    python src/model/report.py                    # main table (test) -> runs/results.md
    python src/model/report.py --split val        #                    -> runs/results_val.md
    python src/model/report.py --learning-curve   # -> runs/learning_curve.md (plots: src/model/figures.py)
    python src/model/report.py --bootstrap        # 95 % intervals on test -> runs/bootstrap_mil.md

Runs are grouped by directory name without "_seedN" (mil_seed1, mil_seed2 -> "mil")
and shown as mean ± std over the seeds. The main table uses the runs trained on
all the gold data; the learning curve uses the gold-only runs trained with
--gold-frac (mil_f25_seed1, baselines_f25_seed1...) plus the full ones.
--bootstrap takes the columns of the main table and reads their test predictions
(data/predictions/test_<run>.jsonl, written by train_mil.py and baselines.py).
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # src/ (paths, criteria, prepare_data...)

import numpy as np
from joblib import Parallel, delayed

from criteria import CRITERION_NAMES
from metrics import load_predictions, mean_std, print_table, results_table, summarize, to_markdown
from paths import PREDICTIONS_DIR, RUNS_DIR


def load_results(split: str) -> list[tuple[str, str, dict, dict, Path]]:
    """(column name, method, train_size, summary, test predictions file) for every baseline and MIL run."""
    results = []
    for path in sorted(RUNS_DIR.glob("baselines*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for method, summary in data[split].items():
            results.append((method, method, data["train_size"], summary,
                            PREDICTIONS_DIR / f"test_{path.stem}_{method}.jsonl"))
    for path in sorted(RUNS_DIR.glob("*/metrics.json")):      # train_mil.py and llm.py runs
        data = json.loads(path.read_text(encoding="utf-8"))
        if split not in data:           # e.g. an LLM evaluated on test only
            continue
        results.append((re.sub(r"_seed\d+$", "", path.parent.name), "MIL", data["train_size"], data[split],
                        PREDICTIONS_DIR / f"test_{path.parent.name}.jsonl"))
    return results


def main_table(results) -> dict[str, list[tuple[dict, Path]]]:
    """Runs trained on all the gold data, grouped by table column: [(summary, test predictions file)]."""
    columns = defaultdict(list)
    for name, method, size, summary, predictions in results:
        if size["gold_frac"] < 1:
            continue
        if method != "MIL" and size["silver_weight"] > 0:
            if method == "majorité":       # same majority with or without silver
                continue
            name += " +silver"
        columns[name].append((summary, predictions))
    return columns


def _draw_scores(runs: dict, idx: np.ndarray) -> dict[str, np.ndarray]:
    """{column: [macro-F1, κ]} on the test articles idx, averaged over the runs (seeds) of each column."""
    scores = {}
    for name, column_runs in runs.items():
        summaries = [summarize(y[idx], p[idx]) for _, y, p in column_runs]
        scores[name] = np.mean([[s["mean_macro_f1"], s["mean_kappa"]] for s in summaries], axis=0)
    return scores


def bootstrap_draws(columns: dict[str, list[Path]], n_draws: int = 1000, seed: int = 0) -> dict[str, np.ndarray]:
    """
    How much the scores depend on which articles happen to be in the test set: draw
    the test articles with replacement, the same draws for every method (paired),
    and recompute macro-F1 and κ of each column (mean over its runs, i.e. seeds).

    Returns {column: array (1 + n_draws, 2)}: row 0 is the real test set, then one
    row per draw; columns macro-F1, κ. Columns without test predictions are skipped.
    """
    runs = {}
    for name, paths in columns.items():
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            print(f"(skipped {name}: no test predictions {missing}; rerun its script)")
            continue
        runs[name] = [load_predictions(p) for p in paths]
    if not runs:
        raise SystemExit("No test predictions: run baselines.py or train_mil.py first")
    uids = next(iter(runs.values()))[0][0]
    if any(r[0] != uids for column_runs in runs.values() for r in column_runs):
        raise SystemExit("The prediction files do not cover the same test articles")

    rng = np.random.default_rng(seed)
    draws = [np.arange(len(uids))] + [rng.integers(0, len(uids), len(uids)) for _ in range(n_draws)]
    scores = cast(list[dict[str, np.ndarray]], Parallel(n_jobs=-1)(delayed(_draw_scores)(runs, idx) for idx in draws))
    print(f"{n_draws} draws of the {len(uids)} test articles")
    return {name: np.array([s[name] for s in scores]) for name in runs}


def bootstrap(columns: dict[str, list[Path]], reference: str, n_draws: int = 1000):
    """Table of bootstrap_draws(): 95 % interval = 2.5th-97.5th percentile of the draws, and the paired Δ vs reference."""
    if reference not in columns:
        raise SystemExit(f"--reference {reference!r} is not among {list(columns)}")
    scores = bootstrap_draws(columns, n_draws)
    if reference not in scores:
        raise SystemExit(f"--reference {reference!r} has no test predictions")

    def cell(point, values, sign=""):
        lo, hi = np.percentile(values, [2.5, 97.5])
        return f"{point:{sign}.3f} [{lo:{sign}.3f}, {hi:{sign}.3f}]"

    header = ["méthode", "macro-F1 [IC 95 %]", f"Δ macro-F1 vs {reference}", "κ linéaire [IC 95 %]", f"Δ κ vs {reference}"]
    rows = []
    ref = scores[reference]
    for name, s in scores.items():
        n_runs = len(columns[name])
        row = [name if n_runs == 1 else f"{name} (n={n_runs})"]
        for k in (0, 1):    # macro-F1, κ
            row.append(cell(s[0, k], s[1:, k]))
            row.append("–" if name == reference else cell(s[0, k] - ref[0, k], s[1:, k] - ref[1:, k], "+"))
        rows.append(row)
    return header, rows


def learning_curve_data(results, family: str):
    """
    Runs trained on a fraction of the gold data (--gold-frac) plus the full ones, gold only.
    Returns curves {method: {gold_frac: [(n gold articles, summary) per seed]}} ("MIL" = the
    <family>_f<pct> runs), the sorted fractions, and the mean number of gold articles per fraction.
    """
    curves = defaultdict(lambda: defaultdict(list))
    for name, method, size, summary, _ in results:
        if size["silver_weight"] > 0 or method == "majorité":
            continue
        if method == "MIL" and re.sub(r"_f\d+$", "", name) != family:
            continue
        curves[method][size["gold_frac"]].append((size["gold"], summary))
    fracs = sorted({f for c in curves.values() for f in c})
    if len(fracs) < 2:
        raise SystemExit("No learning-curve run (--gold-frac < 1): see src/model/README.md")
    n_gold = {f: round(np.mean([n for c in curves.values() for n, _ in c.get(f, [])])) for f in fracs}
    return curves, fracs, n_gold


def learning_curve(results, family: str) -> str:
    """Markdown tables of learning_curve_data(): mean macro-F1 per method, then per criterion for MIL."""
    curves, fracs, n_gold = learning_curve_data(results, family)
    header = ["% gold", "articles gold"] + [f"{m} macro-F1" for m in curves]
    rows = [[f"{f:.0%}", str(n_gold[f])] + [mean_std([s["mean_macro_f1"] for _, s in c.get(f, [])])
                                            for c in curves.values()] for f in fracs]
    crit_header = ["critère (MIL)"] + [f"{f:.0%}" for f in fracs]
    crit_rows = [[crit] + [mean_std([s["per_criterion"].get(crit, {}).get("macro_f1")
                                     for _, s in curves["MIL"].get(f, [])]) for f in fracs]
                 for crit in CRITERION_NAMES]
    return to_markdown(header, rows) + "\n" + to_markdown(crit_header, crit_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--learning-curve", action="store_true")
    parser.add_argument("--family", default="mil",
                        help="MIL runs of the learning curve: <family>_seedN and <family>_f<pct>_seedN")
    parser.add_argument("--bootstrap", action="store_true", help="95 %% intervals on test, by resampling the test articles")
    parser.add_argument("--reference", default="mil", help="--bootstrap: the column the others are compared to")
    args = parser.parse_args()

    results = load_results(args.split)
    if args.learning_curve:
        out = RUNS_DIR / "learning_curve.md"
        text = learning_curve(results, args.family)
        print(text)
    else:
        columns = main_table(results)
        if not columns:
            raise SystemExit("Nothing to report: run baselines.py or train_mil.py first")
        if args.bootstrap:
            header, rows = bootstrap({name: [p for _, p in runs] for name, runs in columns.items()}, args.reference)
            out = RUNS_DIR / f"bootstrap_{args.reference}.md"
        else:
            header, rows = results_table({name: [s for s, _ in runs] for name, runs in columns.items()})
            out = RUNS_DIR / ("results.md" if args.split == "test" else f"results_{args.split}.md")
        print_table(header, rows)
        text = to_markdown(header, rows)
    out.write_text(text, encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
