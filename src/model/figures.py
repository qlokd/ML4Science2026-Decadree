"""
Figures of the report: vector PDFs one column of the two-column LaTeX template wide
(3.4 in), written to figures/<name>.pdf, each with figures/<name>.md holding the
plotted numbers.

    python src/model/figures.py                                   # all the figures
    python src/model/figures.py --only learning_curve silver
    python src/model/figures.py --only evidence_example --uid 2023_r0009 --criterion vocabulaire

  label_distribution  share of the labels -1 / 0 / 1 per criterion, gold training set vs test set
  method_comparison   test macro-F1 of each method with its 95 % bootstrap interval (report.py --bootstrap)
  per_criterion       linear kappa per criterion and method, on the test set
  learning_curve      test macro-F1 against the number of gold training articles (--gold-frac runs)
  ablations           change of macro-F1 per criterion when the lexicon input is removed (mil vs nolex)
  silver              test macro-F1 when training on gold labels only vs gold + silver (tool) labels
  flag_precision      how often a "non conforme" flag (predicted label < 1) is right, per criterion
  evidence_example    contribution of each sentence of one test article to one criterion. Contains
                      article text: figures/evidence_* is not tracked by git.

Inputs: the runs read by report.py (runs/*/metrics.json, runs/baselines*.json, the test
predictions in data/predictions/) and data/processed/dataset.json. evidence_example also
runs a checkpoint (default runs/mil_seed1/model.pt; CPU is enough, the encoder is downloaded
on first use). With no --uid, it takes the first test article (in dataset order) of 8-20
sentences where the checkpoint's run and the human coders both give -1 for --criterion.
"""

import argparse
import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # src/ (paths, criteria...)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

from criteria import CRITERIA, CRITERION_NAMES, IDX_TO_LABEL, IGNORE_INDEX  # noqa: E402
from metrics import flag_precision, load_predictions, to_markdown  # noqa: E402
from paths import PREDICTIONS_DIR, PROCESSED_DIR, REPO_ROOT, RUNS_DIR  # noqa: E402
from report import bootstrap_draws, learning_curve_data, load_results, main_table  # noqa: E402

FIG_DIR = REPO_ROOT / "figures"
WIDTH = 3.4          # inches: one column of the two-column template

# result names (report.py columns) -> display names, in display order. Runs not listed are left out.
METHOD_LABELS = {
    "majorité": "Majority class",
    "lexique+LR": "Lexicon + LR",
    "TF-IDF+LR": "TF-IDF + LR",
    "e5+LR": "e5 + LR",
    "llm_qwen3.5-9b-q8_0": "Qwen3.5 9B zero-shot",
    "llm_qwen3.5-9b-q8_0_think": "Qwen3.5 9B thinking",
    "nolex": "MIL without lexicon",
    "mil": "MIL",
}
METHOD_SHORT = {      # column heads of the heatmap
    "lexique+LR": "Lexicon\n+ LR", "TF-IDF+LR": "TF-IDF\n+ LR", "e5+LR": "e5\n+ LR",
    "llm_qwen3.5-9b-q8_0": "LLM\nplain", "llm_qwen3.5-9b-q8_0_think": "LLM\nthinking", "mil": "MIL",
}
SILVER_RUNS = {"lexique+LR": "lexique+LR +silver", "TF-IDF+LR": "TF-IDF+LR +silver",
               "e5+LR": "e5+LR +silver", "mil": "mil+silver"}
CRITERION_LABELS = {
    "vocabulaire": "vocabulary", "sources": "sources", "validite": "validity of facts",
    "hierarchisation": "hierarchy of facts", "victime": "victim", "agresseur": "perpetrator",
    "relation": "relationship", "mecanismes": "mechanisms", "statistiques": "statistics",
    "autres_violences": "other violence", "citations": "quotes", "ressources": "help resources",
}
KINDS = [("problem", "Problem criteria"), ("presence", "Presence criteria")]   # criteria.CRITERIA "kind"
FEW_FLAGS = 10       # flag_precision: fewer flags than this -> hollow dot

# reference palette (light surface)
METHOD_COLORS = {"mil": "#257de0", "TF-IDF+LR": "#f47230", "e5+LR": "#00b894", "lexique+LR": "#f2a600"}
CONTEXT = "#9c9c9c"                     # de-emphasised marks
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NEG, MID, POS = "#ec4647", "#c2c2c2", "#257de0"      # label scale -1 / 0 / 1 (diverging, gray middle)
LIGHT, DARK = "#84b9f3", "#1757ac"                    # two shades of one hue (before -> after)
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 7, "axes.titlesize": 7.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.labelsize": 7, "axes.labelcolor": INK2,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "xtick.color": INK2, "ytick.color": INK2,
        "ytick.labelcolor": INK, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 0,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.5,
        "legend.fontsize": 6.5, "legend.frameon": False, "text.color": INK,
        "pdf.fonttype": 42, "savefig.dpi": 300,
    })


def new_figure(height: float, **kwargs):
    """A figure exactly one column wide; constrained layout keeps labels, titles and legends inside it."""
    return plt.subplots(figsize=(WIDTH, height), layout="constrained", **kwargs)


def titles(fig, title: str, note: str | None = None):
    """Title at the top left; an optional one-line note (method, caveat) at the bottom left."""
    fig.suptitle(title, x=0.005, ha="left", fontsize=7.5, fontweight="bold", color=INK)
    if note:
        fig.supxlabel(note, x=0.005, ha="left", fontsize=5.5, color=INK2)


def legend(ax, handles, ncol: int):
    """Legend just above the plot, under the title."""
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=ncol, borderaxespad=0,
              handletextpad=0.3, columnspacing=1.0)


def save(fig, name: str, title: str, tables: list, note: str = ""):
    """figures/<name>.pdf (no creation date, so an unchanged figure gives the same file) + the numbers in .md."""
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    parts = [f"# {name}", "", title, ""] + ([note, ""] if note else []) + [to_markdown(h, r) for h, r in tables]
    (FIG_DIR / f"{name}.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"Saved figures/{name}.pdf (+ .md)")


def criterion_rows() -> list[tuple[float, str, int | None]]:
    """Display rows, top to bottom: (y, label, criterion index); index None = heading of a kind of criteria."""
    rows, y = [], 0.0
    for kind, heading in KINDS:
        if rows:
            y -= 0.4                      # space between the two groups
        rows.append((y, heading, None))
        y -= 1
        for i, c in enumerate(CRITERIA):
            if c["kind"] == kind:
                rows.append((y, CRITERION_LABELS[c["key"]], i))
                y -= 1
    return rows


def label_criteria(ax, rows, extra: list[tuple[float, str]] = ()):
    """Criterion names as y tick labels, headings in bold gray."""
    ticks = [(y, label, i is None) for y, label, i in rows] + [(y, label, True) for y, label in extra]
    ax.set_yticks([y for y, _, _ in ticks], [label for _, label, _ in ticks])
    for tick, (_, _, heading) in zip(ax.get_yticklabels(), ticks):
        if heading:
            tick.set_fontweight("bold")
            tick.set_color(INK2)
    ys = [y for y, _, _ in ticks]
    ax.set_ylim(min(ys) - 0.6, max(ys) + 0.6)


def mean_of(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def fmt(v, digits=3):
    """Number for tables and labels; '–' for none, never '-0.00'."""
    if v is None:
        return "–"
    text = f"{v:.{digits}f}"
    return text[1:] if text.startswith("-") and float(text) == 0 else text


def test_columns():
    """Main-table columns of report.py on the test set: {name: [(summary, predictions file) per run]}."""
    return main_table(load_results("test"))


# ------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------

def label_distribution(args):
    articles = json.loads((PROCESSED_DIR / "dataset.json").read_text(encoding="utf-8"))
    sets = [("Training set (gold)", [a for a in articles if a["split"] == "train" and not a["silver"]]),
            ("Test set (2023-24)", [a for a in articles if a["split"] == "test"])]
    rows = criterion_rows()
    fig, axes = new_figure(2.9, ncols=2, sharey=True)
    fig.get_layout_engine().set(wspace=0.06)
    table = []
    shares = {}
    for (name, items), ax in zip(sets, axes):
        labels = np.array([a["labels"] for a in items])
        for _, _, i in rows:
            if i is None:
                continue
            col = labels[:, i][labels[:, i] != IGNORE_INDEX]
            shares[name, i] = [float(np.mean(col == k)) for k in range(3)], len(col)
        for y, _, i in rows:
            if i is None:
                continue
            left = 0.0
            for k, color in enumerate((NEG, MID, POS)):
                share = shares[name, i][0][k]
                ax.barh(y, share, left=left, height=0.62, color=color, edgecolor="white", linewidth=0.7)
                if share >= 0.18 and k != 1:
                    ax.text(left + share / 2, y, f"{share:.0%}", ha="center", va="center", fontsize=5.5,
                            color="white")
                left += share
        ax.set_xlim(0, 1)
        ax.set_xticks([0.25, 0.5, 0.75], ["25%", "50%", "75%"])
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{name}\n{len(items):,} articles", fontsize=6.5, fontweight="normal", color=INK2, loc="center")
    label_criteria(axes[0], rows)
    axes[1].tick_params(axis="y", labelleft=False)
    fig.legend(handles=[Patch(color=c, label=t) for c, t in ((NEG, "−1 problem / missing"), (MID, "0 partial"),
                                                             (POS, "1 good"))],
               loc="outside lower center", ncol=3, handlelength=1, handletextpad=0.4, columnspacing=1.2)
    title = "Share of each human label per criterion"
    titles(fig, title)
    for _, _, i in rows:
        if i is not None:
            table.append([CRITERION_LABELS[CRITERIA[i]["key"]]] + [
                f"{shares[name, i][0][0]:.1%} / {shares[name, i][0][1]:.1%} / {shares[name, i][0][2]:.1%} "
                f"(n={shares[name, i][1]})" for name, _ in sets])
    save(fig, "label_distribution", title, [(["criterion"] + [f"{n}: −1 / 0 / 1" for n, _ in sets], table)],
         "Articles without a label for a criterion are left out of its shares.")


def method_comparison(args):
    columns = test_columns()
    names = [m for m in METHOD_LABELS if m in columns and m != "nolex"]
    scores = bootstrap_draws({m: [p for _, p in columns[m]] for m in names}, n_draws=args.n_draws)
    shown = [m for m in names if m != "majorité"][::-1]          # top to bottom = METHOD_LABELS order
    fig, ax = new_figure(2.0)
    table = []
    for y, m in enumerate(shown):
        point = scores[m][0, 0]
        lo, hi = np.percentile(scores[m][1:, 0], [2.5, 97.5])
        color = METHOD_COLORS["mil"] if m == "mil" else CONTEXT
        ax.plot([lo, hi], [y, y], color=color, lw=1.2, solid_capstyle="round", zorder=2)
        ax.plot(point, y, "o", ms=5, color=color, mec="white", mew=0.8, zorder=3)
        seeds = [s["mean_macro_f1"] for s, _ in columns[m]]
        if len(seeds) > 1:
            ax.plot(seeds, [y - 0.28] * len(seeds), "o", ms=3, mfc="white", mec=color, mew=0.7, zorder=3)
        if m == "mil":
            ax.annotate(f"{point:.3f}", (hi, y), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=6.5, color=INK)
        table.append([METHOD_LABELS[m], f"{point:.3f}", f"[{lo:.3f}, {hi:.3f}]",
                      ", ".join(f"{v:.3f}" for v in seeds) if len(seeds) > 1 else ""])
    if "majorité" in scores:
        floor = scores["majorité"][0, 0]
        ax.axvline(floor, color=AXIS, lw=0.8, zorder=1)
        ax.text(floor + 0.003, len(shown) - 0.55, f"majority class {floor:.3f}", fontsize=6, color=INK2, va="bottom")
        table.append([METHOD_LABELS["majorité"], f"{floor:.3f}", "", ""])
    ax.set_yticks(range(len(shown)), [METHOD_LABELS[m] for m in shown])
    ax.set_ylim(-0.7, len(shown) - 0.2)
    ax.set_xlim(floor - 0.01 if "majorité" in scores else None, None)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Macro-F1 on the test set (531 articles)")
    title = "Test macro-F1 per method, with 95 % bootstrap intervals"
    titles(fig, title, "MIL: mean of 3 seeds, open circles = each seed")
    note = (f"Dots: score on the test set; lines: 2.5th-97.5th percentile over {args.n_draws} resamplings of the "
            "test articles (same draws for every method). MIL: mean of 3 seeds, open circles = each seed.")
    save(fig, "method_comparison", title, [(["method", "macro-F1", "95 % interval", "seeds"], table)], note)


def per_criterion(args):
    columns = test_columns()
    methods = [m for m in METHOD_SHORT if m in columns]
    rows = criterion_rows()
    mean_y = rows[-1][0] - 1.4
    values = {}
    for m in methods:
        for _, _, i in rows:
            if i is not None:
                values[m, i] = mean_of([s["per_criterion"].get(CRITERION_NAMES[i], {}).get("kappa_linear")
                                        for s, _ in columns[m]])
        values[m, "mean"] = mean_of([s["mean_kappa"] for s, _ in columns[m]])
    vmax = max(0.7, max(v for v in values.values() if v is not None))
    cmap, norm = LinearSegmentedColormap.from_list("blue", BLUE_RAMP), Normalize(0, vmax)
    fig, ax = new_figure(3.1)
    cells = [(y, i) for y, _, i in rows if i is not None] + [(mean_y, "mean")]
    for j, m in enumerate(methods):
        for y, i in cells:
            v = values[m, i]
            if v is None:
                continue
            ax.add_patch(Rectangle((j - 0.47, y - 0.45), 0.94, 0.9, color=cmap(norm(max(v, 0))), lw=0))
            ax.text(j, y, fmt(v, 2), ha="center", va="center", fontsize=5.8,
                    color="white" if norm(max(v, 0)) > 0.55 else INK,
                    fontweight="bold" if i == "mean" else "normal")
    label_criteria(ax, rows, extra=[(mean_y, "mean of 12")])
    ax.set_xlim(-0.55, len(methods) - 0.45)
    ax.set_xticks(range(len(methods)), [METHOD_SHORT[m] for m in methods])
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=2, labelsize=6)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    title = "Linear κ per criterion and method on the test set"
    titles(fig, title, "κ = 0: chance agreement with the human labels; MIL: mean of 3 seeds")
    note = "κ is Cohen's linearly weighted kappa between predicted and human labels (0 = chance level). MIL: mean of 3 seeds."
    table = [[CRITERION_LABELS[CRITERIA[i]["key"]] if i != "mean" else "mean of 12"]
             + [fmt(values[m, i]) for m in methods] for _, i in cells]
    save(fig, "per_criterion", title, [(["criterion"] + [METHOD_LABELS[m] for m in methods], table)], note)


def place_end_labels(ax, ends: list[tuple[float, float, str]], min_gap: float, dx: float):
    """Name each line at its right end; labels pushed apart by min_gap (data units) get a leader line."""
    ends = sorted(ends, key=lambda e: e[1])
    ys = [e[1] for e in ends]
    for _ in range(200):                  # push overlapping neighbours apart, half each way
        overlap = False
        for k in range(1, len(ys)):
            if ys[k] - ys[k - 1] < min_gap - 1e-12:
                push = (min_gap - (ys[k] - ys[k - 1])) / 2
                ys[k], ys[k - 1] = ys[k] + push, ys[k - 1] - push
                overlap = True
        if not overlap:
            break
    for (x, y, text), y_label in zip(ends, ys):
        moved = abs(y_label - y) > min_gap / 4
        ax.annotate(text, (x, y), xytext=(x + dx, y_label), textcoords="data", va="center", fontsize=6.5,
                    color=INK, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.5, shrinkA=0, shrinkB=2) if moved else None)


def learning_curve(args):
    curves, fracs, n_gold = learning_curve_data(load_results("test"), "mil")
    order = [("MIL", "mil"), ("TF-IDF+LR", "TF-IDF+LR"), ("e5+LR", "e5+LR"), ("lexique+LR", "lexique+LR")]
    fig, ax = new_figure(2.3)
    table, ends, lows = [], [], []
    for key, name in order:
        if key not in curves:
            continue
        xs, means, stds, cells = [], [], [], {}
        for f in fracs:
            runs = [s["mean_macro_f1"] for _, s in curves[key].get(f, [])]
            if runs:
                xs.append(n_gold[f])
                means.append(np.mean(runs))
                stds.append(np.std(runs, ddof=1) if len(runs) > 1 else 0.0)
                cells[f] = f"{means[-1]:.3f} ± {stds[-1]:.3f}" if len(runs) > 1 else f"{means[-1]:.3f}"
        color = METHOD_COLORS[name]
        ax.errorbar(xs, means, yerr=stds, color=color, lw=1.2, marker="o", ms=3.5, mec="white", mew=0.6,
                    elinewidth=0.8, capsize=0, zorder=3)
        ends.append((xs[-1], means[-1], METHOD_LABELS[name]))
        lows.append(min(np.array(means) - np.array(stds)))
        table.append([METHOD_LABELS[name]] + [cells.get(f, "–") for f in fracs])
    ax.set_xticks([n_gold[f] for f in fracs], [f"{n_gold[f]:,}\n({f:.0%})" for f in fracs])
    ax.set_xlim(n_gold[fracs[0]] - 150, n_gold[fracs[-1]] + 150)
    ax.set_ylim(np.floor(min(lows) * 50) / 50 - 0.005, None)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_xlabel("Gold training articles (share of the gold training set)")
    ax.set_ylabel("Macro-F1 (test)")
    title = "Test macro-F1 against the amount of gold training data"
    titles(fig, title, "Mean ± std over 3 seeds (subsets drawn per seed); LR baselines at 100 %: one run")
    fig.canvas.draw()
    lo, hi = ax.get_ylim()
    min_gap = (hi - lo) * (7.5 / 72) / ax.get_window_extent().height * fig.dpi
    place_end_labels(ax, ends, min_gap, dx=120)
    header = ["method"] + [f"{n_gold[f]:,} ({f:.0%})" for f in fracs]
    save(fig, "learning_curve", title, [(header, table)],
         "Mean ± std of the test macro-F1 over 3 seeds; the gold subsets are drawn per seed (src/model/train_mil.py --gold-frac).")


def run_summaries(run_group: str, split: str = "test") -> list[dict]:
    paths = sorted(RUNS_DIR.glob(f"{run_group}_seed*/metrics.json"))
    return [json.loads(p.read_text(encoding="utf-8"))[split] for p in paths]


def ablations(args):
    with_lex, without = run_summaries("mil"), run_summaries("nolex")
    if not with_lex or len(with_lex) != len(without):
        raise SystemExit("ablations: needs runs/mil_seedN and runs/nolex_seedN with the same seeds")
    rows = criterion_rows()
    mean_y = rows[-1][0] - 1.4
    fig, ax = new_figure(2.7)
    table = []
    entries = [(y, i) for y, _, i in rows if i is not None] + [(mean_y, "mean")]
    for y, i in entries:
        if i == "mean":
            deltas = [a["mean_macro_f1"] - b["mean_macro_f1"] for a, b in zip(with_lex, without)]
        else:
            name = CRITERION_NAMES[i]
            deltas = [a["per_criterion"][name]["macro_f1"] - b["per_criterion"][name]["macro_f1"]
                      for a, b in zip(with_lex, without)]
        d = float(np.mean(deltas))
        ax.barh(y, d, height=0.55, color=POS if d >= 0 else NEG, zorder=2)
        ax.plot([min(deltas), max(deltas)], [y, y], color=INK2, lw=0.8, zorder=3)
        table.append(["mean of 12" if i == "mean" else CRITERION_LABELS[CRITERIA[i]["key"]],
                      f"{d:+.3f}", f"{min(deltas):+.3f}", f"{max(deltas):+.3f}"])
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    label_criteria(ax, rows, extra=[(mean_y, "mean of 12")])
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v:+.2f}".replace("-", "−")))
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Δ test macro-F1: MIL with lexicon − without")
    title = "Effect of the lexicon input, per criterion"
    titles(fig, title, f"Bars: mean over {len(deltas)} seeds; lines: range of the paired seeds (same seed with and without)")
    save(fig, "ablations", title, [(["criterion", "Δ mean", "Δ min", "Δ max"], table)],
         "Δ = macro-F1 of runs/mil_seedN − runs/nolex_seedN (same seed), on the test set. > 0: the lexicon helps.")


def silver_weight(method: str) -> float:
    """Loss weight of the silver articles in the +silver run of a method (train_size.silver_weight)."""
    path = next(RUNS_DIR.glob("mil+silver_seed*/metrics.json")) if method == "mil" else RUNS_DIR / "baselines_silver.json"
    return json.loads(path.read_text(encoding="utf-8"))["train_size"]["silver_weight"]


def silver(args):
    columns = test_columns()
    pairs = [(m, s) for m, s in SILVER_RUNS.items() if m in columns and s in columns][::-1]
    fig, ax = new_figure(1.75)
    table = []
    for y, (gold, both) in enumerate(pairs):
        a = mean_of([s["mean_macro_f1"] for s, _ in columns[gold]])
        b = mean_of([s["mean_macro_f1"] for s, _ in columns[both]])
        ax.plot([a, b], [y, y], color=AXIS, lw=1.2, zorder=1)
        ax.plot(a, y, "o", ms=7, color=LIGHT, mec="white", mew=0.8, zorder=2)    # larger: still visible when b == a
        ax.plot(b, y, "o", ms=4.5, color=DARK, mec="white", mew=0.8, zorder=3)
        table.append([METHOD_LABELS[gold], f"{a:.3f}", f"{b:.3f}", f"{b - a:+.3f}", f"{silver_weight(gold):g}"])
    ax.set_yticks(range(len(pairs)), [METHOD_LABELS[g] for g, _ in pairs])
    ax.set_ylim(-0.6, len(pairs) - 0.4)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Macro-F1 (test)")
    legend(ax, [Line2D([], [], marker="o", ls="", ms=7, color=LIGHT, label="gold labels only"),
                Line2D([], [], marker="o", ls="", ms=4.5, color=DARK, label="gold + silver (tool) labels")], ncol=2)
    title = "Adding silver labels to the training set"
    titles(fig, title, "Silver: 2025-26 articles labelled by the existing tool; MIL: mean of 3 seeds")
    save(fig, "silver", title, [(["method", "gold only", "gold + silver", "Δ", "silver weight"], table)],
         "Silver = articles of 2025-26 labelled by the existing GPT tool, added to the gold training set with the "
         "given loss weight (MIL: mean of 3 seeds).")


def flag_precision_figure(args):
    columns = test_columns()
    candidates = [m for m in ("lexique+LR", "TF-IDF+LR", "e5+LR", "llm_qwen3.5-9b-q8_0", "llm_qwen3.5-9b-q8_0_think")
                  if m in columns]
    best = max(candidates, key=lambda m: mean_of([s["mean_macro_f1"] for s, _ in columns[m]]))
    per_seed = [flag_precision(*load_predictions(p)[1:]) for _, p in columns["mil"]]
    base = flag_precision(*load_predictions(columns[best][0][1])[1:])
    rows = criterion_rows()
    fig, ax = new_figure(3.0)
    table = []
    for y, _, i in rows:
        if i is None:
            continue
        name = CRITERION_NAMES[i]
        mil = [r[name]["precision"] for r in per_seed]
        mil_flags = float(np.mean([r[name]["flags"] for r in per_seed]))
        prevalence = base[name]["problems"] / base[name]["articles"]
        ax.plot([prevalence] * 2, [y - 0.32, y + 0.32], color=INK2, lw=1.0, zorder=2)
        if base[name]["precision"] is not None:
            color = METHOD_COLORS.get(best, CONTEXT)
            few = base[name]["flags"] < FEW_FLAGS          # hollow: a precision from a handful of flags
            ax.plot(base[name]["precision"], y - 0.17, "o", ms=4, color=color, mfc="white" if few else color,
                    mec=color if few else "white", mew=0.8 if few else 0.6, zorder=3, clip_on=False)
        if mean_of(mil) is not None:
            vals = [v for v in mil if v is not None]
            color, few = METHOD_COLORS["mil"], mil_flags < FEW_FLAGS
            ax.plot([min(vals), max(vals)], [y + 0.17] * 2, color=color, lw=1.0, zorder=3)
            ax.plot(mean_of(mil), y + 0.17, "o", ms=4.5, color=color, mfc="white" if few else color,
                    mec=color if few else "white", mew=0.8 if few else 0.6, zorder=4, clip_on=False)
        ax.text(1.16, y, f"{mil_flags:.0f}", transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=6, color=INK)
        table.append([CRITERION_LABELS[CRITERIA[i]["key"]], fmt(mean_of(mil)),
                      "–" if not [v for v in mil if v is not None] else
                      f"{min(v for v in mil if v is not None):.3f}–{max(v for v in mil if v is not None):.3f}",
                      f"{mil_flags:.0f}", fmt(base[name]["precision"]), str(base[name]["flags"]),
                      str(base[name]["problems"]), str(base[name]["articles"]), f"{prevalence:.3f}"])
    ax.text(1.16, rows[0][0], "MIL\nflags", transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=5.5, color=INK2, fontweight="bold")
    label_criteria(ax, rows)
    ax.set_xlim(0, 1)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Precision of the “non conforme” flags (prediction < 1)")
    legend(ax, [Line2D([], [], marker="o", ls="-", lw=1.0, ms=4.5, color=METHOD_COLORS["mil"], mec="white",
                       label="MIL (mean, seed range)"),
                Line2D([], [], marker="o", ls="", ms=4, color=METHOD_COLORS.get(best, CONTEXT), mec="white",
                       label=METHOD_LABELS[best]),
                Line2D([], [], marker="|", ls="", ms=6, mew=1.0, color=INK2, label="flag every article")], ncol=2)
    title = "Precision of the “non conforme” flags per criterion (test)"
    titles(fig, title, f"Flagged test articles whose human label is also < 1; hollow: fewer than {FEW_FLAGS} flags")
    header = ["criterion", "MIL precision", "MIL range (3 seeds)", "MIL flags (mean)", f"{METHOD_LABELS[best]} precision",
              f"{METHOD_LABELS[best]} flags", "non conforme (human)", "labelled articles", "flag everything"]
    save(fig, "flag_precision", title, [(header, table)],
         "Precision = share of the flagged test articles whose human label is also < 1. "
         "'Flag everything' = the precision of flagging every article (share of non conforme articles). "
         f"Hollow dots in the figure: fewer than {FEW_FLAGS} flags. MIL flags: mean over 3 seeds.")


# ------------------------------------------------------------------
# Evidence example (article text: figures/evidence_* is git-ignored)
# ------------------------------------------------------------------

def draw_evidence(sentences: list[str], scores: list[float], indices: list[int], title: str, subtitle: str):
    """Horizontal bars of per-sentence contributions; sentences shortened to 80 characters on two lines."""
    n = len(sentences)
    fig, ax = new_figure(0.27 * n + 0.8)
    ys = np.arange(n)[::-1]
    for y, s in zip(ys, scores):
        ax.barh(y, s, height=0.6, color=NEG if s > 0 else POS, zorder=2)
    labels = [f"S{k + 1}  " + "\n       ".join(textwrap.wrap(" ".join(s.split()), 40, max_lines=2, placeholder=" …"))
              for k, s in zip(indices, sentences)]                # about 80 characters, on two lines at most
    ax.set_yticks(ys, labels, fontsize=5.5, linespacing=1.1)
    fig.canvas.draw()                    # left-align the sentences: pad the ticks by the widest label
    widest = max(t.get_window_extent().width for t in ax.get_yticklabels()) * 72 / fig.dpi
    for tick in ax.get_yticklabels():
        tick.set_horizontalalignment("left")
    ax.tick_params(axis="y", pad=widest + 2)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("Contribution\n(> 0: towards −1)")
    titles(fig, title, subtitle)
    return fig


def label_text(label: int) -> str:
    return {-1: "−1", 0: "0", 1: "1"}[label]


def evidence_example(args):
    from predict import Analyzer

    articles = {a["uid"]: a for a in json.loads((PROCESSED_DIR / "dataset.json").read_text(encoding="utf-8"))}
    c = next(k for k, crit in enumerate(CRITERIA) if crit["key"] == args.criterion)
    uid = args.uid
    if uid is None:
        predictions = PREDICTIONS_DIR / f"test_{args.checkpoint.parent.name}.jsonl"
        if not predictions.exists():
            raise SystemExit(f"evidence_example: no {predictions.name}; pass --uid")
        for line in predictions.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["true"][c] == -1 and row["pred"][c] == -1 and 8 <= len(articles[row["uid"]]["sentences"]) <= 20:
                uid = row["uid"]
                break
        if uid is None:
            raise SystemExit(f"evidence_example: no test article with -1 predicted and coded for {args.criterion}; pass --uid")
    article = articles[uid]
    scored = Analyzer(args.checkpoint).sentence_scores(article["text"])
    scores = scored["towards_bad"][:, c].tolist()
    keep = list(range(len(scores)))
    if len(keep) > 12:                                   # the 10 strongest, in article order
        keep = sorted(sorted(keep, key=lambda s: -abs(scores[s]))[:10])
    pred = IDX_TO_LABEL[int(scored["pred"][c])]
    prob = float(scored["probs"][c, int(scored["pred"][c])])
    true = IDX_TO_LABEL.get(article["labels"][c]) if article["labels"][c] != IGNORE_INDEX else None
    shown = f"{len(keep)} of {len(scores)} sentences" if len(keep) < len(scores) else f"{len(scores)} sentences"
    title = f"Sentence contributions to “{CRITERION_LABELS[args.criterion]}”"
    human = f", human label {label_text(true)}" if true is not None else ""
    subtitle = (f"Test article {uid}: predicted {label_text(pred)} (p = {prob:.2f}){human}\n"
                f"{shown}, checkpoint {args.checkpoint.parent.name}")
    fig = draw_evidence([scored["sentences"][s] for s in keep], [scores[s] for s in keep], keep, title, subtitle)
    table = [[f"S{s + 1}", f"{scores[s]:+.3f}", scored["sentences"][s]] for s in keep]
    save(fig, "evidence_example", title, [(["sentence", "contribution", "text"], table)],
         f"{subtitle}. Contribution = contrib(−1) − contrib(1) of the sentence for this criterion "
         "(mil_model.sentence_evidence): > 0 pushes the article towards −1. Contains article text: not tracked by git.")


FIGURES = {
    "label_distribution": label_distribution,
    "method_comparison": method_comparison,
    "per_criterion": per_criterion,
    "learning_curve": learning_curve,
    "ablations": ablations,
    "silver": silver,
    "flag_precision": flag_precision_figure,
    "evidence_example": evidence_example,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=list(FIGURES), default=list(FIGURES))
    parser.add_argument("--n-draws", type=int, default=1000, help="method_comparison: bootstrap draws")
    parser.add_argument("--uid", help="evidence_example: test article (default: chosen automatically)")
    parser.add_argument("--criterion", default="vocabulaire", choices=[c["key"] for c in CRITERIA],
                        help="evidence_example: criterion key")
    parser.add_argument("--checkpoint", type=Path, default=RUNS_DIR / "mil_seed1" / "model.pt",
                        help="evidence_example: model checkpoint")
    args = parser.parse_args()
    setup_style()
    for name in args.only:
        FIGURES[name](args)


if __name__ == "__main__":
    main()
