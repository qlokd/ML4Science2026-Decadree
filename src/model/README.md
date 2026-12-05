# Models (MIL model, baselines, prediction)

Needs the data pipeline first (see the README at the root): `data/processed/dataset.json`, and the dictionaries of the shared folder (`Outil interne/aid-gem_2025/dictionaries`, read by `lexicon.py`).

| file | role |
|---|---|
| `embed.py` | frozen sentence encoder (multilingual-e5), used by `train_mil.py`, `baselines.py` and `predict.py` |
| `lexicon.py` | dictionaries of the existing tool + hand-written cues per criterion |
| `mil_model.py` | additive attention-MIL over the sentences: one score per criterion, with each sentence's contribution |
| `train_mil.py` | training and evaluation of the MIL model |
| `baselines.py` | majority, lexicon + logistic regression, TF-IDF + logistic regression, e5 (mean of the sentence embeddings) + logistic regression |
| `metrics.py` | metrics and result tables shared by the scripts above |
| `report.py` | result table and learning curve of the report, from `runs/` |
| `predict.py` | analysis of one article: JSON report + highlighted HTML |

## Setup

On top of the data pipeline environment:

```bash
# 1. Install PyTorch, with CUDA 13.2 (NVIDIA GPU, driver >= 580: see the top right of nvidia-smi):
uv pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
#    or CPU only: uv pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

# 2. Install the other dependencies
uv pip install -r requirements-model.txt

# 3. Check
python -c "import torch, transformers, sklearn; print(torch.__version__, torch.cuda.is_available())"
```

## Running

Run all commands from the repository root, with the environment activated.

```bash
python src/model/baselines.py                      # -> runs/baselines.json (a few minutes; GPU for the e5 encoding)
for s in 1 2 3; do python src/model/train_mil.py --seed $s; done     # -> runs/mil_seed1/ ... mil_seed3/
python src/model/report.py                         # mean ± std over seeds next to the baselines -> runs/results.md
python src/model/report.py --bootstrap             # 95 % intervals on test, and differences to the MIL -> runs/bootstrap_mil.md
python src/model/predict.py --uid 2023_r0044       # one article -> data/predictions/2023_r0044.json + .html
```

Each run writes `runs/<run>/model.pt` and `runs/<run>/metrics.json`, plus `data/predictions/test_<run>.jsonl` (labels and probabilities per test article, for error analysis). `runs/` is git-ignored.

Each `train_mil.py` run first encodes all the sentences with the frozen encoder: under a minute on a GPU, much longer on a CPU. The lexicon features are cached in `data/processed/` and recomputed automatically when `dataset.json` or the dictionaries change.

Other options:

```bash
python src/model/baselines.py --with-silver                             # + the GPT-labelled articles
python src/model/train_mil.py --seed 1 --silver-weight 0.5 --out-dir runs/silver_seed1
python src/model/train_mil.py --seed 1 --class-weight-power 1 --out-dir runs/mil_cw1_seed1   # weight of the rare labels (default 0.5)
python src/model/predict.py --text-file article.txt --checkpoint runs/mil_seed2/model.pt
```

## Learning curve

Scores as a function of the number of hand-coded (gold) training articles. The subsets are drawn per near-duplicate group and nested (the 25 % subset is part of the 50 % one).

```bash
for f in 25 50 75; do for s in 1 2 3; do
  python src/model/train_mil.py --gold-frac 0.$f --seed $s          # -> runs/mil_f25_seed1 ...
  python src/model/baselines.py --gold-frac 0.$f --seed $s          # -> runs/baselines_f25_seed1.json ...
done; done
python src/model/report.py --learning-curve     # -> runs/learning_curve.md (.png if matplotlib is installed)
```

The 100 % point reuses `runs/mil_seed*` and `runs/baselines.json`.

## Lexicon comparison

What the lexicon input adds to the sentence embeddings: the same model, with the lexicon counts set to zero.

```bash
for s in 1 2 3; do python src/model/train_mil.py --seed $s --no-lexicon --out-dir runs/nolex_seed$s; done
python src/model/report.py      # "nolex" column next to "mil"
```
