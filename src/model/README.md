# Models (MIL model, baselines, prediction)

Needs `data/processed/dataset.json` and the dictionaries of the shared folder (`Outil interne/aid-gem_2025/dictionaries`, read by `lexicon.py`). Both come from the data pipeline, or from the archive `decadree_models.zip` (see "Data access" in the root README). That archive also holds the runs of the report (`runs/`, `data/predictions/`), so `report.py`, `figures.py` and `llm.py` work without retraining anything.

| file | role |
|---|---|
| `embed.py` | frozen sentence encoder (multilingual-e5), used by `train_mil.py`, `baselines.py` and `predict.py` |
| `lexicon.py` | dictionaries of the existing tool + hand-written cues per criterion |
| `mil_model.py` | additive attention-MIL over the sentences: one score per criterion, with each sentence's contribution |
| `train_mil.py` | training and evaluation of the MIL model |
| `baselines.py` | majority, lexicon + logistic regression, TF-IDF + logistic regression, e5 (mean of the sentence embeddings) + logistic regression |
| `metrics.py` | metrics and result tables shared by the scripts above |
| `llm.py` | zero-shot baseline: a local open-weight LLM (Ollama) codes each article with DécadréE's coding table (`criteria.py`) |
| `report.py` | result tables of the report (main table, bootstrap intervals, learning curve), from `runs/` |
| `figures.py` | figures of the report -> `figures/<name>.pdf` + `.md` (list in the root README) |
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

The first script that encodes sentences (training, baselines, `predict.py`, the `evidence_example` figure) downloads the encoder `intfloat/multilingual-e5-base` from the Hugging Face Hub: about 1 GB, needs internet once, then cached.

## Running

Run all commands from the repository root, with the environment activated.

```bash
python src/model/baselines.py                      # -> runs/baselines.json (a few minutes; GPU for the e5 encoding)
for s in 1 2 3; do python src/model/train_mil.py --seed $s; done     # -> runs/mil_seed1/ ... mil_seed3/
python src/model/report.py                         # mean ± std over seeds next to the baselines -> runs/results.md
python src/model/report.py --bootstrap             # 95 % intervals on test, and differences to the MIL -> runs/bootstrap_mil.md
python src/model/figures.py                        # figures of the report -> figures/ (CPU, about 4 min)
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
python src/model/report.py --learning-curve     # -> runs/learning_curve.md
python src/model/figures.py --only learning_curve   # plot -> figures/learning_curve.pdf
```

The 100 % point reuses `runs/mil_seed*` and `runs/baselines.json`.

## Lexicon comparison

What the lexicon input adds to the sentence embeddings: the same model, with the lexicon counts set to zero.

```bash
for s in 1 2 3; do python src/model/train_mil.py --seed $s --no-lexicon --out-dir runs/nolex_seed$s; done
python src/model/report.py      # "nolex" column next to "mil"
python src/model/figures.py --only ablations    # per-criterion difference -> figures/ablations.pdf
```

## Local LLM (zero-shot)

`llm.py` asks a local open-weight model, through [Ollama](https://ollama.com/download), to code each article with DécadréE's coding table (`criteria.py`): for each criterion, a short quote from the article, then the label. Nothing is trained, and no article leaves the machine. Install Ollama first, then:

```bash
ollama pull qwen3.5:9b-q8_0                       # 10 GB, fits a 16 GB GPU
python src/model/llm.py --split val --limit 10    # timing and a look at the answers
python src/model/llm.py                           # whole test set (~9 s per article, 1 h 20 for 531 articles on an RTX 4070 Ti SUPER) -> runs/llm_qwen3.5-9b-q8_0/
python src/model/llm.py --think true              # reasons before answering: ~2.3 min per article, ~20 h -> runs/llm_qwen3.5-9b-q8_0_think/
python src/model/report.py                        # one more column per run; report.py --bootstrap includes them too
```

The answers, with their quotes (and the reasoning with `--think`), are kept in `data/predictions/<run>_answers.jsonl`. An interrupted run resumes where it stopped, so a long run can be split over several sessions. Ollama is contacted only when some article has no answer yet: with the answers of `decadree_models.zip`, `python src/model/llm.py` and `python src/model/llm.py --think true` recompute the scores in seconds, without Ollama or the model. Other models: `--model gpt-oss:20b --think low` (gpt-oss cannot turn its reasoning off).
