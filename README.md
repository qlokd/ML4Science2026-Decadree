# Coding press articles on gender-based violence with an interpretable model

EPFL Machine Learning course (CS-433, ML4Science), with the lab **DécadréE**.

**Team:** F. Manuel Alvarez, Yuki Crivelli, Loïc Fague   
**Report:** link will be provided when the report is complete

DécadréE reads French-language Swiss press articles about sexist and sexual violence and codes each one with a coding table of **12 criteria**: vocabulary, sources, validity of the facts, hierarchy of the facts, how the victim and the perpetrator are portrayed, and so on (see `src/criteria.py`). Each criterion gets a label **−1** (problematic or missing), **0** (ambiguous or partial) or **1** (good). The task is to predict these 12 labels from the text of an article, and to show which sentences justify each prediction.

The main model is an additive attention-MIL over the sentences of the article: a bag of sentences per article, one score per criterion, with each sentence's exact contribution. It is built on a frozen multilingual sentence encoder (multilingual-e5-base) and on the dictionaries of DécadréE's existing tool. It is compared with a majority baseline, three logistic regressions (lexicon, TF-IDF, mean e5 embedding) and a zero-shot local LLM.

- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Data access](#data-access)
- [Reproducing the report](#reproducing-the-report)
- [Validation strategy](#validation-strategy)
- [Data pipeline](#data-pipeline) and [what could not be fetched](#what-could-not-be-fetched)
- [Models](#models) and [figures](#figures)
- [References](#references)

## Repository layout

```
src/
├── paths.py          where every file lives (data/, runs/, shared folder)
├── criteria.py       the 12 DécadréE criteria and their codebook
├── text_utils.py     accent folding, boilerplate removal, sentence splitter
├── get_data.py       install the private data archives (see Data access)
├── pack_data.py      build these archives (team only)
├── extraction/       step 1: spreadsheets + article files + URLs -> data/extracted/
├── cleaning/         step 2: clean the texts                     -> data/cleaned/
├── prepare_data.py   step 3: deduplicate, split sentences and data -> data/processed/
├── model/            MIL model, baselines, LLM, result tables, figures, prediction (see src/model/README.md)
└── legacy/           first regression model, kept for reference, not in the report (see src/legacy/README.md)
figures/              figures of the report (PDF), each with the plotted numbers (.md)
docs/
├── project-2-description.pdf   project description
└── known_data_problems.md      problems found in the spreadsheets and how the pipeline handles them
data_archives.json    content, size and SHA-256 of the two data archives
```

## Setup

We use [uv](https://docs.astral.sh/uv/) to manage the Python environment.

### Linux / macOS

```bash
# 1. Install uv (once)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Create a virtual environment with Python 3.12
uv venv --python 3.12 .venv
# Activate the environment (needs to be done in every new shell)
source .venv/bin/activate

# 3. Install the dependencies
uv pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
# 1. Install uv (once), then open a new terminal
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. Create and activate the environment (activation needed in every new terminal)
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1
#    If PowerShell refuses to run the script, allow it once for your user:
#    Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
#    (cmd.exe: .venv\Scripts\activate.bat   |   Git Bash: source .venv/Scripts/activate)

# 3. Install the dependencies
uv pip install -r requirements.txt

# 4. Recommended: UTF-8 everywhere (accents in file names and logs)
setx PYTHONUTF8 1          # takes effect in new terminals
```

On Windows, also enable long paths before installing the data: see [Windows: long paths](#windows-long-paths).

### Model dependencies

The models, the result tables and the figures need the extra dependencies of `requirements-model.txt`, with PyTorch installed first from its own index (CPU or CUDA build). The commands are in [`src/model/README.md`](src/model/README.md#setup).

### OCR (optional, only to re-run the extraction)

OCR of the screenshots (PNG/JPG articles, mostly 2019-2021) needs the `tesseract` program with French. Without it, the extraction still runs, but about 200 screenshots get no text.

```bash
sudo dnf install tesseract tesseract-langpack-fra        # Fedora
sudo apt install tesseract-ocr tesseract-ocr-fra         # Ubuntu / Debian
brew install tesseract tesseract-lang                    # macOS
```

On **Windows**, use the installer from [UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki) and tick **French** under "Additional language data" during the installation. Tesseract is found automatically in `C:\Program Files\Tesseract-OCR`. If you installed it elsewhere, set `TESSERACT_CMD` to the full path of `tesseract.exe`.

## Data access

The articles and DécadréE's coding files are **not public**. DécadréE does not allow publishing them, so they are not in this repository: `data/`, `runs/` and the shared folder are ignored by git. The graders receive a private drive link and its password with the submission. The link holds two archives:

| archive | size | contents | enough for |
|---|---|---|---|
| `decadree_models.zip` | 15 MB | `data/processed/dataset.json` and `data_report.json`; the 12 dictionaries of DécadréE's tool; `runs/`: the metrics of every run, the result tables and the 3 final MIL checkpoints; `data/predictions/`: the test predictions of every run and the LLM answers | every table and figure of the report, retraining the models, `predict.py` |
| `decadree_pipeline.zip` | 1.2 GB | the spreadsheets and article files of the shared folder (only the files the extraction reads); `data/raw/` (cache of the downloaded pages and searches); `data/extracted/`; `data/cleaned/merged.json` (legacy model) | re-running the extraction (offline), the cleaning and `prepare_data.py`, which rebuild the same `dataset.json` |

`data_archives.json` lists the size, number of files and SHA-256 of each archive.

1. Clone the repository and do the [setup](#setup). On Windows, enable [long paths](#windows-long-paths) first.
2. Open the link, enter the password and download both archives **in the browser**. Some drives decrypts the files in the browser, so the link can't be downloaded by a script.
3. **Move both archives to the root folder of the repository**, next to this `README.md`. They are ignored by git (`*.zip` in `.gitignore`), and they can be deleted once installed.
4. From the repository root, with the environment activated, run:

```bash
python src/get_data.py decadree_models.zip decadree_pipeline.zip
```

To leave the archives where they are, give their paths instead, e.g. `python src/get_data.py ~/Downloads/decadree_models.zip ~/Downloads/decadree_pipeline.zip`.

`get_data.py` computes the SHA-256 of each file and looks it up in `data_archives.json`, so an incomplete download or a wrong file stops with a clear message. It then unpacks the archive into the repository, overwriting existing files, checks the result and prints the next commands. Each archive can be installed alone: `decadree_models.zip` is enough to reproduce the report. A direct download link also works (`python src/get_data.py "<link>"`, saved in `data/downloads/`), but a Proton Drive link, for example, doesn't.

The team builds the archives with `python src/pack_data.py --out data/archives`, which also rewrites `data_archives.json`. The archives are deterministic: the same files give the same SHA-256.

### Windows: long paths

Some article files have very long names. Inside the repository, the longest path of `decadree_pipeline.zip` has 242 characters, so in most folders it exceeds the 260-character limit of Windows, and unpacking or reading these files fails. Either:

- enable long paths once, then restart the computer. In an **administrator** PowerShell:

  ```powershell
  New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
  ```

  or, with the Group Policy editor (`gpedit.msc`): Computer Configuration > Administrative Templates > System > Filesystem > **Enable Win32 long paths**;
- or clone the repository right under the drive root, e.g. `C:\decadree`.

`decadree_models.zip` alone has no long path.

### Shared data folder (team)

The team works with DécadréE's shared folder `2026_PeaceTechHackaton_DossierPartagé/` copied to the repository root (git-ignored). The spreadsheets and the article files are read from there. `decadree_pipeline.zip` installs the part of it that the extraction reads.

## Reproducing the report

All commands run from the repository root, with the environment activated. **With `decadree_models.zip` only**, every table and figure is rebuilt from the shipped runs on a CPU:

| report item | command | output | hardware, time |
|---|---|---|---|
| main result table: test, mean ± std over 3 seeds | `python src/model/report.py` | `runs/results.md` | CPU, seconds |
| same on the validation set | `python src/model/report.py --split val` | `runs/results_val.md` | CPU, seconds |
| 95 % bootstrap intervals and paired differences to the MIL | `python src/model/report.py --bootstrap` | `runs/bootstrap_mil.md` | CPU, 2–5 min |
| learning-curve table | `python src/model/report.py --learning-curve` | `runs/learning_curve.md` | CPU, seconds |
| all the figures | `python src/model/figures.py` | `figures/*.pdf` + `.md` | CPU, about 4 min; downloads e5-base (about 1 GB) the first time |
| LLM rows, re-scored from the shipped answers | `python src/model/llm.py` and `python src/model/llm.py --think true` | `runs/llm_*/metrics.json`, `data/predictions/test_llm_*.jsonl` | CPU, seconds, no Ollama needed |
| dataset statistics (splits, label distribution, duplicates) | shipped in the archive; rebuilt by `python src/prepare_data.py` (needs `decadree_pipeline.zip`) | `data/processed/data_report.json` | CPU, about 25 s |

**Retraining everything.** These are the commands that produced the shipped runs, on one NVIDIA RTX 4070 Ti SUPER (16 GB): 2 h 30 for all the trainings. One MIL run takes 1.5–6 min. Each run first encodes the 136 124 sentences of the dataset with the frozen encoder (no cache): under a minute on that GPU. On a CPU, each run would take hours (estimated: on a laptop CPU, the encoding alone took 38 min with the smaller e5-small).

```bash
python src/model/baselines.py                           # -> runs/baselines.json (about 10 min)
python src/model/baselines.py --with-silver             # -> runs/baselines_silver.json
for s in 1 2 3; do
  python src/model/train_mil.py --seed $s                                              # mil (main model)
  python src/model/train_mil.py --seed $s --no-lexicon --out-dir runs/nolex_seed$s       # lexicon ablation
  python src/model/train_mil.py --seed $s --silver-weight 0.5 --out-dir runs/mil+silver_seed$s
  python src/model/train_mil.py --seed $s --class-weight-power 0 --out-dir runs/mil_cw0_seed$s
  python src/model/train_mil.py --seed $s --class-weight-power 1 --out-dir runs/mil_cw1_seed$s
  for f in 25 50 75; do                                                                 # learning curve
    python src/model/train_mil.py --gold-frac 0.$f --seed $s
    python src/model/baselines.py --gold-frac 0.$f --seed $s
  done
done
python src/model/report.py && python src/model/report.py --split val
python src/model/report.py --bootstrap && python src/model/report.py --learning-curve
python src/model/figures.py
```

The zero-shot LLM (`llm.py`) needs [Ollama](https://ollama.com/download) and the model `qwen3.5:9b-q8_0` (10 GB, fits a 16 GB GPU) only for articles that have no cached answer yet. On the same GPU it takes about 9 s per article (80 min for the 531 test articles), and with `--think true` 137 s per article (about 20 h). See [`src/model/README.md`](src/model/README.md#local-llm-zero-shot).

The full data pipeline, from the spreadsheets to `dataset.json`, is described [below](#data-pipeline). With `decadree_pipeline.zip`, `extract.py --offline` + `clean_all.py` + `prepare_data.py` need no network (about 1 min in total), and they rebuild a `dataset.json` byte-identical to the shipped one.

## Validation strategy

- **Temporal test set.** The test set is every hand-coded (gold) article of **2023 and 2024**: 531 articles (304 + 227). The models are trained on older articles and evaluated on newer ones, as the tool would be used. Training and early stopping never see it.
- **Validation set.** 15 % of the groups of near-duplicate gold articles of the other years: 366 articles. The MIL keeps the epoch with the best validation macro-F1 (early stopping, patience 10). `report.py --split val` gives the result table on this set. The draw is keyed by a hash of each group's smallest uid, so it does not move when other articles change.
- **No leakage through duplicates.** One press-agency dispatch is often reused by several outlets. Articles whose 5-word shingles have a Jaccard similarity ≥ 0.7 are put in the same group (`prepare_data.group_near_duplicates`), and a group never spans two splits (`prepare_data.assign_splits`). In validation and test, only one copy per group is scored. A silver copy of an evaluation article, or an older copy of a test article, is dropped.
- **Training data.** 2 596 gold articles, plus 1 896 "silver" articles (mostly 2025) whose labels come from DécadréE's GPT-based tool. Silver labels are used only in the `+silver` experiments and never for evaluation.
- **Seeds and uncertainty.** Every MIL configuration is trained with 3 seeds and reported as mean ± std. The logistic regressions are deterministic, so they have one run each. `report.py --bootstrap` resamples the 531 test articles 1 000 times. Each draw is shared by all methods (paired), which gives a 95 % percentile interval for each score and for each difference to the MIL.
- **Metrics.** Macro-F1 over the three labels, averaged over the 12 criteria (main metric, because the labels are imbalanced), linear weighted Cohen's κ, and per-criterion scores (`src/model/metrics.py`).
- **Why no k-fold cross-validation.** Folds would mix the years, so the models would be trained on articles more recent than those they are tested on, which is not how the tool is used. The coding table of 2023–24 also differs slightly from the older sheets (`src/criteria.py`). The fixed temporal split with 3 seeds and the paired bootstrap measures both the training randomness and the sampling of the test articles. A k-fold run would also multiply the cost: the LLM with reasoning already takes about 20 h for one pass over the test set.

## Data pipeline

Run all commands from the repository root, with the environment activated. They are the same on Windows: Python accepts `/` in paths.

```bash
python src/extraction/extract.py --list     # check that every spreadsheet is found (and whether OCR is available)
python src/extraction/extract.py            # 1. spreadsheets -> data/extracted/ (network for the URLs, cached)
python src/cleaning/clean_all.py            # 2. data/extracted/ -> data/cleaned/ (~15 s)
python src/prepare_data.py                  # 3. data/cleaned/ -> data/processed/dataset.json (~25 s)
```

With `decadree_pipeline.zip` installed, use `python src/extraction/extract.py --offline` for step 1: everything is read from the cache in `data/raw/`, in under a minute. `extract.py --list` must find every spreadsheet, and its last line says whether OCR (tesseract + French) is available. With the shipped cache, tesseract is not needed: the converted files are cached by content.

All data lives in `data/`, which is ignored by git because the articles are not public. Paths are defined in `src/paths.py`.

```
data/
├── raw/          cache of the extraction: web pages, converted files, title searches
├── extracted/    <source>.json + <source>_report.json   one record per spreadsheet row
├── cleaned/      <source>.json + <source>_review.json   rows without usable text go to *_review.json
├── processed/    dataset.json + data_report.json
└── predictions/  test predictions of every run, LLM answers, predict.py reports
```

The problems found in the spreadsheets, and how each step handles them, are listed in [docs/known_data_problems.md](docs/known_data_problems.md).

### 1. Extraction (`src/extraction/`)

The sources (one per spreadsheet or CSV of the shared folder) are listed in `src/extraction/sources.py`. Each spreadsheet row becomes one record that keeps **every cell** (`columns`), the hyperlinks behind the cells, the 12 criteria, normalised fields (media, rubric, sub-criteria...) and where the text comes from. In order, the text comes from:

1. a text column of the sheet;
2. a local file whose name is in the `identifiant` or `lien` column (PDF, screenshot via OCR, docx);
3. the URL;
4. a web search on the title (2025 only);
5. the row above, for the "idem" rows of 2019-20.

Rows without text are kept, and `text_status` says why.

Everything downloaded or converted is cached in `data/raw/`. A second run needs no network and gives the same result.

```bash
python src/extraction/extract.py --dry-run                 # read the sheets and match the files only
python src/extraction/extract.py --sources 2019-20 --limit 20
python src/extraction/extract.py --offline                 # files + cache only
python src/extraction/extract.py --retry-failed            # re-try cached errors / timeouts
python src/extraction/extract.py --seed-titles data/extracted/input_2025.json
                                                           # reuse the 2025 title searches of the first extraction (~2 h saved)
```

### 2. Cleaning (`src/cleaning/`)

`clean_all.py` runs `preprocesser.py` on every extracted source. It normalises Unicode and whitespace, removes email and PDF headers (forwarded Keystone-ATS dispatches, page numbers...), repairs words cut across lines and rebuilds the paragraphs. Rows with less than 40 words of usable text go to `data/cleaned/<source>_review.json` with all their data, so nothing is lost.

For web and spreadsheet texts, one line is one paragraph, so single line breaks are kept as paragraph boundaries. Otherwise the title, the lead and the first paragraph would be glued into one sentence. A rubric glued to the title ("FootballLe Graët?") is also cut off.

### 3. Modelling dataset (`src/prepare_data.py`)

1. loads every cleaned source with its year and label quality (gold = coded by hand, silver / tool_corrected = output of the GPT tool);
2. removes boilerplate (cookie banners, "Vous avez trouvé une erreur?"...) and drops paywall teasers, texts under 60 words and articles without labels;
3. drops scraping errors: the same text attached to several unrelated URLs;
4. groups near-duplicates (ATS dispatches reused by several outlets), so that a group never spans two splits;
5. splits the texts into sentences;
6. temporal split: test = 2023 + 2024 (gold), validation = 15 % of the groups of the other gold years, train = the rest (+ silver, flagged);
7. writes `data/processed/dataset.json` and `data/processed/data_report.json` (counts per step and split, label distribution, label agreement between duplicated gold articles).

`python src/prepare_data.py --help` lists the options (test years, duplicate threshold, minimum length...).

The first extraction of the project (`data/cleaned/cleaned_YYYY.json`) can still be used with `python src/prepare_data.py --legacy`.

### What could not be fetched

Of the **7 544** spreadsheet rows, **6 147** have a text after the extraction (`data/extracted/*_report.json`). The 1 397 others:

| reason | rows | labels |
|---|---|---|
| 2025 rows without a link whose title was not searched on the web (not run: silver labels only) | 548 | silver |
| Swissdox links: the press archive needs a login | 373 | gold (1 unlabelled) |
| other download errors, mostly blick.ch, which answers HTTP 403 to scripts (175 rows of 2022–24) | 184 | gold |
| 2025 titles too short to search reliably (fewer than 4 meaningful words) | 170 | silver |
| page removed (HTTP 404/410) or no search result | 67 | gold (4 unlabelled) |
| article file named in the sheet but missing from the shared folder | 48 | gold |
| no link, or an "idem" row whose row above has no text | 7 | gold |

The cleaning sets aside 34 texts with less than 40 usable words (`data/cleaned/*_review.json`). `prepare_data.py` then drops **471** texts that are only the free part of a paywalled article (`partial` fetch), 9 paywall teasers, 27 texts under 60 words, 71 articles without labels and 2 scraping errors. The final dataset has **5 533** articles (`data/processed/data_report.json`).

## Models

The models start from `data/processed/dataset.json`. Setup, commands, options and the role of each file are in [`src/model/README.md`](src/model/README.md).

`src/legacy/` holds the first model of the project (a CamemBERT regression with a random split). It is kept for reference and not used in the report: see [`src/legacy/README.md`](src/legacy/README.md).

## Figures

```bash
python src/model/figures.py                       # all the figures -> figures/<name>.pdf + figures/<name>.md
python src/model/figures.py --only learning_curve silver
```

Each figure is a vector PDF one column wide (3.4 in), next to a `.md` file with the plotted numbers. Rerunning gives byte-identical files.

| figure | shows |
|---|---|
| `label_distribution` | share of the labels −1 / 0 / 1 per criterion, gold training set vs test set |
| `method_comparison` | test macro-F1 of each method with its 95 % bootstrap interval |
| `per_criterion` | linear κ per criterion and method on the test set |
| `learning_curve` | test macro-F1 against the number of gold training articles |
| `ablations` | change of macro-F1 per criterion when the lexicon input is removed |
| `silver` | test macro-F1 with gold labels only vs gold + silver labels |
| `flag_precision` | how often a "problematic" flag (predicted label < 1) is right, per criterion |
| `evidence_example` | contribution of each sentence of one test article to one criterion. It quotes the article, so `figures/evidence_*` is not tracked by git; it is rebuilt with the command above. |

## References

Models and methods:

- **multilingual-e5-base** (frozen sentence encoder, `src/model/embed.py`): L. Wang, N. Yang, X. Huang, L. Yang, R. Majumder, F. Wei, *Multilingual E5 Text Embeddings: A Technical Report*, arXiv:2402.05672, 2024. Model: [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base).
- **Gated attention MIL**: M. Ilse, J. M. Tomczak, M. Welling, *Attention-based Deep Multiple Instance Learning*, ICML 2018.
- **Additive MIL**: S. A. Javed et al., *Additive MIL: Intrinsically Interpretable Multiple Instance Learning for Pathology*, NeurIPS 2022.
- **Qwen3.5-9B** through **Ollama** (zero-shot baseline, `src/model/llm.py`): Qwen team, Alibaba, model `qwen3.5:9b-q8_0` from the [Ollama library](https://ollama.com/library/qwen3.5), run locally with [Ollama](https://ollama.com).
- **CamemBERT** (legacy model only): L. Martin et al., *CamemBERT: a Tasty French Language Model*, ACL 2020.
- **Cohen's weighted κ**: J. Cohen, *Weighted kappa: Nominal scale agreement with provision for scaled disagreement or partial credit*, Psychological Bulletin 70(4), 1968.
- **Bootstrap**: B. Efron, R. J. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, 1993.
- **trafilatura** (text of web pages): A. Barbaresi, *Trafilatura: A Web Scraping Library and Command-Line Tool for Text Discovery and Extraction*, ACL 2021 System Demonstrations.
- **Tesseract OCR**: R. Smith, *An Overview of the Tesseract OCR Engine*, ICDAR 2007.

Libraries (versions pinned in `requirements.txt` and `requirements-model.txt`):

- [PyTorch](https://pytorch.org) 2.15.0: A. Paszke et al., *PyTorch: An Imperative Style, High-Performance Deep Learning Library*, NeurIPS 2019.
- [Hugging Face Transformers](https://github.com/huggingface/transformers) 5.24.1: T. Wolf et al., *Transformers: State-of-the-Art Natural Language Processing*, EMNLP 2020 System Demonstrations.
- [scikit-learn](https://scikit-learn.org) 1.9.1: F. Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12, 2011.
- [NumPy](https://numpy.org) 2.5.5, [matplotlib](https://matplotlib.org) 3.11.2 (figures), [joblib](https://joblib.readthedocs.io) 1.6.0 (parallel bootstrap), [tqdm](https://github.com/tqdm/tqdm) 4.70.1.
- Data pipeline: [trafilatura](https://trafilatura.readthedocs.io) 2.4.0, [Beautiful Soup](https://www.crummy.com/software/BeautifulSoup/) 4.15.0, [requests](https://requests.readthedocs.io) 2.34.2, [PyMuPDF](https://pymupdf.readthedocs.io) 2.2 (PDF text, AGPL-3.0), [pytesseract](https://github.com/madmaze/pytesseract) 0.3.13 and [Pillow](https://python-pillow.org) 13.0.0 (OCR), [openpyxl](https://openpyxl.readthedocs.io) 3.1.5 (spreadsheets), [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz) 3.14.6 (cleaning statistics), [ddgs](https://github.com/deedy5/ddgs) 9.16.1 (2025 title searches).

Data owned by DécadréE, used with their permission and not redistributed:

- the press articles and their coding spreadsheets (labels), 2018–2026;
- the coding table of the 12 criteria, copied word for word in `src/criteria.py` and in the LLM prompt (`src/model/llm.py`);
- the dictionaries of their existing tool (`Outil interne/aid-gem_2025/dictionaries`, read by `src/model/lexicon.py`), and the labels of their GPT-based tool (silver labels).
