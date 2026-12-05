README for the ML4Science 2026 project

## Repository layout

```
src/
├── paths.py          where every file lives (data/, runs/, shared folder)
├── criteria.py       the 12 DécadréE criteria and their codebook
├── text_utils.py     accent folding, boilerplate removal, sentence splitter
├── extraction/       step 1: spreadsheets + article files + URLs -> data/extracted/
├── cleaning/         step 2: clean the texts                     -> data/cleaned/
├── prepare_data.py   step 3: deduplicate, split sentences and data -> data/processed/
├── model/            MIL model, baselines, result tables, prediction (see src/model/README.md)
└── legacy/           first regression model, kept for reference (see src/legacy/README.md)
docs/
├── project-2-description.pdf   project description
└── known_data_problems.md      problems found in the spreadsheets and how the pipeline handles them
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

**Long paths (Windows only, required).** Some files of the shared folder have very long names: once placed in the repository, more than 300 paths exceed the 260-character limit of Windows. Without the setting below, copying the folder or reading these files fails. Do it once, in an **administrator** PowerShell, then restart the computer:

```powershell
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
```

### Shared data folder

The shared data folder `2026_PeaceTechHackaton_DossierPartagé/` is not tracked by git. Copy it to the repository root: the spreadsheets and the article files are read from there.

### OCR (optional but recommended)

OCR of the screenshots (PNG/JPG articles, mostly 2019-2021) needs the `tesseract` program with French. Without it, the extraction still runs, but about 200 screenshots get no text.

```bash
sudo dnf install tesseract tesseract-langpack-fra        # Fedora
sudo apt install tesseract-ocr tesseract-ocr-fra         # Ubuntu / Debian
brew install tesseract tesseract-lang                    # macOS
```

On **Windows**, use the installer from [UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki) and tick **French** under "Additional language data" during the installation. Tesseract is found automatically in `C:\Program Files\Tesseract-OCR`. If you installed it elsewhere, set `TESSERACT_CMD` to the full path of `tesseract.exe`.

### Check the installation

```bash
python src/extraction/extract.py --list
```

Every spreadsheet must be found, and the last line must say `OCR (tesseract + fra) available: True`.

## Data pipeline

Run all commands from the repository root, with the environment activated. They are the same on Windows: Python accepts `/` in paths.

```bash
python src/extraction/extract.py --list     # check that every spreadsheet is found
python src/extraction/extract.py            # 1. spreadsheets -> data/extracted/ (network for the URLs, cached)
python src/cleaning/clean_all.py            # 2. data/extracted/ -> data/cleaned/ (~15 s)
python src/prepare_data.py                  # 3. data/cleaned/ -> data/processed/dataset.json (~25 s)
```

All data lives in `data/`, which is ignored by git because the articles are not public. Paths are defined in `src/paths.py`.

```
data/
├── raw/          cache of the extraction: web pages, converted files, title searches
├── extracted/    <source>.json + <source>_report.json   one record per spreadsheet row
├── cleaned/      <source>.json + <source>_review.json   rows without usable text go to *_review.json
├── processed/    dataset.json + data_report.json
└── files/        team documents (PLAN.md, ...)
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

## Models

The models start from `data/processed/dataset.json` and need the extra dependencies of `requirements-model.txt` (PyTorch first, from its own index). Setup, commands and file roles are in [`src/model/README.md`](src/model/README.md).
