"""
Central place for all data paths.

Everything that contains article text lives under <repo>/data/, which is NOT
tracked by git (the articles are not public):

    data/raw/          cache of the extraction (web pages, converted files, title searches)
    data/extracted/    <source>.json        one record per spreadsheet row (src/extraction/extract.py)
    data/cleaned/      <source>.json        output of src/cleaning/clean_all.py
    data/processed/    dataset.json (src/prepare_data.py), embeddings, lexicon features
    data/predictions/  model outputs (contain sentences)
    data/files/        team documents (plan, notes)

Trained models and their metrics go to <repo>/runs/ (one folder per run),
also not tracked by git.

(data/extracted/input_YYYY.json and data/cleaned/cleaned_YYYY.json are the
outputs of the first, legacy extraction; prepare_data.py --legacy still reads them.)
"""

from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
WEB_CACHE_DIR = RAW_DIR / "web"
FILE_CACHE_DIR = RAW_DIR / "files"
SEARCH_CACHE_DIR = RAW_DIR / "search"
EXTRACTED_DIR = DATA_DIR / "extracted"
CLEANED_DIR = DATA_DIR / "cleaned"
PROCESSED_DIR = DATA_DIR / "processed"
PREDICTIONS_DIR = DATA_DIR / "predictions"

RUNS_DIR = REPO_ROOT / "runs"
SHARED_DIR = REPO_ROOT / "2026_PeaceTechHackaton_DossierPartagé"
