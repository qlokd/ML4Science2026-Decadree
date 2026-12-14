"""
Pack the private data of the project into the two archives that can be reinstalled
with src/get_data.py, and write their SHA-256 to data_archives.json.
We run it on the machine that has the shared folder, data/ and runs/.

    python src/pack_data.py --out data/archives                  # both archives
    python src/pack_data.py --out data/archives --only models    # one of them

  decadree_models.zip    dataset.json, the lexicon dictionaries, the metrics and
                         test predictions of every run, the LLM answers and the
                         3 final checkpoints: rebuild every table and figure,
                         retrain the models
  decadree_pipeline.zip  the spreadsheets and article files of the shared folder,
                         the download cache (data/raw/), the extracted texts and
                         the inputs of the legacy model: re-run the extraction
                         (offline), the cleaning and prepare_data.py

Every input is checked first (e.g. each test prediction file must cover exactly
the test split of dataset.json); the script stops on the first problem.

The archives are deterministic (sorted members, fixed timestamps): packing the
same files again gives the same SHA-256. After packing, we upload both archives
and commit data_archives.json.

Not packed: the embedding / lexicon caches (recomputed), runs/archive_*, the
logs, and the files of the shared folder that the extraction never reads.
"""

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "extraction"))   # files_to_text imports cache

from extraction import files_to_text  # noqa: E402
from extraction.sources import SOURCES, file_dirs, table_path  # noqa: E402
from paths import (CLEANED_DIR, EXTRACTED_DIR, PREDICTIONS_DIR, PROCESSED_DIR, RAW_DIR,  # noqa: E402
                   REPO_ROOT, RUNS_DIR, SHARED_DIR)

MANIFEST = REPO_ROOT / "data_archives.json"
DICT_DIR = SHARED_DIR / "Outil interne" / "aid-gem_2025" / "dictionaries"   # read by src/model/lexicon.py
FINAL_RUNS = ["mil_seed1", "mil_seed2", "mil_seed3"]                        # checkpoints shipped (predict.py, figures)
LEGACY_YEARS = range(2020, 2026)                                            # data/extracted/input_YYYY.json

ZIP_DATE = (1980, 1, 1, 0, 0, 0)          # fixed timestamp: same files -> same archive
STORED = {".gz", ".zip", ".xlsx", ".docx", ".odt", ".ods", ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp"}

DESCRIPTIONS = {
    "models": "dataset.json, the lexicon dictionaries, the metrics, test predictions and LLM answers of every "
              "run, and the 3 final checkpoints: rebuild the tables and figures of the report, retrain the models",
    "pipeline": "the spreadsheets and article files of the shared folder, the download cache (data/raw/), the "
                "extracted texts and the inputs of the legacy model: re-run extraction (offline), cleaning "
                "and prepare_data.py",
}


def rel(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT).as_posix()


def visible_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and not p.name.startswith((".", "~$")))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str):
    if not condition:
        raise SystemExit(f"Not packed: {message}")


# ------------------------------------------------------------------
# Archive A: models
# ------------------------------------------------------------------

def prediction_uids(path: Path) -> list[str]:
    return [json.loads(line)["uid"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def models_files() -> tuple[list[Path], dict]:
    """Files of decadree_models.zip, after checking that the runs match dataset.json."""
    dataset_path = PROCESSED_DIR / "dataset.json"
    require(dataset_path.exists(), f"{rel(dataset_path)} is missing (run src/prepare_data.py)")
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    test_uids = [a["uid"] for a in dataset if a["split"] == "test"]

    dictionaries = visible_files(DICT_DIR) if DICT_DIR.exists() else []
    require(len(dictionaries) > 0, f"no dictionary in {DICT_DIR}")

    run_dirs = sorted(p.parent for p in RUNS_DIR.glob("*/metrics.json"))   # train_mil.py and llm.py runs
    baselines = sorted(RUNS_DIR.glob("baselines*.json"))
    require(len(run_dirs) > 0 and len(baselines) > 0, f"no run in {RUNS_DIR}")

    # every run read by report.py has its test predictions
    expected = [PREDICTIONS_DIR / f"test_{d.name}.jsonl" for d in run_dirs]
    for path in baselines:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["train_size"]["gold_frac"] == 1:   # the --gold-frac runs only feed the learning curve
            expected += [PREDICTIONS_DIR / f"test_{path.stem}_{method}.jsonl" for method in data["test"]]
    missing = [rel(p) for p in expected if not p.exists()]
    require(not missing, f"runs without test predictions: {missing}")

    # every prediction file covers exactly the test split of this dataset.json
    predictions = sorted(PREDICTIONS_DIR.glob("test_*.jsonl"))
    wrong = [rel(p) for p in predictions if prediction_uids(p) != test_uids]
    require(not wrong, f"these predictions are not on the {len(test_uids)} test articles of "
                       f"dataset.json (old runs?): {wrong}")

    checkpoints = [RUNS_DIR / run / "model.pt" for run in FINAL_RUNS]
    missing = [rel(p) for p in checkpoints if not p.exists()]
    require(not missing, f"missing checkpoints: {missing}")

    # LLM answers: one per test article, with the prompt of the run (llm.py then only rescores)
    answers = []
    for run_dir in run_dirs:
        if not run_dir.name.startswith("llm_"):
            continue
        prompt_id = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["config"]["prompt_id"]
        path = PREDICTIONS_DIR / f"{run_dir.name}_answers.jsonl"
        require(path.exists(), f"{rel(path)} is missing")
        answered = {json.loads(line)["uid"] for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip() and json.loads(line)["prompt_id"] == prompt_id}
        unanswered = [u for u in test_uids if u not in answered]
        require(not unanswered, f"{rel(path)}: {len(unanswered)} test articles without an answer")
        answers.append(path)

    files = [dataset_path, PROCESSED_DIR / "data_report.json", *dictionaries,
             *(d / "metrics.json" for d in run_dirs), *baselines, *sorted(RUNS_DIR.glob("*.md")),
             *checkpoints, *predictions, *answers]
    check = [rel(dataset_path), *(rel(p) for p in dictionaries), *(rel(p) for p in checkpoints)]
    return files, {"check": check, "dataset_sha256": sha256_file(dataset_path), "test_articles": len(test_uids)}


# ------------------------------------------------------------------
# Archive B: pipeline
# ------------------------------------------------------------------

def pipeline_files() -> tuple[list[Path], dict]:
    """Files of decadree_pipeline.zip: what extract.py --offline, clean_all.py and the legacy model read."""
    require(SHARED_DIR.exists(), f"shared folder not found: {SHARED_DIR}")
    shared = []
    for source in SOURCES:
        table = table_path(source)
        require(table is not None, f"spreadsheet of {source.name} not found ({source.table})")
        shared.append(table)
        dirs = file_dirs(source)
        if source.files:
            require(len(dirs) > 0, f"article folders of {source.name} not found ({source.files})")
        # the same filter as the extraction: unsupported files (videos, audio...) are never read
        shared += [p for paths in files_to_text.index_files(dirs).values() for p in paths]
    shared = sorted(set(shared))

    raw = {name: visible_files(RAW_DIR / name) if (RAW_DIR / name).exists() else [] for name in ("web", "files", "search")}
    empty = [name for name, files in raw.items() if not files]
    require(not empty, f"empty download cache: {[str(RAW_DIR / name) for name in empty]}")

    extracted = [EXTRACTED_DIR / f"{s.name}{suffix}.json" for s in SOURCES for suffix in ("", "_report")]
    legacy = [EXTRACTED_DIR / f"input_{year}.json" for year in LEGACY_YEARS] + [CLEANED_DIR / "merged.json"]
    missing = [rel(p) for p in extracted + legacy if not p.exists()]
    require(not missing, f"missing (run src/extraction/extract.py): {missing}")

    dictionaries = visible_files(DICT_DIR) if DICT_DIR.exists() else []
    files = [*shared, *dictionaries, *(p for files in raw.values() for p in files), *extracted, *legacy]
    check = [rel(EXTRACTED_DIR / f"{s.name}.json") for s in SOURCES] + [rel(CLEANED_DIR / "merged.json")]
    return files, {"check": check}


# ------------------------------------------------------------------
# Writing
# ------------------------------------------------------------------

def write_zip(path: Path, files: list[Path]):
    """Deterministic zip: members sorted by path, fixed timestamps and permissions."""
    members = sorted({rel(p): p for p in files}.items())
    tmp = path.with_name(path.name + ".part")
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as zf:
        for i, (name, source) in enumerate(members, 1):
            info = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            info.create_system = 3                     # unix, so external_attr is read as permissions
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_STORED if source.suffix.lower() in STORED else zipfile.ZIP_DEFLATED
            with open(source, "rb") as src, zf.open(info, "w", force_zip64=source.stat().st_size > 1 << 30) as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            if i % 2000 == 0:
                print(f"  {i}/{len(members)} files")
    tmp.replace(path)
    return len(members)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="folder for the two .zip files")
    parser.add_argument("--only", choices=["models", "pipeline"], nargs="+", default=["models", "pipeline"])
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    manifest.setdefault("about", "Private data of the project (DécadréE), sent to the graders with a private link. "
                                 "Install: python src/get_data.py <file or link> (see README, Data access).")
    archives = manifest.setdefault("archives", {})

    collect = {"models": models_files, "pipeline": pipeline_files}
    plans = {}
    for key in args.only:                 # check everything before writing anything
        files, extra = collect[key]()
        plans[key] = (files, extra)
        print(f"{key}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.0f} MB before compression")

    args.out.mkdir(parents=True, exist_ok=True)
    for key, (files, extra) in plans.items():
        path = args.out / f"decadree_{key}.zip"
        print(f"Writing {path}")
        n = write_zip(path, files)
        archives[key] = {"file": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size,
                         "files": n, "packed": date.today().isoformat(), "description": DESCRIPTIONS[key], **extra}
        print(f"  {n} files, {archives[key]['bytes'] / 1e6:.0f} MB, sha256 {archives[key]['sha256']}")

    manifest["archives"] = {k: archives[k] for k in ("models", "pipeline") if k in archives}
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nWritten {MANIFEST.name}. Next: upload {', '.join(f'decadree_{k}.zip' for k in plans)} "
          f"(private link + password), then commit {MANIFEST.name}.")


if __name__ == "__main__":
    main()
