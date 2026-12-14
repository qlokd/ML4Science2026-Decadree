"""
Install the private data of the project. The data of DécadréE
is not public. Download the two archives from the link in the browser, move
them to the root folder of the repository (next to README.md; *.zip is ignored
by git), then run from that folder:

    python src/get_data.py decadree_models.zip decadree_pipeline.zip

The archives can also stay elsewhere: give their paths instead
(python src/get_data.py ~/Downloads/decadree_models.zip ...). A direct
download link can also work (saved in data/downloads/):

    python src/get_data.py "<direct download link>"

Each archive is first checked against the SHA-256 in data_archives.json, so an
incomplete download or a wrong file stops here. It is then unpacked into the
repository; files that already exist are overwritten.

  decadree_models.zip    data/processed/dataset.json, the lexicon dictionaries,
                         runs/ (metrics, final checkpoints), data/predictions/:
                         enough for report.py, figures.py and the training scripts
  decadree_pipeline.zip  the spreadsheets and article files of the shared folder,
                         data/raw/ (download cache) and data/extracted/: enough to
                         re-run the extraction (offline), cleaning and prepare_data.py

Only the standard library, plus requests for a link.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

from paths import DATA_DIR, REPO_ROOT

MANIFEST = REPO_ROOT / "data_archives.json"
DOWNLOAD_DIR = DATA_DIR / "downloads"

NEXT_STEPS = {
    "models": [
        ("python src/model/report.py", "tables of the report -> runs/results.md"),
        ("python src/model/figures.py", "figures of the report -> figures/"),
        ("python src/model/train_mil.py --seed 1", "retrain the final model (a GPU helps)"),
    ],
    "pipeline": [
        ("python src/extraction/extract.py --offline", "re-extract the texts from the cache"),
        ("python src/cleaning/clean_all.py", "clean them"),
        ("python src/prepare_data.py", "-> data/processed/dataset.json"),
    ],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str) -> Path:
    """Stream a direct link into data/downloads/; stop if it opens a web page instead of the file."""
    import requests

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        if "text/html" in response.headers.get("Content-Type", ""):
            raise SystemExit("This link opens a web page (password page, preview...), not the archive.\n"
                             "Download the file in your browser, then: python src/get_data.py <path of the file>")
        match = re.search(r"filename\*?=(?:UTF-8'')?\"?([^\";]+)", response.headers.get("Content-Disposition", ""))
        name = Path(match.group(1) if match else url.split("?")[0].rstrip("/").rsplit("/", 1)[-1]).name
        path = DOWNLOAD_DIR / (name if name.endswith(".zip") else "download.zip")
        total = int(response.headers.get("Content-Length", 0))
        part = path.with_name(path.name + ".part")
        done, step = 0, 100 << 20
        with open(part, "wb") as f:
            for block in response.iter_content(1 << 20):
                f.write(block)
                done += len(block)
                if done // step != (done - len(block)) // step:
                    print(f"  {done / 1e6:.0f}" + (f" / {total / 1e6:.0f}" if total else "") + " MB")
        part.replace(path)
    print(f"Downloaded {path}")
    return path


def identify(path: Path, archives: dict) -> str:
    """Name of the archive whose SHA-256 matches the file ("models" / "pipeline"), or stop."""
    print(f"Checking {path.name} ({path.stat().st_size / 1e6:.0f} MB)...")
    digest = sha256_file(path)
    for key, entry in archives.items():
        if entry["sha256"] == digest:
            return key
    for entry in archives.values():
        if entry["file"] == path.name:
            got, expected = path.stat().st_size, entry["bytes"]
            if got < expected:
                raise SystemExit(f"{path.name} is incomplete ({got:,} of {expected:,} bytes): download it again.")
            raise SystemExit(f"{path.name} has the right name but not the expected content "
                             f"(SHA-256 {digest}): download it again.")
    raise SystemExit(f"{path} is not one of the archives of data_archives.json: "
                     f"{', '.join(e['file'] for e in archives.values())}.")


def safe_target(name: str) -> Path:
    """Path of a zip member inside the repository; refuse absolute paths and '..'."""
    member = PurePosixPath(name.replace("\\", "/"))
    if member.is_absolute() or ".." in member.parts or (member.parts and ":" in member.parts[0]):
        raise SystemExit(f"Refused: the archive contains the unsafe path {name!r}.")
    return REPO_ROOT.joinpath(*member.parts)


def unpack(path: Path):
    with zipfile.ZipFile(path) as zf:
        members = zf.infolist()
        for i, info in enumerate(members, 1):
            target = safe_target(info.filename)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as dst:   # the CRC of each file is checked on read
                    shutil.copyfileobj(src, dst, 1 << 20)
            except OSError as exc:
                if os.name == "nt" and len(str(target)) >= 260:
                    raise SystemExit(f"Path too long for Windows ({len(str(target))} characters): {target}\n"
                                     "Enable long paths (README, Data access) or clone the repository "
                                     "closer to the drive root, e.g. C:\\decadree.") from exc
                raise
            if i % 2000 == 0:
                print(f"  {i}/{len(members)} files")
    print(f"  {len(members)} files unpacked into {REPO_ROOT}")


def check_installed(key: str, entry: dict):
    missing = [p for p in entry.get("check", []) if not (REPO_ROOT / p).exists()]
    if missing:
        raise SystemExit(f"Installed, but these files are missing: {missing}")
    if key == "models":
        dataset = REPO_ROOT / "data" / "processed" / "dataset.json"
        if sha256_file(dataset) != entry["dataset_sha256"]:
            raise SystemExit(f"{dataset} differs from the packed one.")
        articles = json.loads(dataset.read_text(encoding="utf-8"))
        print(f"  dataset.json: {len(articles)} articles, {sum(a['split'] == 'test' for a in articles)} in test")
    if key == "pipeline":
        from extraction.sources import SOURCES, table_path
        not_found = [s.name for s in SOURCES if table_path(s) is None]
        if not_found:
            raise SystemExit(f"Installed, but the spreadsheets of {not_found} are not found "
                             "(see python src/extraction/extract.py --list).")
        print(f"  the spreadsheets of the {len(SOURCES)} sources are found")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archives", nargs="+", help="archive file(s) or direct download link(s)")
    args = parser.parse_args()

    if not MANIFEST.exists():
        raise SystemExit(f"{MANIFEST} is missing: run this script from a complete clone of the repository.")
    archives = json.loads(MANIFEST.read_text(encoding="utf-8"))["archives"]

    paths = []
    for arg in args.archives:
        path = download(arg) if re.match(r"https?://", arg) else Path(arg).expanduser()
        if not path.is_file():
            raise SystemExit(f"File not found: {path.resolve()}\n"
                             "Move the archives to the root folder of the repository and run this command "
                             "from there, or give the full path of each file.")
        paths.append(path)

    installed = []
    for path in paths:              # check every file before unpacking any
        installed.append((identify(path, archives), path))
    for key, path in installed:
        print(f"Installing {path.name} ({key}): {archives[key]['description']}")
        unpack(path)
        check_installed(key, archives[key])

    print("\nDone. Next:")
    for key, _ in installed:
        for command, what in NEXT_STEPS[key]:
            if (REPO_ROOT / command.split()[1]).exists():
                print(f"  {command:48s} # {what}")
    absent = [entry["file"] for entry in archives.values()
              if not all((REPO_ROOT / p).exists() for p in entry.get("check", []))]
    if absent:
        print(f"(Not installed yet: {', '.join(absent)}.)")


if __name__ == "__main__":
    sys.exit(main())
