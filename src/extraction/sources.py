"""
Every spreadsheet of the shared folder that we extract, and where its article
files are. Paths are globs relative to <shared folder>/Données and are matched
after Unicode normalisation (folders copied from macOS use decomposed accents).

Not extracted on purpose (duplicates or tests):
  veille 2023/veille_violence_2023.ods        same content as the .xlsx
  veille 2023/24.09.2024_test_sem.38.ods      test of the tool
  veille 2024/archives/*.ods                  copies / tool output of the 2024 sheet
  veille 2026/2026_Juin.csv, input*.csv       inputs of the tool, no labels
"""

import fnmatch
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from paths import SHARED_DIR

DATA_ROOT = SHARED_DIR / "Données"


@dataclass(frozen=True)
class Source:
    name: str                     # used in file names and uids
    year: int                     # default year when the row has no usable date
    table: str                    # glob of the spreadsheet / csv
    label_quality: str            # gold (human) | silver (tool) | tool_corrected | none
    files: tuple[str, ...] = ()   # folders searched (recursively) for the article files
    sheet: str | None = None      # None = first sheet that has a link column
    idem: bool = False            # "idem" in the link column = same article as the row above
    title_search: bool = False    # text found by a web search on the title (2025)
    note: str = ""


SOURCES = [
    Source("2018-19", 2018, "veille 2018 à 2020/1_*/*.xlsx", "gold",
           files=("veille 2018 à 2020/1_*",),
           note="73 rows, does not use the 12 criteria"),
    Source("2019-20", 2019, "veille 2018 à 2020/2_*/*.xlsx", "gold",
           files=("veille 2018 à 2020/2_*",), idem=True,
           note="files in weekly sub-folders, matched with the 'identifiant' column"),
    Source("2020", 2020, "veille 2018 à 2020/3_*/*.xlsx", "gold",
           files=("veille 2018 à 2020/3_*",)),
    Source("2021", 2021, "veille 2021/*.xlsx", "gold", files=("veille 2021",)),
    Source("2022", 2022, "veille 2022/*.xlsx", "gold", files=("veille 2022",),
           note="the only year with the binary sub-criteria filled by hand"),
    Source("2023", 2023, "veille 2023/veille_violence_2023.xlsx", "gold", files=("veille 2023",)),
    Source("2024", 2024, "veille 2024/archives/veille_violence_2024.xlsx", "gold",
           files=("veille 2024",)),
    Source("2024-outil", 2024, "veille 2024/02.12.2024_output*.xlsx", "tool_corrected",
           note="27 rows, output of the tool corrected by hand, text in the sheet"),
    Source("2025", 2025, "veille 2025/analyse_violence2025.xlsx", "silver", title_search=True,
           note="only titles: text found by a web search (see --seed-titles)"),
    Source("2026-02", 2026, "veille 2026/*GEM_fevrier.csv", "silver"),
    Source("2026-03", 2026, "veille 2026/*GEM_mars.csv", "silver"),
    Source("2026-04", 2026, "veille 2026/*GEM_avril.csv", "silver"),
    Source("2026-05", 2026, "veille 2026/*GEM_mai.csv", "silver"),
    Source("2026-06", 2026, "veille 2026/*GEM_Juin.csv", "silver"),
]

SOURCES_BY_NAME = {s.name: s for s in SOURCES}


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def resolve_glob(pattern: str, base: Path = DATA_ROOT) -> list[Path]:
    """Glob that compares names after NFC normalisation, part by part."""
    current = [base]
    for part in Path(pattern).parts:
        part = _nfc(part)
        nxt = []
        for directory in current:
            if not directory.is_dir():
                continue
            for entry in sorted(directory.iterdir()):
                if fnmatch.fnmatchcase(_nfc(entry.name), part):
                    nxt.append(entry)
        current = nxt
    return current


def table_path(source: Source) -> Path | None:
    matches = [p for p in resolve_glob(source.table) if not p.name.startswith(("~$", ".~lock"))]
    return matches[0] if matches else None


def file_dirs(source: Source) -> list[Path]:
    return [p for pattern in source.files for p in resolve_glob(pattern) if p.is_dir()]
