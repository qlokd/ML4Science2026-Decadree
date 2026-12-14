"""
Read a spreadsheet (.xlsx, .ods, .csv) and return every row of its data sheet
with ALL its cells, the hyperlinks hidden behind cells, the 12 criteria and a
few normalised fields (media, rubric, sub-criteria...).

Based on excel_to_json.py (PythonPDF/Vector), extended to keep every column.
"""

import csv
import datetime as dt
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

from criteria import CRITERION_NAMES

LINK_HEADERS = ["lien", "url", "article_title"]   # first one present = link column
TEXT_HEADERS = ["article_content", "texte"]      # article text already in the sheet
TITLE_HEADERS = ["article_title", "titre"]
LEAD_HEADERS = ["article_desc", "chapeau"]
ID_HEADERS = ["identifiant"]

CRITERIA_ALIASES = {
    "Les mécanismes qui sous-tendent les violences": ["Les mécanismes des violences"],
}

# canonical field -> normalised header prefixes (first match wins).
# Codes are those of the "table de codage" (e.g. 1 = oui, 2 = non for the binary sub-criteria).
FIELDS = {
    "date": ["date"],
    "semaine": ["semaine"],
    "media": ["média", "media"],
    "reprise": ["reprise", "articlerepris"],
    "agence": ["l'articleprovientd'uneagence", "articleprovientd'uneagence"],
    "rubrique": ["rubrique"],
    "type_article": ["typed'article"],
    "lien_affaire": ["articleenliendirectavecuneaffaire", "enliendirectavecuneaffaire"],
    "provenance_affaire": ["provenancedel'affaire"],
    "taille": ["tailledel'article"],
    "type_violence": ["typedeviolencetraitée", "typedeviolence"],
    "cadre_violence": ["cadredeviolencetraitée"],
    "feminicide": ["féminicide"],
    "mention_feminicide": ["mentionféminicide"],
    "analyse_image": ["analysedel'image"],
    "nationalite_auteur": ["lanationalitéestmentionnée", "lanationalitédel'auteurestmentionnée"],
    "nationalite_victime": ["lanationalitédelavictimeestmentionnée"],
    "nationalite_suisse_auteur": ["lanationalitésuissedel'auteurestmentionnée"],
    "nationalite_suisse_victime": ["lanationalitésuissedelavictimeestmentionnée"],
    "sante_mentale": ["lasantémentaleestmentionnée"],
    "substances": ["lerapportadessubstancespsychotropes"],
    "animalisation": ["uneformed'animalisationestprésente"],
    "type_relation": ["letypedelarelation"],
    "escalade_continuum": ["l'escalade/continuum"],
    "sideration": ["leprocessusdesidération"],
    "culture_du_viol": ["lacultureduviol"],
    "consequences_auteur": ["conséquencesdesaccusations"],
    "consequences_victime": ["conséquencesdesviolences"],
    "moyenne": ["moyennegénérale", "résultatdelamoyenne"],
    "categorie": ["catégoriedel'article", "catégorie"],
    "remarques": ["remarques", "remarque"],
    "journaliste": ["nomdujournaliste"],
    "sexe_journaliste": ["sexedujournaliste"],
    "abonnement": ["surabonnement"],
}

MAX_EMPTY_ROWS = 200   # stop reading a sheet after this many consecutive empty rows


def normalize(header) -> str:
    """Robust to spaces, apostrophes and case (accents are kept)."""
    s = unicodedata.normalize("NFC", str(header or ""))
    s = s.replace("’", "'").replace("`", "'").lower()
    return "".join(s.split())


def clean_value(value):
    """
    One cell value as JSON can store it: dates and times as ISO strings, whole
    floats as int, strings stripped, and an empty string as None.
    """
    if value is None:
        return None
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat()
    if isinstance(value, dt.time):
        return value.isoformat()
    if isinstance(value, float):
        return int(value) if value.is_integer() else value
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return value


def to_number(value):
    """A number stored as text ("1", "2.0") as int or float; any other value is returned unchanged."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return value
    return int(f) if f.is_integer() else f


@dataclass
class Row:
    """One non-empty spreadsheet row."""
    number: int                 # row number in the spreadsheet (1-based, as shown by Excel)
    values: list                # cleaned cell values
    links: list                 # hyperlink target of each cell (or None)


@dataclass
class Table:
    """The data sheet of a spreadsheet: its header row (unique names) and the rows below it."""
    path: Path
    sheet: str
    header_row: int
    headers: list[str]
    rows: list[Row]


# ------------------------------------------------------------------
# Readers: yield (sheet name, list[Row]) for every sheet
# ------------------------------------------------------------------

def _read_xlsx(path: Path):
    try:
        import openpyxl
    except ImportError:
        sys.exit("Reading .xlsx needs openpyxl: uv pip install openpyxl")
    # not read_only: we need the hyperlinks behind the cells
    wb = openpyxl.load_workbook(path, data_only=True)
    for ws in wb.worksheets:
        rows, empty = [], 0
        for r in ws.iter_rows():
            values = [clean_value(c.value) for c in r]
            links = [c.hyperlink.target.strip() if c.hyperlink and c.hyperlink.target else None for c in r]
            if not any(v is not None for v in values):
                empty += 1
                if empty > MAX_EMPTY_ROWS:
                    break
                continue
            empty = 0
            rows.append(Row(r[0].row, values, links))
        yield ws.title, rows


_T = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
_TXT = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
_OFF = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}"
_XLINK = "{http://www.w3.org/1999/xlink}href"
_MAX_REPEAT = 200


def _read_ods(path: Path):
    """.ods with the standard library only (from excel_to_json.py)."""
    root = ET.fromstring(zipfile.ZipFile(path).read("content.xml"))
    for table in root.iter(_T + "table"):
        rows, number = [], 0
        for row in table.iter(_T + "table-row"):
            values, links = [], []
            for cell in row:
                if cell.tag not in (_T + "table-cell", _T + "covered-table-cell"):
                    continue
                repeat = min(int(cell.get(_T + "number-columns-repeated", "1")), _MAX_REPEAT)
                vtype = cell.get(_OFF + "value-type")
                if vtype in ("float", "percentage", "currency"):
                    value = float(cell.get(_OFF + "value"))
                elif vtype == "date":
                    value = cell.get(_OFF + "date-value")
                else:
                    value = "\n".join("".join(p.itertext()) for p in cell.iter(_TXT + "p")) or None
                link = next((a.get(_XLINK) for a in cell.iter(_TXT + "a") if a.get(_XLINK)), None)
                values.extend([clean_value(value)] * repeat)
                links.extend([link] * repeat)
            repeat = min(int(row.get(_T + "number-rows-repeated", "1")), _MAX_REPEAT)
            for _ in range(repeat):
                number += 1
                if any(v is not None for v in values):
                    rows.append(Row(number, list(values), list(links)))
        yield table.get(_T + "name"), rows


def _read_csv(path: Path):
    """Standard (RFC 4180) CSV; only the delimiter is guessed, from the header line.
    csv.Sniffer is not used: on these files (long texts with quotes and line
    breaks) it guesses a wrong quoting and shifts the columns."""
    csv.field_size_limit(sys.maxsize)
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        first_line = f.readline()
        f.seek(0)
        delimiter = max([",", ";", "\t"], key=first_line.count)
        rows = []
        for number, values in enumerate(csv.reader(f, delimiter=delimiter), start=1):
            values = [clean_value(v) for v in values]
            if any(v is not None for v in values):
                rows.append(Row(number, values, [None] * len(values)))
    yield path.stem, rows


def read_table(path: Path, sheet: str | None = None) -> Table:
    """
    Read the data sheet of a .xlsx/.xlsm, .ods or .csv file.

    The data sheet is the first sheet (or the sheet named `sheet`) with a header
    row among its first 30 rows, i.e. a row containing a link column
    (LINK_HEADERS). Empty headers become "colonne_<n>" and repeated ones get a
    " (2)" suffix. Raises ValueError for another format or when no sheet has a
    link column.
    """
    suffix = path.suffix.lower()
    reader = {".xlsx": _read_xlsx, ".xlsm": _read_xlsx, ".ods": _read_ods, ".csv": _read_csv}.get(suffix)
    if reader is None:
        raise ValueError(f"Unsupported spreadsheet format: {path.name}")
    link_names = {normalize(h) for h in LINK_HEADERS}
    for name, rows in reader(path):
        if sheet is not None and normalize(name) != normalize(sheet):
            continue
        header_idx = next(
            (i for i, r in enumerate(rows[:30]) if link_names & {normalize(v) for v in r.values}), None
        )
        if header_idx is None:
            continue
        header = rows[header_idx]
        headers = _unique_headers(header.values)
        return Table(path, name, header.number, headers, rows[header_idx + 1:])
    raise ValueError(f"No sheet with a link column {LINK_HEADERS} in {path.name}")


def _unique_headers(values) -> list[str]:
    headers, seen = [], {}
    for i, v in enumerate(values):
        h = " ".join(str(v).split()) if v is not None else f"colonne_{i + 1}"
        if h in seen:
            seen[h] += 1
            h = f"{h} ({seen[h]})"
        else:
            seen[h] = 1
        headers.append(h)
    return headers


# ------------------------------------------------------------------
# Column lookup
# ------------------------------------------------------------------

class Columns:
    """Indices of the special columns of a table."""

    def __init__(self, headers: list[str]):
        self.headers = headers
        self.norm = [normalize(h) for h in headers]
        self.link = self._first(LINK_HEADERS)
        self.text = self._first(TEXT_HEADERS)
        self.title = self._first(TITLE_HEADERS)
        self.lead = self._first(LEAD_HEADERS)
        self.ident = self._first(ID_HEADERS)
        self.criteria = []
        self.missing_criteria = []
        for name in CRITERION_NAMES:
            idx = self._first([name] + CRITERIA_ALIASES.get(name, []))
            self.criteria.append(idx)
            if idx is None:
                self.missing_criteria.append(name)
        self.fields = {}
        for key, prefixes in FIELDS.items():
            idx = self._prefix(prefixes)
            if idx is not None:
                self.fields[key] = idx

    def _usable(self, i):
        # "Explication - ..." columns (GPT rationale) are never the value column
        return not self.norm[i].startswith("explication")

    def _first(self, names):
        for name in names:
            target = normalize(name)
            for i, h in enumerate(self.norm):
                if h == target and self._usable(i):
                    return i
        return None

    def _prefix(self, prefixes):
        for p in prefixes:
            p = normalize(p)
            for i, h in enumerate(self.norm):
                if h.startswith(p) and self._usable(i) and i not in self.criteria:
                    return i
        return None


def cell(row: Row, idx):
    """Value of column idx in row, or None if the column is missing (idx None) or the row is shorter."""
    if idx is None or idx >= len(row.values):
        return None
    return row.values[idx]


def cell_link(row: Row, idx):
    """Hyperlink target behind the cell of column idx, or None (as cell())."""
    if idx is None or idx >= len(row.links):
        return None
    return row.links[idx]


def is_url(value) -> bool:
    """Does the value start like a link (http://, https:// or www.)?"""
    return bool(value) and bool(re.match(r"(https?://|www\.)", str(value).strip(), re.I))


def _squash(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(s)).lower().split())


def compose_text(title, lead, body) -> str | None:
    """Title + lead + body, as an article reads (the "hiérarchisation" criterion
    is about the title and the lead). Parts already at the start of the body
    are not repeated."""
    if not body:
        return None
    body = str(body).strip()
    start = _squash(body[:600])
    parts = []
    for part in (title, lead):
        if part and not is_url(part):
            part = str(part).strip()
            if _squash(part)[:80] not in start:
                parts.append(part)
    return "\n\n".join(parts + [body])
