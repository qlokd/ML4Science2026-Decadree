"""
Text of an article file: PDF, image (PNG/JPG screenshots), DOCX, ODT, HTML.
Based on pdf_to_txt.py (PythonPDF/PDF_converter):

  - PDF page with a text layer: the text layer is used, images are ignored;
  - page without text / image: OCR (eng+fra) with tesseract, low-confidence
    words dropped so photos and logos do not turn into junk.

Results are cached by file content (data/raw/files/), so renaming or moving
a file does not trigger a new OCR.

OCR needs the tesseract program with French:
    Fedora:  sudo dnf install tesseract tesseract-langpack-fra
    macOS:   brew install tesseract tesseract-lang
    Windows: installer of UB Mannheim (tick "French"); found automatically in
             C:\\Program Files\\Tesseract-OCR, or set TESSERACT_CMD=<path to tesseract.exe>
Without it, image pages get status "ocr_unavailable" (nothing crashes).
"""

import io
import os
import shutil
import xml.etree.ElementTree as ET
import zipfile
from functools import lru_cache
from pathlib import Path

from .cache import Cache, sha1

VERSION = 1             # bump to invalidate the cache after changing the conversion
LANG = "eng+fra"
DPI = 300
MIN_TEXT_CHARS = 25     # below this, a PDF page is treated as an image page
MIN_CONFIDENCE = 60     # OCR words below this confidence (0-100) are dropped

PDF_LIKE = {".pdf", ".png", ".jpg", ".jpeg", ".jfif", ".gif", ".tif", ".tiff", ".bmp"}
SUPPORTED = PDF_LIKE | {".docx", ".odt", ".html", ".htm"}


WINDOWS_TESSERACT = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]


def _tesseract_cmd() -> str | None:
    """TESSERACT_CMD, else tesseract on the PATH, else the default Windows install folder."""
    cmd = os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
    if cmd:
        return cmd
    return next((p for p in WINDOWS_TESSERACT if os.path.exists(p)), None)


@lru_cache(maxsize=1)
def ocr_available() -> bool:
    try:
        import pytesseract
        cmd = _tesseract_cmd()
        if cmd is None:
            return False
        pytesseract.pytesseract.tesseract_cmd = cmd
        langs = pytesseract.get_languages(config="")
        return "fra" in langs
    except Exception:
        return False


def _ocr_page(page) -> str:
    import pytesseract
    from PIL import Image
    pix = page.get_pixmap(dpi=DPI)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    data = pytesseract.image_to_data(img, lang=LANG, output_type=pytesseract.Output.DICT)
    lines: dict[tuple, list[str]] = {}
    for i, word in enumerate(data["text"]):
        word = word.strip()
        if word and float(data["conf"][i]) >= MIN_CONFIDENCE:
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(key, []).append(word)
    return "\n".join(" ".join(ws) for ws in lines.values())


def _pdf_like(path: Path) -> dict:
    import pymupdf
    pages, methods = [], []
    ocr_missing = False
    with pymupdf.open(path) as doc:
        for page in doc:
            text = page.get_text().strip()
            method = "text"
            if len(text) < MIN_TEXT_CHARS:
                if ocr_available():
                    text = _ocr_page(page).strip()
                    method = "ocr" if text else "empty"
                else:
                    text, method, ocr_missing = "", "ocr_unavailable", True
            pages.append(text)
            methods.append(method)
    text = "\n\n".join(p for p in pages if p)
    if text:
        status = "ok"
    elif ocr_missing:
        status = "ocr_unavailable"
    else:
        status = "empty"
    kinds = set(methods) - {"empty"}
    method = kinds.pop() if len(kinds) == 1 else ("mixed" if kinds else "empty")
    return {"status": status, "method": method, "page_count": len(pages),
            "page_methods": methods, "text": text or None}


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_ODT_TEXT = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"


def _docx(path: Path) -> dict:
    root = ET.fromstring(zipfile.ZipFile(path).read("word/document.xml"))
    paragraphs = ["".join(t.text or "" for t in p.iter(_W + "t")) for p in root.iter(_W + "p")]
    text = "\n\n".join(p.strip() for p in paragraphs if p.strip())
    return {"status": "ok" if text else "empty", "method": "docx", "text": text or None}


def _odt(path: Path) -> dict:
    root = ET.fromstring(zipfile.ZipFile(path).read("content.xml"))
    paragraphs = ["".join(p.itertext()) for p in root.iter() if p.tag in (_ODT_TEXT + "p", _ODT_TEXT + "h")]
    text = "\n\n".join(p.strip() for p in paragraphs if p.strip())
    return {"status": "ok" if text else "empty", "method": "odt", "text": text or None}


def _html(path: Path) -> dict:
    from .fetch import extract_html
    result = {"title": None, "author": None, "date": None, "sitename": None, "text": None,
              "status": None, "error": None}
    extract_html(path.read_bytes(), "", result)
    return {"status": "ok" if result["text"] else "empty", "method": "html",
            "text": result["text"], "title": result["title"]}


def convert(path: Path, cache: Cache, refresh: bool = False) -> dict:
    """{status, method, text, ...}; status ok | empty | ocr_unavailable | unsupported | error."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        return {"status": "unsupported", "method": None, "text": None, "error": f"{suffix} not supported"}
    key = f"file:v{VERSION}:{sha1(path.read_bytes())}"
    cached = None if refresh else cache.get(key)
    # a file converted before tesseract was installed (some pages without OCR) is converted again
    missed_ocr = cached and "ocr_unavailable" in (cached.get("page_methods") or [cached.get("status")])
    if cached and not (missed_ocr and ocr_available()):
        return cached
    try:
        if suffix in PDF_LIKE:
            result = _pdf_like(path)
        elif suffix == ".docx":
            result = _docx(path)
        elif suffix == ".odt":
            result = _odt(path)
        else:
            result = _html(path)
    except Exception as exc:
        result = {"status": "error", "method": None, "text": None, "error": f"{type(exc).__name__}: {exc}"}
    result["file_name"] = path.name
    cache.put(key, result)
    return result


def file_key(name) -> str:
    """Match a name written in the sheet to a file on disk: letters and digits
    only, no accents, no extension ("190506_20min_jza_3_mainsauxfesseàl'UNI")."""
    import unicodedata
    s = unicodedata.normalize("NFKD", str(name).strip().lower())
    stem, dot, ext = s.rpartition(".")
    if dot and "." + ext in SUPPORTED | {".pdf"}:
        s = stem
    return "".join(c for c in s if c.isalnum() and not unicodedata.combining(c))


def index_files(dirs: list[Path]) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for d in dirs:
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in SUPPORTED and not p.name.startswith((".", "~$")):
                index.setdefault(file_key(p.name), []).append(p)
    return index
