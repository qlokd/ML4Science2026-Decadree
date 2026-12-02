"""
Run preprocesser.py on every extracted source.

    python src/cleaning/clean_all.py              # data/extracted/<source>.json -> data/cleaned/<source>.json

Rows without usable text (or < 40 words) go to data/cleaned/<source>_review.json
with all their data, so nothing is lost.

preprocesser.py joins single line breaks, which is right for PDF / OCR text
(lines wrapped at the page width) but glues the title, the lead and the first
paragraph of a web page into one "sentence". For web and spreadsheet text, one
line is one paragraph, so single line breaks are turned into blank lines first,
and a rubric glued to the title ("FootballLe Graët?") is cut off.
preprocesser.py itself is unchanged (the legacy pipeline still uses it).
"""

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # src/

from paths import CLEANED_DIR, EXTRACTED_DIR  # noqa: E402
from cleaning.preprocesser import preprocess_json  # noqa: E402

# text_source values whose line breaks are paragraph boundaries
LINE_IS_PARAGRAPH = {"url", "title_search", "sheet"}


def extracted_files(directory: Path) -> list[Path]:
    return sorted(
        p for p in directory.glob("*.json")
        if not p.stem.endswith("_report") and not p.name.startswith("input_")   # input_YYYY = legacy
    )


def split_rubric(text: str, title: str | None) -> str:
    """
    20 minutes and Le Matin pages put the rubric right before the title, and
    the text extractor glues them: "FootballLe Graët? «...»" (413 articles).
    The page title is known, so the rubric can be cut off safely.
    """
    if not title:
        return text
    first, sep, rest = text.partition("\n")
    first, title = first.strip(), title.strip()
    if first != title and first.endswith(title):
        rubric = first[: -len(title)]
        if rubric and not rubric[-1].isspace() and len(rubric) <= 40:
            return f"{rubric}\n{title}{sep}{rest}"
    return text


def prepare_web_text(records: list[dict]) -> list[dict]:
    for r in records:
        if not r.get("text") or r.get("text_source") not in LINE_IS_PARAGRAPH:
            continue
        text = r["text"].strip()
        if r.get("text_source") in ("url", "title_search"):
            text = split_rubric(text, (r.get("web") or {}).get("title"))
        r["text"] = re.sub(r"\s*\n\s*", "\n\n", text)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", type=Path, default=EXTRACTED_DIR)
    parser.add_argument("--out-dir", type=Path, default=CLEANED_DIR)
    parser.add_argument("--verbose", action="store_true", help="one line per article")
    args = parser.parse_args()

    files = extracted_files(args.in_dir)
    if not files:
        sys.exit(f"No extracted file in {args.in_dir}: run src/extraction/extract.py first")
    with tempfile.TemporaryDirectory() as tmp:
        for path in files:
            print(f"\n##### {path.name}")
            records = prepare_web_text(json.loads(path.read_text(encoding="utf-8")))
            staged = Path(tmp) / path.name
            staged.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
            preprocess_json(str(staged), str(args.out_dir / path.name), verbose=args.verbose)


if __name__ == "__main__":
    main()
