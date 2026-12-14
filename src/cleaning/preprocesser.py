"""
Cleaning of the extracted article texts (step 2 of the pipeline).

For each article: normalise Unicode and whitespace, cut trailing press-agency
blocks, drop e-mail and PDF header lines (sender, date, page numbers, URLs...),
repair words hyphenated across lines and rebuild the paragraphs. Articles with
less than 40 words left go to <output>_review.json instead of the cleaned file,
with every field kept.

The pipeline runs it through clean_all.py, which first marks the paragraph
breaks of web and spreadsheet texts. Alone, on one file (as the legacy pipeline does):

    python src/cleaning/preprocesser.py <input.json> <output.json>
"""

from rapidfuzz.distance import Levenshtein
import json
import re
import unicodedata
import argparse
from pathlib import Path
import difflib
from statistics import mean


def preprocess_article(raw_text: str) -> dict:
    """
    Clean one article text.

    Returns {"text", "status", "reason", "word_count"}: status is "ok", or
    "needs_review" when the text is empty or has less than 40 words after cleaning
    (reason says which). Paragraphs are separated by a blank line in "text".
    """

    if not isinstance(raw_text, str) or not raw_text.strip():
        return {
            "text": "",
            "status": "needs_review",
            "reason": "Empty extraction",
            "word_count": 0
        }

    # 1. Normalize Unicode and whitespace
    text = unicodedata.normalize("NFC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "")
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)

    # 2. Remove known trailing agency blocks
    # Do this BEFORE removing embargo lines.
    text = re.split(
        r"(?im)^Absender:\s*$",
        text,
        maxsplit=1
    )[0]

    text = re.split(
        r"(?im)^Note:\s*\n(?=Embargo\b)",
        text,
        maxsplit=1
    )[0]

    # 3. Remove email and PDF metadata lines
    noise_patterns = [
        r"^(?:de|a|à|date|sujet)\s*:",
        r"^about:blank$",
        r"^\d+\s*(?:sur|/)\s*\d+$",
        r"^Pages? \d+.*du journal\b",
        r"^EMBARGO\b",
        r"^\d{2}[./]\d{2}[./]\d{4}\s*$",
        r"^\d{2}[./]\d{2}[./]\d{4},?\s+\d{2}:\d{2}.*$",
        r"^https?://\S+$",
        r"^\d{2}\.\d{2}\.\d{4}\s+\d{2}:\d{2}"
        r"\s+[a-z]{2,}\d+\b.*$",
    ]

    # Remove an email subject repeated above email headers
    raw_lines = text.split("\n")

    if (
        len(raw_lines) > 1
        and re.match(r"(?i)^de\s*:", raw_lines[1].strip())
    ):
        raw_lines = raw_lines[1:]

    lines = []

    for line in raw_lines:
        line = line.strip()

        if any(
            re.match(pattern, line, re.I)
            for pattern in noise_patterns
        ):
            continue

        lines.append(line)

    text = "\n".join(lines)

    # 4. Repair words broken across lines
    # "augmen-\nté" -> "augmenté"
    text = re.sub(
        r"(?<=[A-Za-zÀ-ÿ])-\n\s*(?=[a-zà-ÿ])",
        "",
        text
    )

    # 5. Reconstruct paragraphs
    # Keep explicit blank lines, join wrapped lines.
    paragraphs = re.split(r"\n\s*\n", text)

    paragraphs = [
        " ".join(
            line.strip()
            for line in paragraph.splitlines()
            if line.strip()
        )
        for paragraph in paragraphs
        if paragraph.strip()
    ]

    text = "\n\n".join(paragraphs).strip()

    # 6. Validate extraction
    word_count = len(text.split())

    if word_count < 40:
        return {
            "text": text,
            "status": "needs_review",
            "reason": "Too little usable text",
            "word_count": word_count
        }

    return {
        "text": text,
        "status": "ok",
        "reason": None,
        "word_count": word_count
    }

def calculate_stats(original: str, cleaned: str) -> dict:
    """
    How much the cleaning changed a text: word counts before and after, the net
    share of words removed, and the normalised Levenshtein distance between the
    two texts (in % of characters), for the preprocessing report.
    """
    original = original or ""
    cleaned = cleaned or ""

    original_words = len(original.split())
    cleaned_words = len(cleaned.split())

    removed_words = max(0, original_words - cleaned_words)

    removed_percent = (
        100 * removed_words / original_words
        if original_words else 0
    )

    modified_percent = (
        100 * Levenshtein.normalized_distance(original, cleaned)
    )

    return {
        "original_words": original_words,
        "cleaned_words": cleaned_words,
        "words_removed_net": removed_words,
        "words_removed_percent": round(removed_percent, 2),
        "characters_modified_percent": round(modified_percent, 2)
    }

def preprocess_json(input_path: str, output_path: str, verbose: bool = True):
    """
    Clean every article of an extracted JSON file (a list of records, or one record).

    Writes three files next to output_path:
      <output>.json                       articles with status "ok", "text" replaced by the cleaned text
      <output>_review.json                the other articles, unchanged, plus the reason and word count
      <output>_preprocessing_report.json  calculate_stats() per article
    verbose prints one line per article; the summary is always printed.
    """
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    single_article = isinstance(data, dict)

    if single_article:
        data = [data]

    if not isinstance(data, list):
        raise ValueError("Expected a JSON object or list of objects")

    cleaned_articles = []
    review_articles = []
    report = []

    for article in data:
        if not isinstance(article, dict):
            raise ValueError("Each article must be a JSON object")

        article_id = article.get("uid", article.get("id", "unknown"))
        original_text = article.get("text") or ""

        result = preprocess_article(original_text)
        stats = calculate_stats(original_text, result["text"])

        report.append({
            "id": article_id,
            "status": result["status"],
            "reason": result["reason"],
            **stats
        })

        if result["status"] == "ok":
            cleaned_article = article.copy()
            cleaned_article["text"] = result["text"]
            cleaned_articles.append(cleaned_article)
        else:
            review_articles.append({
                **article,
                "preprocessing_status": result["status"],
                "reason": result["reason"],
                "word_count": result["word_count"]
            })

        # Per-article terminal summary
        if verbose:
            print(
                f"[{article_id}] {result['status']} | "
                f"Words: {stats['original_words']} -> "
                f"{stats['cleaned_words']} | "
                f"Removed: {stats['words_removed_percent']:.1f}% | "
                f"Modified chars: "
                f"{stats['characters_modified_percent']:.1f}%"
            )

    # Ensure output directory exists
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save cleaned articles
    output_data = (
        cleaned_articles[0]
        if single_article and cleaned_articles
        else cleaned_articles
    )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            output_data, f,
            ensure_ascii=False,
            indent=2
        )

    # Save articles requiring review (named after the output, so that
    # several sources can be cleaned into the same folder)
    review_path = output_dir / f"{Path(output_path).stem}_review.json"

    with open(review_path, "w", encoding="utf-8") as f:
        json.dump(
            review_articles, f,
            ensure_ascii=False,
            indent=2
        )

    # Save detailed statistics
    report_path = output_dir / f"{Path(output_path).stem}_preprocessing_report.json"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            report, f,
            ensure_ascii=False,
            indent=2
        )

    # Overall summary
    print("\n" + "=" * 50)
    print("PREPROCESSING SUMMARY")
    print("=" * 50)
    print(f"Total articles: {len(data)}")
    print(f"Successfully processed: {len(cleaned_articles)}")
    print(f"Needs review: {len(review_articles)}")

    if report:
        print(
            f"Average words removed: "
            f"{mean(r['words_removed_percent'] for r in report):.2f}%"
        )
        print(
            f"Average characters modified: "
            f"{mean(r['characters_modified_percent'] for r in report):.2f}%"
        )

    if review_articles and verbose:
        print("\nARTICLES NEEDING REVIEW:")
        for article in review_articles:
            print(
                f"  - ID {article.get('uid', article.get('id', 'unknown'))}: "
                f"{article['reason']}"
            )

    print(f"\nCleaned JSON: {output_path}")
    print(f"Review JSON: {review_path}")
    print(f"Report JSON: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess extracted article texts"
    )

    parser.add_argument("input", help="Input JSON path")
    parser.add_argument("output", help="Output JSON path")

    args = parser.parse_args()

    preprocess_json(args.input, args.output)