
import json
import math
from pathlib import Path

CLEANED_DIR = Path(__file__).resolve().parents[2] / "data" / "cleaned"
INPUT_PATH = CLEANED_DIR / "merged.json"
OUTPUT_PATH = CLEANED_DIR / "merged_clean.json"


def valid_criteria(criteria):
    if not isinstance(criteria, list) or len(criteria) != 12:
        return False

    for criterion in criteria:
        if not isinstance(criterion, dict) or "value" not in criterion:
            return False

        value = criterion["value"]

        # Reject non-numeric values, booleans, NaN and infinity
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not -1 <= value <= 1
        ):
            return False

    return True


with open(INPUT_PATH, "r", encoding="utf-8") as f:
    articles = json.load(f)

valid_articles = []
removed_ids = []

for article in articles:
    if valid_criteria(article.get("criteria")):
        valid_articles.append(article)
    else:
        removed_ids.append(article.get("id", "unknown"))

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(valid_articles, f, ensure_ascii=False, indent=2)

print(f"Original articles: {len(articles)}")
print(f"Valid articles: {len(valid_articles)}")
print(f"Removed articles: {len(removed_ids)}")
print(f"Removed IDs: {removed_ids}")
print(f"Saved to: {OUTPUT_PATH}")
