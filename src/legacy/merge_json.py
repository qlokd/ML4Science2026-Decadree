
import json
import argparse
from pathlib import Path


def merge_json(input_paths: list[str], output_path: str):
    merged_articles = []

    for path in input_paths:
        with open(path, "r", encoding="utf-8") as f:
            articles = json.load(f)

        # Support both a single article and a list
        if isinstance(articles, dict):
            articles = [articles]

        if not isinstance(articles, list):
            raise ValueError(f"Invalid JSON structure in {path}")

        for article in articles:
            if not isinstance(article, dict):
                raise ValueError(f"Invalid article in {path}")

            # Preserve all fields, but assign a new unique ID
            new_article = article.copy()
            new_article["id"] = len(merged_articles) + 1

            merged_articles.append(new_article)

        print(f"{path}: {len(articles)} articles loaded")

    # Create output folder if needed
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Save merged JSON
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(merged_articles, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 40)
    print("MERGE SUMMARY")
    print("=" * 40)
    print(f"Total articles: {len(merged_articles)}")
    print(f"Unique IDs: 1 to {len(merged_articles)}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Merge multiple article JSON files"
    )

    parser.add_argument(
        "inputs",
        nargs="+",
        help="Input JSON files"
    )

    parser.add_argument(
        "-o", "--output",
        required=True,
        help="Output JSON file"
    )

    args = parser.parse_args()
    merge_json(args.inputs, args.output)
