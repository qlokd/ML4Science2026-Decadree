
import json
import argparse
from statistics import mean, median


def count_characters(input_path: str):
    with open(input_path, "r", encoding="utf-8") as f:
        articles = json.load(f)

    counts = []

    for article in articles:
        article_id = article.get("id", "unknown")
        text = article.get("text", "") or ""

        n_chars = len(text)
        counts.append(n_chars)

        print(f"Article {article_id}: {n_chars} characters")

    print("\n" + "=" * 40)
    print("SUMMARY")
    print("=" * 40)
    print(f"Total articles: {len(articles)}")

    if counts:
        print(f"Average characters: {mean(counts):.0f}")
        print(f"Median characters: {median(counts):.0f}")
        print(f"Minimum characters: {min(counts)}")
        print(f"Maximum characters: {max(counts)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Count characters in article texts"
    )
    parser.add_argument("input", help="Input JSON file")
    args = parser.parse_args()

    count_characters(args.input)
