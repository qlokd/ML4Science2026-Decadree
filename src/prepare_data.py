"""
Build the modelling dataset from data/cleaned/<source>.json
(src/extraction/extract.py, then src/cleaning/clean_all.py).

    python src/prepare_data.py
    python src/prepare_data.py --legacy     # first extraction: data/cleaned/cleaned_YYYY.json

Steps
  1. load every source, keep its year and label quality (gold = coded by hand,
     silver / tool_corrected = output of the GPT tool);
  2. drop paywall teasers (banner + ~100 words, or flagged "partial" by the
     fetcher): the label concerns the full article;
  3. drop scraping errors: the *same* text attached to several unrelated URLs
     (e.g. 21 laliberte.ch links that all point to an article about GTA VI);
  4. group near-duplicates (ATS dispatches reused by several outlets) with
     word-shingle Jaccard similarity, so that a group never spans two splits;
  5. split sentences;
  6. temporal split: test = 2023 + 2024 (gold), val = random groups from the
     remaining gold years, train = the rest (+ silver years, flagged);
  7. report label agreement between duplicated gold articles (= a rough
     estimate of the human ceiling).

Output: data/processed/dataset.json and data/processed/data_report.json
"""

import argparse
import hashlib
import json
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from criteria import (
    CRITERION_NAMES, IGNORE_INDEX, LABEL_TO_IDX, N_CRITERIA, NAME_TO_INDEX,
    normalize_name,
)
from extraction.sources import SOURCES
from paths import CLEANED_DIR, PROCESSED_DIR
from text_utils import fold, normalize_for_dedup, split_sentences, strip_paywall

DEFAULT_INPUT_DIR = CLEANED_DIR
DEFAULT_OUTPUT_DIR = PROCESSED_DIR


# ------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------

def parse_labels(criteria: list[dict]) -> list[int]:
    """Return 12 class indices (0,1,2) with IGNORE_INDEX for missing values."""
    labels = [IGNORE_INDEX] * N_CRITERIA
    for c in criteria or []:
        idx = NAME_TO_INDEX.get(normalize_name(c.get("criterion", "")))
        value = c.get("value")
        if idx is None or isinstance(value, bool) or value is None:
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if value.is_integer() and int(value) in LABEL_TO_IDX:
            labels[idx] = LABEL_TO_IDX[int(value)]
    return labels


def load_extracted(input_dir: Path, source_names: list[str]):
    """Records of src/extraction/extract.py, cleaned by src/cleaning/clean_all.py."""
    articles = []
    for name in source_names:
        path = input_dir / f"{name}.json"
        if not path.exists():
            print(f"missing {path}, skipped")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for a in data:
            attempts = a.get("provenance", {}).get("attempts", [])
            url = next((t.get("final_url") or t.get("url") for t in attempts
                        if t.get("kind") in ("url", "title_search") and t.get("url")), "")
            articles.append({
                "uid": a["uid"],
                "source": a["source"],
                "year": a["year"],
                "label_quality": a["label_quality"],
                "silver": a["label_quality"] != "gold",
                "link": a.get("link") or "",
                "url": url or "",
                "text_source": a.get("text_source"),
                "partial": a.get("text_status") == "partial",
                "raw_text": a.get("text") or "",
                "labels": parse_labels(a.get("criteria")),
                "fields": a.get("fields", {}),
            })
        print(f"{path.name}: {len(data)} articles")
    return articles


def load_legacy(input_dir: Path, years: list[int], silver_years: set[int]):
    """Output of the first extraction (data/cleaned/cleaned_YYYY.json)."""
    articles = []
    for year in years:
        path = input_dir / f"cleaned_{year}.json"
        if not path.exists():
            print(f"missing {path}, skipped")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for i, a in enumerate(data):
            articles.append({
                "uid": f"{year}_{i:05d}",
                "source": str(year),
                "year": year,
                "label_quality": "silver" if year in silver_years else "gold",
                "silver": year in silver_years,
                "link": a.get("link") or "",
                "url": a.get("found_url") or (a.get("link") if str(a.get("link", "")).startswith("http") else ""),
                "text_source": None,
                "partial": False,
                "raw_text": a.get("text") or "",
                "labels": parse_labels(a.get("criteria")),
                "fields": {},
            })
        print(f"{path.name}: {len(data)} articles")
    return articles


# ------------------------------------------------------------------
# Cleaning
# ------------------------------------------------------------------

_SLUG_STOP = {"html", "shtml", "story", "index", "article", "news", "fr", "www"}


def slug_overlap(url: str, text: str) -> float | None:
    """Fraction of the URL slug's words that appear in the text (None if no slug)."""
    if not url.startswith("http"):
        return None
    path = url.split("/", 3)[-1] if url.count("/") >= 3 else ""
    segments = re.split(r"[/?#]", path)
    if not segments:
        return None
    slug = max(segments, key=len)
    tokens = [
        t for t in re.split(r"[-_.]", fold(slug))
        if len(t) > 3 and not t.isdigit() and t not in _SLUG_STOP
    ]
    if len(tokens) < 3:
        return None
    folded = fold(text)
    return sum(t in folded for t in tokens) / len(tokens)


def find_scraping_errors(articles, min_links=2, max_overlap=0.3):
    """Identical texts shared by several different URLs that do not match them."""
    by_text = defaultdict(list)
    for a in articles:
        by_text[hashlib.md5(normalize_for_dedup(a["text"]).encode()).hexdigest()].append(a)
    bad = set()
    for group in by_text.values():
        links = {a["url"] or a["link"] for a in group}
        if len(links) < min_links:
            continue
        overlaps = [slug_overlap(a["url"], a["text"]) for a in group]
        overlaps = [o for o in overlaps if o is not None]
        if overlaps and sum(o < max_overlap for o in overlaps) >= len(overlaps) / 2:
            bad.update(a["uid"] for a in group)
    return bad


# ------------------------------------------------------------------
# Near-duplicate grouping (bottom-k MinHash sketch + exact Jaccard check)
# ------------------------------------------------------------------

def shingles(text: str, n: int = 5) -> set[int]:
    # crc32 rather than hash(): Python's str hash is randomized per process,
    # which would make the grouping (and thus the splits) non-reproducible.
    words = normalize_for_dedup(text).split()
    if len(words) < n:
        return {zlib.crc32(" ".join(words).encode())}
    return {zlib.crc32(" ".join(words[i:i + n]).encode()) for i in range(len(words) - n + 1)}


def group_near_duplicates(articles, threshold=0.7, sketch_size=32):
    """
    Put near-duplicate articles (e.g. one ATS dispatch reused by several outlets)
    in the same group, so that assign_splits() never puts copies of one text in
    two splits. Sets a["group"] (an integer) on every article and returns the
    number of groups.

    Two articles are near-duplicates when the Jaccard similarity of their sets
    of 5-word shingles is >= threshold. Only the pairs that share at least one
    hash of their bottom-k sketch (the sketch_size smallest shingle hashes) are
    compared, which avoids comparing all pairs; the similarity itself is exact.
    A hash shared by more than 200 articles (boilerplate) is not used to find pairs.
    Groups are the connected components (union-find), so A~B and B~C put A, B, C
    together.
    """
    sets = [shingles(a["text"]) for a in articles]
    sketches = [sorted(s)[:sketch_size] for s in sets]

    parent = list(range(len(articles)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    index = defaultdict(list)
    for i, sk in enumerate(sketches):
        for h in sk:
            index[h].append(i)

    checked = set()
    for bucket in index.values():
        if len(bucket) < 2 or len(bucket) > 200:
            continue
        for x in range(len(bucket)):
            for y in range(x + 1, len(bucket)):
                i, j = bucket[x], bucket[y]
                if (i, j) in checked:
                    continue
                checked.add((i, j))
                inter = len(sets[i] & sets[j])
                union = len(sets[i] | sets[j])
                if union and inter / union >= threshold:
                    parent[find(i)] = find(j)

    roots = {}
    for i, a in enumerate(articles):
        a["group"] = roots.setdefault(find(i), len(roots))
    return len(roots)


# ------------------------------------------------------------------
# Splits
# ------------------------------------------------------------------

def group_draw(members, seed, salt: str = "") -> float:
    """
    Deterministic number in [0, 1) per group, keyed by its smallest uid. Unlike
    a sequential random draw, the validation set does not get reshuffled when
    other groups change (e.g. after a cleaning fix merges two duplicates).
    Another salt gives an independent draw (train_mil.py --gold-frac).
    SHA-256 rather than crc32: crc32 is linear, so keys that differ only by
    the seed or the row number give strongly correlated, non-uniform draws.
    """
    key = f"{salt}{seed}:{min(a['uid'] for a in members)}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64


def gold_subsample(articles, frac: float, seed: int) -> set | None:
    """
    Groups of gold training articles kept for a learning curve (train_mil.py and
    baselines.py --gold-frac). Drawn per near-duplicate group, so that the
    subsets are nested for a given seed (the 25 % subset is part of the 50 % one).
    """
    if frac >= 1:
        return None
    groups = defaultdict(list)
    for a in articles:
        if a["split"] == "train" and not a["silver"]:
            groups[a["group"]].append(a)
    return {g for g, members in groups.items() if group_draw(members, seed, salt="gold-frac:") < frac}


def assign_splits(articles, test_years, val_frac, seed):
    """
    Set a["split"] on every article, one decision per near-duplicate group
    (group_near_duplicates() first), so that no text is in two splits.

    - test:  a group with a gold article of test_years (temporal split: the model
             is evaluated on articles more recent than its training data);
    - val:   a gold group of another year, with probability val_frac
             (group_draw(): keyed by the group's smallest uid, stable when other
             groups change);
    - train: the other groups, and the groups made only of silver articles.

    In val and test, only one gold article per group is kept; the other copies
    become "<split>_dup". Silver copies of an evaluation article, and older gold
    copies of a test article, become "dropped_leak". Both are left out of every
    split used by the models.
    """
    groups = defaultdict(list)
    for a in articles:
        groups[a["group"]].append(a)

    group_split = {}
    for g, members in groups.items():
        if any(not a["silver"] and a["year"] in test_years for a in members):
            group_split[g] = "test"
        elif all(a["silver"] for a in members):
            group_split[g] = "train"
        else:
            group_split[g] = "val" if group_draw(members, seed) < val_frac else "train"

    for g, members in groups.items():
        split = group_split[g]
        seen_eval = False
        for a in members:
            if split == "train":
                a["split"] = "train"
            elif a["silver"]:
                a["split"] = "dropped_leak"      # silver copy of an eval article
            elif a["year"] in test_years or split == "val":
                # one representative per group in val/test to avoid double counting
                a["split"] = split if not seen_eval else f"{split}_dup"
                seen_eval = True
            else:
                a["split"] = "dropped_leak"      # older copy of a test article


def duplicate_agreement(articles):
    """Pairwise label agreement between gold articles of the same group."""
    groups = defaultdict(list)
    for a in articles:
        if not a["silver"]:
            groups[a["group"]].append(a)
    agree = [0] * N_CRITERIA
    total = [0] * N_CRITERIA
    for members in groups.values():
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                for c in range(N_CRITERIA):
                    lx, ly = members[x]["labels"][c], members[y]["labels"][c]
                    if IGNORE_INDEX in (lx, ly):
                        continue
                    total[c] += 1
                    agree[c] += int(lx == ly)
    return {
        CRITERION_NAMES[c]: {
            "pairs": total[c],
            "agreement": round(agree[c] / total[c], 3) if total[c] else None,
        }
        for c in range(N_CRITERIA)
    }


# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sources", nargs="+", default=[s.name for s in SOURCES],
                        help="extracted sources to use (default: all of src/extraction/sources.py)")
    parser.add_argument("--legacy", action="store_true",
                        help="use the first extraction (cleaned_YYYY.json) instead")
    parser.add_argument("--years", type=int, nargs="+", default=[2020, 2021, 2022, 2023, 2024, 2025],
                        help="--legacy only")
    parser.add_argument("--silver-years", type=int, nargs="*", default=[2025], help="--legacy only")
    parser.add_argument("--test-years", type=int, nargs="+", default=[2023, 2024])
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--dup-threshold", type=float, default=0.7)
    parser.add_argument("--min-words", type=int, default=60)
    parser.add_argument("--max-sentences", type=int, default=128)
    parser.add_argument("--keep-paywall", action="store_true",
                        help="keep paywall teasers and texts the fetcher flagged as partial")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.legacy:
        articles = load_legacy(args.input_dir, args.years, set(args.silver_years))
    else:
        articles = load_extracted(args.input_dir, args.sources)
        if not articles:
            raise SystemExit(
                f"No extracted source in {args.input_dir}. Run src/extraction/extract.py and "
                "src/cleaning/clean_all.py, or use --legacy for the first extraction."
            )
    report = {"loaded": len(articles), "removed": Counter(),
              "loaded_by_source": dict(Counter(a["source"] for a in articles))}

    kept = []
    for a in articles:
        text, had_paywall = strip_paywall(a.pop("raw_text"))
        a["text"] = text
        a["paywall"] = had_paywall
        if had_paywall and not args.keep_paywall:
            report["removed"]["paywall_teaser"] += 1
            continue
        if a["partial"] and not args.keep_paywall:
            report["removed"]["partial_fetch"] += 1     # paywall / teaser detected by the fetcher
            continue
        if len(text.split()) < args.min_words:
            report["removed"]["too_short"] += 1
            continue
        if all(l == IGNORE_INDEX for l in a["labels"]):
            report["removed"]["no_labels"] += 1
            continue
        kept.append(a)
    articles = kept

    bad = find_scraping_errors(articles)
    report["removed"]["scraping_error"] = len(bad)
    articles = [a for a in articles if a["uid"] not in bad]

    n_groups = group_near_duplicates(articles, threshold=args.dup_threshold)
    report["near_duplicate_groups"] = n_groups
    report["articles_in_duplicate_groups"] = sum(
        c for c in Counter(a["group"] for a in articles).values() if c > 1
    )

    for a in articles:
        a["sentences"] = split_sentences(a["text"], max_sentences=args.max_sentences)

    assign_splits(articles, set(args.test_years), args.val_frac, args.seed)

    report["duplicate_label_agreement"] = duplicate_agreement(articles)
    report["splits"] = {}
    for split in sorted({a["split"] for a in articles}):
        members = [a for a in articles if a["split"] == split]
        report["splits"][split] = {
            "articles": len(members),
            "silver": sum(a["silver"] for a in members),
            "years": dict(sorted(Counter(a["year"] for a in members).items())),
            "sources": dict(sorted(Counter(a["source"] for a in members).items())),
        }
    n_sent = [len(a["sentences"]) for a in articles]
    report["sentences"] = {
        "total": sum(n_sent),
        "mean_per_article": round(sum(n_sent) / max(1, len(n_sent)), 1),
        "max_per_article": max(n_sent, default=0),
    }
    report["label_distribution_train_gold"] = {}
    for c, name in enumerate(CRITERION_NAMES):
        cnt = Counter(
            a["labels"][c] for a in articles
            if a["split"] == "train" and not a["silver"] and a["labels"][c] != IGNORE_INDEX
        )
        report["label_distribution_train_gold"][name] = {
            "-1": cnt[0], "0": cnt[1], "1": cnt[2],
        }
    report["removed"] = dict(report["removed"])
    report["args"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "dataset.json").write_text(
        json.dumps(articles, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (args.output_dir / "data_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: report[k] for k in ("loaded", "removed", "near_duplicate_groups", "splits", "sentences")},
                     ensure_ascii=False, indent=2))
    print(f"\nSaved {len(articles)} articles to {args.output_dir / 'dataset.json'}")


if __name__ == "__main__":
    main()
