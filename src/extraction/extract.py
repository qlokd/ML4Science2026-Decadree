#!/usr/bin/env python3
"""
Extract every DécadréE spreadsheet (see sources.py) into data/extracted/<source>.json,
one record per spreadsheet row, keeping ALL the cells of the row.

    python src/extraction/extract.py --list                 # which files are found
    python src/extraction/extract.py --dry-run              # what would be done, no conversion / download
    python src/extraction/extract.py                        # everything (downloads the URLs not cached yet)
    python src/extraction/extract.py --sources 2019-20 2024 --limit 20
    python src/extraction/extract.py --offline              # only files + cache, no network
    python src/extraction/extract.py --seed-titles data/extracted/input_2025.json
                                                            # reuse the 2025 title searches of the first extraction

Where the text of a row comes from, in this order:
  1. a text column of the sheet (article_content);
  2. a local file (PDF / screenshot / docx) whose name is in the identifiant or lien column;
  3. the URL of the lien column (or the hyperlink behind the cell);
  4. a web search on the title (2025 only, with --title-search, or from the cache);
  5. "idem" rows (2019-20): the text of the row above.
Rows without any text are kept (text = null, text_status says why).

Everything downloaded or converted is cached in data/raw/, so a second run is
offline and gives the same result. --retry-failed re-tries errors and timeouts.

Record format:
  uid, source, year, label_quality (gold|silver|tool_corrected|none),
  sheet {file, sheet, row}, link, link_target, identifiant, title,
  text, text_source (sheet|file|url|title_search|idem|null), text_status,
  criteria [12 x {criterion, value}], fields {media, rubrique, sub-criteria...},
  provenance {attempts [...], idem_of}, web {title, author, date, sitename},
  columns {every non-empty cell, by header}, hyperlinks {header: target}
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # src/

from criteria import CRITERION_NAMES  # noqa: E402
from extraction import fetch, files_to_text, sheets  # noqa: E402
from extraction.cache import Cache  # noqa: E402
from extraction.sources import DATA_ROOT, SOURCES, SOURCES_BY_NAME, file_dirs, table_path  # noqa: E402
from paths import EXTRACTED_DIR, FILE_CACHE_DIR, SEARCH_CACHE_DIR, SHARED_DIR, WEB_CACHE_DIR  # noqa: E402

IDEM_WORDS = {"idem", "idme", "id."}
TEXT_STATUSES = {"ok", "partial"}      # fetch statuses whose text is kept (partial = flagged)
URL_WORKERS = 8
TITLE_WORKERS = 4                      # DuckDuckGo rate-limits


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def rel(path: Path) -> str:
    try:
        return str(Path(path).relative_to(DATA_ROOT))
    except ValueError:
        return str(path)


def guess_year(values, default: int) -> int:
    """Year from a date-like value: ISO date, dd.mm.yyyy, or a YYMMDD file-name prefix."""
    for v in values:
        if v is None:
            continue
        s = str(v)
        m = re.search(r"(?<!\d)(20[12]\d)(?!\d)", s)
        if m:
            return int(m.group(1))
        m = re.match(r"\s*(1[89]|2[0-6])(0[1-9]|1[0-2])([0-3]\d)", s)
        if m:
            return 2000 + int(m.group(1))
    return default


# ------------------------------------------------------------------
# One source
# ------------------------------------------------------------------

def build_records(source, table, cols):
    records = []
    for row in table.rows:
        columns, hyperlinks = {}, {}
        for i, value in enumerate(row.values):
            header = cols.headers[i] if i < len(cols.headers) else f"colonne_{i + 1}"
            if value is not None and i != cols.text:
                columns[header] = value
            link = sheets.cell_link(row, i)
            if link:
                hyperlinks[header] = link
        link = sheets.cell(row, cols.link)
        title = sheets.cell(row, cols.title)
        lead = sheets.cell(row, cols.lead)
        sheet_text = sheets.compose_text(title, lead, sheets.cell(row, cols.text))
        criteria = [
            {"criterion": name, "value": sheets.to_number(sheets.cell(row, idx))}
            for name, idx in zip(CRITERION_NAMES, cols.criteria)
        ]
        has_labels = any(c["value"] is not None for c in criteria)
        if link is None and sheet_text is None and not has_labels:
            continue   # stray cells below the table
        fields = {k: sheets.cell(row, i) for k, i in cols.fields.items() if sheets.cell(row, i) is not None}
        ident = sheets.cell(row, cols.ident)
        records.append({
            "uid": f"{source.name}_r{row.number:04d}",
            "source": source.name,
            "year": guess_year([fields.get("date"), fields.get("semaine"), ident, link], source.year),
            "label_quality": source.label_quality if has_labels else "none",
            "sheet": {"file": rel(table.path), "sheet": table.sheet, "row": row.number},
            "link": link,
            "link_target": sheets.cell_link(row, cols.link),
            "identifiant": ident,
            "title": title if title is not None and not sheets.is_url(title) else None,
            "lead": lead,
            "text": sheet_text,
            "text_source": "sheet" if sheet_text else None,
            "text_status": "ok" if sheet_text else None,
            "criteria": criteria,
            "fields": fields,
            "provenance": {"attempts": []},
            "web": None,
            "columns": columns,
            "hyperlinks": hyperlinks,
        })
    return records


def is_idem(source, rec) -> bool:
    if not source.idem:
        return False
    return any(str(v).strip().lower() in IDEM_WORDS for v in (rec["link"], rec["identifiant"]) if v)


def url_of(rec):
    for v in (rec["link"], rec["link_target"]):
        if sheets.is_url(v):
            return fetch.normalize_url(v)
    return None


def file_of(rec, index):
    names = [rec["identifiant"], None if sheets.is_url(rec["link"]) else rec["link"]]
    if rec["link_target"] and not sheets.is_url(rec["link_target"]):
        names.append(Path(rec["link_target"]).name)
    for name in names:
        if name and str(name).strip().lower() not in IDEM_WORDS | {"inconnu", "swissdox"}:
            paths = index.get(files_to_text.file_key(name))
            if paths:
                return paths[0], len(paths)
    return None, 0


def run_parallel(items, fn, workers, label):
    results = {}
    if not items:
        return results
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(fn, it): it for it in items}
        for i, fut in enumerate(as_completed(futures), start=1):
            it = futures[fut]
            try:
                res = fut.result()
            except Exception as exc:   # never let one item stop the run
                res = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "text": None}
            results[it] = res
            if i % 25 == 0 or i == len(items):
                log(f"  {label} {i}/{len(items)} [{res.get('status')}] {str(it)[:80]}")
    return results


def extract_source(source, args, caches):
    path = table_path(source)
    if path is None:
        log(f"[{source.name}] spreadsheet not found ({source.table}), skipped")
        return None
    log(f"[{source.name}] reading {rel(path)}")
    table = sheets.read_table(path, source.sheet)
    cols = sheets.Columns(table.headers)
    records = build_records(source, table, cols)
    if args.limit:
        records = records[:args.limit]
    log(f"[{source.name}] sheet '{table.sheet}', header row {table.header_row}, {len(records)} rows")

    index = files_to_text.index_files(file_dirs(source))
    report = Counter()
    ambiguous = []

    # 1. local files
    pending = [r for r in records if not r["text"] and not is_idem(source, r)]
    to_convert = {}
    for r in pending:
        p, n = file_of(r, index)
        if p:
            to_convert.setdefault(p, []).append(r)
            if n > 1:
                ambiguous.append(f"{r['uid']}: {n} files match, took {rel(p)}")
    log(f"[{source.name}] {len(to_convert)} files to convert")
    for i, (p, recs) in enumerate(sorted(to_convert.items()), start=1):
        if args.dry_run:
            res = {"status": "dry_run", "method": None, "text": None}
        else:
            res = files_to_text.convert(p, caches["files"], refresh=args.refresh)
            if i % 50 == 0 or i == len(to_convert):
                log(f"  file {i}/{len(to_convert)} [{res['status']}] {p.name[:70]}")
        for r in recs:
            r["provenance"]["attempts"].append({
                "kind": "file", "path": rel(p), "status": res["status"],
                "method": res.get("method"), "error": res.get("error"),
            })
            if res.get("text"):
                r.update(text=res["text"], text_source="file", text_status="ok")

    # 2. URLs
    pending = [r for r in records if not r["text"] and url_of(r)]
    urls = sorted({url_of(r) for r in pending})
    log(f"[{source.name}] {len(urls)} URLs")
    if args.dry_run:
        fetched = {u: {"status": "dry_run", "text": None} for u in urls}
    else:
        fetched = run_parallel(urls, lambda u: fetch.fetch_url(
            u, caches["web"], offline=args.offline, refresh=args.refresh, retry_failed=args.retry_failed,
            max_seconds=args.max_seconds,
        ), args.workers, "url")
    for r in pending:
        res = fetched[url_of(r)]
        r["provenance"]["attempts"].append({
            "kind": "url", "url": url_of(r), "final_url": res.get("url"), "status": res["status"],
            "error": res.get("error"), "fetched_at": res.get("fetched_at"),
        })
        if res.get("text") and res["status"] in TEXT_STATUSES:
            r.update(text=sheets.compose_text(res.get("title"), None, res["text"]),
                     text_source="url", text_status=res["status"])
            r["web"] = {k: res.get(k) for k in ("title", "author", "date", "sitename")}

    # 3. title search (2025)
    if source.title_search:
        pending = [r for r in records if not r["text"] and not url_of(r)]
        query = {r["uid"]: str(r["title"] or r["link"] or "").strip() for r in pending}
        titles = sorted({q for q in query.values() if fetch.title_searchable(q)})
        offline_titles = args.offline or not args.title_search
        log(f"[{source.name}] {len(titles)} titles"
            + (" (from the cache only: add --title-search to search the web)" if offline_titles else ""))
        if args.dry_run:
            found = {t: {"status": "dry_run", "text": None} for t in titles}
        else:
            found = run_parallel(titles, lambda t: fetch.search_title(
                t, caches["search"], caches["web"], offline=offline_titles,
                refresh=args.refresh, retry_failed=args.retry_failed,
            ), TITLE_WORKERS if not offline_titles else 1, "title")
        for r in pending:
            q = query[r["uid"]]
            res = found.get(q, {"status": "title_too_short", "text": None})
            r["provenance"]["attempts"].append({
                "kind": "title_search", "query": q, "url": res.get("url"), "status": res["status"],
                "match_score": res.get("match_score"), "error": res.get("error"),
            })
            if res.get("text") and res["status"] in TEXT_STATUSES:
                r.update(text=sheets.compose_text(res.get("title"), None, res["text"]),
                         text_source="title_search", text_status=res["status"])
                r["web"] = {k: res.get(k) for k in ("title", "author", "date", "sitename")}

    # 4. "idem" = same article as the last non-idem row above
    original = None
    for r in records:
        if not is_idem(source, r):
            original = r
            continue
        if original is not None:
            r["provenance"]["idem_of"] = original["uid"]
            if not r["text"] and original["text"]:
                r.update(text=original["text"], text_source="idem", text_status=original["text_status"])
                r["web"] = original["web"]

    # status of rows without text = last attempt (or why nothing was tried)
    for r in records:
        if not r["text"]:
            attempts = r["provenance"]["attempts"]
            if attempts:
                r["text_status"] = attempts[-1]["status"]
            elif is_idem(source, r):
                r["text_status"] = "idem_without_text"
            elif r["link"] is None:
                r["text_status"] = "no_link"
            else:
                r["text_status"] = "file_not_found"
        report[f"text_source={r['text_source']}"] += 1
        report[f"text_status={r['text_status']}"] += 1
        report[f"label_quality={r['label_quality']}"] += 1

    bad_values = [
        f"{r['uid']}: '{c['criterion']}' = {c['value']!r}"
        for r in records for c in r["criteria"] if c["value"] not in (None, -1, 0, 1)
    ]
    not_found = [
        f"{r['uid']}: {str(r['identifiant'] or r['link'])[:80]!r}"
        for r in records if r["text_status"] == "file_not_found"
    ]
    summary = {
        "source": source.name,
        "spreadsheet": rel(path),
        "sheet": table.sheet,
        "header_row": table.header_row,
        "rows": len(records),
        "with_text": sum(1 for r in records if r["text"]),
        "columns": table.headers,
        "missing_criteria_columns": cols.missing_criteria,
        "fields_found": sorted(cols.fields),
        "files_indexed": sum(len(v) for v in index.values()),
        "counts": dict(sorted(report.items())),
        "criteria_values_outside_-1_0_1": bad_values,
        "file_names_not_found": not_found,
        "ambiguous_file_matches": ambiguous,
        "note": source.note,
    }
    return records, summary


# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", nargs="+", default=[s.name for s in SOURCES],
                        help=f"default: all ({', '.join(s.name for s in SOURCES)})")
    parser.add_argument("--out-dir", type=Path, default=EXTRACTED_DIR)
    parser.add_argument("--list", action="store_true", help="show which spreadsheets / folders are found")
    parser.add_argument("--dry-run", action="store_true", help="read the sheets and match files, convert / download nothing")
    parser.add_argument("--offline", action="store_true", help="no network: URLs and titles from the cache only")
    parser.add_argument("--title-search", action="store_true", help="search titles on the web (2025, ~2 h)")
    parser.add_argument("--retry-failed", action="store_true", help="re-try cached errors and timeouts")
    parser.add_argument("--refresh", action="store_true", help="ignore the cache")
    parser.add_argument("--workers", type=int, default=URL_WORKERS,
                        help=f"URLs downloaded in parallel (default {URL_WORKERS}; lower it if sites answer HTTP 429)")
    parser.add_argument("--max-seconds", type=float, default=fetch.MAX_SECONDS,
                        help=f"time allowed per URL before 'timeout' (default {fetch.MAX_SECONDS:g})")
    parser.add_argument("--limit", type=int, default=None, help="only the first N rows of each source (tests)")
    parser.add_argument("--seed-titles", type=Path, default=None,
                        help="import the title searches of the first extraction (input_2025.json) into the cache")
    args = parser.parse_args()

    unknown = [s for s in args.sources if s not in SOURCES_BY_NAME]
    if unknown:
        sys.exit(f"Unknown source(s) {unknown}. Known: {list(SOURCES_BY_NAME)}")
    if not SHARED_DIR.exists():
        sys.exit(f"Shared folder not found: {SHARED_DIR}")

    caches = {"web": Cache(WEB_CACHE_DIR), "files": Cache(FILE_CACHE_DIR), "search": Cache(SEARCH_CACHE_DIR)}

    if args.seed_titles:
        n = fetch.seed_titles(args.seed_titles, caches["search"])
        log(f"{n} title searches imported into {SEARCH_CACHE_DIR}")

    if args.list:
        for name in args.sources:
            s = SOURCES_BY_NAME[name]
            p = table_path(s)
            dirs = file_dirs(s)
            n_files = sum(len(v) for v in files_to_text.index_files(dirs).values()) if dirs else 0
            print(f"{s.name:10s} {s.label_quality:15s} {rel(p) if p else 'NOT FOUND: ' + s.table}")
            for d in dirs:
                print(f"{'':27s}files: {rel(d)}")
            if s.files:
                print(f"{'':27s}{n_files} article files")
            if s.note:
                print(f"{'':27s}{s.note}")
        print(f"\nOCR (tesseract + fra) available: {files_to_text.ocr_available()}")
        return

    if not files_to_text.ocr_available():
        log("WARNING: tesseract with French not found: screenshots (PNG/JPG) will have no text.\n"
            "         Fedora: sudo dnf install tesseract tesseract-langpack-fra")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    totals = []
    for name in args.sources:
        start = time.time()
        out = extract_source(SOURCES_BY_NAME[name], args, caches)
        if out is None:
            continue
        records, summary = out
        summary["seconds"] = round(time.time() - start, 1)
        if not args.dry_run:
            (args.out_dir / f"{name}.json").write_text(
                json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
        (args.out_dir / f"{name}_report.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        totals.append(summary)
        sources = {k.split("=", 1)[1]: v for k, v in summary["counts"].items() if k.startswith("text_source=")}
        log(f"[{name}] {summary['with_text']}/{summary['rows']} rows with text {sources}"
            + (f" | missing criteria: {summary['missing_criteria_columns']}" if summary["missing_criteria_columns"] else ""))

    print("\nsource        rows  with text")
    for s in totals:
        print(f"{s['source']:12s} {s['rows']:5d}  {s['with_text']:5d}")
    print(f"{'total':12s} {sum(s['rows'] for s in totals):5d}  {sum(s['with_text'] for s in totals):5d}")
    if not args.dry_run:
        print(f"\nWritten to {args.out_dir} (<source>.json + <source>_report.json)")


if __name__ == "__main__":
    main()
