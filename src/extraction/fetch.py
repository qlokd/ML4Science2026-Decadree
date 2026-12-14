"""
Download a news article (from a URL or a title) and extract its text, with an
on-disk cache: each URL / title is fetched once, later runs are offline and
reproducible. Based on article_fetcher.py (PythonPDF/Vector).

Result keys: input, input_type ("url"|"title"), status, url, title, author,
date, sitename, text, error, match_score (titles only), fetched_at.

status: ok | partial (paywall or short text) | low_confidence (title search,
probably the wrong article) | requires_auth (swissdox) | not_found | error |
timeout | not_cached (offline mode, never fetched)
"""

from __future__ import annotations

import datetime as dt
import json
import re
import threading
import time
import unicodedata
from urllib.parse import urlparse

from .cache import Cache

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)
HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "fr-CH,fr;q=0.9,en;q=0.8,de;q=0.7",
}

AUTH_HOSTS = {"pro.swissdox.ch", "swissdox.ch"}   # need a login: never fetched

NEWS_DOMAINS = {
    "20min.ch", "tdg.ch", "lematin.ch", "blick.ch", "watson.ch", "24heures.ch",
    "rts.ch", "lemanbleu.ch", "letemps.ch", "lecourrier.ch", "laliberte.ch",
    "lenouvelliste.ch", "arcinfo.ch", "latele.ch", "illustre.ch", "canal9.ch",
    "femina.ch", "swissinfo.ch", "keystone-sda.ch", "rtn.ch", "lfm.ch",
    "lqj.ch", "radiofr.ch", "bfmtv.com", "lemonde.fr", "lefigaro.fr",
    "liberation.fr", "francetvinfo.fr", "20minutes.fr", "leparisien.fr",
    "nzz.ch", "srf.ch", "tagesanzeiger.ch",
}

MAX_SECONDS = 15        # total time per URL, then "timeout"
TITLE_MAX_SECONDS = 60  # search + up to 3 candidate pages
MIN_FULL_TEXT = 500     # below this many characters: "partial"
MIN_TITLE_MATCH = 0.4   # title search: share of the title's words found in the result
TITLE_MIN_WORDS = 4     # shorter titles match unrelated articles: not searched

RETRYABLE = {"error", "timeout", "not_cached"}

PAYWALL_PATTERNS = [
    re.compile(rb'"isAccessibleForFree"\s*:\s*"?false', re.I),
    re.compile(rb'wall_type(?:&quot;|")\s*:\s*(?:&quot;|")paywall', re.I),
]

_STOPWORDS = {
    "les", "des", "une", "aux", "par", "pour", "sur", "dans", "avec", "est", "sont",
    "qui", "que", "son", "ses", "leur", "pas", "plus", "the", "and", "ats", "bis",
    "compl", "complement",
}

_session = None
_session_lock = threading.Lock()


def _get_session():
    global _session
    with _session_lock:
        if _session is None:
            import requests
            _session = requests.Session()
            _session.headers.update(HEADERS)
        return _session


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _empty_result(query: str, input_type: str) -> dict:
    return {
        "input": query, "input_type": input_type, "status": None, "url": None,
        "title": None, "author": None, "date": None, "sitename": None, "text": None,
        "error": None, "match_score": None, "fetched_at": None,
    }


def normalize_url(url: str) -> str:
    """Strip spaces and add https:// to a "www." link written without a scheme."""
    url = str(url).strip()
    if url.lower().startswith("www."):
        url = "https://" + url
    return url


def words(s: str) -> set[str]:
    """Distinct words of 3+ letters or digits, lowercased, without accents and stopwords."""
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return {w for w in re.findall(r"[a-z0-9]{3,}", s) if w not in _STOPWORDS}


def title_match_score(query: str, title: str | None, text: str | None) -> float:
    """
    Share (0-1) of the searched title's words found in a page's title or the
    first 400 characters of its text: is this page the article we searched for?
    """
    q = words(query)
    if not q:
        return 0.0
    found = words(f"{title or ''} {(text or '')[:400]}")
    return round(len(q & found) / len(q), 2)


def _host(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def _is_news_domain(url: str) -> bool:
    host = _host(url)
    return any(host == d or host.endswith("." + d) for d in NEWS_DOMAINS)


# ------------------------------------------------------------------
# Download + extraction (no cache)
# ------------------------------------------------------------------

def _download(url: str, timeout: float, retries: int = 1):
    import requests
    last_exc = None
    for attempt in range(retries + 1):
        try:
            resp = _get_session().get(url, timeout=(min(5, timeout), timeout), allow_redirects=True)
            if resp.status_code >= 500 and attempt < retries:
                time.sleep(1.5)
                continue
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(1.5)
    raise last_exc


def _meta(soup, *names):
    for name in names:
        tag = soup.find("meta", attrs={"property": name}) or soup.find("meta", attrs={"name": name})
        if tag and tag.get("content"):
            return tag["content"].strip()
    return None


def _fallback_extract(html: bytes) -> dict:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside"]):
        tag.decompose()
    container = soup.find("article") or soup.find("main") or soup.body or soup
    paragraphs = [p.get_text(" ", strip=True) for p in container.find_all("p")]
    text = "\n".join(p for p in paragraphs if len(p) > 40)
    return {
        "title": _meta(soup, "og:title", "twitter:title") or (soup.title.get_text(strip=True) if soup.title else None),
        "author": _meta(soup, "author", "article:author"),
        "date": _meta(soup, "article:published_time", "date", "pubdate", "og:updated_time"),
        "sitename": _meta(soup, "og:site_name"),
        "text": text or None,
    }


def extract_html(html: bytes, url: str, result: dict) -> dict:
    """Fill result with the text and metadata extracted from a page."""
    import trafilatura
    extracted = trafilatura.extract(
        html, url=url, output_format="json", with_metadata=True,
        favor_recall=True, include_comments=False, include_tables=False,
    )
    data = json.loads(extracted) if extracted else {}
    fb = _fallback_extract(html)
    if not data.get("text"):
        data = {**data, **{k: v for k, v in fb.items() if v}}
    else:
        for key in ("title", "author", "date", "sitename"):
            if not data.get(key) and fb.get(key):
                data[key] = fb[key]
    for key in ("title", "author", "date", "sitename", "text"):
        result[key] = data.get(key) or None
    if result["author"] and (
        re.fullmatch(r"(?i)(undefined|null|none|\s|;)+", result["author"])
        or re.match(r"(?i)(accueil|home)\s*;", result["author"])
    ):
        result["author"] = None

    if not result["text"]:
        result["status"], result["error"] = "error", "No article text could be extracted"
    elif any(p.search(html) for p in PAYWALL_PATTERNS):
        result["status"], result["error"] = "partial", "Paywall: only the free part of the article was extracted"
    elif len(result["text"]) < MIN_FULL_TEXT:
        result["status"], result["error"] = "partial", "Short text: possible paywall, cookie wall or teaser only"
    else:
        result["status"] = "ok"
    return result


def _fetch_url(url: str, timeout: float) -> tuple[dict, bytes | None]:
    import requests
    result = _empty_result(url, "url")
    result["url"] = url
    result["fetched_at"] = _now()
    if _host(url) in AUTH_HOSTS:
        result["status"], result["error"] = "requires_auth", "Source requires a login (swissdox)"
        return result, None
    try:
        resp = _download(url, timeout)
    except requests.RequestException as exc:
        result["status"], result["error"] = "error", f"{type(exc).__name__}: {exc}"
        return result, None
    result["url"] = resp.url
    if resp.status_code in (404, 410):
        result["status"], result["error"] = "not_found", f"HTTP {resp.status_code}"
        return result, None
    if resp.status_code >= 400:
        result["status"], result["error"] = "error", f"HTTP {resp.status_code}"
        return result, None
    html = resp.content
    try:
        extract_html(html, resp.url, result)
    except Exception as exc:  # never let one page crash a batch
        result["status"], result["error"] = "error", f"{type(exc).__name__}: {exc}"
    return result, html


def _with_deadline(fn, max_seconds, on_timeout):
    """Run fn in a daemon thread; return on_timeout() if it takes too long."""
    box = {}

    def run():
        try:
            box["result"] = fn()
        except Exception as exc:
            box["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(max_seconds)
    if "result" in box:
        return box["result"]
    if "error" in box:
        raise box["error"]
    return on_timeout()


# ------------------------------------------------------------------
# Cached API
# ------------------------------------------------------------------

def fetch_url(url: str, cache: Cache, offline=False, refresh=False, retry_failed=False,
              timeout: float = 20, max_seconds: float = MAX_SECONDS) -> dict:
    """
    Text and metadata of the article at url (result keys: see the module docstring).

    The result is read from the cache when it is there. Otherwise the page is
    downloaded and extracted (trafilatura, BeautifulSoup as a fallback), and the
    result and the gzipped page are cached. Some links are never fetched
    (requires_auth).
      offline       never use the network: "not_cached" if the URL was never fetched
      refresh       ignore the cache and fetch again
      retry_failed  fetch again only if the cached status is error, timeout or not_cached
      timeout       of one HTTP request; max_seconds caps the whole download +
                    extraction, after which the status is "timeout"
    """
    url = normalize_url(url)
    key = f"url:{url}"
    cached = None if refresh else cache.get(key)
    if cached and not (retry_failed and cached.get("status") in RETRYABLE):
        return cached
    if offline:
        if cached:
            return cached
        result = _empty_result(url, "url")
        result.update(url=url, status="not_cached", error="Offline mode: never fetched")
        return result

    def work():
        result, html = _fetch_url(url, timeout)
        cache.put(key, result, {".html.gz": html} if html else None)
        return result

    def on_timeout():
        result = _empty_result(url, "url")
        result.update(url=url, status="timeout", error=f"No text after {max_seconds:g} s",
                      fetched_at=_now())
        if cache.get(key) is None:          # the worker may still finish and overwrite it
            cache.put(key, result)
        return result

    return _with_deadline(work, max_seconds, on_timeout)


def clean_title(title: str) -> str:
    """Strip file-name-like prefixes such as "05.12.2022 ", "bis21.11.2022 " or "220116_"."""
    clean = re.sub(r"^\s*(bis)?[\d.:_\- ]{4,}(ats_\d_?)?\s*", "", title, flags=re.I)
    clean = re.sub(r"\.(pdf|png|jpe?g)$", "", clean, flags=re.I)
    return clean.replace("_", " ").strip() or title


def title_searchable(title) -> bool:
    """A title with fewer than TITLE_MIN_WORDS meaningful words is not searched (it matches unrelated articles)."""
    return bool(title) and len(words(str(title))) >= TITLE_MIN_WORDS


def _search_candidates(title: str, max_results: int = 5) -> list[str]:
    from ddgs import DDGS
    for attempt in range(3):   # DuckDuckGo sometimes answers "no result" when rate-limiting
        try:
            hits = DDGS().text(clean_title(title), region="ch-fr", max_results=max_results) or []
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))
    urls = [h.get("href") for h in hits if h.get("href")]
    news = [u for u in urls if _is_news_domain(u)]
    return news + [u for u in urls if u not in news]


def search_title(title: str, cache: Cache, web_cache: Cache, offline=False, refresh=False,
                 retry_failed=False) -> dict:
    """
    Find an article from its title only.

    Searches the title with DuckDuckGo (ddgs, region ch-fr, news sites first),
    then fetches the first 3 results with fetch_url (web_cache) and keeps the
    first one whose text is "ok" and has title_match_score >= MIN_TITLE_MATCH.
    Otherwise it keeps the best-matching page and marks it "low_confidence" if
    it has text. The result is cached under the title in cache; offline,
    refresh and retry_failed work as in fetch_url. The whole search stops
    after TITLE_MAX_SECONDS ("timeout", not cached).
    """
    title = str(title).strip()
    key = f"title:{title}"
    cached = None if refresh else cache.get(key)
    if cached and not (retry_failed and cached.get("status") in RETRYABLE):
        return cached
    if offline:
        if cached:
            return cached
        result = _empty_result(title, "title")
        result.update(status="not_cached", error="Offline mode: never searched")
        return result

    def work():
        result = _empty_result(title, "title")
        result["fetched_at"] = _now()
        try:
            candidates = _search_candidates(title)
        except Exception as exc:
            result.update(status="error", error=f"Search failed: {type(exc).__name__}: {exc}")
            cache.put(key, result)
            return result
        if not candidates:
            result.update(status="not_found", error="No search result for this title")
            cache.put(key, result)
            return result
        best = None
        for url in candidates[:3]:
            attempt = dict(fetch_url(url, web_cache))
            attempt.update(input=title, input_type="title")
            attempt["match_score"] = title_match_score(clean_title(title), attempt["title"], attempt["text"])
            if attempt["status"] == "ok" and attempt["match_score"] >= MIN_TITLE_MATCH:
                best = attempt
                break
            rank = (attempt["match_score"], bool(attempt["text"]))
            if best is None or rank > (best["match_score"], bool(best["text"])):
                best = attempt
        if best["text"] and best["match_score"] < MIN_TITLE_MATCH:
            best.update(status="low_confidence", error="Search result may not be the right article (low title match)")
        cache.put(key, best)
        return best

    def on_timeout():
        result = _empty_result(title, "title")
        result.update(status="timeout", error=f"No result after {TITLE_MAX_SECONDS} s", fetched_at=_now())
        return result

    return _with_deadline(work, TITLE_MAX_SECONDS, on_timeout)


def seed_titles(legacy_json, cache: Cache) -> int:
    """
    Fill the title cache with the results of the first extraction
    (PythonPDF/Vector/Output/2025.json = data/extracted/input_2025.json), so
    that 2025 does not need the ~2 h web search again.
    """
    records = json.loads(open(legacy_json, encoding="utf-8").read())
    n = 0
    for rec in records:
        if not rec.get("found_url") or not rec.get("text"):
            continue
        title = str(rec["link"]).strip()
        result = _empty_result(title, "title")
        result.update(status="ok", url=rec["found_url"], text=rec["text"],
                      error="Imported from the first extraction (status ok or partial, not recorded)",
                      fetched_at="legacy")
        cache.put(f"title:{title}", result)
        n += 1
    return n
