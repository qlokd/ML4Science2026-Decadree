"""
Tiny on-disk cache: one JSON file per key (sha1), plus optional binary
attachments (e.g. the raw HTML, gzipped). Writes are atomic, so several
threads can fill the cache at the same time.

    data/raw/web/ab/ab12....json       fetch result of one URL
    data/raw/web/ab/ab12....html.gz    the downloaded page (to re-extract later offline)
    data/raw/files/...                 text of one PDF / image / docx (keyed by file content)
    data/raw/search/...                result of one title search
"""

import gzip
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path


def sha1(data: str | bytes) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha1(data).hexdigest()


class Cache:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, key: str, suffix: str = ".json") -> Path:
        h = sha1(key)
        return self.root / h[:2] / f"{h}{suffix}"

    def get(self, key: str) -> dict | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def put(self, key: str, value: dict, attachments: dict[str, bytes] | None = None):
        for suffix, data in (attachments or {}).items():
            if data:
                self._atomic_write(self._path(key, suffix), gzip.compress(data))
        payload = json.dumps({"key": key, **value}, ensure_ascii=False, indent=1)
        self._atomic_write(self._path(key), payload.encode("utf-8"))

    def attachment(self, key: str, suffix: str) -> bytes | None:
        path = self._path(key, suffix)
        return gzip.decompress(path.read_bytes()) if path.exists() else None

    def __len__(self):
        return sum(1 for _ in self.root.rglob("*.json")) if self.root.exists() else 0

    @staticmethod
    def _atomic_write(path: Path, data: bytes):
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        # On Windows, replacing a file that another thread is reading fails
        # with PermissionError for a short moment: retry a few times.
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 4:
                    os.remove(tmp)
                    raise
                time.sleep(0.2 * (attempt + 1))
