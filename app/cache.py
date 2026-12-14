"""Small thread-safe LRU + TTL cache for finished chat answers.

Why it exists: recruiters mostly click the same suggested questions. The first
visitor pays for the LLM call, everyone after gets the stored answer instantly
and the API key is not touched.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_question(text: str) -> str:
    """'Tell me about yourself!!' and 'tell  me about yourself' share a key."""
    text = _PUNCT_RE.sub(" ", text.casefold())
    return _SPACE_RE.sub(" ", text).strip()


def make_cache_key(question: str, knowledge_fingerprint: str) -> str:
    # The fingerprint changes whenever profile/projects/prompts change, so
    # editing your data automatically invalidates stale answers.
    payload = f"{knowledge_fingerprint}\n{normalize_question(question)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, max_entries: int = 300, ttl_seconds: int = 7 * 24 * 3600,
                 path: str | None = None):
        self.max_entries = max(1, max_entries)
        self.ttl = ttl_seconds
        self.path = Path(path) if path else None
        self._data: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self._load()

    def get(self, key: str) -> str | None:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                self.misses += 1
                return None
            stored_at, answer = item
            if time.time() - stored_at > self.ttl:
                del self._data[key]
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return answer

    def set(self, key: str, answer: str) -> None:
        with self._lock:
            self._data[key] = (time.time(), answer)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)
            self._save_locked()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"entries": len(self._data), "hits": self.hits, "misses": self.misses}

    # Optional persistence so a restart does not wipe the cache. On hosts with
    # an ephemeral disk (Render free tier) this simply starts empty again.
    def _load(self) -> None:
        if not self.path or not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            for key, (ts, answer) in raw.items():
                if time.time() - ts <= self.ttl:
                    self._data[key] = (ts, answer)
        except Exception:
            self._data.clear()

    def _save_locked(self) -> None:
        if not self.path:
            return
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data), encoding="utf-8")
            tmp.replace(self.path)
        except Exception:
            pass
