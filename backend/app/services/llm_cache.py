"""
LLM Response Cache

In-memory TTL cache for LLM responses.  Avoids redundant LLM calls for
identical or near-identical queries within a configurable time window.

Three independent caches:
  - **SQL cache**: question + semantic context → generated SQL
  - **Insight cache**: sql + data fingerprint → insight JSON
  - **Routing cache**: normalised question → route decision

All caches are bounded by ``CACHE_MAX_SIZE`` and use per-cache TTLs from
``settings``.

Thread-safety: the underlying ``dict`` is protected by a simple lock per
cache.  For high-concurrency deployments, swap to Redis.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from typing import Any, Dict, Optional, Tuple

from app.core.config import settings

_logger = logging.getLogger(__name__)


class _TTLCache:
    """Minimal bounded TTL dict."""

    def __init__(self, max_size: int, ttl_seconds: int):
        self._max_size = max_size
        self._ttl = ttl_seconds
        self._store: Dict[str, Tuple[float, Any]] = {}  # key → (expire_ts, value)
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expire_ts, value = entry
            if time.time() > expire_ts:
                del self._store[key]
                return None
            return value

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            # Evict expired entries when at capacity
            if len(self._store) >= self._max_size:
                now = time.time()
                expired = [k for k, (ts, _) in self._store.items() if now > ts]
                for k in expired:
                    del self._store[k]
            # If still at capacity after eviction, drop oldest
            if len(self._store) >= self._max_size:
                oldest_key = min(self._store, key=lambda k: self._store[k][0])
                del self._store[oldest_key]

            self._store[key] = (time.time() + self._ttl, value)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    @property
    def size(self) -> int:
        return len(self._store)


class LLMCache:
    """Three-tier LLM response cache."""

    def __init__(self):
        self._sql_cache = _TTLCache(settings.CACHE_MAX_SIZE, settings.CACHE_SQL_TTL)
        self._insight_cache = _TTLCache(settings.CACHE_MAX_SIZE, settings.CACHE_INSIGHT_TTL)
        self._routing_cache = _TTLCache(settings.CACHE_MAX_SIZE, settings.CACHE_ROUTING_TTL)

    # ──────────────────────────────────────────────────────────────────────
    # Key builders
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _hash(*parts: str) -> str:
        h = hashlib.sha256()
        for p in parts:
            h.update((p or "").encode("utf-8"))
        return h.hexdigest()

    @staticmethod
    def _normalize_question(q: str) -> str:
        """Lower-case, collapse whitespace, strip punctuation for cache matching."""
        import re
        q = q.lower().strip()
        q = re.sub(r"[^\w\s]", "", q)
        q = re.sub(r"\s+", " ", q)
        return q

    # ──────────────────────────────────────────────────────────────────────
    # SQL cache
    # ──────────────────────────────────────────────────────────────────────

    def get_sql(self, question: str, semantic_context_str: str = "") -> Optional[str]:
        if not settings.CACHE_ENABLED:
            return None
        key = self._hash(self._normalize_question(question), semantic_context_str)
        hit = self._sql_cache.get(key)
        if hit is not None:
            _logger.info(f"[CACHE HIT] SQL cache for question (hash={key[:12]}…)")
        return hit

    def put_sql(self, question: str, sql: str, semantic_context_str: str = "") -> None:
        if not settings.CACHE_ENABLED:
            return
        key = self._hash(self._normalize_question(question), semantic_context_str)
        self._sql_cache.put(key, sql)

    # ──────────────────────────────────────────────────────────────────────
    # Insight cache
    # ──────────────────────────────────────────────────────────────────────

    def get_insight(self, sql: str, row_count: int) -> Optional[Dict[str, Any]]:
        if not settings.CACHE_ENABLED:
            return None
        key = self._hash(sql, str(row_count))
        hit = self._insight_cache.get(key)
        if hit is not None:
            _logger.info(f"[CACHE HIT] Insight cache (hash={key[:12]}…)")
        return hit

    def put_insight(self, sql: str, row_count: int, insights: Dict[str, Any]) -> None:
        if not settings.CACHE_ENABLED:
            return
        key = self._hash(sql, str(row_count))
        self._insight_cache.put(key, insights)

    # ──────────────────────────────────────────────────────────────────────
    # Routing cache
    # ──────────────────────────────────────────────────────────────────────

    def get_route(self, question: str) -> Optional[Dict[str, Any]]:
        if not settings.CACHE_ENABLED:
            return None
        key = self._hash(self._normalize_question(question))
        hit = self._routing_cache.get(key)
        if hit is not None:
            _logger.info(f"[CACHE HIT] Routing cache (hash={key[:12]}…)")
        return hit

    def put_route(self, question: str, route_result: Dict[str, Any]) -> None:
        if not settings.CACHE_ENABLED:
            return
        key = self._hash(self._normalize_question(question))
        # Don't cache semantic_context objects (they're not serializable / large)
        cacheable = {k: v for k, v in route_result.items() if k != "semantic_context"}
        self._routing_cache.put(key, cacheable)

    # ──────────────────────────────────────────────────────────────────────
    # Admin
    # ──────────────────────────────────────────────────────────────────────

    def clear_all(self) -> None:
        self._sql_cache.clear()
        self._insight_cache.clear()
        self._routing_cache.clear()
        _logger.info("All LLM caches cleared")

    def stats(self) -> Dict[str, int]:
        return {
            "sql_cache_size": self._sql_cache.size,
            "insight_cache_size": self._insight_cache.size,
            "routing_cache_size": self._routing_cache.size,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Module-level singleton
# ──────────────────────────────────────────────────────────────────────────────
_instance: Optional[LLMCache] = None


def get_llm_cache() -> LLMCache:
    """Return (or create) the module-level singleton."""
    global _instance
    if _instance is None:
        _instance = LLMCache()
    return _instance
