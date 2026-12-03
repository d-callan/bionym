"""Shared upstream-client infrastructure.

The failure contract every client follows: absence must mean absence.
A transient network failure (timeout, dropped connection, 429, 5xx)
retries, then raises ``UpstreamError`` — it must never degrade to "no
records", or a green job would ship a graph silently missing enrichment.
Only genuine non-200 *answers* (404s, empty hit lists) mean "no data".
Auth failures (401/403) are never retried and always raise.

``open_cache`` wires diskcache's TTL and size bound uniformly — cached
upstream annotations go stale otherwise, and an unbounded cache on
shared HPC scratch grows forever.

``Throttle`` paces request starts across threads (resolver prefetches
run in workers); every client gets it, since a job bursting a small
academic API is both a reliability problem (429s) and a social one.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any

import httpx

log = logging.getLogger(__name__)

# Responses older than this are served stale forever after — upstream
# annotations (UniProt, NCBI, OMA) do change. Weeks, not hours: the
# cache exists to survive re-runs, not to pin data.
DEFAULT_CACHE_EXPIRE = float(os.environ.get("BIONYM_CACHE_EXPIRE", 14 * 86400))
# diskcache's own default size_limit is 1 GiB; make it explicit and
# overridable — an unbounded cache on shared scratch is a quota hazard.
DEFAULT_CACHE_SIZE_LIMIT = int(
    os.environ.get("BIONYM_CACHE_SIZE_LIMIT", 2**30)
)


class UpstreamError(RuntimeError):
    """An upstream service failed transiently or rejected credentials.

    Distinct from "no data": callers either propagate it (identity
    resolution, where guessing is corruption) or mark the stage
    ``fetch_failed`` (best-effort enrichment), but never treat it as an
    empty result.
    """


class Throttle:
    """Min-seconds-between-request-starts, enforced across threads."""

    def __init__(self, min_interval: float) -> None:
        self._min_interval = min_interval
        self._throttle_lock = threading.Lock()
        self._last_request = 0.0

    def pace(self) -> None:
        with self._throttle_lock:
            wait = self._min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()


class ExpiringCache:
    """diskcache wrapper that applies a default TTL to every write.

    This exists because diskcache (at least through 5.6.3) silently
    ignores an ``expire`` constructor kwarg — it is not one of the
    documented settings — so a cache constructed with ``expire=``
    accepts it without error and then never expires anything. The TTL
    only applies when passed per-write to ``set()``. Rather than
    touching every write site in every client (and hoping future
    clients remember), writes go through here.

    ``size_limit`` *is* a real constructor setting, so the underlying
    cache still enforces the byte cap itself. Only the write path is
    wrapped; reads pass through attribute lookup.
    """

    def __init__(self, cache, expire: float) -> None:
        self._cache = cache
        self._expire = expire

    def __getattr__(self, name: str):
        return getattr(self._cache, name)

    def __contains__(self, key) -> bool:
        return key in self._cache

    def __getitem__(self, key):
        return self._cache[key]

    def __setitem__(self, key, value) -> None:
        self._cache.set(key, value, expire=self._expire)

    def set(self, key, value, expire: float | None = None, **kw):
        return self._cache.set(
            key, value, expire=self._expire if expire is None else expire, **kw
        )


def open_cache(cache_dir: str | None, name: str):
    """diskcache for one client, with TTL + size bound; None if no dir."""
    if not cache_dir:
        return None
    import diskcache

    return ExpiringCache(
        diskcache.Cache(
            os.path.join(cache_dir, name),
            size_limit=DEFAULT_CACHE_SIZE_LIMIT,
        ),
        expire=DEFAULT_CACHE_EXPIRE,
    )


def request(
    http: httpx.Client,
    method: str,
    url: str,
    *,
    throttle: Throttle | None = None,
    attempts: int = 3,
    timeout: float = 30.0,
    service: str = "upstream",
    **kwargs: Any,
) -> httpx.Response:
    """One HTTP request with the shared failure contract.

    Retries 429/5xx/timeouts/connection errors with backoff, pacing
    every *attempt* (a retry that skipped the throttle races other
    threads' paced requests and cascades 429s). Raises UpstreamError on
    auth failure (immediately) or exhausted retries. Returns the
    response for everything else — the caller decides which non-200
    statuses are genuine "no data" answers for its API.
    """
    last: httpx.Response | None = None
    err: Exception | None = None
    for attempt in range(attempts):
        if throttle is not None:
            throttle.pace()
        try:
            resp = http.request(method, url, timeout=timeout, **kwargs)
        except httpx.HTTPError as e:
            err = e
            if attempt < attempts - 1:
                wait = 0.5 * (attempt + 1)
                log.warning(
                    "%s %s attempt %d failed (%s); retrying in %.1fs",
                    service, url, attempt + 1, e, wait,
                )
                time.sleep(wait)
            continue
        if resp.status_code in (401, 403):
            raise UpstreamError(
                f"{service} auth rejected ({resp.status_code}) for {url}: "
                f"{resp.text[:200]}"
            )
        if resp.status_code == 429 or resp.status_code >= 500:
            last = resp
            if attempt < attempts - 1:
                wait = 0.5 * (attempt + 1)
                log.warning(
                    "%s %s -> %d; retrying in %.1fs",
                    service, url, resp.status_code, wait,
                )
                time.sleep(wait)
            continue
        return resp
    if err is not None:
        raise UpstreamError(f"{service} {url} failed: {err}") from err
    assert last is not None
    raise UpstreamError(
        f"{service} {url} -> {last.status_code} after {attempts} attempts"
    )
