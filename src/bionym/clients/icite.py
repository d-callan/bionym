"""NIH iCite client: citation metrics for publication pre-ordering.

Used by `_propose_claims` to rank Publication nodes before the
TRIAGE_PER_KIND cut (specs/enhanced_pub_mining.md §4): RCR
(field-normalized citation ratio) descending, raw citation_count where
RCR is absent, year as tiebreak. This is a *best-effort ranking
signal* — the API is a single extra dependency, so `pub_metrics` never
raises: any failure degrades to an empty map and callers fall back to
year-only ordering.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import httpx

log = logging.getLogger(__name__)

ICITE = "https://icite.od.nih.gov/api"

# /api/pubs accepts comma-separated pmids; 200 keeps URLs and payloads
# modest (same batching discipline as NcbiClient.pubmed_details).
_BATCH = 200


class IciteClient:
    def __init__(
        self,
        timeout: float = 30.0,
        cache_dir: str | None = None,
        min_interval: float = 0.34,
    ) -> None:
        self.timeout = timeout
        self._min_interval = min_interval
        self._last_request = 0.0
        self._http = httpx.Client()
        self._cache = None
        if cache_dir:
            import diskcache

            self._cache = diskcache.Cache(os.path.join(cache_dir, "icite"))

    def pub_metrics(self, pmids: list[str]) -> dict[str, dict[str, Any]]:
        """{pmid: {"rcr": float|None, "citation_count": int|None}}.

        PMIDs lacking an iCite record simply don't appear — callers
        treat them as rank 0. Returns {} on any transport/API failure:
        the caller's ranking degrades to year-desc, never a crash.
        """
        out: dict[str, dict[str, Any]] = {}
        pmids = [p for p in dict.fromkeys(str(p) for p in pmids) if p]
        if not pmids:
            return out
        try:
            for i in range(0, len(pmids), _BATCH):
                chunk = pmids[i : i + _BATCH]
                data = self._get(
                    f"{ICITE}/pubs", params={"pmids": ",".join(chunk)}
                )
                for rec in data.get("data", []):
                    pmid = str(rec.get("pmid", ""))
                    if not pmid:
                        continue
                    out[pmid] = {
                        "rcr": rec.get("relative_citation_ratio"),
                        "citation_count": rec.get("citation_count"),
                    }
        except (httpx.HTTPError, ValueError) as e:
            log.warning("iCite lookup failed (%s) — year-only ordering", e)
            return {}
        return out

    def _get(self, url: str, params: dict[str, Any] | None = None) -> Any:
        params = dict(params or {})
        cache_key = url + "?" + "&".join(
            f"{k}={v}" for k, v in sorted(params.items())
        )
        if self._cache is not None and cache_key in self._cache:
            return self._cache[cache_key]
        # same transient-retry discipline as NcbiClient: 429/5xx and
        # dropped connections retry; a persistent failure raises and the
        # caller degrades to year-only ordering.
        for attempt in range(3):
            wait = self._min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()
            try:
                resp = self._http.get(url, params=params, timeout=self.timeout)
                if resp.status_code == 429 or resp.status_code >= 500:
                    resp.raise_for_status()
                if resp.status_code != 200:
                    log.warning(
                        "iCite %s -> %s: %s",
                        url, resp.status_code, resp.text[:200],
                    )
                    return {}
                data = resp.json()
                if self._cache is not None:
                    self._cache[cache_key] = data
                return data
            except (httpx.HTTPError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(0.5 * (attempt + 1))
        return {}
