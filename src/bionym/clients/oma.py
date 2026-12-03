"""OMA Browser REST client: precomputed ortholog calls, no auth needed.

https://omabrowser.org/api/ — resolves many ID namespaces (UniProt, RefSeq,
Ensembl, some locus tags) and returns orthologs with rel_type (1:1, 1:n,
m:1, m:n). Coverage of VEuPathDB-style IDs is spotty; callers should treat
empty results as "no data", not "no orthologs".

Future sources for this stage: Ensembl Compara REST (ensemblgenomes for
protists/fungi), OrthoDB, VEuPathDB OrthoMCL groups (needs VEUPATHDB_API_KEY).
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from ..evidence import Evidence
from .common import Throttle, UpstreamError, open_cache, request

log = logging.getLogger(__name__)

BASE = "https://omabrowser.org/api"


class OmaClient:
    def __init__(self, timeout: float = 30.0, cache_dir: str | None = None) -> None:
        self.timeout = timeout
        # shared client: keep-alive/connection pooling across calls
        # (and across threads — resolver prefetches run in workers).
        self._http = httpx.Client()
        # ~3 req/s ceiling — OMA is a small academic service, and
        # resolver prefetch waves would otherwise burst it.
        self._throttle = Throttle(0.34)
        self._cache = open_cache(cache_dir, "oma")

    def protein_info(
        self, identifier: str
    ) -> tuple[dict[str, Any] | None, list[Evidence]]:
        url = f"{BASE}/protein/{identifier}/"
        data = self._get(url)
        ev = Evidence(
            source="oma",
            endpoint=url,
            summary=f"protein/{identifier}",
            payload={"found": bool(data)},
        )
        if not data:
            return None, [ev]
        return self._normalize_entry(data), [ev]

    def xrefs(self, entry_nr: int | str) -> list[dict[str, Any]]:
        """Cross-references for an OMA entry (SourceID, ORF name, UniProt…).

        Used to find a resolvable identifier for an ortholog — OMA returns
        UniProt canonical IDs, which don't resolve well via NCBI gene; the
        SourceID (e.g. a VEuPathDB locus tag) usually does.
        """
        url = f"{BASE}/protein/{entry_nr}/xref/"
        data = self._get(url)
        return data if isinstance(data, list) else []

    def orthologs(
        self, identifier: str
    ) -> tuple[list[dict[str, Any]], list[Evidence]]:
        url = f"{BASE}/protein/{identifier}/orthologs/"
        data = self._get(url)
        entries = data if isinstance(data, list) else data.get("orthologs", [])
        records = [self._normalize_ortholog(e) for e in entries]
        ev = Evidence(
            source="oma",
            endpoint=url,
            summary=f"protein/{identifier}/orthologs: {len(records)} hit(s)",
            payload={"n": len(records)},
        )
        return records, [ev]

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _normalize_entry(e: dict[str, Any]) -> dict[str, Any]:
        species = e.get("species") or {}
        return {
            "source": "oma",
            "entry_nr": e.get("entry_nr"),
            "omaid": e.get("omaid"),
            "canonical_id": e.get("canonicalid"),
            # protein entries nest the name under species.species
            # (species.name is the genome-page form)
            "species": species.get("name") or species.get("species"),
            "tax_id": species.get("taxon_id") or species.get("taxid"),
            "raw": e,
        }

    @classmethod
    def _normalize_ortholog(cls, e: dict[str, Any]) -> dict[str, Any]:
        rec = cls._normalize_entry(e)
        rec["rel_type"] = e.get("rel_type")
        rec["distance"] = e.get("distance")
        rec["score"] = e.get("score")
        return rec

    def _get(self, url: str) -> Any:
        if self._cache is not None and url in self._cache:
            return self._cache[url]
        resp = request(
            self._http,
            "GET",
            url,
            throttle=self._throttle,
            timeout=self.timeout,
            service="OMA",
            headers={"Accept": "application/json"},
        )
        if resp.status_code != 200:
            log.info("OMA %s -> %s", url, resp.status_code)
            return {}
        try:
            data = resp.json()
        except ValueError:
            raise UpstreamError(f"OMA {url}: malformed JSON body") from None
        if self._cache is not None:
            self._cache[url] = data
        return data
