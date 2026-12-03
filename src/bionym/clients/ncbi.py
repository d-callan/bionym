"""NCBI client: Datasets v2 + E-utilities, with polite rate limiting.

Covers the M1 needs (gene resolution, taxon lineage) plus
`assemblies_for_taxon` which S2 will consume. All methods return
(normalized_records, Evidence) so claims can cite what was retrieved.
"""

from __future__ import annotations

import gzip
import logging
import os
import re
import threading
import time
from typing import Any

import httpx

from ..evidence import Evidence
from .common import UpstreamError, open_cache

log = logging.getLogger(__name__)

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
DATASETS = "https://api.ncbi.nlm.nih.gov/datasets/v2"


class NcbiClient:
    def __init__(
        self,
        api_key: str | None = None,
        timeout: float = 30.0,
        cache_dir: str | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("NCBI_API_KEY") or None
        self.timeout = timeout
        # shared client: keep-alive/connection pooling across calls
        # (and across threads — resolver prefetches run in workers).
        self._http = httpx.Client()
        self._last_request = 0.0
        # Parallel resolver fetches can call _get from several threads;
        # the lock keeps _last_request updates + pacing atomic.
        self._throttle_lock = threading.Lock()
        # NCBI's nominal caps (10/s keyed, 3/s unkeyed) are enforced on a
        # sliding window that is stricter than the nominal rate — sustained
        # request *starts* at exactly 10/s still 429 under bursts. Pacing
        # below the cap (~8/s, ~2.5/s) keeps retries from amplifying it.
        self._min_interval = 0.12 if self.api_key else 0.4
        self._retmax = 20
        self._cache = open_cache(cache_dir, "ncbi")

    # -- public API --------------------------------------------------------

    def gene_by_id(self, gene_id: str) -> tuple[list[dict[str, Any]], list[Evidence]]:
        """Datasets v2 gene report for a numeric NCBI Gene ID."""
        url = f"{DATASETS}/gene/id/{gene_id}"
        data = self._get(url)
        reports = data.get("reports", [])
        records = [self._normalize_gene_report(r) for r in reports]
        ev = Evidence(
            source="ncbi_datasets",
            endpoint=url,
            summary=f"gene/id/{gene_id}: {len(reports)} report(s)",
            payload={"n_reports": len(reports)},
        )
        return records, [ev]

    def find_gene(self, term: str) -> tuple[list[dict[str, Any]], list[Evidence]]:
        """E-utilities esearch+esummary on db=gene.

        Tries a fielded `[Gene Name]` search first — a bare All Fields query
        matches any record mentioning the term (37k hits for BRCA1, top hits
        in unrelated species), so symbol-like inputs need the field
        qualifier. Falls back to unqualified for locus tags and other IDs
        that aren't symbols (incl. VEuPathDB-style IDs NCBI indexes).
        """
        search_url = f"{EUTILS}/esearch.fcgi"
        evidence = []
        ids: list[str] = []
        for query in (f"{term}[Gene Name]", term):
            search = self._get(
                search_url,
                params={"db": "gene", "term": query, "retmode": "json", "retmax": 20},
            )
            ids = search.get("esearchresult", {}).get("idlist", [])
            evidence.append(
                Evidence(
                    source="ncbi_eutils",
                    endpoint=search_url,
                    summary=f"esearch db=gene term={query!r}: {len(ids)} hit(s)",
                    payload={"term": query, "idlist": ids},
                )
            )
            if ids:
                break
        if not ids:
            return [], evidence

        summary_url = f"{EUTILS}/esummary.fcgi"
        summ = self._get(
            summary_url,
            params={
                "db": "gene",
                "id": ",".join(ids),
                "retmode": "json",
            },
        )
        result = summ.get("result", {})
        records = [
            self._normalize_gene_summary(result[uid]) for uid in result.get("uids", [])
        ]
        ev2 = Evidence(
            source="ncbi_eutils",
            endpoint=summary_url,
            summary=f"esummary db=gene: {len(records)} record(s)",
            payload={"uids": result.get("uids", [])},
        )
        return records, evidence + [ev2]

    def gene_products(
        self, gene_id: str
    ) -> tuple[dict[str, Any], list[Evidence]]:
        """Transcript/protein accessions from the gene_table report.

        efetch rettype=gene_table is plain text; accessions are pulled
        from the 'mRNA XM_...' / 'protein ... XP_...' lines. Returns
        ({transcripts, proteins}, evidence).
        """
        url = f"{EUTILS}/efetch.fcgi"
        text = self._get(
            url,
            params={
                "db": "gene",
                "id": str(gene_id),
                "rettype": "gene_table",
                "retmode": "text",
            },
            parse="text",
        )
        ev = Evidence(
            source="ncbi_eutils",
            endpoint=url,
            summary=f"efetch db=gene rettype=gene_table id={gene_id}",
            payload={"gene_id": str(gene_id)},
        )
        transcripts = re.findall(r"\bmRNA\s+([A-Z]{2}_\d+\.\d+)", text)
        # protein lines carry a free-text name before the accession:
        # "protein fructose-bisphosphate aldolase XP_001348599.1, ..."
        proteins = re.findall(r"\bprotein\s+[^\n]*?\b([A-Z]{2}_\d+\.\d+)", text)
        return {
            "transcripts": sorted(set(transcripts)),
            "proteins": sorted(set(proteins)),
        }, [ev]

    def gene_pubmed(
        self, gene_id: str
    ) -> tuple[list[dict[str, Any]], list[Evidence]]:
        """PubMed IDs linked from the Gene record (elink gene->pubmed).

        Collects both 'gene_pubmed' (general refs) and 'gene_pubmed_rif'
        (GeneRIF-bearing articles). Returns ([{pubmed_id, kind}], evidence).
        """
        url = f"{EUTILS}/elink.fcgi"
        data = self._get(
            url,
            params={
                "dbfrom": "gene",
                "db": "pubmed",
                "id": str(gene_id),
                "retmode": "json",
            },
        )
        links = []
        for ls in (data.get("linksets") or [{}])[0].get("linksetdbs") or []:
            kind = ls.get("linkname", "")
            for pmid in ls.get("links", []):
                links.append({"pubmed_id": pmid, "kind": kind})
        ev = Evidence(
            source="ncbi_eutils",
            endpoint=url,
            summary=f"elink gene->pubmed id={gene_id}: {len(links)} link(s)",
            payload={"gene_id": str(gene_id), "n": len(links)},
        )
        return links, [ev]

    def pubmed_search(
        self, term: str, retmax: int = 100
    ) -> tuple[dict[str, Any], list[Evidence]]:
        """E-utilities esearch db=pubmed on a raw term string.

        Returns {"pmids": [...], "count": int} — `count` is PubMed's
        total-hits estimate (the flood guard needs it even when only
        retmax ids come back), `pmids` the returned id list. Evidence is
        sourced `ncbi_pubmed_search` so downstream `mentions` edges are
        distinguishable from curated elink `cited_in` provenance.
        """
        url = f"{EUTILS}/esearch.fcgi"
        data = self._get(
            url,
            params={
                "db": "pubmed",
                "term": term,
                "retmode": "json",
                "retmax": str(retmax),
            },
        )
        result = data.get("esearchresult", {})
        ev = Evidence(
            source="ncbi_pubmed_search",
            endpoint=url,
            summary=(
                f"esearch db=pubmed '{term}': "
                f"{result.get('count', 0)} hit(s)"
            ),
            payload={"term": term, "count": int(result.get("count", 0))},
        )
        return (
            {
                "pmids": result.get("idlist", []),
                "count": int(result.get("count", 0)),
            },
            [ev],
        )

    def pubmed_gene_counts(self, pmids: list[str]) -> dict[str, int]:
        """Count curated pubmed->gene links per PMID (batched elink).

        These are the same `pubmed_gene` links that produce `cited_in`
        edges, read in reverse: a publication linked to hundreds of
        genes is a genome-wide study, not gene-specific (verified live —
        whole-genome papers return ~4k links). List-valued `id` params
        serialize as repeated `id=` keys, so one request returns a
        linkset per PMID. PMIDs with no curated links are simply absent
        from the result — treat as 0, i.e. "not known genome-wide".
        """
        url = f"{EUTILS}/elink.fcgi"
        data = self._get(
            url,
            params={
                "dbfrom": "pubmed",
                "db": "gene",
                "id": pmids,
                "retmode": "json",
            },
        )
        return {
            ls["ids"][0]: sum(
                len(x.get("links", []))
                for x in ls.get("linksetdbs", [])
                if x.get("linkname") == "pubmed_gene"
            )
            for ls in data.get("linksets", [])
            if ls.get("ids")
        }

    def pubmed_details(
        self, pmids: list[str]
    ) -> tuple[dict[str, dict[str, Any]], list[Evidence]]:
        """Title/abstract/journal/authors/year for PMIDs (efetch db=pubmed).

        Batched in chunks of 200 — efetch accepts comma-separated ids and
        full PubmedArticle XML is large. Returns ({pmid: {...}}, evidence).
        """
        url = f"{EUTILS}/efetch.fcgi"
        out: dict[str, dict[str, Any]] = {}
        evs = []
        for i in range(0, len(pmids), 200):
            chunk = pmids[i : i + 200]
            text = self._get(
                url,
                params={
                    "db": "pubmed",
                    "id": ",".join(chunk),
                    "retmode": "xml",
                },
                parse="text",
            )
            evs.append(
                Evidence(
                    source="ncbi_eutils",
                    endpoint=url,
                    summary=f"efetch db=pubmed: {len(chunk)} pmid(s)",
                    payload={"pmids": chunk},
                )
            )
            if text:
                out.update(self._parse_pubmed_xml(text))
        return out, evs

    def taxon(self, tax_id: int | str) -> tuple[dict[str, Any] | None, list[Evidence]]:
        """E-utilities efetch db=taxonomy: rank + lineage with ranks/taxids.

        (Datasets v2 taxonomy returns lineage as bare taxids without ranks,
        which can't drive species-rank normalization; efetch LineageEx can.)
        """
        url = f"{EUTILS}/efetch.fcgi"
        text = self._get(
            url,
            params={"db": "taxonomy", "id": str(tax_id), "retmode": "xml"},
            parse="text",
        )
        ev = Evidence(
            source="ncbi_eutils",
            endpoint=url,
            summary=f"efetch db=taxonomy id={tax_id}",
            payload={"tax_id": str(tax_id)},
        )
        if not text:
            return None, [ev]
        return self._parse_taxon_xml(text), [ev]

    def assemblies_for_taxon(
        self, tax_id: int | str
    ) -> tuple[list[dict[str, Any]], list[Evidence]]:
        """All assemblies annotated to a taxid (S2 will consume this)."""
        url = f"{DATASETS}/genome/taxon/{tax_id}/dataset_report"
        data = self._get(url, params={"filters.assembly_source": "all"})
        reports = data.get("reports", [])
        records = [self._normalize_assembly_report(r) for r in reports]
        ev = Evidence(
            source="ncbi_datasets",
            endpoint=url,
            summary=f"genome/taxon/{tax_id}: {len(records)} assemblies",
            payload={"n_reports": len(reports)},
        )
        return records, [ev]

    def geo_datasets_for_gene(
        self, symbol: str, organism: str | None = None
    ) -> tuple[list[dict[str, Any]], list[Evidence]]:
        """GEO DataSets/Series (db=gds) that profile a gene symbol.

        GSE = submitted series, GDS = curated datasets; both are
        dataset-level units (as opposed to per-gene Profiles).
        """
        term = f"{symbol}[Gene Symbol]"
        if organism:
            term += f" AND {organism}[Organism]"
        term += " AND (GSE[ETYP] OR GDS[ETYP])"
        search_url = f"{EUTILS}/esearch.fcgi"
        data = self._get(
            search_url,
            params={
                "db": "gds", "term": term,
                "retmode": "json", "retmax": str(self._retmax),
            },
        )
        result = data.get("esearchresult", {})
        ids = result.get("idlist", [])
        ev = Evidence(
            source="ncbi_eutils",
            endpoint=search_url,
            summary=f"esearch db=gds '{term}': {result.get('count', 0)} hit(s)",
            payload={"term": term, "count": int(result.get("count", 0))},
        )
        if not ids:
            return [], [ev]

        summary_url = f"{EUTILS}/esummary.fcgi"
        data = self._get(
            summary_url,
            params={"db": "gds", "id": ",".join(ids), "retmode": "json"},
        )
        sresult = data.get("result", {})
        records = [
            self._normalize_gds_summary(sresult[uid])
            for uid in sresult.get("uids", [])
            if uid in sresult
        ]
        ev2 = Evidence(
            source="ncbi_eutils",
            endpoint=summary_url,
            summary=f"esummary db=gds: {len(records)} record(s)",
            payload={"uids": sresult.get("uids", [])},
        )
        return records, [ev, ev2]

    def geo_dataset_values(
        self, accession: str, symbol: str
    ) -> tuple[list[dict[str, Any]], list[Evidence]]:
        """Per-sample values for a gene in a curated GEO DataSet (GDS*).

        Reads the SOFT file from NCBI's FTP mirror — acc.cgi is
        captcha-walled for programmatic use. Rows are {sample, value,
        percentile} where percentile is the within-gene rank across
        samples (NOT the within-sample percentile VEuPathDB reports).
        GSE series are skipped: their series-matrix layout differs and
        they're the long tail.
        """
        if not accession.startswith("GDS"):
            return [], []
        # GDS6177 -> datasets/GDS6nnn/GDS6177/soft/GDS6177.soft.gz
        prefix = accession[:-3] + "nnn"
        url = (
            "https://ftp.ncbi.nlm.nih.gov/geo/datasets/"
            f"{prefix}/{accession}/soft/{accession}.soft.gz"
        )
        try:
            resp = self._http.get(
                url, timeout=self.timeout, follow_redirects=True
            )
            if resp.status_code != 200:
                return [], []
            text = gzip.decompress(resp.content).decode("utf-8", "replace")
        except Exception as e:
            log.warning("GEO SOFT %s failed: %s", accession, e)
            return [], []
        rows = _parse_gds_soft(text, symbol)
        ev = Evidence(
            source="geo",
            endpoint=url,
            summary=(
                f"SOFT {accession}: {len(rows)} sample values for {symbol}"
            ),
            payload={
                "accession": accession,
                "symbol": symbol,
                "n": len(rows),
            },
        )
        return rows, [ev]

    # -- normalizers -------------------------------------------------------

    @staticmethod
    def _normalize_gene_report(r: dict[str, Any]) -> dict[str, Any]:
        # Datasets v2 wraps the gene record: report = {"gene": {...}, "query": ...}
        g = r.get("gene") or r
        annotations = g.get("annotations") or []
        assemblies = [
            a["assembly_accession"]
            for a in annotations
            if a.get("assembly_accession")
        ]
        genomic = [
            loc["genomic_accession_version"]
            for a in annotations
            for loc in (a.get("genomic_locations") or [])
            if loc.get("genomic_accession_version")
        ]
        return {
            "source": "ncbi_datasets",
            "gene_id": str(g.get("gene_id", "")),
            "symbol": g.get("symbol"),
            "description": g.get("description"),
            "locus_tag": g.get("locus_tag"),
            "aliases": [
                x
                for x in [
                    *(g.get("other_designations") or []),
                    g.get("old_symbol"),
                    g.get("old_locus_tag"),
                    (g.get("nomenclature_authority") or {}).get("identifier"),
                    *(g.get("ensembl_gene_ids") or []),
                    *(g.get("omim_ids") or []),
                ]
                if x is not None
            ],
            "tax_id": g.get("tax_id"),
            "organism": g.get("taxname"),
            "assembly_accession": assemblies[0] if assemblies else None,
            "assembly_accessions": assemblies,
            "genomic_accessions": genomic,
            "gene_type": g.get("type"),
            "transcript_count": g.get("transcript_count"),
            "protein_count": g.get("protein_count"),
            "chromosomes": g.get("chromosomes"),
            "orientation": g.get("orientation"),
            "gene_groups": g.get("gene_groups"),
            "raw": r,
        }

    @staticmethod
    def _normalize_gene_summary(r: dict[str, Any]) -> dict[str, Any]:
        genomic = r.get("genomicinfo") or []
        return {
            "source": "ncbi_eutils",
            "gene_id": str(r.get("uid", "")),
            "symbol": r.get("name"),
            "description": r.get("description"),
            "locus_tag": None,
            "aliases": [
                x for x in (r.get("otheraliases"), r.get("otherids")) if x
            ],
            "tax_id": (r.get("organism") or {}).get("taxid"),
            "organism": (r.get("organism") or {}).get("scientificname"),
            "assembly_accession": None,
            "genomic_accessions": [
                g.get("chraccver") for g in genomic if g.get("chraccver")
            ],
            "raw": r,
        }

    @staticmethod
    def _normalize_gds_summary(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "source": "geo",
            "accession": r.get("accession"),
            "title": r.get("title") or r.get("seriestitle"),
            "taxon": r.get("taxon"),
            "n_samples": r.get("n_samples"),
            "gds_type": r.get("gdstype"),
            "tech_type": r.get("ptechtype"),
            "pubmed_ids": r.get("pubmedids"),
            "summary": r.get("summary"),
            "raw": {},
        }

    @staticmethod
    def _parse_pubmed_xml(text: str) -> dict[str, dict[str, Any]]:
        """PubmedArticleSet -> {pmid: {title, abstract, journal, authors, year}}."""
        import xml.etree.ElementTree as ET

        try:
            root = ET.fromstring(text)
        except ET.ParseError:
            return {}
        out = {}
        for art in root.findall(".//PubmedArticle"):
            med = art.find("MedlineCitation")
            if med is None:
                continue
            pmid = med.findtext("PMID")
            article = med.find("Article")
            if not pmid or article is None:
                continue
            title_el = article.find("ArticleTitle")
            # itertext: titles can embed <i>/<sub> tags
            title = (
                "".join(title_el.itertext()).strip() if title_el is not None else None
            )
            abstract = " ".join(
                "".join(a.itertext()).strip()
                for a in article.findall(".//Abstract/AbstractText")
            ).strip() or None
            authors = [
                " ".join(
                    p for p in (a.findtext("LastName"), a.findtext("Initials")) if p
                )
                for a in article.findall(".//AuthorList/Author")
            ]
            out[pmid] = {
                "title": title,
                "abstract": abstract,
                "journal": article.findtext(".//Journal/Title"),
                "authors": [a for a in authors if a],
                "year": article.findtext(".//JournalIssue/PubDate/Year")
                or article.findtext(".//JournalIssue/PubDate/MedlineDate"),
            }
        return out

    @staticmethod
    def _parse_taxon_xml(text: str) -> dict[str, Any] | None:
        import xml.etree.ElementTree as ET

        root = ET.fromstring(text)
        t = root.find(".//Taxon")
        if t is None:
            return None
        lineage = [
            {
                "tax_id": int(e.findtext("TaxId") or 0),
                "name": e.findtext("ScientificName"),
                "rank": (e.findtext("Rank") or "").lower(),
            }
            for e in t.findall(".//LineageEx/Taxon")
        ]
        rank = (t.findtext("Rank") or "").lower()
        tax_id = int(t.findtext("TaxId") or 0)
        name = t.findtext("ScientificName")
        species = next((e for e in lineage if e["rank"] == "species"), None)
        return {
            "tax_id": tax_id,
            "name": name,
            "rank": rank,
            "species_tax_id": (
                species["tax_id"] if species else (tax_id if rank == "species" else None)
            ),
            "species_name": (
                species["name"] if species else (name if rank == "species" else None)
            ),
            "lineage": lineage,
            "raw": {},
        }

    @staticmethod
    def _normalize_assembly_report(r: dict[str, Any]) -> dict[str, Any]:
        info = r.get("assembly_info") or {}
        org = r.get("organism") or {}
        return {
            "accession": r.get("accession"),
            "name": (info.get("assembly_name")) or r.get("assembly_name"),
            "organism": org.get("organism_name"),
            "tax_id": org.get("tax_id"),
            "level": info.get("assembly_level") or r.get("assembly_level"),
            "refseq": bool(info.get("refseq") or r.get("refseq_category")),
            "submission_date": info.get("submission_date"),
            "raw": r,
        }

    # -- transport ---------------------------------------------------------

    def _get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        parse: str = "json",
    ) -> Any:
        params = dict(params or {})
        # Cache key is built BEFORE the api key goes in: responses don't
        # depend on which valid key was used, and writing keys into
        # plaintext cache keys would leak them on shared filesystems.
        cache_key = url + "?" + "&".join(f"{k}={v}" for k, v in sorted(params.items()))
        if self._cache is not None and cache_key in self._cache:
            return self._cache[cache_key]
        if self.api_key:
            params["api_key"] = self.api_key

        # Transient failures retry 3x, then propagate: a dropped connection
        # or 429/5xx must NOT degrade to "no records" — that would fabricate
        # a "refused" outcome or a graph silently missing enrichment. Only
        # genuine non-200 *answers* (404 etc.) degrade to empty.
        #
        # Pacing is per *attempt*, not per call: a 429-retry that skipped
        # the throttle races other threads' paced requests, keeping the
        # combined rate over NCBI's sliding window and cascading 429s.
        for attempt in range(3):
            with self._throttle_lock:
                wait = self._min_interval - (time.monotonic() - self._last_request)
                if wait > 0:
                    time.sleep(wait)
                self._last_request = time.monotonic()
            try:
                resp = self._http.get(url, params=params, timeout=self.timeout)
                if resp.status_code == 429 or resp.status_code >= 500:
                    resp.raise_for_status()  # transient — retry below
                if resp.status_code in (401, 403):
                    # Auth rejected (revoked/expired key) must never
                    # degrade to empty: every lookup would look like a
                    # miss and the job would go green on an empty graph.
                    raise UpstreamError(
                        f"NCBI auth rejected ({resp.status_code}) for {url}: "
                        f"{resp.text[:200]}"
                    )
                if resp.status_code != 200:
                    log.warning(
                        "NCBI %s -> %s: %s",
                        url, resp.status_code, resp.text[:200],
                    )
                    return {} if parse == "json" else ""
                try:
                    data = resp.text if parse == "text" else resp.json()
                except ValueError:
                    # A malformed body is malformed on every retry —
                    # retrying burns the rate budget for a guaranteed
                    # failure. Raise immediately.
                    raise UpstreamError(
                        f"NCBI {url}: malformed JSON body"
                    ) from None
                if self._cache is not None:
                    self._cache[cache_key] = data
                return data
            except httpx.HTTPError as e:
                if attempt == 2:
                    # Must be UpstreamError, not the raw httpx error:
                    # resolver stage isolation and the CLI catch key on
                    # it — a raw exception would kill the whole resolve
                    # with a bare traceback instead of a fetch_failed
                    # stage marker or a clean exit 2.
                    raise UpstreamError(
                        f"NCBI {url} failed after 3 attempts: {e}"
                    ) from e
                wait = 0.5 * (attempt + 1)
                log.warning(
                    "NCBI %s attempt %d failed (%s); retrying in %.1fs",
                    url, attempt + 1, e, wait,
                )
                time.sleep(wait)


def _parse_gds_soft(text: str, symbol: str) -> list[dict[str, Any]]:
    """Pull one gene's per-sample values out of a GDS SOFT file.

    Structure: ``^SUBSET`` blocks map GSM ids to condition descriptions;
    ``!dataset_table_begin`` starts the ID_REF x GSM value matrix. A gene
    can span multiple probe rows — values are averaged per sample.
    """
    gsm_label: dict[str, str] = {}
    cur_desc = None
    in_table = False
    header: list[str] = []
    gcol = 1
    gsm_idx: list[int] = []
    gene_rows: list[list[str]] = []
    sym = symbol.lower()
    for line in text.splitlines():
        if line.startswith("!subset_description"):
            cur_desc = line.split("=", 1)[1].strip()
        elif line.startswith("!subset_sample_id") and cur_desc:
            for gsm in line.split("=", 1)[1].split(","):
                gsm_label.setdefault(gsm.strip(), cur_desc)
        elif line.startswith("!dataset_table_begin"):
            in_table = True
        elif line.startswith("!dataset_table_end"):
            break
        elif in_table:
            cols = line.split("\t")
            if not header:
                header = cols
                try:
                    gcol = header.index("IDENTIFIER")
                except ValueError:
                    gcol = 1  # conventional position after ID_REF
                gsm_idx = [
                    i for i, h in enumerate(header) if h.startswith("GSM")
                ]
                continue
            if gcol < len(cols) and cols[gcol].strip().lower() == sym:
                gene_rows.append(cols)
    if not gene_rows or not gsm_idx:
        return []
    out = []
    for i in gsm_idx:
        vals = []
        for r in gene_rows:
            try:
                vals.append(float(r[i]))
            except (IndexError, ValueError):
                continue
        if vals:
            out.append(
                {
                    "sample": gsm_label.get(header[i], header[i]),
                    "value": round(sum(vals) / len(vals), 3),
                }
            )
    n = len(out)
    if n > 1:
        for rank, i in enumerate(
            sorted(range(n), key=lambda j: out[j]["value"])
        ):
            out[i]["percentile"] = round(100 * rank / (n - 1), 1)
    return out
