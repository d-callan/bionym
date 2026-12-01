# Spec: Enhanced Publication Mining — Locus-Tag/Alias Search + Deterministic Pre-Ordering

Status: **spec** (not implemented). Target: first feature release *after* the
eval-pinned release — see §7.

## 1. Motivation

Empirical finding (2026-11-13, Suite 6 analysis of gene `885521` = *M.
tuberculosis* `egtD`/`Rv3701c`):

- NCBI Gene's `gene→pubmed` elink yields exactly **3 PMIDs**, all
  annotation-provenance papers (genome paper, re-annotation, TubercuList).
- A bare PubMed text search on the locus tag + symbol yields **9 papers** of
  functional, biochemical, structural, and drug-target literature — **zero
  overlap** with the elink set.
- BioNym faithfully mirrored the curated linkage (3 `cited_in` edges), so the
  Q3 "where has this gene been measured / what was found" evidence-arm answer
  abstained while the control arm recovered the functional record via open
  literature search.

Conclusion: `cited_in` edges capture **annotation provenance, not literature
coverage**. The gap is mechanistically upstream (GeneRIF curation misses
locus-tag-only mentions), and the cheapest fix is a PubMed text search on the
identifiers we already resolved.

## 2. Search stage

New `NcbiClient.pubmed_search(term, retmax)` (esearch `db=pubmed`) plus a
`_search_literature(graph, match)` resolver stage. Queries are built from the
match dict (`locus_tag`, `symbol`, `aliases` incl. `old_locus_tag`) in two
tiers:

- **Tier 1 — systematic identifiers, unguarded**: locus tag and
  old/alternate locus tags as `[tiab]` terms with no organism filter. Locus
  tags are near-unique (`Rv3701c` → 2 hits); an organism clause would only
  lose hits.
- **Tier 2 — symbol/aliases, organism-guarded**: `{term}[tiab] AND
  {organism}[tiab]`, but only for terms passing a sanity filter:

  - length ≥ 4 characters
  - not an English stopword or degenerate token (`orf1`-shaped, single-word
    common nouns)
  - **drop any term returning > ~50 hits** and log it — a term that floods
    is an ambiguous term, not a productive one

Dedup is structural: `pubmed:{pmid}` node ids collide with existing
publication nodes naturally; different discovery routes merge as multiple
Evidence records on the same node/edge.

## 3. Provenance — a distinct predicate, not a flag

Search-discovered pubs get a **`mentions`** edge (gene `mentions`
`pubmed:…`), distinct from curated `cited_in`. Transparency is then
structural: the predicate itself records that the association came from text
match, not from curated linkage.

- `evidence.source = "ncbi_pubmed_search"`, `evidence.payload` records the
  query and the matched term (`{"query": "Rv3701c[tiab]", "matched_term":
  "Rv3701c"}`).
- **Confidence stays `1.0`.** The edge claim is "this publication's
  title/abstract mentions this identifier" — that is API-asserted and
  deterministic, correctly in the `1.0` band. The weaker *semantic*
  (mention vs. curated citation) is carried by the predicate, not the score.
- `questions/ask.py` literature slice gains `mentions` alongside `cited_in`
  so `bionym ask` literature questions see both.

## 4. Prioritization — fix the pre-pool ordering

JEV triage already ranks publications semantically (`_propose_claims` triage
pass), but it only sees the first `TRIAGE_PER_KIND` (400) items — and the
pre-cut sort key is best in-edge confidence, which is `1.0` for *every*
publication edge. For pub-dense genes the pool is cut at insertion order:
arbitrary.

Deterministic pre-order for `Publication` nodes before the cap:

1. **Citation signal** via the free NIH iCite API
   (`https://icite.od.nih.gov/api/pubs?pmids=…`, batched): sort by **RCR**
   (field-normalized citation ratio) descending; fall back to raw
   `citation_count` where RCR is absent.
2. **Year descending** as tiebreak.
3. **No privilege for elink-curated pubs over search hits** — the motivating
   finding showed elink links are annotation provenance while search hits
   carry the functional record.

Failure mode to respect: iCite is one extra API dependency. If the call
fails, degrade to year-desc ordering only, never to crash. All of this is
cacheable in the shared `diskcache`.

JEV triage stays the semantic gate downstream — residual homonym noise from
Tier 2 terms (a `CAT`-shaped alias) scores to zero under "does this text
discuss the gene" and costs nothing but a triage slot.

## 5. Integration points (all existing machinery)

- `_enrich_publications` batched-efetches title/abstract/year onto **every**
  `pubmed:` node — search-discovered nodes inherit enrichment for free.
- `_propose_claims` treats all `Publication` nodes uniformly — `mentions`
  nodes flow through triage → LLM proposal → JEV verification unchanged.
- New resolver param `literature_search: bool = True` for determinism and an
  off-switch (Suite 2 refusal paths and minimal `--quick` resolves may want
  it off).
- Report/manuscript wording: `mentions` = "publications whose text names a
  resolved identifier"; `cited_in` = "publications a database curators
  linked to the gene record". Both statements are citable.

## 6. Verification

- **Unit test on 885521**: assert `pubmed:21035536` and `pubmed:26229105`
  nodes exist, have `mentions` edges with `source=ncbi_pubmed_search`, and
  survive enrichment (title/abstract populated).
- **Tier-2 guard test**: a noisy alias term is dropped or organism-guarded;
  an `orf1` run does not explode the pool.
- **Orbit pack rebuild on 885521**: Q3 evidence-arm answer should move from
  abstention to grounded — the single most direct functional check.

## 7. Sequencing vs. the release

- Cut the **eval-pinned release first** (all current suite numbers + the
  running Orbit grid cite it), then land this feature on the next version.
  Packs for any future eval rebuild under the new resolver.
- The running Orbit grid's packs stay pinned to the pre-search resolver —
  that is what keeps the current comparison reproducible.

## 8. Open questions

- Retmax per tier (start ~100)? Pool contribution cap per query?
- Should `mentions` edges feed the summarize stage the same way `cited_in`
  does, or stay triage-only until we see claim quality?
- iCite rate limits on 7.7k-pub genes (BRCA1-class) — batch size + backoff.
