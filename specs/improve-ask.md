# Spec: Ask Slice Rebuild — Anchored Slicing + Per-Category Selection Semantics

Status: **spec** (not implemented). Target: same post-eval-release version as
`enhanced_pub_mining.md` — see §9.

## 1. Motivation

Empirical finding (2026-11-14, reproduced on the `3641571` = *C. albicans*
ERG11 Orbit pack — 2,664 nodes, 2,994 edges):

| classified categories | candidate edges | survives `MAX_EDGES=300` | dropped |
|---|---|---|---|
| `datasets` alone | 119 | all 119 | — |
| `identity + datasets` | 1,173 | 254 `same_as`, 44 `has_alias`, 2 misc | **all 23 `measured_in` + 96 `has_condition`** |
| `identity + datasets + claims` | 1,655 | 234 `same_as`, 44 `has_alias`, 20 `cited_in` | **all 407 `reports`, 151 `has_condition`, 23 `measured_in`** |

The Q3 answer model truthfully reported "the excerpt contains only
identity/alias edges" — the datasets were in the graph and in the
classification, but never in the slice. Three compounding defects in
`questions/ask.py`:

1. **Both-endpoints rule floods candidates.** Selecting `identity` keeps all
   ~986 `Gene` nodes by type, so every `same_as` edge in the ortholog cloud
   (911 on ERG11) joins the candidate pool. `same_as` edges between ortholog
   genes are *legitimately* selected by the predicate rule — the category has
   no notion of "this gene's identity vs. a neighbor's".
2. **`_projection` caps blindly.** Confidence sort + `edges[:300]`, but nearly
   all edges tie at `1.0`; stable sort reduces to **graph insertion order**,
   which favors early-resolution identity edges. Answer-carrying predicates
   (`measured_in`, `has_condition`, `reports`) are silently starved.
3. **Node dict is uncapped.** `[identity, datasets, claims]` keeps ~2,201
   node entries against 300 edges — that's what blew the JEV judge to
   `max_tokens_exceeded` and left the row unscored.

Design goal restated from the user: the slice should commit to **specific
nodes and edges**. For node-selected material, an included node should arrive
with *all* its relevant edges — a Dataset without its conditions and claims
is useless — and the right unit of selection (nodes vs. edges vs. bounded
closure) is **category-specific**, not uniform.

## 2. The anchor set — "this gene" vs. "its ortholog neighborhood"

Every slice first computes an **anchor set**: the query node's identity
closure — `metadata["input"]`/`metadata["query"]` plus every node reachable
via `same_as`, `has_alias`, `is_a` edges (one connected component of the
identity subgraph). On ERG11 that is ~10–30 nodes (ncbigene, veupathdb,
uniprot, kegg, oma records + aliases + organism + idtypes); on hub genes the
distinction is the entire flood problem — the other ~960 `Gene` nodes are
orthologs, not aliases.

The anchor is what "filter gene nodes by alias for identity questions" means
mechanically: identity edges *within* the anchor are the answer to "what did
this identifier resolve to"; `same_as` edges *between* ortholog genes are
orthology-neighborhood bookkeeping and never enter an identity slice.

**The anchor is always included in every projection, regardless of selected
categories** — it is cheap, grounds the answer ("the graph resolved X to
ERG11 in *C. albicans*"), and gives `other`/uncategorized questions a
well-formed minimal slice instead of an unscored empty one.

## 3. Per-category selection semantics

Replace the uniform rule with a per-category declaration in `CATEGORIES`:

| category | unit | selection rule | intra-category priority |
|---|---|---|---|
| `identity` | closure | all edges with both endpoints ∈ anchor | n/a (tiny by construction) |
| `products` | edge | `has_transcript`/`has_protein`/`located_on` where subject ∈ anchor | confidence, then id |
| `function` | edge | `has_go_term`/`has_domain`/`in_pathway` where subject ∈ anchor ∪ anchor's products | confidence, then id |
| `datasets` | **node** | `Dataset`/`Condition` nodes adjacent to anchor via `measured_in`/`has_factor`; each included node carries its full edge set (`measured_in`, `has_factor`, `has_condition`, `reports`) | node rank: count of `reports` edges desc, then confidence sum, then id |
| `literature` | **node** | `Publication` nodes adjacent to anchor via `cited_in`/`described_in`/`mentions`; each carries `reports`/`described_in` edges | node rank: `reports` count, then year desc if present in attrs |
| `claims` | **node** | `Claim` nodes — all claims on already-included nodes come free; if `claims` selected alone, all Claim nodes ranked | confidence desc, then id |
| `orthology` | edge | `ortholog_of`/`in_orthogroup`/`has_member`/`absent_in`/`ortholog_present`/`likely_present`/`has_candidate_gene` — unrestricted (ortholog genes enter *only* here) | anchor-touching first, then confidence |
| `assemblies` | edge | `annotated_in`/`in_assembly`/`related_assembly`/`superseded_by`/`ortholog_present`/`likely_present` — unrestricted | anchor-touching first, then confidence |

Rules that follow from the table (uniform, no special-casing):

- **Node-mode categories are atomic**: a node enters with its complete
  relevant edge set or not at all. Truncation happens at *node* granularity —
  drop the lowest-ranked whole node, never half of a node.
- **Edge-mode categories** admit individual edges, ranked as declared.
- **Non-anchor `Gene`/`Protein` nodes can only enter via predicate-selected
  edges** (`orthology`, `assemblies`). No type-based gene admission anywhere
  — that clause is the flood and is deleted.
- **Node dict = endpoints of surviving edges + anchor.** Nothing else; this
  alone fixes the JEV `max_tokens_exceeded` symptom.

## 4. Budgeting — replace the global cap

`MAX_EDGES` becomes a soft budget allocated in two passes:

- **Pass 1 — guarantee**: every selected category contributes its atomic
  units in declared priority order. Small categories (`identity`, `products`,
  `function`, `datasets` on most genes) simply fit.
- **Pass 2 — fill**: remaining budget to categories in classification-score
  order until exhausted. `edges_total` per category is reported so the judge
  knows what was withheld: `edges_total: {"measured_in": 23, "reports": 407, ...}`
  instead of one flat number (also feeds the completeness-question wording).

Atomicity makes the cap soft by design — a node unit may overshoot the
residual budget slightly; prompt budget is approximate anyway. What must be
**hard** is determinism: every ordering is `(priority-key, confidence,
node/edge id)` — **insertion order must never decide content**, so rebuilt
graphs and re-sliced packs produce identical excerpts.

## 5. Category taxonomy changes

- **Orphaned predicates found in the emission inventory**: `in_organism`
  (anchor's organism-of-record — move into `identity`/`anchor`, an identity
  fact) and `described_in` (move to `literature`). `mentions` joins
  `literature` when the pub-mining spec lands.
- **`has_condition` stays claims-adjacent** but is emitted under the
  node-mode datasets rule — conditions arrive as part of their dataset.
- **Tighten `identity`'s classifier `desc`** to "questions about what the
  identifier resolved to" — currently any question about a gene plausibly
  selects it, and under the old flood semantics that was the trigger. With
  anchored slicing identity is harmless, but cleaner classification still
  helps the budget.
- **Candidate additions (open, §10)**: a `sequences` category if OrthoMCL
  `omclseq:`/`Sequence` nodes carry emitted edges worth asking about;
  otherwise fold under `products`. No `phenotype`/`provenance` category —
  presence/absence lives in `orthology`/`assemblies`, evidence isn't in the
  projection anyway.

## 6. Classification & fallback changes

- `slice_graph(graph, categories)` → `slice_graph(graph, categories, anchor)`
  where `anchor` is computed once; exposed as `anchor_nodes` in the
  projection for debugging and the JEV state's `judged_categories` field.
- `other` path: instead of "unscored with warning", return the **anchor-only
  projection** — judged as usual; completeness correctly scores low.
- Keep `build_classify_questions` mechanics (noul per category); only `desc`
  strings change.

## 7. Integration points (existing machinery)

- `ask_graph` (`src/bionym/ask.py`): unchanged call shape — category list in,
  projection out. Add `categories`, `category_scores`, and per-category
  `edges_total` to the returned result row so future eval failures are
  diagnosable from the JSONL alone (the original Q3 row was not).
- `compact_graph`: adopt the same deterministic ordering + endpoint-bounded
  node dict for the `other`/unsliced path.
- Judge prompt: `completeness` instructions already mention the cap —
  reword to per-category totals (§4).
- Works on **already-built packs**: slicing is a read-time transform of
  `graph.json` — no re-resolve needed to validate.

## 8. Verification

- **Regression test on the ERG11 pack**: `slice_graph(graph,
  ["identity","datasets","claims"])` must contain all 23 `measured_in`, all
  `has_condition`/`has_factor` edges of included datasets, and **zero**
  `same_as` edges whose endpoints are both non-anchor. Node dict ⊆ edge
  endpoints ∪ anchor.
- **Insertion-order invariance**: shuffle `graph.edges`, assert byte-identical
  projection.
- **Node atomicity**: for every included Dataset node, its full
  `has_factor`/`has_condition`/`reports` set is present.
- **Small-graph non-regression**: on a <300-edge graph the new slicer returns
  the same content as today for every category combination.
- **Replay Q3 on the pack** end-to-end: answer should move from
  honest-abstention to a grounded dataset summary; JEV `max_tokens_exceeded`
  gone.
- Record `categories`/`category_scores` in result rows (§7) and re-run the
  failing Suite 4 cells post-release.

## 9. Sequencing vs. the release

- Same rule as `enhanced_pub_mining`: **eval-pinned release first** — current
  Suite 4 numbers and the running Orbit grid cite the current slicer. Land on
  the next version.
- Unlike pub mining, this fix **does not require rebuilt packs** — it applies
  to existing `graph.json` files, so A/B comparison of Q3 answers pre/post
  fix is possible on the same evidence packs.

## 10. Open questions

- **Question-derived entity hints**: match question tokens (symbols, locus
  tags, accessions) against `has_alias` labels to rank specific genes/datasets
  — e.g. "what was found for ERG11 under fluconazole" should boost the
  fluconazole Condition node. Worth it, or is classification-score ordering
  enough?
- Node-rank function for `datasets`/`literature`: claim-count is cheap;
  iCite RCR (pub-mining spec §4) could rank publications too — shared
  ranking or separate?
- Does `Sequence`/`omclseq:` material carry edges in practice? Own category
  or `products`?
- Budget shape: flat `MAX_EDGES` split, or per-category mins
  (`datasets`≥all, `literature`≤N) — decide after replaying the 12-target
  grid.
- Should `claims`-only questions cap claims at all, or stream all 407?
