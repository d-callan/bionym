"""Ask-the-graph — free-form Q&A over a resolved knowledge graph.

Two-step: JEV first classifies the question into graph categories
(noul per category — multi-select, since e.g. "which assemblies have
orthologs" is assemblies + orthology). Only the matching slice goes to
the LLM and the JEV judge — whole-graph payloads blow JEV's context.

Slicing is anchored (see specs/improve-ask.md): every projection first
computes the query gene's *anchor* — the identity closure under
same_as/has_alias/is_a/in_organism — so "this gene's identity" never
includes the ortholog neighborhood. Categories then select either
individual edges (edge-mode) or whole nodes with their complete
relevant edge set (node-mode, atomic). The node dict is exactly the
endpoints of surviving edges plus the anchor — nothing else.

No category above threshold = `other` (rare): the projection is then
anchor-only, and is still judged as usual (completeness correctly
scores low).
"""

from __future__ import annotations

import re
from typing import Any

# JEV's state embeds the graph slice inline — same context limit the
# chunked asks exist for. The judge sees up to roughly this many edges
# (soft cap: node-mode categories admit whole nodes atomically, so one
# unit may overshoot); edges_total reports the full per-predicate pool.
MAX_EDGES = 300

# Predicates that define "this gene" — the anchor is the connected
# component of the identity subgraph containing the query node
# (ncbigene/veupathdb/uniprot/kegg/oma records + aliases + organism +
# idtypes: ~10-30 nodes, never the ~960-node ortholog cloud).
ANCHOR_PREDS = {"same_as", "has_alias", "is_a", "in_organism"}

# Category -> what in the graph answers it. `unit` declares the
# selection granularity (specs/improve-ask.md §3):
#   closure — all edges with both endpoints in the anchor
#   edge    — individual edges matching `predicates` under
#             `subject_scope` ("anchor" / "anchor_products" / "any");
#             `anchor_first` ranks anchor-touching edges first
#   node    — atomic node units: a candidate node enters with its
#             complete `bundle` edge set or not at all. `via` lists the
#             predicates that make a node of `node_types` a candidate
#             when anchor-adjacent; `scope: "any"` admits all nodes of
#             `node_types` as candidates instead. `guarantee_all`
#             admits the whole pool in pass 1 regardless of budget —
#             the per-category minimum (datasets>=all) contemplated in
#             specs/improve-ask.md §10: a datasets question that names
#             a subset of the gene's datasets recreates the starvation
#             bug this rewrite fixes.
CATEGORIES: dict[str, dict[str, Any]] = {
    "identity": {
        "desc": "questions about what the identifier resolved to — its "
        "canonical gene record, symbols, aliases, namespaces, organism",
        "unit": "closure",
    },
    "products": {
        "desc": "the gene's transcripts, proteins, and genomic location",
        "unit": "edge",
        "predicates": {"has_transcript", "has_protein", "located_on"},
        "subject_scope": "anchor",
    },
    "orthology": {
        "desc": "orthologs in other species, orthogroup membership, and "
        "judged presence/absence in specific genomes",
        "unit": "edge",
        "predicates": {
            "ortholog_of",
            "in_orthogroup",
            "has_member",
            "absent_in",
            "ortholog_present",
            "likely_present",
            "has_candidate_gene",
        },
        "subject_scope": "any",
        "anchor_first": True,
    },
    "assemblies": {
        "desc": "genome assemblies — which contain the gene or its "
        "orthologs, and related/superseded assemblies",
        "unit": "edge",
        "predicates": {
            "annotated_in",
            "in_assembly",
            "related_assembly",
            "superseded_by",
            "ortholog_present",
            "likely_present",
        },
        "subject_scope": "any",
        "anchor_first": True,
    },
    "function": {
        "desc": "functional annotation — GO terms, protein domains, and "
        "pathway membership",
        "unit": "edge",
        "predicates": {"has_go_term", "has_domain", "in_pathway"},
        "subject_scope": "anchor_products",
    },
    "datasets": {
        "desc": "datasets associated with the gene — expression, "
        "phenotypic, variant, or other measurements — and their "
        "experimental conditions",
        "unit": "node",
        "node_types": {"Dataset", "Condition"},
        "via": {"measured_in", "has_factor"},
        "bundle": {
            "measured_in",
            "has_factor",
            "has_condition",
            "reports",
        },
        # every anchor dataset fits or none do — arbitrary truncation
        # here is the defect this rebuild exists to fix
        "guarantee_all": True,
    },
    "literature": {
        "desc": "publications linked to the gene — curated citation "
        "links, dataset descriptions, and text mentions of a resolved "
        "identifier",
        "unit": "node",
        "node_types": {"Publication"},
        "via": {"cited_in", "described_in", "mentions"},
        "bundle": {"reports", "described_in"},
    },
    "claims": {
        "desc": "AI-proposed claims about the gene or its datasets "
        "and publications, or the generated summary (full analysis "
        "only) — anything LLM-proposed and JEV-verified",
        "unit": "node",
        "node_types": {"Claim"},
        # Claims only attach to other material (subject --reports-->
        # claim), never to the anchor — the candidate pool is every
        # Claim node, ranked. Claims on already-included nodes come
        # free via the datasets/literature bundles' reports edges.
        "scope": "any",
        "bundle": {"reports"},
    },
}


def _type_of(n) -> str:
    return n.type.value if hasattr(n.type, "value") else n.type


def compute_anchor(graph: Any) -> set[str]:
    """The query node's identity closure under ANCHOR_PREDS.

    Connected component (either edge direction) containing the query —
    aliases, cross-database records, organism-of-record, idtypes.
    Ortholog genes link via ortholog_of/has_member, never ANCHOR_PREDS,
    so they can't leak in. Empty metadata/query -> empty anchor.
    """
    seed = graph.metadata.get("query") or graph.metadata.get("input")
    anchor = {seed} if seed and seed in graph.nodes else set()
    adj: dict[str, set[str]] = {}
    for e in graph.edges:
        if e.predicate in ANCHOR_PREDS:
            adj.setdefault(e.subject, set()).add(e.object)
            adj.setdefault(e.object, set()).add(e.subject)
    frontier = list(anchor)
    while frontier:
        for nxt in adj.get(frontier.pop(), ()):
            if nxt not in anchor:
                anchor.add(nxt)
                frontier.append(nxt)
    return anchor


def _anchor_products(graph: Any, anchor: set[str]) -> set[str]:
    preds = CATEGORIES["products"]["predicates"]
    return {
        e.object
        for e in graph.edges
        if e.predicate in preds and e.subject in anchor
    }


def _edge_key(e) -> tuple:
    return (e.subject, e.predicate, e.object)


def _edges_conf(graph: Any, idxs: list[int]) -> float:
    return max((graph.edges[i].confidence for i in idxs), default=0.0)


def _int_year(v: Any) -> int:
    m = re.search(r"\d{4}", str(v or ""))
    return int(m.group()) if m else -1


def _node_rank(graph: Any, cat: str, nid: str, idxs: list[int]) -> tuple:
    """Deterministic node-unit ordering within a category (spec §3)."""
    edges = graph.edges
    n_reports = sum(1 for i in idxs if edges[i].predicate == "reports")
    if cat == "datasets":
        conf_sum = sum(edges[i].confidence for i in idxs)
        return (-n_reports, -conf_sum, nid)
    if cat == "literature":
        year = _int_year(graph.nodes[nid].attrs.get("year"))
        return (-n_reports, -year, nid)
    # claims and any other node category: confidence desc, then id
    return (-_edges_conf(graph, idxs), nid)


def _category_units(
    graph: Any, cat: str, anchor: set[str], products: set[str]
) -> list[tuple[Any, list[int]]]:
    """Ranked (key, [edge indexes]) candidate units for one category.

    Every ordering is a deterministic key — never graph insertion
    order — so rebuilt graphs and re-sliced packs are identical.
    """
    cfg = CATEGORIES[cat]
    edges = graph.edges
    if cfg["unit"] == "closure":
        units = [
            ((e.subject, e.predicate, e.object), [i])
            for i, e in enumerate(edges)
            if e.subject in anchor and e.object in anchor
        ]
        return sorted(units, key=lambda u: u[0])
    if cfg["unit"] == "edge":
        scope = cfg["subject_scope"]
        if scope == "anchor":
            subjects = anchor
        elif scope == "anchor_products":
            subjects = anchor | products
        else:
            subjects = None  # unrestricted
        cands = [
            (i, e)
            for i, e in enumerate(edges)
            if e.predicate in cfg["predicates"]
            and (subjects is None or e.subject in subjects)
        ]
        if cfg.get("anchor_first"):
            return sorted(
                [(_edge_key(e), [i]) for i, e in cands],
                key=lambda u: (
                    0 if (u[0][0] in anchor or u[0][2] in anchor) else 1,
                    -_edges_conf(graph, u[1]),
                    u[0],
                ),
            )
        return sorted(
            [(_edge_key(e), [i]) for i, e in cands],
            key=lambda u: (-_edges_conf(graph, u[1]), u[0]),
        )
    # node-mode: candidate nodes -> atomic units of their bundle edges
    candidates = set()
    if cfg.get("scope") == "any":
        candidates = {
            n.id
            for n in graph.nodes.values()
            if _type_of(n) in cfg["node_types"]
        }
    else:
        for e in edges:
            if e.predicate not in cfg["via"]:
                continue
            for nid in (e.subject, e.object):
                # the via edge must touch the anchor at one end and the
                # candidate node at the other
                other = e.object if nid == e.subject else e.subject
                if other not in anchor or nid in anchor:
                    continue
                n = graph.nodes.get(nid)
                if n is not None and _type_of(n) in cfg["node_types"]:
                    candidates.add(nid)
    units = [
        (
            nid,
            [
                i
                for i, e in enumerate(edges)
                if e.predicate in cfg["bundle"]
                and (e.subject == nid or e.object == nid)
            ],
        )
        for nid in candidates
    ]
    return sorted(units, key=lambda u: _node_rank(graph, cat, u[0], u[1]))


def _edge_totals(graph: Any, idxs: list[int]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for i in idxs:
        p = graph.edges[i].predicate
        totals[p] = totals.get(p, 0) + 1
    return dict(sorted(totals.items()))


def _projection(graph: Any, edge_idxs: list[int], anchor: set[str]) -> dict:
    """Endpoint-bounded projection: nodes = edge endpoints + anchor."""
    kept = sorted(
        edge_idxs,
        key=lambda i: (-graph.edges[i].confidence, _edge_key(graph.edges[i])),
    )
    keep_nodes = set(anchor)
    for i in kept:
        keep_nodes.update(
            (graph.edges[i].subject, graph.edges[i].object)
        )
    return {
        "nodes": {
            i: _node_dict(graph.nodes[i])
            for i in sorted(keep_nodes)
            if i in graph.nodes
        },
        "edges": [
            [
                graph.edges[i].subject,
                graph.edges[i].predicate,
                graph.edges[i].object,
                # scored=False means never judged — 0.0 is a placeholder,
                # not a verdict. Emit a string so the LLM can't read
                # "no support" into "never evaluated".
                (
                    round(graph.edges[i].confidence, 3)
                    if graph.edges[i].scored
                    else "unscored"
                ),
            ]
            for i in kept
        ],
        "edges_total": _edge_totals(graph, kept),
        "anchor_nodes": sorted(anchor),
    }


def _node_dict(n) -> dict[str, Any]:
    return {
        "type": _type_of(n),
        "label": n.label,
        **({"organism": n.attrs["organism"]} if n.attrs.get("organism") else {}),
    }


def compact_graph(graph: Any) -> dict[str, Any]:
    """Minimal {nodes, edges} projection for prompt/state embedding."""
    return _projection(
        graph, list(range(len(graph.edges))), compute_anchor(graph)
    )


def slice_graph(
    graph: Any,
    categories: list[str],
    scores: dict[str, float] | None = None,
    anchor: set[str] | None = None,
) -> dict[str, Any]:
    """Anchored, category-scoped projection of the graph.

    Two-pass budget over MAX_EDGES (soft — node units are atomic, so a
    unit may overshoot the residual budget):
      pass 1 — guarantee: every selected category gets an equal share,
               admitting its atomic units in declared priority order;
      pass 2 — fill: remaining budget goes to categories in
               classification-score order until exhausted.
    Determinism is hard: every ordering is (rank key, confidence, id) —
    insertion order never decides content.
    """
    if anchor is None:
        anchor = compute_anchor(graph)
    products = _anchor_products(graph, anchor)
    pools: dict[str, list] = {
        cat: _category_units(graph, cat, anchor, products)
        for cat in categories
        if cat in CATEGORIES
    }
    # per-predicate totals of the full candidate pool — what the judge
    # is told was withheld (replaces the old flat edges_total int)
    candidate_idxs: set[int] = set()
    for units in pools.values():
        for _, idxs in units:
            candidate_idxs.update(idxs)

    admitted: set[int] = set()

    def _new(idxs: list[int]) -> int:
        return sum(1 for i in idxs if i not in admitted)

    selected = [c for c in CATEGORIES if c in pools]
    total = 0
    if selected:
        share = MAX_EDGES // len(selected)
        for cat in selected:  # pass 1 — guarantee, declaration order
            all_units = CATEGORIES[cat].get("guarantee_all")
            cat_total = 0
            for _, idxs in pools[cat]:
                if not all_units and (cat_total >= share or total >= MAX_EDGES):
                    break
                n = _new(idxs)
                if not idxs:
                    continue
                admitted.update(idxs)
                cat_total += n
                total += n
        order = sorted(  # pass 2 — fill, classification-score order
            selected,
            key=lambda c: (
                -(scores or {}).get(c, 0.0),
                list(CATEGORIES).index(c),
            ),
        )
        for cat in order:
            for _, idxs in pools[cat]:
                if total >= MAX_EDGES:
                    break
                n = _new(idxs)
                if not idxs:
                    continue
                admitted.update(idxs)
                total += n

    proj = _projection(graph, sorted(admitted), anchor)
    proj["edges_total"] = _edge_totals(graph, sorted(candidate_idxs))
    return proj


def build_classify_state(question: str) -> dict:
    return {
        "question": question,
        "categories": {k: v["desc"] for k, v in CATEGORIES.items()},
    }


def build_classify_questions() -> dict:
    return {
        f"cat_{k}": {
            "type": "noul",
            "instructions": (
                f"Does answering `question` require information of this "
                f"kind: {v['desc']}? Score high if yes, low if unrelated."
            ),
        }
        for k, v in CATEGORIES.items()
    }


def build_answer_messages(
    graph_json: str, question: str, excerpt: bool = False
) -> tuple[str, str]:
    """(system, user) for LlmClient.complete.

    `excerpt` tells the model it's seeing a category-filtered slice, so
    it won't infer "not in graph" for material the filter removed.
    """
    scope = (
        "a filtered excerpt of the knowledge graph — it contains only the "
        "edges relevant to the question's categories, so don't assume "
        "absent material doesn't exist in the full graph"
        if excerpt
        else "the knowledge graph"
    )
    system = (
        f"You answer questions about a resolved identifier using only "
        f"{scope} in the user message — never outside knowledge. "
        "The graph maps the identifier to gene records, assemblies, "
        "orthologs, annotations, and expression datasets; every edge has a "
        "confidence score and provenance — except edges marked unscored, "
        "which reached the graph from a database but were never "
        "confidence-judged (an upstream failure); treat them as known-but-"
        "unevaluated facts, not as weak or absent evidence. If the graph "
        "doesn't contain the "
        "answer, say so. Respond as JSON: "
        '{"answer": "<plain prose>", "cited_nodes": ["<node id>", ...]}'
    )
    user = (
        "Knowledge graph (JSON):\n" f"{graph_json}\n\n" f"Question: {question}"
    )
    return system, user


def _compact_graph(projection: dict) -> dict:
    """Slim projection rendering for JEV judge states. The criteria
    score ids, labels and relations — not per-edge confidence or node-
    dict overhead — so nodes render as {id: label} and edges group
    {predicate: {subject: [objects]}}. `edges_total` carries the exact
    per-predicate counts the instructions cite. Any question embedding
    graph material should go through this rather than the raw
    projection: JEV's context cap is far tighter than the LLM's."""
    edges: dict[str, dict[str, list[str]]] = {}
    for s, p, o, *_rest in projection["edges"]:
        edges.setdefault(p, {}).setdefault(s, []).append(o)
    return {
        "nodes": {
            nid: n.get("label", "") for nid, n in projection["nodes"].items()
        },
        "edges": edges,
        "edges_total": projection.get("edges_total", {}),
        "anchor_nodes": projection.get("anchor_nodes", []),
    }


def build_states(
    question: str, answer: str, projection: dict, categories: list[str]
) -> dict[str, dict]:
    """Minimal JEV state per judge question — each criterion embeds only
    what it scores, so a state that outgrows JEV's cap fails only its
    own criterion group, not the whole judge batch. Criteria with
    identical states still share one jev.ask call (ask.py groups on
    serialized state)."""
    base = {
        "question": question,
        "answer": answer,
        "judged_categories": categories,
        "graph": _compact_graph(projection),
    }
    return {qid: base for qid in build_questions()}


def build_questions() -> dict:
    return {
        "accuracy": {
            "type": "noul",
            "instructions": (
                "How accurate is `answer` relative to `graph`? Score high "
                "only if every claim is supported by a node or edge there; "
                "score low for claims absent from or contradicting the "
                "graph, and for invented node ids."
            ),
        },
        "completeness": {
            "type": "noul",
            "instructions": (
                "How completely does `answer` cover what `graph` contains "
                "relevant to `question`? `graph` is a category-filtered "
                "slice (see `judged_categories`) — judge completeness only "
                "within the slice, not the whole resolved graph. `edges` "
                "(grouped predicate → subject → objects) is capped near "
                f"{MAX_EDGES} edges and `edges_total` gives "
                "the full per-predicate candidate counts — don't penalize "
                "material that falls below the cap."
            ),
        },
    }
