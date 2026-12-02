"""Anchored slicer regression tests (specs/improve-ask.md §8).

The original regressions ran against a real ERG11 pack (2,664 nodes,
2,994 edges — the graph that exposed the old slicer's starvation:
`identity + datasets + claims` dropped every measured_in/has_condition/
reports edge under the 300-edge cap). These tests now build the same
*structure* synthetically instead: a small anchor closure, a large
ortholog cloud inserted first, 23 dataset units whose bundle edges
plus the claims pool far exceed MAX_EDGES. Counts are pinned via the
builder constants, no committed fixture file — a pack snapshot would
silently drift from bionym's current output schema, whereas the
starvation mechanism is structural, not data-specific.
"""
import copy
import json
import random

from bionym.graph import Edge, KnowledgeGraph, Node, NodeType
from bionym.questions import ask as ask_q

from fakes import mini_graph

# builder constants — expectations below reference these, never magic
# numbers, so the structural pinning survives retuning
N_ORTHOLOGS = 40
N_DATASETS = 23
REPORTS_PER_DS = 8
N_PUBS = 10
REPORTS_PER_PUB = 20
ANCHOR_SIZE = 6

QUERY = "q"
GENE = "ncbigene:1"


def erg11_like() -> KnowledgeGraph:
    """Synthetic reproduction of the ERG11 starvation structure.

    Insertion order is adversarial on purpose — the ortholog cloud
    comes first and the anchor closure last, the arrangement under
    which the old insertion-driven slicer starved datasets entirely.
    """
    g = KnowledgeGraph(metadata={"input": QUERY})

    def node(nid, ntype):
        g.add_node(Node(id=nid, type=ntype, label=nid, id_namespace="test"))

    def edge(s, p, o, conf):
        g.add_edge(Edge(subject=s, predicate=p, object=o, confidence=conf))

    def conf(i):
        # deterministic spread so confidence ordering is exercised
        return round(0.95 - (i % 5) * 0.05, 3)

    # ortholog cloud: ortholog_of / same_as / has_go_term edges that
    # must never enter an identity/datasets/claims slice — the crowd
    for i in range(N_ORTHOLOGS):
        edge(f"ortho:{i}", "ortholog_of", GENE, conf(i))
        edge(f"ortho:{i}", "same_as", f"up:{i}", conf(i))
        edge(f"ortho:{i}", "has_go_term", f"go:{i}", conf(i))
        node(f"ortho:{i}", NodeType.GENE)
        node(f"up:{i}", NodeType.GENE)
        node(f"go:{i}", NodeType.CONDITION)  # type irrelevant here

    # datasets: measured_in via-edge + has_factor/has_condition/reports
    # bundle per dataset
    for i in range(N_DATASETS):
        ds = f"ds:{i}"
        node(ds, NodeType.DATASET)
        node(f"factor:{i}", NodeType.CONDITION)
        node(f"cond:{i}", NodeType.CONDITION)
        edge(GENE, "measured_in", ds, conf(i))
        edge(ds, "has_factor", f"factor:{i}", conf(i + 1))
        edge(ds, "has_condition", f"cond:{i}", conf(i + 2))
        for j in range(REPORTS_PER_DS):
            cl = f"claim:d{i}_{j}"
            node(cl, NodeType.CLAIM)
            edge(ds, "reports", cl, conf(i + j))

    # publications carrying their own claims — extra pressure on the
    # claims pool beyond what datasets already admit
    for i in range(N_PUBS):
        pub = f"pubmed:{i}"
        node(pub, NodeType.PUBLICATION)
        for j in range(REPORTS_PER_PUB):
            cl = f"claim:p{i}_{j}"
            node(cl, NodeType.CLAIM)
            edge(pub, "reports", cl, conf(i + j))

    # anchor closure LAST in insertion order (worst case for the old
    # slicer): query -> ncbi gene -> aliases / idtype / organism
    for nid in (QUERY, GENE, "alias:erg11", "alias:Erg11p",
                "idtype:ncbi_gene", "taxid:5476"):
        node(nid, NodeType.GENE)
    edge(QUERY, "same_as", GENE, 1.0)
    edge(GENE, "has_alias", "alias:erg11", 1.0)
    edge(GENE, "has_alias", "alias:Erg11p", 1.0)
    edge(GENE, "is_a", "idtype:ncbi_gene", 1.0)
    edge(GENE, "in_organism", "taxid:5476", 1.0)

    return g


def test_anchor_is_query_identity_closure():
    g = erg11_like()
    anchor = ask_q.compute_anchor(g)
    # query node is the anchor seed
    assert QUERY in anchor
    assert len(anchor) == ANCHOR_SIZE
    # the anchor is a fraction of the graph — the ortholog cloud stays out
    assert len(anchor) < len(g.nodes) / 10
    # anchor-internal same_as/alias edges only connect anchor nodes
    for e in g.edges:
        if e.subject in anchor and e.predicate in ask_q.ANCHOR_PREDS:
            assert e.object in anchor


def test_regression_all_datasets_survive():
    """The failing case: identity + datasets + claims must keep every
    measured_in edge and the full has_* set of included datasets."""
    g = erg11_like()
    p = ask_q.slice_graph(g, ["identity", "datasets", "claims"])
    anchor = set(p["anchor_nodes"])

    mi = [e for e in p["edges"] if e[1] == "measured_in"]
    assert len(mi) == N_DATASETS

    included_ds = {e[2] for e in mi}
    expected_hf = {
        (e.subject, e.predicate, e.object)
        for e in g.edges
        if e.predicate in ("has_factor", "has_condition") and e.subject in included_ds
    }
    kept_hf = {(e[0], e[1], e[2]) for e in p["edges"]}
    assert expected_hf <= kept_hf

    # zero same_as edges between non-anchor nodes
    assert not [
        e for e in p["edges"] if e[1] == "same_as" and e[0] not in anchor
    ]


def test_node_dict_is_endpoints_plus_anchor():
    g = erg11_like()
    p = ask_q.slice_graph(g, ["identity", "datasets", "claims"])
    endpoints = set(p["anchor_nodes"])
    for e in p["edges"]:
        endpoints.update((e[0], e[2]))
    assert set(p["nodes"]) <= endpoints


def test_insertion_order_invariance():
    """Shuffling graph.edges must produce a byte-identical projection."""
    g = erg11_like()
    p1 = ask_q.slice_graph(g, ["identity", "datasets", "claims"])
    shuffled = copy.deepcopy(g)
    random.Random(7).shuffle(shuffled.edges)
    p2 = ask_q.slice_graph(shuffled, ["identity", "datasets", "claims"])
    assert json.dumps(p1, sort_keys=True) == json.dumps(p2, sort_keys=True)


def test_dataset_units_are_atomic():
    """Every included Dataset carries its complete
    has_factor/has_condition/reports edge set."""
    g = erg11_like()
    p = ask_q.slice_graph(g, ["datasets"])
    kept = {(e[0], e[1], e[2]) for e in p["edges"]}
    included_ds = {e[2] for e in p["edges"] if e[1] == "measured_in"}
    assert len(included_ds) == N_DATASETS
    for e in g.edges:
        if (
            e.predicate in ("has_factor", "has_condition", "reports")
            and e.subject in included_ds
        ):
            assert (e.subject, e.predicate, e.object) in kept


def test_other_slice_is_anchor_only():
    """No categories -> projection is the anchor closure alone, judged
    downstream (spec §6)."""
    g = erg11_like()
    p = ask_q.slice_graph(g, [])
    anchor = set(p["anchor_nodes"])
    assert len(anchor) == ANCHOR_SIZE
    for e in p["edges"]:
        assert e[0] in anchor and e[2] in anchor


def test_mini_graph_datasets_slice():
    """Small-graph non-regression: the fixture's one dataset + its
    measured_in edge both survive."""
    g = mini_graph()
    p = ask_q.slice_graph(g, ["datasets"])
    assert ["veupathdb:PF3D7_0710100", "measured_in", "ds:EXP001", 0.9] in [
        [e[0], e[1], e[2], e[3]] for e in p["edges"]
    ] or ["ds:EXP001", "measured_in", "veupathdb:PF3D7_0710100", 0.9] in [
        [e[0], e[1], e[2], e[3]] for e in p["edges"]
    ]
    assert "ds:EXP001" in p["nodes"]


def test_edges_total_is_per_predicate():
    g = erg11_like()
    p = ask_q.slice_graph(g, ["datasets", "claims"])
    assert p["edges_total"]["measured_in"] == N_DATASETS
    # pool reports = every reports edge in the graph: dataset claims
    # (shared between the datasets bundle and the claims pool) plus
    # publication claims
    assert p["edges_total"]["reports"] == (
        N_DATASETS * REPORTS_PER_DS + N_PUBS * REPORTS_PER_PUB
    )
