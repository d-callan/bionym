"""Anchored slicer regression tests (specs/improve-ask.md §8).

The ERG11 pack (evals/orbit_packs/3641571/graph.json — 2,664 nodes,
2,994 edges) is the pack that exposed the old slicer's starvation:
`identity + datasets + claims` dropped every measured_in/has_condition/
reports edge under the 300-edge cap. These tests pin the anchored,
atomic-node semantics that replaced it — all offline, slicing is a
read-time transform of graph.json.
"""
import json
import random
from pathlib import Path

import pytest

from bionym.graph import KnowledgeGraph
from bionym.questions import ask as ask_q

from fakes import mini_graph

ERG11 = Path(__file__).parent.parent / "evals" / "orbit_packs" / "3641571" / "graph.json"


@pytest.fixture(scope="module")
def erg11() -> KnowledgeGraph:
    return KnowledgeGraph.model_validate(json.loads(ERG11.read_text()))


def test_anchor_is_query_identity_closure(erg11):
    anchor = ask_q.compute_anchor(erg11)
    # query node is the anchor seed
    assert erg11.metadata["input"] in anchor
    # the anchor is a fraction of the graph — the ortholog cloud stays out
    assert len(anchor) < len(erg11.nodes) / 10
    # anchor-internal same_as/alias edges only connect anchor nodes
    for e in erg11.edges:
        if e.subject in anchor and e.predicate in ask_q.ANCHOR_PREDS:
            assert e.object in anchor


def test_erg11_regression_all_datasets_survive(erg11):
    """The failing case: identity + datasets + claims must keep every
    measured_in edge and the full has_* set of included datasets."""
    p = ask_q.slice_graph(erg11, ["identity", "datasets", "claims"])
    anchor = set(p["anchor_nodes"])

    mi = [e for e in p["edges"] if e[1] == "measured_in"]
    assert len(mi) == 23

    included_ds = {e[2] for e in mi}
    expected_hf = {
        (e.subject, e.predicate, e.object)
        for e in erg11.edges
        if e.predicate in ("has_factor", "has_condition") and e.subject in included_ds
    }
    kept_hf = {(e[0], e[1], e[2]) for e in p["edges"]}
    assert expected_hf <= kept_hf

    # zero same_as edges between non-anchor nodes
    assert not [
        e for e in p["edges"] if e[1] == "same_as" and e[0] not in anchor
    ]


def test_node_dict_is_endpoints_plus_anchor(erg11):
    p = ask_q.slice_graph(erg11, ["identity", "datasets", "claims"])
    endpoints = set(p["anchor_nodes"])
    for e in p["edges"]:
        endpoints.update((e[0], e[2]))
    assert set(p["nodes"]) <= endpoints


def test_insertion_order_invariance(erg11):
    """Shuffling graph.edges must produce a byte-identical projection."""
    p1 = ask_q.slice_graph(erg11, ["identity", "datasets", "claims"])
    raw = json.loads(ERG11.read_text())
    random.Random(7).shuffle(raw["edges"])
    shuffled = KnowledgeGraph.model_validate(raw)
    p2 = ask_q.slice_graph(shuffled, ["identity", "datasets", "claims"])
    assert json.dumps(p1, sort_keys=True) == json.dumps(p2, sort_keys=True)


def test_dataset_units_are_atomic(erg11):
    """Every included Dataset carries its complete
    has_factor/has_condition/reports edge set."""
    p = ask_q.slice_graph(erg11, ["datasets"])
    kept = {(e[0], e[1], e[2]) for e in p["edges"]}
    included_ds = {e[2] for e in p["edges"] if e[1] == "measured_in"}
    assert included_ds  # sanity
    for e in erg11.edges:
        if (
            e.predicate in ("has_factor", "has_condition", "reports")
            and e.subject in included_ds
        ):
            assert (e.subject, e.predicate, e.object) in kept


def test_other_slice_is_anchor_only(erg11):
    """No categories -> projection is the anchor closure alone, judged
    downstream (spec §6)."""
    p = ask_q.slice_graph(erg11, [])
    anchor = set(p["anchor_nodes"])
    assert anchor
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


def test_edges_total_is_per_predicate(erg11):
    p = ask_q.slice_graph(erg11, ["datasets", "claims"])
    assert p["edges_total"]["measured_in"] == 23
    assert p["edges_total"]["reports"] == 407
