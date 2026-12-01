"""Literature-search stage tests (specs/enhanced_pub_mining.md §2/§6).

Off-line: a canned PubMed fake answers esearch by query string, and
`_search_literature` is exercised directly on a Resolver — no full
resolve needed. Covers the two query tiers, the sanity/flood guards,
and the mentions-edge provenance contract.
"""
import pytest

from bionym.evidence import Evidence
from bionym.graph import Edge, KnowledgeGraph, Node, NodeType
from bionym.jev import JevClient
from bionym.llm import LlmClient
from bionym.resolver import Resolver

_EV = [Evidence(source="fake", endpoint="fake://x", summary="fake", payload={})]


class SearchNcbi:
    """Answers pubmed_search from a canned {substring: (pmids, count)}
    table; records every query it was asked."""

    def __init__(self, table):
        self._table = table
        self.queries: list[str] = []

    def pubmed_search(self, term, retmax=100):
        self.queries.append(term)
        for key, (pmids, count) in self._table.items():
            if key in term:
                return {"pmids": pmids, "count": count}, _EV
        return {"pmids": [], "count": 0}, _EV


class _NoIcite:
    def pub_metrics(self, pmids):
        return {}


def _resolver(ncbi):
    return Resolver(
        jev=JevClient(mock=True),
        ncbi=ncbi,
        icite=_NoIcite(),
        llm=LlmClient(mock=True),
    )


def _graph() -> KnowledgeGraph:
    g = KnowledgeGraph(metadata={"input": "885521", "query": "885521"})
    g.add_node(
        Node(id="ncbigene:885521", type=NodeType.GENE, label="egtD",
             id_namespace="ncbi_gene")
    )
    g.add_edge(
        Edge(subject="885521", predicate="same_as",
             object="ncbigene:885521", confidence=1.0, evidence=_EV)
    )
    return g


def _match(**over) -> dict:
    m = {
        "anchor": "ncbigene:885521",
        "symbol": "egtD",
        "locus_tag": "Rv3701c",
        "organism": "Mycobacterium tuberculosis",
        "aliases": [],
    }
    m.update(over)
    return m


def test_tier1_locus_tag_unguarded():
    ncbi = SearchNcbi({"Rv3701c": (["21035536", "26229105"], 2)})
    g = _graph()
    _resolver(ncbi)._search_literature(g, _match())
    assert "Rv3701c[tiab]" in ncbi.queries
    assert {"pubmed:21035536", "pubmed:26229105"} <= set(g.nodes)
    mentions = [e for e in g.edges if e.predicate == "mentions"]
    assert len(mentions) == 2
    assert all(e.confidence == 1.0 for e in mentions)
    assert all(e.subject == "ncbigene:885521" for e in mentions)
    ev = mentions[0].evidence[0]
    assert ev.source == "ncbi_pubmed_search"
    assert ev.payload["matched_term"] == "Rv3701c"
    assert ev.payload["query"] == "Rv3701c[tiab]"


def test_tier2_symbol_is_organism_guarded():
    ncbi = SearchNcbi({"egtD": (["99999999"], 1)})
    g = _graph()
    _resolver(ncbi)._search_literature(g, _match())
    assert "egtD[tiab] AND Mycobacterium tuberculosis[tiab]" in ncbi.queries


def test_tier2_dropped_without_organism():
    ncbi = SearchNcbi({"egtD": (["99999999"], 1)})
    g = _graph()
    _resolver(ncbi)._search_literature(g, _match(organism=None))
    assert not any("egtD" in q for q in ncbi.queries)


def test_orf_shaped_alias_never_searched():
    ncbi = SearchNcbi({"orf1": (["1"] * 60, 60)})
    g = _graph()
    _resolver(ncbi)._search_literature(g, _match(aliases=["orf1"]))
    assert not any("orf1" in q for q in ncbi.queries)


def test_flood_guard_drops_noisy_term():
    ncbi = SearchNcbi({"egtD": (["1"] * 51, 51)})
    g = _graph()
    _resolver(ncbi)._search_literature(g, _match())
    assert not any(e.predicate == "mentions" for e in g.edges)


def test_short_and_stopword_terms_skipped():
    ncbi = SearchNcbi({})
    g = _graph()
    _resolver(ncbi)._search_literature(g, _match(aliases=["ab", "the"]))
    # only the legit tier-1 tag + tier-2 symbol queries fire — 'ab'
    # (<4 chars) and 'the' (stopword) produce nothing
    assert ncbi.queries == [
        "Rv3701c[tiab]",
        "egtD[tiab] AND Mycobacterium tuberculosis[tiab]",
    ]


def test_search_discovered_pubs_merge_with_existing_nodes():
    """Dedup is structural: a pmid already present as a publication node
    gains a mentions edge next to its curated cited_in."""
    ncbi = SearchNcbi({"Rv3701c": (["12345"], 1)})
    g = _graph()
    g.add_node(
        Node(id="pubmed:12345", type=NodeType.PUBLICATION, label="x",
             id_namespace="pubmed")
    )
    g.add_edge(
        Edge(subject="ncbigene:885521", predicate="cited_in",
             object="pubmed:12345", confidence=1.0, evidence=_EV)
    )
    _resolver(ncbi)._search_literature(g, _match())
    preds = {e.predicate for e in g.edges if e.object == "pubmed:12345"}
    assert preds == {"cited_in", "mentions"}


def test_resolve_literature_search_flag():
    """End-to-end: mentions appear by default, skipped under
    literature_search=False."""
    from test_resolver import (
        FakeGxa,
        FakeKegg,
        FakeNcbi,
        FakeOma,
        FakeUniProt,
        FakeVeuPathDB,
    )

    class LitNcbi(FakeNcbi):
        def pubmed_search(self, term, retmax=100):
            return {"pmids": ["424242"], "count": 1}, _EV

    def _r():
        return Resolver(
            jev=JevClient(mock=True),
            ncbi=LitNcbi(),
            icite=_NoIcite(),
            veupathdb=FakeVeuPathDB(),
            oma=FakeOma(),
            uniprot=FakeUniProt(),
            gxa=FakeGxa(),
            kegg=FakeKegg(),
            llm=LlmClient(mock=True),
        )

    g = _r().resolve("672", depth=1)
    assert any(e.predicate == "mentions" for e in g.edges)
    assert "literature_search" in g.metadata["stages"]

    g = _r().resolve("672", depth=1, literature_search=False)
    assert not any(e.predicate == "mentions" for e in g.edges)
    assert "literature_search" not in g.metadata["stages"]
