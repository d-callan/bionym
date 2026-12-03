"""Regression tests for the production-hardening contract (PRODUCTION_REVIEW.md):

- upstream clients raise on transient failure, never degrade to "no data"
- auth failures are always loud
- NCBI api keys stay out of cache keys
- JEV batches validate at the client boundary
- LLM 429s retry
- graph schema versioning + migration-on-load
- unscored-edge contract (scored=False) and add_edge dedup/lift semantics
- claim node ids: readable, collision-safe, case-fold merging
"""

import json

import httpx
import pytest

from bionym.clients.common import UpstreamError
from bionym.clients.ncbi import NcbiClient
from bionym.clients.uniprot import UniProtClient
from bionym.clients.oma import OmaClient
from bionym.clients.kegg import KeggClient
from bionym.clients.veupathdb import VEuPathDBClient
from bionym.graph import Edge, KnowledgeGraph, Node, NodeType, SCHEMA_VERSION
from bionym.jev import JevClient, JevError
from bionym.llm import LlmClient, LlmError
from bionym.resolver import Resolver, _claim_key


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """Retry backoff is real in production but has no place in tests."""
    monkeypatch.setattr("bionym.clients.common.time.sleep", lambda s: None)
    monkeypatch.setattr("bionym.clients.ncbi.time.sleep", lambda s: None)
    monkeypatch.setattr("bionym.llm.time.sleep", lambda s: None)
    # zero out pacing so tests don't wait on the throttle
    monkeypatch.setattr(
        "bionym.clients.common.Throttle.pace", lambda self: None
    )


def _swap_http(client, handler):
    """Point a client's internal httpx.Client at a mock transport."""
    client._http = httpx.Client(transport=httpx.MockTransport(handler))
    return client


# -- transient failure must raise, never degrade ----------------------------

def test_uniprot_raises_on_persistent_500():
    def handler(request):
        return httpx.Response(500, text="server error")

    c = _swap_http(UniProtClient(), handler)
    with pytest.raises(UpstreamError):
        c.search_gene("BRCA1")


def test_oma_raises_on_persistent_500():
    def handler(request):
        return httpx.Response(500, text="server error")

    c = _swap_http(OmaClient(), handler)
    with pytest.raises(UpstreamError):
        c.protein_info("BRCA1")


def test_kegg_raises_on_persistent_500():
    def handler(request):
        return httpx.Response(500, text="server error")

    c = _swap_http(KeggClient(), handler)
    with pytest.raises(UpstreamError):
        c.pathways_for_gene("hsa:672")


def test_uniprot_404_is_genuine_no_data():
    """A definitive non-200 answer (not a failure) still means empty."""
    def handler(request):
        return httpx.Response(404, text="not found")

    c = _swap_http(UniProtClient(), handler)
    records, _ = c.search_gene("BRCA1")
    assert records == []


def test_uniprot_recovers_when_retry_succeeds():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) < 2:
            return httpx.Response(500, text="flaky")
        return httpx.Response(200, json={"results": []})

    c = _swap_http(UniProtClient(), handler)
    records, _ = c.search_gene("BRCA1")
    assert records == []
    assert len(calls) == 2


def test_malformed_json_raises():
    def handler(request):
        return httpx.Response(200, text="<html>not json</html>")

    c = _swap_http(UniProtClient(), handler)
    with pytest.raises(UpstreamError, match="malformed JSON"):
        c.search_gene("BRCA1")


# -- auth failures are loud --------------------------------------------------

def test_auth_rejected_raises_immediately():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(403, text="bad key")

    c = _swap_http(UniProtClient(), handler)
    with pytest.raises(UpstreamError, match="auth rejected"):
        c.search_gene("BRCA1")
    assert len(calls) == 1  # no retrying auth failures


def test_ncbi_auth_rejected_raises():
    def handler(request):
        return httpx.Response(403, text="invalid api key")

    c = _swap_http(NcbiClient(api_key="bad-key"), handler)
    with pytest.raises(UpstreamError):
        c.gene_by_id("672")


def test_veupathdb_no_key_skips_request():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(401, text="unauthorized")

    c = _swap_http(VEuPathDBClient(api_key=None), handler)
    c.api_key = None
    result, _ = c.lookup_gene("PF3D7_0710100")
    assert result == []
    assert calls == []  # no request at all without a key


def test_veupathdb_bad_key_raises():
    def handler(request):
        return httpx.Response(401, text="bad key")

    c = _swap_http(VEuPathDBClient(api_key="bad-key"), handler)
    with pytest.raises(UpstreamError):
        c.lookup_gene("PF3D7_0710100")


# -- cache keys never carry credentials --------------------------------------

def test_ncbi_cache_key_excludes_api_key(tmp_path):
    seen_keys = []

    def handler(request):
        return httpx.Response(200, json={"reports": []})

    c = _swap_http(NcbiClient(api_key="secret-key", cache_dir=str(tmp_path)), handler)
    c.gene_by_id("672")
    cache = c._cache
    assert cache is not None
    for key in cache.iterkeys():
        assert "secret-key" not in key
        assert "api_key" not in key
    # sanity: the response really did cache (keyed without the secret)
    assert len(list(cache.iterkeys())) == 1


# -- JEV boundary validation --------------------------------------------------

def _jev_questions():
    return {
        "rank": {"type": "choice", "criteria": {"a": "", "b": ""}},
        "conf": {"type": "noul", "criteria": ""},
    }


def test_jev_validate_accepts_wellformed():
    answers = {
        "rank": {"type": "choice", "choice": "a"},
        "conf": {"type": "noul", "noul": 0.5},
    }
    JevClient.validate(_jev_questions(), answers)  # no raise


def test_jev_validate_rejects_missing_answer():
    answers = {"rank": {"type": "choice", "choice": "a"}}
    with pytest.raises(JevError, match="missing"):
        JevClient.validate(_jev_questions(), answers)


def test_jev_validate_rejects_malformed_answer():
    answers = {
        "rank": {"type": "choice"},  # no "choice" value key
        "conf": {"type": "noul", "noul": 0.5},
    }
    with pytest.raises(JevError, match="malformed"):
        JevClient.validate(_jev_questions(), answers)


def test_jev_ask_rejects_partial_batch():
    """A live response missing answers must fail the batch as JevError,
    not crash downstream with a raw KeyError."""
    def handler(request):
        return httpx.Response(
            200,
            json={
                "answers": {"rank": {"type": "choice", "choice": "a"}},
                "usage": {},
            },
        )

    jev = JevClient(api_key="x")
    jev._http = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(JevError, match="missing"):
        jev.ask({}, _jev_questions(), stage="test")


# -- LLM 429 retries ----------------------------------------------------------

def test_llm_429_retries_then_succeeds():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) < 2:
            return httpx.Response(429, text="slow down")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    llm = LlmClient(api_key="k", model="m")
    llm._http = httpx.Client(transport=httpx.MockTransport(handler))
    llm.min_interval = 0
    assert llm.complete("s", "u") == "{}"
    assert len(calls) == 2


def test_llm_400_still_fails_fast():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(400, text="bad request")

    llm = LlmClient(api_key="k", model="m")
    llm._http = httpx.Client(transport=httpx.MockTransport(handler))
    llm.min_interval = 0
    with pytest.raises(LlmError):
        llm.complete("s", "u")
    assert len(calls) == 1


# -- schema versioning ---------------------------------------------------------

def test_schema_version_stamped_on_write(tmp_path):
    g = KnowledgeGraph(metadata={"query": "x"})
    out = tmp_path / "g.json"
    g.to_json(out)
    data = json.loads(out.read_text())
    assert data["metadata"]["schema_version"] == SCHEMA_VERSION


def test_unversioned_graph_loads_as_v1(tmp_path):
    g = KnowledgeGraph(metadata={"query": "x"})
    out = tmp_path / "g.json"
    g.to_json(out)
    data = json.loads(out.read_text())
    del data["metadata"]["schema_version"]
    out.write_text(json.dumps(data))
    loaded = KnowledgeGraph.from_json(out)
    assert loaded.metadata["schema_version"] == 1


def test_newer_schema_version_fails_loud(tmp_path):
    g = KnowledgeGraph(metadata={"query": "x"})
    out = tmp_path / "g.json"
    g.to_json(out)
    data = json.loads(out.read_text())
    data["metadata"]["schema_version"] = SCHEMA_VERSION + 1
    out.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="newer than this bionym"):
        KnowledgeGraph.from_json(out)


# -- edge dedup + unscored contract ---------------------------------------------

def _edge(conf, scored=True, ev_summary="a"):
    from bionym.evidence import Evidence

    return Edge(
        subject="s",
        predicate="p",
        object="o",
        confidence=conf,
        scored=scored,
        evidence=[
            Evidence(source="t", endpoint="e", summary=ev_summary, payload={})
        ],
    )


def test_add_edge_dedups_and_unions_evidence():
    g = KnowledgeGraph()
    g.add_edge(_edge(0.5, ev_summary="first"))
    g.add_edge(_edge(0.8, ev_summary="second"))
    assert len(g.edges) == 1
    assert g.edges[0].confidence == 0.8
    assert {e.summary for e in g.edges[0].evidence} == {"first", "second"}


def test_add_edge_dedup_survives_roundtrip(tmp_path):
    """The index rebuilds on load — dedup must work after deserialization."""
    g = KnowledgeGraph()
    g.add_edge(_edge(0.5))
    out = tmp_path / "g.json"
    g.to_json(out)
    loaded = KnowledgeGraph.from_json(out)
    loaded.add_edge(_edge(0.9))
    assert len(loaded.edges) == 1
    assert loaded.edges[0].confidence == 0.9


def test_scored_judgment_lifts_unscored_edge():
    """A scored re-judgment replaces the placeholder even when its
    confidence doesn't exceed the unscored 0.0 placeholder."""
    g = KnowledgeGraph()
    g.add_edge(_edge(0.0, scored=False))
    g.add_edge(_edge(0.0, scored=True))
    assert g.edges[0].scored is True


def test_unscored_does_not_clobber_scored():
    g = KnowledgeGraph()
    g.add_edge(_edge(0.7, scored=True))
    g.add_edge(_edge(0.0, scored=False))
    assert g.edges[0].scored is True
    assert g.edges[0].confidence == 0.7


def test_filter_by_confidence_roots_on_input_when_no_query():
    g = KnowledgeGraph(metadata={"input": "BRCA1"})
    g.add_node(Node(id="BRCA1", type=NodeType.GENE, label="BRCA1"))
    g.add_edge(_edge(0.1))
    g.filter_by_confidence(0.5)
    assert "BRCA1" in g.nodes


# -- claim node ids -------------------------------------------------------------

def test_claim_key_casefold_merges():
    assert _claim_key("Hydrolyzes ATP") == _claim_key("hydrolyzes atp")


def test_claim_key_collapses_whitespace_and_unicode():
    assert _claim_key("a\u00a0b   c") == "a b c"


def test_claim_key_short_claims_readable():
    assert _claim_key("does X") == "does x"


def test_claim_key_long_claims_truncated_with_hash():
    long_a = "x" * 70 + " alpha tail " + "y" * 40
    long_b = "x" * 70 + " beta tail " + "y" * 40
    ka, kb = _claim_key(long_a), _claim_key(long_b)
    assert ka != kb  # shared 80-char prefix must not merge distinct claims
    assert "~" in ka
    assert ka.startswith("x" * 70)  # readable prefix retained


# -- stage failure isolation -----------------------------------------------------

def test_run_stage_marks_fetch_failed():
    def boom(*args):
        raise UpstreamError("service down")

    g = KnowledgeGraph(metadata={})
    Resolver._run_stage("s3_orthologs", g, boom, g)
    assert "s3_orthologs:fetch_failed" in g.metadata["stages"]
    assert g.metadata["warnings"]


def test_run_stage_marks_success():
    g = KnowledgeGraph(metadata={})
    Resolver._run_stage("s3_orthologs", g, lambda *a: None, g)
    assert "s3_orthologs" in g.metadata["stages"]
    assert "warnings" not in g.metadata


def test_run_stage_propagates_non_upstream_errors():
    def boom(*args):
        raise JevError("judge down")

    g = KnowledgeGraph(metadata={})
    with pytest.raises(JevError):
        Resolver._run_stage("s3_orthologs", g, boom, g)


# -- round 2: cache TTL, NCBI contract, disclosure ----------------------------

def _wait(seconds):
    # time.sleep is patched to a no-op in this module (autouse fixture),
    # so wait by spinning on the clock itself.
    import time as _time

    end = _time.time() + seconds
    while _time.time() < end:
        pass


def test_cache_entries_actually_expire(tmp_path):
    """diskcache ignores a constructor expire kwarg — the wrapper must
    inject it per-write. Regression for the silently-never-expiring
    cache."""
    import diskcache

    from bionym.clients.common import ExpiringCache

    cache = ExpiringCache(diskcache.Cache(str(tmp_path / "c")), expire=0.2)
    cache["k"] = {"data": 1}
    assert "k" in cache
    _wait(0.4)
    assert "k" not in cache


def test_cache_write_path_default_expire(tmp_path):
    """item assignment goes through the TTL path (clients write with
    cache[key] = value, not .set())."""
    import diskcache

    from bionym.clients.common import ExpiringCache

    cache = ExpiringCache(diskcache.Cache(str(tmp_path / "c")), expire=0.2)
    cache["k"] = 1
    cache.set("k2", 2)
    _wait(0.4)
    assert "k" not in cache
    assert "k2" not in cache


def test_ncbi_exhausted_retries_raise_upstream_error():
    def handler(request):
        return httpx.Response(500, text="down")

    c = _swap_http(NcbiClient(), handler)
    with pytest.raises(UpstreamError, match="after 3 attempts"):
        c.gene_by_id("672")


def test_ncbi_malformed_json_raises_without_retry():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, text="<html>oops</html>")

    c = _swap_http(NcbiClient(), handler)
    with pytest.raises(UpstreamError, match="malformed JSON"):
        c.gene_by_id("672")
    # parse errors are permanent — retrying burns the rate budget
    assert len(calls) == 1


def test_filter_warns_on_dropped_unscored():
    g = KnowledgeGraph(metadata={"input": "x"})
    e1 = _edge(0.0, scored=False)
    e2 = _edge(0.0, scored=False)
    e2.object = "o2"  # distinct triple — same triple would dedup-merge
    g.add_edge(e1)
    g.add_edge(e2)
    g.filter_by_confidence(0.5)
    warnings = g.metadata.get("warnings") or []
    assert any("2 unscored" in w for w in warnings)


def test_filter_no_warning_when_nothing_unscored():
    g = KnowledgeGraph(metadata={"input": "x"})
    g.add_edge(_edge(0.1, scored=True))
    g.filter_by_confidence(0.5)
    assert "warnings" not in g.metadata


def test_report_renders_warnings_banner():
    from bionym.report import render_html

    g = KnowledgeGraph(
        metadata={"input": "BRCA1", "warnings": ["s3_orthologs: upstream fetch failed"]}
    )
    html_out = render_html(g)
    assert "Incomplete results" in html_out
    assert "s3_orthologs: upstream fetch failed" in html_out


def test_report_no_banner_without_warnings():
    from bionym.report import render_html

    g = KnowledgeGraph(metadata={"input": "BRCA1"})
    assert "Incomplete results" not in render_html(g)


def test_ncbi_fetch_failure_marks_stage_not_crash():
    """End-to-end contract: NCBI down during an enrichment stage must
    yield a fetch_failed graph, not a dead resolve."""
    from bionym.resolver import Resolver

    def boom(*args):
        raise UpstreamError("ncbi down")

    g = KnowledgeGraph(metadata={"input": "x"})
    Resolver._run_stage("s2_assemblies", g, boom, None, g)
    assert "s2_assemblies:fetch_failed" in g.metadata["stages"]
    assert any("s2_assemblies" in w for w in g.metadata["warnings"])


# -- round 3: scored contract reaches consumers --------------------------------

def test_serialize_graph_marks_unscored():
    from bionym import proposals

    g = KnowledgeGraph(metadata={"input": "x"})
    g.add_node(Node(id="s", type=NodeType.GENE, label="geneA"))
    g.add_node(Node(id="o", type=NodeType.DATASET, label="ds1"))
    g.add_node(Node(id="o2", type=NodeType.DATASET, label="ds2"))
    e1 = Edge(subject="s", predicate="measured_in", object="o",
              confidence=0.0, scored=False, evidence=[])
    e2 = Edge(subject="s", predicate="measured_in", object="o2",
              confidence=0.0, scored=True, evidence=[])
    g.add_edge(e1)
    g.add_edge(e2)
    text = proposals.serialize_graph(g)
    assert "(unscored)" in text
    assert "(0.00)" in text  # judged-zero still renders as a number


def test_ask_projection_marks_unscored():
    from bionym.questions.ask import compact_graph

    g = KnowledgeGraph(metadata={"input": "x"})
    g.add_node(Node(id="s", type=NodeType.GENE, label="geneA"))
    g.add_node(Node(id="o", type=NodeType.DATASET, label="ds1"))
    g.add_edge(Edge(subject="s", predicate="measured_in", object="o",
                    confidence=0.0, scored=False, evidence=[]))
    proj = compact_graph(g)
    assert proj["edges"][0][3] == "unscored"


def test_add_edge_unscored_never_downgrades_scored():
    """A hypothetical nonzero-confidence unscored duplicate must not
    erase a scored verdict on merge (invariant guard)."""
    g = KnowledgeGraph(metadata={"input": "x"})
    g.add_edge(_edge(0.5, scored=True))
    incoming = _edge(0.8, scored=False)
    g.add_edge(incoming)
    e = g.edges[0]
    assert e.scored is True
    assert e.confidence == 0.8  # confidence still merges upward


def test_report_conf_column_marks_unscored():
    js = open("src/bionym/_static/report.js").read()
    assert '"unscored"' in js
    bundle = open("src/bionym/_static/components.iife.js").read()
    assert "unscored" in bundle
