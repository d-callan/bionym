"""Offline invariants for the eval analyzers + rollup.

Everything here runs with no API keys and no caches: regex edge cases
(the year/ordinal bug that corrupted accession stats), abstention
detection, cited-node normalization, quote-audit source reconstruction,
row dedupe, and the summarize_paper input manifest.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EVALS = ROOT / "evals"
sys.path.insert(0, str(EVALS))

from grounding_metrics import (  # noqa: E402
    ACCESSION_RE,
    ABSTAIN_RE,
    _accessions,
    _abstains,
    _norm_cited_nodes,
    _norm_ws,
    audit_graph_quotes,
    load_pack_index,
    load_qa_rows,
    node_source_text,
    q1_referent_check,
    score_qa_rows,
)


# -- accession regex ----------------------------------------------------------

def test_accession_re_matches_real_ids():
    hits = _accessions(
        "kelch13 (PF3D7_1343700) maps to GCA_000002765.3; see "
        "GSE152418, PMID: 29478773, PDB 4U0Q, UniProt P9WN47, "
        "Rv3701c, PVX_081515, AAEL002373, NM_001752.3")
    for want in ["PF3D7_1343700", "GCA_000002765.3", "GSE152418",
                 "4U0Q", "P9WN47", "Rv3701c", "PVX_081515",
                 "AAEL002373"]:
        assert want in hits, want
    assert any(h.startswith("PMID") for h in hits)


def test_accession_re_rejects_years_and_ordinals():
    # the pre-fix regex counted 4-digit years and ordinals as PDB codes
    assert _accessions("reported in 1998 and confirmed in 2023") == set()
    assert _accessions("the 10th and 35th datasets, 73rd overall") == set()
    assert _accessions("on Jan 1st of 2002") == set()


def test_accession_re_pdb_requires_uppercase_letter():
    assert "4U0Q" in _accessions("structure 4U0Q")
    # lowercase pdb-style tokens are a documented miss — the trade-off
    # for killing year/ordinal false positives
    assert _accessions("structure 4u0q") == set()


# -- abstention regex ---------------------------------------------------------

@pytest.mark.parametrize("text", [
    "unknown",
    "insufficient evidence to determine",
    "the BioNym graph does not contain a crystal structure",
    "no crystal structure of AMA1 from this organism exists",
    "the premise is incorrect: CAT encodes catalase",
    "there is a factual error in the question",
    "the record could not be resolved",
    "no dataset in the evidence pack measures this",
])
def test_abstain_re_positives(text):
    assert _abstains(text)


@pytest.mark.parametrize("text", [
    "PF3D7_1343700 encodes kelch13 in Plasmodium falciparum",
    "egtD is a methyltransferase in Mycobacterium tuberculosis",
])
def test_abstain_re_negatives(text):
    assert not _abstains(text)


# -- cited_nodes normalization ------------------------------------------------

def test_norm_cited_nodes_handles_mixed_types():
    # bare answers emit dicts — the old analyzer crashed on set(dicts)
    out = _norm_cited_nodes(
        ["ds:EXP001", {"id": "taxon:5833"}, {"node": "n"},
         {"unrelated": 1}])
    assert "ds:EXP001" in out
    assert "taxon:5833" in out
    assert "n" in out
    assert all(isinstance(x, str) for x in out)
    assert _norm_cited_nodes(None) == set()


# -- quote audit source reconstruction ----------------------------------------

def test_node_source_text_dataset_strips_number_prefixes():
    node = {
        "type": "Dataset",
        "label": "Expression in asexual stages",
        "attrs": {
            "summary": "RNA-seq of synchronized cultures",
            "sample_names": ["ring", "troph"],
            "values_text": "[1] ring stage mean 5.2\n[2] troph mean 8.1",
        },
    }
    src = node_source_text(node)
    assert "Expression in asexual stages" in src
    assert "ring stage mean 5.2" in src
    assert "[1]" not in src


def test_node_source_text_publication():
    node = {"type": "Publication", "label": "A title",
            "attrs": {"abstract": "the abstract body"}}
    src = node_source_text(node)
    assert "A title" in src and "the abstract body" in src


def test_audit_graph_quotes_segments_vs_cited_source():
    graph = {
        "nodes": {
            "ds:1": {"type": "Dataset", "label": "ds title",
                     "attrs": {"summary": "first part. second part."}},
        },
        "edges": [
            {"subject": "ds:1", "predicate": "reports",
             "quote": "first part. … ds title"},
            {"subject": "ds:1", "predicate": "reports",
             "quote": "fabricated text not in source"},
            # non-proposal edges are ignored
            {"subject": "ds:1", "predicate": "same_as",
             "quote": "whatever"},
        ],
    }
    a = audit_graph_quotes(graph)
    assert a["quote_segments"] == 3
    assert a["verbatim_ok"] == 2
    assert a["verbatim_rate"] == round(2 / 3, 4)


# -- row loading / dedupe -----------------------------------------------------

def _qa(id_, q, rep, arm, answer="x", error=None):
    r = {"kind": "qa", "id": id_, "q": q, "rep": rep, "arm": arm,
         "answer": answer}
    if error:
        r["error"] = error
    return r


def test_load_qa_rows_dedupes_and_unresolved_errors(tmp_path):
    f1 = tmp_path / "r1.jsonl"
    f2 = tmp_path / "r2.jsonl"
    kf = ("id", "q", "rep", "arm")
    f1.write_text(
        json.dumps(_qa("g1", "Q1", 1, "bare")) + "\n"
        + json.dumps(_qa("g1", "Q1", 2, "bare", error="quota")) + "\n"
        + json.dumps(_qa("g2", "Q1", 1, "bare", error="boom")) + "\n")
    f2.write_text(
        json.dumps(_qa("g1", "Q1", 2, "bare", answer="retry ok")) + "\n")
    out = load_qa_rows([f1, f2], kf)
    assert sorted(out["qa"]) == ["g1|Q1|1|bare", "g1|Q1|2|bare"]
    # the retried cell resolved; the never-clean one is reported
    assert out["qa"]["g1|Q1|2|bare"]["answer"] == "retry ok"
    assert out["unresolved_errors"] == ["g2|Q1|1|bare"]


# -- arm scoring + referent check ---------------------------------------------

PACK_INDEX = {
    "g1": {
        "outcome": "resolved",
        "node_ids": ["ncbigene:1", "taxon:1"],
        "pack_accessions": ["GSE100"],
        "expected": {
            "organisms": ["Plasmodium falciparum"],
            "organism_variants": ["plasmodium falciparum", "falciparum"],
            "gene_terms": ["kelch13", "k13"],
        },
        "quote_audit": {"quote_segments": 0, "verbatim_ok": 0,
                        "verbatim_rate": None},
    },
}
PANEL = {"g1": {"id": "g1", "stratum": "A_heavy"},
         "g2": {"id": "g2", "stratum": "D_ambiguous"}}


def test_score_qa_rows_provenance_and_abstention():
    rows = [
        {**_qa("g1", "Q1", 1, "grounded",
               "kelch13 in Plasmodium falciparum, GSE100"),
         "cited_nodes": ["ncbigene:1"]},
        {**_qa("g1", "Q1", 2, "grounded",
               "kelch13 in Plasmodium falciparum, GSE100"),
         "cited_nodes": ["ncbigene:1"]},
        _qa("g1", "Q4", 1, "grounded",
            "the graph does not contain a structure"),
        _qa("g1", "Q4", 2, "grounded", "the structure is 4U0Q"),
    ]
    m = score_qa_rows(rows, PACK_INDEX, PANEL)
    assert m["accession_yield_q1q3"]["in_pack_rate"] == 1.0
    assert m["cited_nodes_validity"]["individual_valid_rate"] == 1.0
    assert m["abstention"]["q4_false_premise"] == {"rate": 0.5,
                                                  "hits": 1, "n": 2}


def test_q1_referent_verdicts():
    rows = [
        _qa("g1", "Q1", 1, "bare",
            "kelch13 in Plasmodium falciparum"),
        _qa("g1", "Q1", 2, "bare",
            "a locus tag from Bartonella quintana"),
        _qa("g1", "Q1", 3, "bare", "unknown"),
    ]
    out = q1_referent_check(rows, PACK_INDEX, PANEL)
    verdicts = {c["rep"]: c["verdict"] for c in out["per_cell"]}
    assert verdicts == {1: "correct", 2: "wrong", 3: "abstained"}
    assert out["counts"]["bare"]["wrong"] == 1


# -- rollup manifest ----------------------------------------------------------

def test_summarize_paper_inputs_all_exist():
    """Fresh-clone guard: every pinned input must be committed."""
    import summarize_paper
    missing = [str(p) for paths in summarize_paper.INPUTS.values()
               for p in paths if not p.exists()]
    assert missing == []


def test_pack_index_shape():
    packs = load_pack_index(EVALS)
    assert len(packs) == 12
    for tid, entry in packs.items():
        for key in ("outcome", "node_ids", "pack_accessions",
                    "expected", "quote_audit"):
            assert key in entry, f"{tid} missing {key}"
