import pytest

from bionym.evidence import Evidence
from bionym.graph import NodeType
from bionym.jev import JevClient
from bionym.llm import LlmClient
from bionym.resolver import Resolver

_EV = [Evidence(source="fake", endpoint="fake://x", summary="fake", payload={})]


class FakeNcbi:
    def gene_by_id(self, gene_id):
        return [
            {
                "source": "ncbi_datasets",
                "gene_id": gene_id,
                "symbol": "BRCA2",
                "description": "BRCA2 DNA repair associated",
                "locus_tag": None,
                "tax_id": 9606,
                "organism": "Homo sapiens",
                "assembly_accession": "GCF_000001405.40",
                "assembly_accessions": ["GCF_000001405.40", "GCF_009914755.1"],
                "genomic_accessions": ["NC_000013.11"],
                "raw": {},
            }
        ], _EV

    def find_gene(self, term):
        return [
            {
                "source": "ncbi_eutils",
                "gene_id": "8107544",
                "symbol": "PF3D7_0710100",
                "description": "hypothetical protein",
                "locus_tag": "PF3D7_0710100",
                "tax_id": 5833,
                "organism": "Plasmodium falciparum 3D7",
                "assembly_accession": None,
                "genomic_accessions": [],
                "raw": {},
            }
        ], []

    def taxon(self, tax_id):
        return {
            "tax_id": tax_id,
            "name": "Homo sapiens" if tax_id == 9606 else "Plasmodium falciparum",
            "rank": "species",
            "species_tax_id": tax_id,
            "species_name": "x",
            "lineage": [],
            "raw": {},
        }, []

    def assemblies_for_taxon(self, tax_id):
        return [
            {
                "accession": "GCF_999999999.1",
                "name": "ASM999v1",
                "organism": "Homo sapiens",
                "tax_id": tax_id,
                "level": "Complete Genome",
                "refseq": True,
                "submission_date": "2025-01-01",
                "raw": {},
            },
            {
                # version bump of the source accession (GCF_000001405.40)
                "accession": "GCF_000001405.41",
                "name": "ASM1405v41",
                "organism": "Homo sapiens",
                "tax_id": tax_id,
                "level": "Complete Genome",
                "refseq": True,
                "submission_date": "2025-06-01",
                "raw": {},
            },
        ], []

    def gene_products(self, gene_id):
        return {
            "transcripts": ["XM_001348563.4"],
            "proteins": ["XP_001348599.1"],
        }, _EV

    def gene_pubmed(self, gene_id):
        # real NCBI overlap: the same PMID under both link kinds —
        # exercises edge dedup on cited_in
        return [
            {"pubmed_id": "26289816", "kind": "gene_pubmed"},
            {"pubmed_id": "26289816", "kind": "gene_pubmed_rif"},
        ], _EV

    def pubmed_search(self, term, retmax=100):
        # no search hits in fixture land — the mentions stage is a no-op
        return {"pmids": [], "count": 0}, _EV

    def pubmed_gene_counts(self, pmids):
        return {}

    def pubmed_details(self, pmids):
        return {
            "26289816": {
                "title": "BRCA1 loss alters the DNA damage response",
                "abstract": "BRCA1 is required for homologous recombination.",
                "journal": "Nature",
                "authors": ["Smith J"],
                "year": "2016",
            }
        }, _EV

    def geo_datasets_for_gene(self, symbol, organism=None):
        return [
            {
                "source": "geo",
                "accession": "GSE12345",
                "title": "Expression profiling of BRCA1",
                "taxon": "Homo sapiens",
                "n_samples": 20,
                "gds_type": "Expression profiling by array",
                "tech_type": "in situ oligonucleotide",
                "pubmed_ids": [],
                "summary": "",
                "raw": {},
            },
            {
                "source": "geo",
                "accession": "GDS9999",
                "title": "Curated BRCA2 dataset",
                "taxon": "Homo sapiens",
                "n_samples": 10,
                "gds_type": "Expression profiling by array",
                "tech_type": "in situ oligonucleotide",
                "pubmed_ids": [],
                "summary": "",
                "raw": {},
            },
        ], []

    def geo_dataset_values(self, accession, symbol):
        if not accession.startswith("GDS"):
            return [], []
        return [
            {"sample": "control", "value": 2.0, "percentile": 10.0},
            {"sample": "treated", "value": 8.5, "percentile": 95.0},
        ], _EV


class FakeVeuPathDB:
    def lookup_gene(self, gene_id):
        if gene_id != "PF3D7_1477700":
            return [], []
        return [
            {
                "source": "veupathdb",
                "project": "plasmodb",
                "gene_id": gene_id,
                "symbol": "MAL13P1.100",
                "tax_id": 5833,
                "organism": "Plasmodium falciparum 3D7",
                "url": "https://plasmodb.org/x",
                "aliases": [
                    {
                        "db": "Uniprot/SWISSPROT",
                        "alias": "Q8I5A7",
                        "type": "protein",
                    },
                    {"db": "GeneDB", "alias": "PFF0740w", "type": "previous ID"},
                    # duplicate + self-reference: both must be skipped
                    {"db": "GeneDB", "alias": "PFF0740w", "type": "previous ID"},
                    {"db": "PlasmoDB", "alias": gene_id, "type": "primary key"},
                ],
            }
        ], _EV

    def gene_pubmed(self, gene_id):
        return [], _EV

    def gene_datasets(self, gene_id):
        return {
            "project": "plasmodb",
            "datasets": [
                {
                    "dataset_id": "DS_TEST",
                    "url": "https://plasmodb.org/x",
                    "sample_names": ["ring", "trophozoite"],
                    "values": [
                        {"sample": "ring", "value": "10.0", "percentile": "12.0"},
                        {
                            "sample": "trophozoite",
                            "value": "900.0",
                            "percentile": "99.1",
                        },
                    ],
                }
            ],
            "dataset_names": ["Test dataset"],
        }, _EV

    def dataset_records(self, dataset_ids):
        return {
            dsid: {
                "display_name": "Test dataset",
                "type": "rna seq",
                "summary": "test",
                "pmid": None,
            }
            for dsid in dataset_ids
        }


class FakeOma:
    def protein_info(self, identifier):
        return {
            "source": "oma",
            "entry_nr": 12345,
            "omaid": "HUMAN00000",
            "canonical_id": "BRCA2_HUMAN",
            "species": "Homo sapiens",
            "tax_id": 9606,
            "raw": {},
        }, _EV

    def orthologs(self, identifier):
        return [
            {
                "source": "oma",
                "omaid": "HUMAN00001",
                "canonical_id": "BRCA1_HUMAN",
                "species": "Mus musculus",
                "tax_id": 10090,
                "rel_type": "1:1",
                "score": 0.9,
                "raw": {},
            }
        ], []


class FakeUniProt:
    def entry_by_accession(self, accession):
        return None, _EV

    def search_gene(self, symbol, tax_id=None, organism=None):
        return [
            {
                "source": "uniprot",
                "accession": "P38398",
                "uniprot_id": "BRCA1_HUMAN",
                "gene_name": "BRCA1",
                "protein_name": "Breast cancer type 1 susceptibility protein",
                "organism": "Homo sapiens",
                "tax_id": 9606,
                "go_terms": [
                    {"id": "GO:0003677", "term": "DNA binding", "aspect": "F", "evidence": "IDA"},
                    {"id": "GO:0006281", "term": "DNA repair", "aspect": "P", "evidence": "IEA"},
                    # real UniProt responses carry the assignment source
                    {"id": "GO:0005737", "term": "cytoplasm", "aspect": "C", "evidence": "IEA:UniProtKB-SubCell"},
                ],
                "kegg": ["hsa:672"],
                "interpro": [{"id": "IPR001357", "name": "BRCT"}],
                "pfam": [{"id": "PF00533", "name": "BRCT"}],
                "keywords": ["DNA damage"],
                "raw": {},
            }
        ], []


class FakeKegg:
    def pathways_for_gene(self, kegg_gene_id):
        return [
            {"pathway_id": "hsa03440", "name": "Homologous recombination"},
        ], []


class FakeGxa:
    def experiments_for_gene(self, symbol, organism=None):
        return [
            {
                "source": "expression_atlas",
                "accession": "E-MTAB-0000",
                "title": "RNA-seq of human tissues",
                "type": "Baseline",
                "species": "Homo sapiens",
                "factors": ["organism part"],
                "n_assays": 100,
                "technology": ["RNA-Seq mRNA"],
                "raw": {},
            }
        ], []

    def experiment_gene_values(self, accession, symbol, differential=False):
        return [
            {"sample": "liver", "value": 45.0, "percentile": 90.0},
            {"sample": "brain", "value": 3.0, "percentile": 15.0},
        ], _EV


class _NoIcite:
    """Offline stand-in for IciteClient — never ranks."""

    def pub_metrics(self, pmids):
        return {}


def _resolver():
    return Resolver(
        jev=JevClient(mock=True),
        ncbi=FakeNcbi(),
        icite=_NoIcite(),
        veupathdb=FakeVeuPathDB(),
        oma=FakeOma(),
        uniprot=FakeUniProt(),
        gxa=FakeGxa(),
        kegg=FakeKegg(),
        llm=LlmClient(mock=True),
    )


def test_resolve_numeric_id_mock_jev():
    r = _resolver()
    g = r.resolve("672", depth=1)
    assert "idtype:ncbi_gene" in g.nodes
    assert "taxon:9606" in g.nodes
    assert "assembly:GCF_000001405.40" in g.nodes
    predicates = {e.predicate for e in g.edges}
    assert {"is_a", "same_as", "in_organism", "in_assembly"} <= predicates
    # query node is a pure input: only is_a + same_as edges
    q_edges = [e for e in g.edges if e.subject == "672"]
    assert {e.predicate for e in q_edges} <= {"is_a", "same_as"}
    # the anchor carries the resource data
    assert any(
        e.subject == "ncbigene:672" and e.predicate == "in_organism"
        for e in g.edges
    )
    assert all(e.evidence or e.jev_question_id for e in g.edges)
    # s0/s1 resolve deterministically (single regex hint, exact gene-id
    # match) — only proposals_triage + proposals hit JEV at depth 1
    assert g.metadata["jev_usage"]["total"]["calls"] == 2


def test_resolve_veupathdb_id_falls_back_to_ncbi():
    r = _resolver()
    g = r.resolve("PF3D7_0710100", depth=1)
    assert "idtype:veupathdb" in g.nodes
    assert "taxon:5833" in g.nodes


def test_veupathdb_aliases_become_idtype_nodes():
    r = _resolver()
    g = r.resolve("PF3D7_1477700", depth=1)
    assert "veupathdb:PF3D7_1477700" in g.nodes
    # alias list → IdType nodes; duplicate and self-reference skipped
    assert g.nodes["alias:Q8I5A7"].type == NodeType.ID_TYPE
    assert g.nodes["alias:Q8I5A7"].id_namespace == "uniprot/swissprot"
    edges = [e for e in g.edges if e.predicate == "has_alias"]
    assert {e.object for e in edges} == {"alias:Q8I5A7", "alias:PFF0740w"}
    assert all(e.subject == "veupathdb:PF3D7_1477700" for e in edges)
    assert all(e.confidence == 1.0 for e in edges)


def test_dataset_values_produce_data_claims():
    r = _resolver()
    g = r.resolve("PF3D7_1477700", depth=5)
    assert "dataset:DS_TEST" in g.nodes
    assert g.nodes["dataset:DS_TEST"].attrs["kind"] == "expression"
    # the mock LLM's canned proposal becomes a claim node off the dataset
    # via the data-claims pass (text pass would make a condition: node)
    edge = next(
        e
        for e in g.edges
        if e.subject == "dataset:DS_TEST" and e.predicate == "reports"
    )
    assert edge.object == "claim:mock proposal"
    assert edge.evidence[0].payload["n_rows"] == 2
    # data claims get categorized like text-path claims — mock JEV
    # picks the first criteria option
    assert edge.evidence[0].payload["category"] == "molecular function"
    # GEO GDS + GXA datasets lazy-fetch values and get the same treatment;
    # the GSE series is skipped (series-matrix layout, not fetched)
    reports_from = {
        e.subject for e in g.edges if e.predicate == "reports"
    }
    assert "dataset:GDS9999" in reports_from
    assert "dataset:E-MTAB-0000" in reports_from
    assert "dataset:GSE12345" not in reports_from


def test_propose_false_skips_llm_passes():
    # quick mode: deterministic stages + JEV edge scoring still run, but
    # no LLM-proposed nodes/edges and no summary. (condition: nodes from
    # GXA factors are deterministic and still expected.)
    g = _resolver().resolve("672", depth=6, propose=False)
    assert "condition:mock proposal" not in g.nodes
    assert "claim:mock proposal" not in g.nodes
    assert not any(
        e.predicate in ("mentions", "reports") for e in g.edges
    )
    assert "summary" not in g.metadata
    # deterministic edges are unaffected
    assert g.edges


def test_summarize_populates_metadata():
    r = _resolver()
    g = r.resolve("672", depth=1, summarize=True)
    summary = g.metadata.get("summary")
    assert summary
    assert summary[0]["claim"] == "mock proposal"
    assert summary[0]["confidence"] == 0.5
    # off by default
    g2 = r.resolve("672", depth=1)
    assert "summary" not in g2.metadata


def test_summarize_on_existing_graph():
    # the /api/summarize path: summarize a graph built without it
    r = _resolver()
    g = r.resolve("672", depth=1)
    assert "summary" not in g.metadata
    r.summarize(g, {"symbol": "BRCA2", "organism": "Homo sapiens"})
    assert g.metadata["summary"][0]["claim"] == "mock proposal"


def test_no_dangling_edges_at_any_depth():
    # issue #6: every edge endpoint must exist as a node, at every
    # depth, for both ID sources (bridged VEuPathDB and NCBI)
    for ident in ("672", "PF3D7_1477700"):
        for depth in range(1, 7):
            g = _resolver().resolve(ident, depth=depth)
            for e in g.edges:
                assert e.subject in g.nodes and e.object in g.nodes, (
                    f"{ident} depth {depth}: dangling edge "
                    f"{e.subject} --{e.predicate}--> {e.object}"
                )
    # the reported case: the source assembly learned during the NCBI
    # bridge must be a real node before S2 hangs edges off it
    g = _resolver().resolve("PF3D7_1477700", depth=2)
    assert g.nodes["assembly:GCF_000001405.40"].type == NodeType.ASSEMBLY


def test_serialize_rows_sorts_caps_tolerates():
    from bionym import proposals

    rows = [
        {"sample": "low", "value": "1", "percentile": "5.0"},
        {"sample": "high", "value": "9", "percentile": "99.0"},
        {"sample": "bad", "value": "x", "percentile": None},
    ]
    lines = proposals.serialize_rows(rows).split("\n")
    assert lines[0] == "sample | value | percentile"
    assert "high" in lines[1]  # highest percentile first
    many = [
        {"sample": f"s{i}", "value": "1", "percentile": "1"}
        for i in range(proposals.DATA_ROWS_MAX + 10)
    ]
    assert "more rows" in proposals.serialize_rows(many)


def test_depth_zero_classifies_only():
    r = _resolver()
    g = r.resolve("672", depth=0)
    assert "idtype:ncbi_gene" in g.nodes
    assert "taxon:9606" not in g.nodes


def test_depth_two_adds_related_assembly():
    r = _resolver()
    g = r.resolve("672", depth=2)
    assert "assembly:GCF_999999999.1" in g.nodes
    predicates = {e.predicate for e in g.edges}
    assert "related_assembly" in predicates
    # superseded_by only for accession version bumps: .41 supersedes
    # source .40; the unrelated GCF_999999999.1 does not
    sup = [e.object for e in g.edges if e.predicate == "superseded_by"]
    assert sup == ["assembly:GCF_000001405.41"]


def test_depth_three_adds_ortholog():
    r = _resolver()
    g = r.resolve("672", depth=3)
    assert "gene:BRCA1_HUMAN" in g.nodes
    predicates = {e.predicate for e in g.edges}
    assert "ortholog_of" in predicates


def test_depth_four_adds_annotation():
    r = _resolver()
    g = r.resolve("672", depth=4)
    assert "uniprot:P38398" in g.nodes
    assert "go:GO:0003677" in g.nodes
    assert "kegg:hsa:672" in g.nodes
    assert "kegg:hsa03440" in g.nodes
    assert g.nodes["kegg:hsa03440"].type == NodeType.PATHWAY
    assert "domain:IPR001357" in g.nodes
    predicates = {e.predicate for e in g.edges}
    assert {"same_as", "has_go_term", "in_pathway", "has_domain"} <= predicates
    # GO assertions are all 1.0 — the evidence code rides in edge
    # evidence as provenance, not a confidence tier.
    go_edges = {e.object: e for e in g.edges if e.predicate == "has_go_term"}
    assert all(e.confidence == 1.0 for e in go_edges.values())
    codes = {
        go: [
            (ev.payload.get("evidence_code"), ev.payload.get("evidence_source"))
            for ev in e.evidence
            if ev.payload.get("go_id") == go.split(":", 1)[1]
        ]
        for go, e in go_edges.items()
    }
    assert codes["go:GO:0003677"] == [("IDA", None)]
    assert codes["go:GO:0006281"] == [("IEA", None)]
    assert codes["go:GO:0005737"] == [("IEA", "UniProtKB-SubCell")]


def test_depth_five_adds_expression():
    r = _resolver()
    g = r.resolve("672", depth=5)
    assert "dataset:GSE12345" in g.nodes
    assert "dataset:E-MTAB-0000" in g.nodes
    assert "condition:organism part" in g.nodes
    predicates = {e.predicate for e in g.edges}
    assert {"measured_in", "has_factor"} <= predicates


def test_depth_six_adds_remap():
    r = _resolver()
    g = r.resolve("672", depth=6)
    predicates = {e.predicate for e in g.edges}
    # GCF_000001405.40 + GCF_009914755.1 are in the record's annotations
    assert "annotated_in" in predicates
    # GCF_999999999.1 (S2 fake) is not annotated and no resolved ortholog
    # verifies presence -> no edge at all (JEV likely_present guesses removed)
    assert "likely_present" not in predicates
    assert not [
        e for e in g.edges
        if e.object == "assembly:GCF_999999999.1"
        and e.predicate in ("likely_present", "ortholog_present")
    ]


def test_llm_proposals_add_gated_claims():
    r = _resolver()
    g = r.resolve("672", depth=1)
    # mock LLM proposes one claim per text-bearing node; mock JEV scores 0.5
    reports = [e for e in g.edges if e.predicate == "reports"]
    assert reports
    assert reports[0].subject == "pubmed:26289816"
    assert reports[0].object == "claim:mock proposal"
    assert reports[0].confidence == 0.5
    assert reports[0].jev_question_id.startswith("prop_")
    assert reports[0].evidence[0].source == "llm_proposal"
    # the mock cites unit 1 — the quote is copied verbatim from the
    # source text (title line), never reworded (issue #8)
    assert reports[0].evidence[0].payload["quote"] == (
        "BRCA1 loss alters the DNA damage response"
    )


def test_proposals_jev_failure_drops_claims():
    # issue #8: a claim whose JEV verification raised is unverified —
    # it must never reach the graph
    from bionym.jev import JevError

    r = _resolver()
    orig = r.jev.ask

    def fail_proposals(state, questions, stage=""):
        if stage == "proposals":
            raise JevError("boom")
        return orig(state, questions, stage=stage)

    r.jev.ask = fail_proposals
    g = r.resolve("672", depth=1)
    assert not [e for e in g.edges if e.predicate == "reports"]
    assert not [n for n in g.nodes.values() if n.type == NodeType.CLAIM]


def test_lone_candidate_low_noul_refused():
    # issue #8: a single S1 candidate can still be rejected — below
    # SINGLE_HIT_MIN_NOUL the match is refused outright
    r = _resolver()
    orig = r.jev.ask

    def low_noul(state, questions, stage=""):
        if stage == "s1_resolve":
            return {"gene_match": {"type": "noul", "noul": 0.02,
                                   "confidence": 0.02}}
        return orig(state, questions, stage=stage)

    r.jev.ask = low_noul
    g = r.resolve("BRCA2", depth=1)
    assert g.metadata["outcome"] == "refused"
    assert "s1_resolve:no_match" in g.metadata["stages"]


def test_ncbi_link_lone_hit_low_noul_refused():
    # issue #8: a lone find_gene hit is still a JEV judgment — below
    # SINGLE_HIT_MIN_NOUL it must not set match["ncbi_gene_id"], which
    # _enrich_ncbi_gene, OMA links and S6 all build on
    r = _resolver()
    r.jev.ask = lambda state, questions, stage="": {
        "gene_match": {"type": "noul", "noul": 0.02, "confidence": 0.02}
    }
    records = [
        {"gene_id": "1", "symbol": "ZZZ", "locus_tag": "ZZZ1",
         "tax_id": 5833}
    ]
    hit, _, _ = r._pick_ncbi_hit("no_exact_match", records, 9999)
    assert hit is None


def test_s4_lone_uniprot_low_noul_refused():
    # lone UniProt hit without a noul >= SINGLE_HIT_MIN_NOUL is not
    # attached
    r = _resolver()
    orig = r.jev.ask

    def low(state, questions, stage=""):
        if stage == "s4_pick":
            return {"uniprot_match": {"type": "noul", "noul": 0.02,
                                      "confidence": 0.02}}
        return orig(state, questions, stage=stage)

    r.jev.ask = low
    g = r.resolve("672", depth=4)
    assert "s4_annotate:no_uniprot_match" in g.metadata["stages"]
    assert not [n for n in g.nodes if n.startswith("uniprot:")]


def test_data_claims_missing_answer_dropped():
    # a data claim JEV never answered is unverified — same rule as the
    # proposals stage, it must not reach the graph
    r = _resolver()
    orig = r.jev.ask
    asked = []

    def silent(state, questions, stage=""):
        asked.append(stage)
        if stage == "data_proposals":
            return {}
        return orig(state, questions, stage=stage)

    r.jev.ask = silent
    g = r.resolve("672", depth=5)  # s5 attaches the GEO/GXA datasets
    assert "data_proposals" in asked  # the stage actually ran
    assert not [
        e for e in g.edges
        if any("n_rows" in ev.payload for ev in e.evidence)
    ]


def test_summary_jev_failure_drops_summary():
    # a JEV error at summary verification is best-effort — the resolve
    # completes but no summary is recorded
    from bionym.jev import JevError

    r = _resolver()
    orig = r.jev.ask

    def fail(state, questions, stage=""):
        if stage == "summary":
            raise JevError("boom")
        return orig(state, questions, stage=stage)

    r.jev.ask = fail
    g = r.resolve("672", depth=1, summarize=True)
    assert "summary" not in g.metadata


def test_summary_missing_answer_filtered():
    # claims JEV never answered are filtered out of the summary — an
    # unverified claim must never be presented
    r = _resolver()
    orig = r.jev.ask

    def silent(state, questions, stage=""):
        if stage == "summary":
            return {}
        return orig(state, questions, stage=stage)

    r.jev.ask = silent
    g = r.resolve("672", depth=1, summarize=True)
    assert g.metadata["summary"] == []


def test_verify_sees_full_numbered_source():
    # issue #8: the verify ask must see the whole numbered source —
    # truncating the numbered text a second time could hide the unit a
    # model cited. Raw text is capped at PROMPT_TEXT_CHARS before
    # numbering, so the numbered text runs past the cap; a sentinel
    # near the end proves nothing was clipped
    from bionym import proposals

    r = _resolver()
    # fill to just under the raw cap, then the sentinel: inside the raw
    # slice but past PROMPT_TEXT_CHARS once numbering overhead is added
    sents = []
    while len(" ".join(sents)) < proposals.PROMPT_TEXT_CHARS - 200:
        sents.append(f"Filler sentence {len(sents):04d} keeps going.")
    sents.append("End sentinel SENTINEL.")
    raw = " ".join(sents)
    numbered, _ = proposals.numbered_sentences(
        raw[: proposals.PROMPT_TEXT_CHARS]
    )
    # fixture premises: the sentinel survives the raw cap, but sits past
    # it in the numbered text — where a second [: cap] would clip it
    assert "SENTINEL" in numbered
    assert numbered.index("SENTINEL") > proposals.PROMPT_TEXT_CHARS

    details, _ = FakeNcbi().pubmed_details(["26289816"])
    details["26289816"]["abstract"] = raw
    r.ncbi.pubmed_details = lambda pmids: (details, _EV)

    orig = r.jev.ask
    seen = []

    def watch(state, questions, stage=""):
        if stage == "proposals":
            seen.append(state)
        return orig(state, questions, stage=stage)

    r.jev.ask = watch
    r.resolve("672", depth=1)
    assert seen, "verify ask never ran"
    # state is a dict: {"source_texts": {node: text}, "proposals": [...]}
    assert any("SENTINEL" in str(s) for s in seen)


def test_summarize_standalone_raises_jev_error():
    # the /api/summarize path: a failed verification must surface — a
    # silent [] or a stale summary on a reposted graph is wrong (PR #10)
    from bionym.jev import JevError

    r = _resolver()
    g = r.resolve("672", depth=1)
    orig = r.jev.ask

    def fail(state, questions, stage=""):
        if stage == "summary":
            raise JevError("boom")
        return orig(state, questions, stage=stage)

    r.jev.ask = fail
    with pytest.raises(JevError):
        r.summarize(g, {"symbol": "BRCA2", "organism": "Homo sapiens"})


def test_truncated_source_drops_dangling_last_unit():
    # a source cut at PROMPT_TEXT_CHARS can end mid-sentence — the
    # dangling fragment is dropped so a quote is always a complete
    # span of source text (PR #10)
    from bionym import proposals

    r = _resolver()
    sents = []
    while len(" ".join(sents)) < proposals.PROMPT_TEXT_CHARS - 200:
        sents.append(f"Filler sentence {len(sents):04d} keeps going.")
    # long trailing sentence with no terminator yet — the cap cuts it
    # mid-way, leaving a fragment (with the marker inside it) as the
    # last unit
    sents.append("Trailing FRAGMENT sentence " + "word " * 300)
    raw = " ".join(sents)
    _, units = proposals.numbered_sentences(
        raw[: proposals.PROMPT_TEXT_CHARS]
    )
    # premise: the marker survives the cap inside an incomplete unit
    assert "FRAGMENT" in units[-1]
    assert not units[-1].endswith(".")

    details, _ = FakeNcbi().pubmed_details(["26289816"])
    details["26289816"]["abstract"] = raw
    r.ncbi.pubmed_details = lambda pmids: (details, _EV)

    orig = r.jev.ask
    seen = []

    def watch(state, questions, stage=""):
        if stage == "proposals":
            seen.append(state)
        return orig(state, questions, stage=stage)

    r.jev.ask = watch
    r.resolve("672", depth=1)
    assert seen, "verify ask never ran"
    # the fragment was dropped — the marker can never be cited/quoted
    assert not any("FRAGMENT" in str(s) for s in seen)


def test_parse_normalized():
    from bionym import proposals
    ok = '{"normalized": ["time series post infection", "  drug  treatment "]}'
    assert proposals.parse_normalized(ok, 2) == [
        "time series post infection", "drug treatment",
    ]
    # wrong length / missing key / garbage -> None (caller falls back)
    assert proposals.parse_normalized('{"normalized": ["only one"]}', 2) is None
    assert proposals.parse_normalized('{"proposals": []}', 1) is None
    assert proposals.parse_normalized("not json", 1) is None


def test_jev_ask_splits_on_max_tokens(monkeypatch):
    from bionym.jev import JevClient, JevError
    jev = JevClient(model="m", api_key="x")
    calls = []

    def fake_call(body):
        qs = body["questions"]
        calls.append(len(qs))
        if len(qs) > 2:
            raise JevError(
                'JEV API error 400: {"detail":{"error_type":"max_tokens_exceeded"}}'
            )
        return {k: {"noul": 0.5} for k in qs}, {"input_tokens": 1, "output_tokens": 1}

    monkeypatch.setattr(jev, "_call", fake_call)
    questions = {f"q{i}": {"type": "noul", "instructions": "x"} for i in range(4)}
    answers = jev.ask({"s": 1}, questions, stage="t")
    assert set(answers) == set(questions)
    assert calls == [4, 2, 2]
    # a single oversized question can't be split -> propagates
    import pytest

    def always_fail(body):
        raise JevError(
            'JEV API error 400: {"detail":{"error_type":"max_tokens_exceeded"}}'
        )

    monkeypatch.setattr(jev, "_call", always_fail)
    with pytest.raises(JevError):
        jev.ask({"s": 1}, {"q0": questions["q0"]}, stage="t")


def test_filter_by_confidence_and_url():
    from bionym.graph import KnowledgeGraph, Node, NodeType, Edge
    g = KnowledgeGraph(metadata={"query": "Q"})
    g.add_node(Node(id="Q", type=NodeType.GENE, attrs={"gene_id": "672"}))
    g.add_node(Node(id="kegg:hsa05290", type=NodeType.PATHWAY, id_namespace="kegg"))
    g.add_node(Node(id="dataset:GSE1", type=NodeType.DATASET))
    g.add_edge(Edge(subject="Q", predicate="in_pathway", object="kegg:hsa05290", confidence=0.8))
    g.add_edge(Edge(subject="Q", predicate="measured_in", object="dataset:GSE1", confidence=0.2))
    # urls
    assert g.nodes["Q"].url == "https://www.ncbi.nlm.nih.gov/gene/672"
    assert g.nodes["kegg:hsa05290"].url == "https://www.kegg.jp/entry/hsa05290"
    assert "geo/query/acc.cgi?acc=GSE1" in g.nodes["dataset:GSE1"].url
    # filter
    g.filter_by_confidence(0.5)
    assert len(g.edges) == 1 and g.edges[0].predicate == "in_pathway"
    assert "dataset:GSE1" not in g.nodes and "Q" in g.nodes


def test_s5_expression_caps_and_chunks_candidate_flood():
    """Well-studied genes (BRCA1 → ~1.7k fuzzy GXA hits) must not send
    one giant ask: candidates live in JEV's state, so asks are chunked
    at S5_ASK_CHUNK, then survivors are ranked exact-species-then-score
    and capped at S5_MAX_CANDIDATES."""
    import math

    from bionym.resolver import S5_ASK_CHUNK, S5_MAX_CANDIDATES

    class FloodedGxa(FakeGxa):
        def experiments_for_gene(self, symbol, organism=None):
            human = [
                {
                    "source": "expression_atlas",
                    "accession": f"E-MTAB-{i:05d}",
                    "title": f"Experiment {i}",
                    "type": "Baseline",
                    "species": "Homo sapiens",
                }
                for i in range(S5_MAX_CANDIDATES + 60)
            ]
            mouse = [
                {**human[0], "accession": f"E-MOUS-{i:05d}",
                 "species": "Mus musculus"}
                for i in range(40)
            ]
            return human + mouse, []

    jev = JevClient(mock=True)
    r = Resolver(
        jev=jev,
        ncbi=FakeNcbi(),
        veupathdb=FakeVeuPathDB(),
        oma=FakeOma(),
        uniprot=FakeUniProt(),
        gxa=FloodedGxa(),
        kegg=FakeKegg(),
        llm=LlmClient(mock=True),
    )
    g = r.resolve("672", depth=5, propose=False)
    # 2 GEO + 350 GXA = 352 candidates, all scored in 50-sized chunks
    n_cand = 2 + S5_MAX_CANDIDATES + 60 + 40
    s5_calls = [u for u in jev.usage_log if u["stage"] == "s5_expression"]
    assert len(s5_calls) == math.ceil(n_cand / S5_ASK_CHUNK)
    assert all(u["n_questions"] <= S5_ASK_CHUNK for u in s5_calls)
    # cap keeps 250 — exact-species first, so every mouse hit drops out
    datasets = [n for n in g.nodes if n.startswith("dataset:")]
    assert len(datasets) == S5_MAX_CANDIDATES
    assert not any("E-MOUS" in n for n in datasets)
    assert "dataset:GSE12345" in g.nodes  # GEO always survives
    assert len([e for e in g.edges if e.predicate == "measured_in"]) == S5_MAX_CANDIDATES


def test_proposals_triage_caps_and_chunks_item_flood():
    """A well-cited gene yields thousands of publication nodes, and every
    triage item is embedded in JEV's state — one giant ask overflows the
    context (BRCA1: 7.7k questions → recursive splitting multiplied the
    same state into a 429 storm). The pool is pre-capped per kind and
    asked in TRIAGE_CHUNK-sized batches."""
    import math

    from bionym.graph import Edge, KnowledgeGraph, Node, NodeType
    from bionym.proposals import TRIAGE_CHUNK, TRIAGE_PER_KIND

    g = KnowledgeGraph(metadata={"query": "BRCA1"})
    g.add_node(Node(id="gene", type=NodeType.GENE, label="BRCA1"))
    for i in range(TRIAGE_PER_KIND + 50):  # over the pre-cap
        pid = f"pubmed:{i}"
        g.add_node(
            Node(id=pid, type=NodeType.PUBLICATION, label=f"Study {i}")
        )
        g.add_edge(
            Edge(subject="gene", predicate="cited_in", object=pid,
                 confidence=0.5)
        )

    jev = JevClient(mock=True)
    r = Resolver(
        jev=jev,
        ncbi=FakeNcbi(),
        veupathdb=FakeVeuPathDB(),
        oma=FakeOma(),
        uniprot=FakeUniProt(),
        gxa=FakeGxa(),
        kegg=FakeKegg(),
        llm=LlmClient(mock=True),
    )
    r._propose_claims(g, {"symbol": "BRCA1", "organism": "Homo sapiens"})

    triage_calls = [
        u for u in jev.usage_log if u["stage"] == "proposals_triage"
    ]
    # pool pre-capped to TRIAGE_PER_KIND, chunked at TRIAGE_CHUNK
    assert len(triage_calls) == math.ceil(TRIAGE_PER_KIND / TRIAGE_CHUNK)
    assert all(u["n_questions"] <= TRIAGE_CHUNK for u in triage_calls)
    assert sum(u["n_questions"] for u in triage_calls) == TRIAGE_PER_KIND


def test_resolve_records_outcome_and_stage_times():
    """metadata.outcome + stage_times are the evals contract."""
    g = _resolver().resolve("672", depth=1)
    assert g.metadata["outcome"] == "resolved"
    times = g.metadata["stage_times"]
    assert times and set(times) <= set(g.metadata["stages"])
    assert all(isinstance(v, float) and v >= 0 for v in times.values())
    # never serialized: the timing clock is a PrivateAttr, not metadata
    assert "_stage_t" not in g.metadata


def test_resolve_records_refused_outcome():
    r = _resolver()
    # every candidate-lookup path misses -> refused, not error
    r.ncbi.find_gene = lambda term: ([], [])
    r.ncbi.gene_by_id = lambda gid: ([], [])
    r.veupathdb.lookup_gene = lambda gid: ([], [])
    g = r.resolve("672", depth=1)
    assert g.metadata["outcome"] == "refused"


def _saturation_candidates(n=20):
    return [
        {
            "source": "ncbi_eutils",
            "gene_id": str(9000 + i),
            "symbol": f"GAPDH{i}",
            "description": "glyceraldehyde-3-phosphate dehydrogenase",
            "locus_tag": f"GAPDH{i}",
            "tax_id": 9606,
            "organism": f"Species {i}",
            "assembly_accession": None,
            "genomic_accessions": [],
            "raw": {},
        }
        for i in range(n)
    ]


def test_saturated_candidates_no_exact_refused_ambiguous():
    # A retmax-length find_gene list means the term maps to MORE genes
    # than we can enumerate — refuse honestly rather than coin-flip on
    # a truncated pool and fan out into transport errors (gapdh/PMID
    # ambiguity -> NCBI 429s observed in the refusal suite).
    r = _resolver()
    r.ncbi.find_gene = lambda term: (_saturation_candidates(), [])
    g = r.resolve("gapdh", depth=1)
    assert g.metadata["outcome"] == "refused"
    assert "s1_resolve:ambiguous" in g.metadata["stages"]


def test_saturated_candidates_exact_hit_still_resolves():
    # The bound only applies when nothing is API-verifiable: an exact
    # symbol/locus hit pins the referent even inside a saturated list.
    r = _resolver()
    recs = _saturation_candidates()
    recs[0]["symbol"] = "gapdh"
    r.ncbi.find_gene = lambda term: (recs, [])
    g = r.resolve("gapdh", depth=1)
    assert g.metadata["outcome"] == "resolved"


def test_crossdb_id_in_string_aliases_exact_matches():
    # NCBI esummary packs otheraliases/otherids as *strings* — iterating
    # a string yields characters, so curated cross-DB IDs never matched
    # and reached JEV under-specified (Suite 3A: WBGene/VectorBase IDs
    # refused at noul ~0.3). The packed string must tokenize to the
    # bare ID.
    r = _resolver()
    rec = _saturation_candidates(n=1)[0]
    rec["symbol"] = "unc-32"
    rec["locus_tag"] = "F20G9.8"
    rec["aliases"] = (
        "WormBase:WBGene00000898|VEuPathDB:WBGene00000898 WB:WBGene00000898"
    )
    r.ncbi.find_gene = lambda term: ([rec], [])
    g = r.resolve("WBGene00000898", depth=1)
    assert g.metadata["outcome"] == "resolved"


def test_nuccore_typed_by_kind():
    # genomic accessions are sequences (NC_*), transcript accessions
    # stay transcripts (XM_*) — issue #6
    g = _resolver().resolve("672", depth=1)
    assert g.nodes["nuccore:NC_000013.11"].type == NodeType.SEQUENCE
    assert g.nodes["nuccore:XM_001348563.4"].type == NodeType.TRANSCRIPT


def test_no_duplicate_edges():
    # issue #6: (subject, predicate, object) names one claim — NCBI
    # returning a PMID under both link kinds must not produce a
    # second cited_in edge; both link kinds stay on the node
    g = _resolver().resolve("672", depth=1)
    triples = [(e.subject, e.predicate, e.object) for e in g.edges]
    assert len(triples) == len(set(triples))
    assert triples.count(("ncbigene:672", "cited_in", "pubmed:26289816")) == 1


def test_dataset_described_in_publication():
    # VEuPathDB curates each dataset's primary publication — wire it as
    # a described_in edge so datasets and publications meet off the
    # gene node
    r = _resolver()
    r.veupathdb.dataset_records = lambda ids: {
        dsid: {
            "display_name": "Test dataset",
            "type": "rna seq",
            "summary": "test",
            "pmid": "99999",
            "citation": "Smith et al. 2020",
        }
        for dsid in ids
    }
    g = r.resolve("PF3D7_1477700", depth=5)
    assert "pubmed:99999" in g.nodes
    assert g.nodes["pubmed:99999"].label == "Smith et al. 2020"
    assert any(
        e.subject == "dataset:DS_TEST"
        and e.predicate == "described_in"
        and e.object == "pubmed:99999"
        for e in g.edges
    )


def test_publication_condition_becomes_condition_node():
    # output type, not source kind, decides the edge: a publication
    # proposing a condition lands as condition: via has_condition —
    # the shared label later merges it with dataset conditions
    r = _resolver()
    r.llm.complete = lambda system, user: (
        '{"proposals": [{"claim": "heat shock", "type": "condition",'
        ' "citations": [1]}]}'
    )
    g = r.resolve("672", depth=1)
    cond_edges = [
        e for e in g.edges
        if e.predicate == "has_condition" and e.subject.startswith("pubmed:")
    ]
    assert cond_edges, "no publication-sourced condition edge"
    assert g.nodes[cond_edges[0].object].type == NodeType.CONDITION
    
    
def test_claim_categories_fallback_chain(monkeypatch):
    from bionym import proposals

    # explicit arg wins over env
    monkeypatch.setenv("BIONYM_CLAIM_CATEGORIES", "env cat")
    r = Resolver(
        jev=JevClient(mock=True),
        llm=LlmClient(mock=True),
        claim_categories={"arg cat": ""},
    )
    assert r.claim_categories == {"arg cat": ""}
    # env feeds in when no arg given
    r2 = Resolver(jev=JevClient(mock=True), llm=LlmClient(mock=True))
    assert r2.claim_categories == {"env cat": ""}
    # no arg, no env -> built-in vocabulary
    monkeypatch.delenv("BIONYM_CLAIM_CATEGORIES")
    r3 = Resolver(jev=JevClient(mock=True), llm=LlmClient(mock=True))
    assert r3.claim_categories == proposals.DEFAULT_CLAIM_CATEGORIES


def test_claim_nodes_carry_category():
    # JEV classifies text-path claims into the configured vocabulary;
    # mock JEV deterministically picks the first criteria option
    r = _resolver()
    r.claim_categories = {"kinase activity": "", "expression": ""}
    g = r.resolve("672", depth=1)
    node = g.nodes["claim:mock proposal"]
    assert node.attrs["category"] == "kinase activity"
    reports = [e for e in g.edges if e.predicate == "reports"]
    assert reports[0].evidence[0].payload["category"] == "kinase activity"


def test_provenance_metadata():
    # every graph records which bionym + models produced it
    from datetime import datetime

    g = _resolver().resolve("672", depth=1)
    prov = g.metadata["provenance"]
    assert prov["bionym"]
    datetime.fromisoformat(prov["generated_at"])
    # mock clients still report their configured model names
    assert prov["models"]["jev"]
    assert "llm" in prov["models"]
