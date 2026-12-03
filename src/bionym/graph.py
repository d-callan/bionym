"""Knowledge graph model: typed nodes, scored edges, evidence provenance."""

from __future__ import annotations

import json
import logging
import re
import time
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, PrivateAttr, computed_field

from .evidence import Evidence

log = logging.getLogger(__name__)

# Serialized-graph format version, stamped into metadata by to_json and
# checked by from_json. Bump on any breaking model change and add a
# migration step below — Galaxy datasets are permanent user artifacts,
# so every released version must load every older one (or fail loud).
SCHEMA_VERSION = 1

# hostnames the browser's URL parser also accepts; urlsplit is more lenient
# (spaces, "%"), and a url the browser rejects would hide the template link
_HOST_RE = re.compile(r"[a-z0-9._-]+|[0-9a-f:.]+")  # name, or IPv6 (brackets stripped)


class NodeType(str, Enum):
    GENE = "Gene"
    ASSEMBLY = "Assembly"
    ORGANISM = "Organism"
    ORTHOLOG_GROUP = "OrthologGroup"
    PATHWAY = "Pathway"
    GO_TERM = "GOTerm"
    DOMAIN = "Domain"
    DATASET = "Dataset"
    CONDITION = "Condition"
    CLAIM = "Claim"
    ID_TYPE = "IdType"
    TRANSCRIPT = "Transcript"
    SEQUENCE = "Sequence"
    PROTEIN = "Protein"
    PUBLICATION = "Publication"


class Node(BaseModel):
    id: str
    type: NodeType
    label: str = ""
    id_namespace: str = ""  # e.g. "ncbi_gene", "veupathdb", "uniprot"
    attrs: dict[str, Any] = Field(default_factory=dict)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def url(self) -> str | None:
        """External database page for this entity, derived from id/namespace.

        Single source of truth — flows to CLI JSON, API, web UI and HTML
        report automatically via model_dump. Only https: URLs are returned;
        ``attrs["url"]`` stays as raw upstream data and is not safe to link.
        """
        # an explicit url recorded on the node wins (e.g. VEuPathDB
        # project-specific gene pages, OrthoMCL sequence_link) if it is https:
        explicit = self.attrs.get("url")
        if isinstance(explicit, str):
            try:
                parts = urlsplit(explicit)
                parts.port  # urlsplit validates the port only when it is read
            except ValueError:  # malformed host or port, e.g. "http://[broken"
                parts = None
            if (parts and parts.scheme == "https" and parts.hostname
                    and _HOST_RE.fullmatch(parts.hostname)):
                return explicit
        ns, nid = self.id_namespace, self.id
        if ":" in nid:
            prefix, _, rest = nid.partition(":")
        else:
            prefix, rest = "", nid
        if self.type == NodeType.GENE:
            if ns == "uniprot":
                return f"https://www.uniprot.org/uniprotkb/{rest}"
            if ns == "oma":
                return f"https://omabrowser.org/oma/info/{rest}"
            if ns == "veupathdb":
                return f"https://veupathdb.org/veupathdb/app/record/gene/{rest}"
            if ns == "kegg":
                return f"https://www.kegg.jp/entry/{rest}"
            gene_id = self.attrs.get("gene_id") or (rest if rest.isdigit() else None)
            if gene_id:
                return f"https://www.ncbi.nlm.nih.gov/gene/{gene_id}"
            return None
        if prefix == "assembly":
            return f"https://www.ncbi.nlm.nih.gov/datasets/genome/{rest}/"
        if prefix == "taxon":
            return f"https://www.ncbi.nlm.nih.gov/Taxonomy/Browser/wwwtax.cgi?id={rest}"
        if prefix == "go":
            return f"https://www.ebi.ac.uk/QuickGO/term/{rest}"
        if prefix == "kegg":
            return f"https://www.kegg.jp/entry/{rest}"
        if prefix == "domain":
            if ns == "pfam":
                return f"https://www.ebi.ac.uk/interpro/entry/pfam/{rest}"
            return f"https://www.ebi.ac.uk/interpro/entry/InterPro/{rest}"
        if prefix == "orthogroup":
            return f"https://orthomcl.org/orthomcl/app/record/group/{rest}"
        if prefix == "omclseq":
            return f"https://orthomcl.org/orthomcl/app/record/sequence/{rest}"
        if prefix == "dataset":
            if ns == "veupathdb":
                return f"https://veupathdb.org/veupathdb/app/record/dataset/{rest}"
            if rest.startswith("E-"):
                return f"https://www.ebi.ac.uk/gxa/experiments/{rest}"
            return f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={rest}"
        if prefix == "nuccore":
            return f"https://www.ncbi.nlm.nih.gov/nuccore/{rest}"
        if prefix == "protein":
            return f"https://www.ncbi.nlm.nih.gov/protein/{rest}"
        if prefix == "pubmed":
            return f"https://pubmed.ncbi.nlm.nih.gov/{rest}/"
        return None


class Edge(BaseModel):
    """A claim: subject --predicate--> object, with confidence + evidence.

    Confidence is two-band: 1.0 means asserted — an API states the edge
    or deterministic inference produced it (the how lives in evidence);
    sub-1.0 means JEV judged it (jev_question_id records the question).
    """

    subject: str
    predicate: str  # e.g. "is_a", "resolved_to", "in_organism", "in_assembly"
    object: str
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    # False means judging was attempted but failed (a JEV chunk error):
    # confidence carries no information and must not be read as "judged
    # irrelevant". Only API-derived candidates (never LLM-generated
    # claims, which are dropped unverified instead) enter the graph
    # unscored — see resolver._s5_expression.
    scored: bool = True
    probabilities: dict[str, float] = Field(default_factory=dict)
    jev_question_id: str = ""
    evidence: list[Evidence] = Field(default_factory=list)


class KnowledgeGraph(BaseModel):
    nodes: dict[str, Node] = Field(default_factory=dict)
    _stage_t: float = PrivateAttr(default_factory=time.monotonic)
    # (subject, predicate, object) -> Edge, kept in sync with the edges
    # list so add_edge dedups in O(1) instead of scanning every edge —
    # the scan made pub-dense resolves quadratic (~1.4k-edge median was
    # fine; 10k-edge genes were minutes of pure Python).
    _edge_index: dict[tuple[str, str, str], Edge] = PrivateAttr(
        default_factory=dict
    )
    edges: list[Edge] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, context: Any, /) -> None:
        self._reindex()

    def _reindex(self) -> None:
        self._edge_index = {
            (e.subject, e.predicate, e.object): e for e in self.edges
        }

    def add_node(self, node: Node) -> Node:
        """Insert or merge a node (later attrs enrich, don't clobber)."""
        existing = self.nodes.get(node.id)
        if existing is None:
            self.nodes[node.id] = node
            return node
        if node.label and not existing.label:
            existing.label = node.label
        if node.id_namespace and not existing.id_namespace:
            existing.id_namespace = node.id_namespace
        existing.attrs.update({k: v for k, v in node.attrs.items() if v is not None})
        return existing

    def add_edge(self, edge: Edge) -> Edge:
        """Insert an edge, or merge into one making the same claim.

        A (subject, predicate, object) triple names a single claim —
        repeats from different sources strengthen rather than restate
        it. Evidence entries union (each source link stays recorded),
        confidence keeps the max, and provenance fields come from the
        higher-confidence claim.
        """
        key = (edge.subject, edge.predicate, edge.object)
        existing = self._edge_index.get(key)
        if existing is not None:
            if edge.confidence > existing.confidence:
                existing.confidence = edge.confidence
                existing.probabilities = dict(edge.probabilities)
                existing.jev_question_id = edge.jev_question_id
                # Never copy scored=False onto a scored edge: a
                # never-judged duplicate must not erase an actual
                # verdict. (Today unscored edges always carry
                # confidence 0.0 and can't reach this branch, but
                # nothing enforces that invariant — don't rely on it.)
                if edge.scored:
                    existing.scored = True
            elif not existing.jev_question_id:
                existing.jev_question_id = edge.jev_question_id
            # a later scored judgment lifts an unscored edge even when
            # its confidence doesn't exceed the placeholder 0.0
            if edge.scored and not existing.scored:
                existing.scored = True
                existing.confidence = edge.confidence
                existing.probabilities = dict(edge.probabilities)
                existing.jev_question_id = edge.jev_question_id
            for ev in edge.evidence:
                # Evidence equality includes retrieved_at, which
                # always differs — compare the claim fields instead
                if not any(
                    ev.source == e.source
                    and ev.endpoint == e.endpoint
                    and ev.summary == e.summary
                    and ev.payload == e.payload
                    for e in existing.evidence
                ):
                    existing.evidence.append(ev)
            return existing
        self.edges.append(edge)
        self._edge_index[key] = edge
        return edge

    def mark_stage(self, name: str) -> None:
        """Record a completed pipeline stage and log it — the only
        progress signal while a resolve is in flight. Wall time lands
        in metadata["stage_times"] (stages stays a plain name list —
        report/web join it as strings)."""
        now = time.monotonic()
        if self._stage_t is not None:
            self.metadata.setdefault("stage_times", {})[name] = round(
                now - self._stage_t, 2
            )
        self._stage_t = now
        self.metadata.setdefault("stages", []).append(name)
        log.info("[%s] stage %s", self.metadata.get("input"), name)

    def filter_by_confidence(self, min_confidence: float) -> "KnowledgeGraph":
        """Drop edges below `min_confidence`, then nodes left with no edges.

        The root node (metadata['query'], falling back to
        metadata['input']) is always kept so the graph retains an
        anchor even when everything is filtered out.
        """
        if min_confidence <= 0:
            return self
        # Unscored edges carry confidence 0.0 as a placeholder, not a
        # judgment — dropping them is defensible (they can't meet any
        # threshold they were never measured against), but their
        # absence must not be silent: count them into warnings.
        n_unscored_dropped = sum(
            1
            for e in self.edges
            if not e.scored and e.confidence < min_confidence
        )
        keep = {
            x
            for e in self.edges
            if e.confidence >= min_confidence
            for x in (e.subject, e.object)
        }
        # resolve() writes both keys; graphs built by hand may set only
        # one — root on whichever exists so the graph keeps its anchor.
        keep.add(self.metadata.get("query") or self.metadata.get("input", ""))
        self.edges = [e for e in self.edges if e.confidence >= min_confidence]
        self._reindex()
        self.nodes = {k: v for k, v in self.nodes.items() if k in keep}
        if n_unscored_dropped:
            self.metadata.setdefault("warnings", []).append(
                f"filter: dropped {n_unscored_dropped} unscored edges "
                f"(never judged — fetch or JEV failure upstream) below "
                f"min-confidence {min_confidence}"
            )
        return self

    def to_json(self, path: str | Path) -> None:
        self.metadata["schema_version"] = SCHEMA_VERSION
        Path(path).write_text(self.model_dump_json(indent=2) + "\n")

    @classmethod
    def from_json(cls, path: str | Path) -> "KnowledgeGraph":
        data = json.loads(Path(path).read_text())
        version = (data.get("metadata") or {}).get("schema_version")
        if version is None:
            # unversioned graphs predate the versioned format — they are
            # v1 in everything but the stamp
            version = 1
            data.setdefault("metadata", {})["schema_version"] = 1
        if version > SCHEMA_VERSION:
            raise ValueError(
                f"graph schema v{version} is newer than this bionym "
                f"(supports up to v{SCHEMA_VERSION}) — upgrade bionym"
            )
        # migrations: version N -> N+1, applied in order. Empty while
        # v1 is current; the machinery exists so the first breaking
        # change is a function here, not a silent misread or a hard
        # pydantic failure.
        migrations: dict[int, Any] = {}
        while version < SCHEMA_VERSION:
            data = migrations[version](data)
            version += 1
        return cls.model_validate(data)
