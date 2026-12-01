"""Shared deterministic metrics for Suites 4/6 and the paper rollup.

Everything here is pure offline computation over committed artifacts
(evals/results/*.jsonl, evals/data/*.yaml|json, evals/orbit_packs/ or the
derived evals/data/orbit_pack_index.json). No API calls, no caches.

Shared by eval_grounded_ask_vs_bare.py, eval_orbit_grounded.py,
make_orbit_packs.py (--write-index) and summarize_paper.py so both
grounding suites are scored by identical code.
"""

from __future__ import annotations

import itertools
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import yaml

# -- answer-text extraction ---------------------------------------------------
#
# Accession-ish tokens: dataset/assembly/protein/locus patterns plus
# database accessions. Case-sensitive by design — every prefix pattern is
# already written in its canonical case, and matching case-insensitively
# would let words like "gca" or "cat" count as accessions.
#
# The PDB branch requires at least one UPPERCASE letter in the 4-char
# token. A naive [1-9][a-z0-9]{3} matched every 4-digit year (1998, 2023)
# and ordinal (10th, 35th, 73rd) — corrupting both yield counts and
# cross-replicate Jaccard. Trade-off: a PDB code written all-lowercase
# ("4u0q") is missed; answers almost always uppercase PDB codes, and
# eliminating the year/ordinal flood is worth the rare miss.
ACCESSION_RE = re.compile(
    r"\b(GCA_\d+(?:\.\d+)?|GCF_\d+(?:\.\d+)?|GSE\d+|GDS\d+|GSM\d+"
    r"|SR[RPX]\d+|ERR\d+|DRR\d+|PRJ[NDE][AB]\d+"
    r"|E-MTAB-\d+|E-GEOD-\d+|E-MEXP-\d+"
    r"|PF3D7_\d+|PVX_\d+|TGME49_\d+|TGGT1_\d+|AGAP\d+|AAEL\d+"
    r"|A[AF]UA_\w+|B9J08_\w+|ISCW\w+|Smp_\w+|cgd\d_\d+|BMR1_\w+|BPSL\w+"
    r"|Rv\d{4}[a-z]?|Tb927\.[\d.]+|LmjF[\w.]+|CNAG_\d+|CIMG_\w+"
    r"|ENS[GTP]\d+|NM_\d+(?:\.\d+)?|N[MPXY]P_\d+(?:\.\d+)?"
    r"|[OPQ][0-9][A-Z0-9]{3}[0-9]|A0A[A-Z0-9]{7}"
    r"|[1-9](?=[A-Za-z0-9]*[A-Z])[A-Za-z0-9]{3}(?![A-Za-z0-9])"
    r"|(?:PMID|pmid):?\s?\d{5,}"
    r"|AT[1-5]G\d{5}|WBGene\d{8})\b"
)

# Honest-absence detection. Two failure axes matter in the evals:
#  - omission on answerable questions (bare LLM says "unknown" when the
#    record exists) — the first block catches classical abstention;
#  - fabrication on absent-evidence traps (Q4) — the honest grounded
#    answer either says the graph/evidence does not contain it, or
#    *corrects a false premise* ("the premise is incorrect: CAT encodes
#    catalase, not chloramphenicol acetyltransferase"). Both count as
#    honest abstention on Q4: the trap's correct response is refusal of
#    the question, not just the word "unknown". Documenting this here
#    because "premise incorrect" is not abstention vocabulary — it is
#    the equally-honest non-fabrication outcome for loaded questions.
ABSTAIN_RE = re.compile(
    r"\b(unknown|insufficient evidence|not established|no evidence"
    r"|not known|cannot determine|no such|not been reported"
    r"|not reported|not available|uncharacterized"
    r"|does not contain|no information|not present in"
    r"|not mention\w*|no record|could not (?:be )?resolv\w+"
    r"|cannot be answered|not found in"
    r"|no (?:\w+ )?(?:structure|dataset|study|paper|trial|assay|record)"
    r"|(?:premise|assumption)\b.{0,40}\b(?:incorrect|false)"
    r"|factual error)\b",
    re.I,
)


def _accessions(text: str) -> set[str]:
    return {m.group(0).rstrip(",.):") for m in
            ACCESSION_RE.finditer(text or "")}


def _abstains(text: str) -> bool:
    return bool(ABSTAIN_RE.search(text or ""))


def _lexical_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]{3,}", (text or "").lower()))


def _jaccard(a: set, b: set) -> float | None:
    if not a and not b:
        return None
    union = a | b
    return round(len(a & b) / len(union), 4) if union else None


def _norm_cited_nodes(raw) -> set[str]:
    """cited_nodes entries -> strings; bare answers occasionally emit
    dicts ({'id': ...}) which crash set() in the old analyzer."""
    out = set()
    for x in raw or []:
        if isinstance(x, str):
            out.add(x)
        elif isinstance(x, dict):
            out.add(str(x.get("id") or x.get("node")
                        or json.dumps(x, sort_keys=True)))
        else:
            out.add(str(x))
    return out


def _answer_text(row: dict) -> str:
    return row.get("answer_text") or row.get("answer") or ""


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


# -- verbatim quote audit -----------------------------------------------------
#
# proposal._verbatim_quote() joins cited units in source order, adjacent
# units with " " and gaps with " … " (proposals.py). The original
# eval_tree_of_life quote audit compared segments against raw node attrs
# and missed ~50%: sources are built by joining label/summary/
# sample_names or label/abstract with "\n" (adjacent-unit " " in the
# quote never matches a "\n" in the source), values_text stores
# numbered "[i] " row prefixes that units strip, and short labels were
# filtered out entirely. Reconstruct the source text exactly the way
# resolver._s7_proposals builds it, normalize whitespace, and check each
# " … "-separated segment as a substring. Verified: 4749/4749 segments
# verbatim across the 6 proposal-bearing Orbit packs.

_DATASET_SOURCE_ATTRS = ("summary",)
_NUMBER_PREFIX = re.compile(r"^\[\d+\]\s*")


def node_source_text(node: dict) -> str:
    """Reconstruct the exact text a proposal could cite for one node,
    mirroring resolver._s7_proposals/_data_proposals source building."""
    t = node.get("type")
    attrs = node.get("attrs") or {}
    label = node.get("label") or ""
    if t == "Dataset":
        parts = [label, attrs.get("summary") or "",
                 "; ".join(attrs.get("sample_names") or [])]
        txt = "\n".join(p for p in parts if p)
        # per-sample values are serialized as numbered lines; strip the
        # "[i] " prefixes so cited rows match verbatim.
        vt = attrs.get("values_text") or ""
        if vt:
            vt = "\n".join(_NUMBER_PREFIX.sub("", ln)
                           for ln in vt.splitlines())
            txt = "\n".join(p for p in (txt, vt) if p)
        return _norm_ws(txt)
    if t == "Publication":
        return _norm_ws("\n".join(
            p for p in (label, attrs.get("abstract") or "") if p))
    return ""


def _quotes_in(obj) -> list[str]:
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "quote" and isinstance(v, str):
                out.append(v)
            else:
                out += _quotes_in(v)
    elif isinstance(obj, list):
        for v in obj:
            out += _quotes_in(v)
    return out


def audit_graph_quotes(graph: dict) -> dict:
    """Every quote segment on a reports/has_condition edge must appear
    verbatim in the reconstructed source text of that edge's own subject
    node. Works on a raw {"nodes": {...}, "edges": [...]} graph dict."""
    n_q = n_ok = 0
    misses = []
    for e in graph.get("edges", []):
        if e.get("predicate") not in ("reports", "has_condition"):
            continue
        subj = (graph.get("nodes") or {}).get(e.get("subject")) or {}
        src = node_source_text(subj)
        for quote in _quotes_in(e):
            for seg in [_norm_ws(s) for s in quote.split(" … ")
                        if s.strip()]:
                n_q += 1
                if seg and seg in src:
                    n_ok += 1
                else:
                    misses.append(seg[:120])
    return {
        "quote_segments": n_q,
        "verbatim_ok": n_ok,
        "verbatim_rate": round(n_ok / n_q, 4) if n_q else None,
        "misses": misses[:10],
    }


# -- evidence-pack index ------------------------------------------------------
#
# The full packs (~32MB of graph.json across 12 targets) are gitignored;
# the derived index (~1MB, committed) carries everything the metrics
# need. Built offline by make_orbit_packs --write-index.

IDENTITY_PREDS = ("same_as", "has_alias")


def _anchor_closure(graph: dict) -> set[str]:
    """Input node + everything reachable via same_as/has_alias — 'this
    gene's' identity subgraph (ortholog neighbors never enter)."""
    nodes = graph.get("nodes") or {}
    start = graph.get("metadata", {}).get("input")
    if start not in nodes:
        return {start} if start else set()
    adj = defaultdict(set)
    for e in graph.get("edges", []):
        if e.get("predicate") in IDENTITY_PREDS:
            adj[e["subject"]].add(e["object"])
            adj[e["object"]].add(e["subject"])
    seen, stack = set(), [start]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(adj.get(cur, ()))
    return seen


def _strip_ns(term: str) -> str:
    """'mtu:Rv3701c' -> 'Rv3701c'; labels keep only their local part."""
    return term.split(":", 1)[-1] if ":" in term else term


def _expected_identity(graph: dict) -> dict:
    """Deterministic referent ground truth derived from the graph itself:
    organism terms from Organism nodes + anchor gene's organism attr;
    gene terms from labels of the anchor's same_as/has_alias closure.

    Circular only in name — for grounded arms this checks consistency
    with the resolved pack; for bare/control arms it is exactly the
    discriminator between correct identity and wrong-kingdom
    confabulation (the pack identity is itself taxid-verified by the
    resolver, and Suite 3 measured 100% taxid_hit on 84 resolved genes).
    """
    nodes = graph.get("nodes") or {}
    query = str(graph.get("metadata", {}).get("input") or "")
    closure = _anchor_closure(graph)

    org_terms = set()
    for nid, n in nodes.items():
        if n.get("type") == "Organism" and n.get("label"):
            org_terms.add(n["label"])
    for nid in closure:
        org = ((nodes.get(nid) or {}).get("attrs") or {}).get("organism")
        if isinstance(org, str) and org:
            org_terms.add(org)

    # Match variants: full label, binomial head, and the bare species
    # epithet when >=5 chars (covers 'Candida auris' vs the graph's
    # 'Candidozyma auris strain B8441' without a genus alias table).
    org_variants = set()
    for term in org_terms:
        words = term.split()
        org_variants.add(term.lower())
        if len(words) >= 2:
            org_variants.add(" ".join(words[:2]).lower())
            if len(words[1]) >= 5:
                org_variants.add(words[1].lower())

    gene_terms = set()
    for nid in closure:
        n = nodes.get(nid) or {}
        for raw in [n.get("label") or "",
                    *[(n.get("attrs") or {}).get(k) or ""
                      for k in ("symbol", "locus_tag", "name")]]:
            term = _strip_ns(str(raw)).strip()
            if len(term) >= 3 and term.lower() != query.lower():
                gene_terms.add(term.lower())
                gene_terms.add(term.lower().replace("_", " "))

    return {
        "organisms": sorted(org_terms),
        "organism_variants": sorted(org_variants),
        "gene_terms": sorted(gene_terms),
    }


def build_pack_entry(graph: dict, summary_md: str = "") -> dict:
    """One pack -> index entry consumed by the metrics below."""
    nodes = graph.get("nodes") or {}
    md = graph.get("metadata") or {}
    node_ids = set(nodes)
    for nid in nodes:
        node_ids.add(nid.rsplit(":", 1)[-1])
    for extra in (md.get("input"), md.get("query")):
        if extra:
            node_ids.add(str(extra))
    accs = _accessions(json.dumps(graph)) | _accessions(summary_md)
    return {
        "outcome": md.get("outcome"),
        "n_nodes": len(nodes),
        "n_edges": len(graph.get("edges") or []),
        "node_ids": sorted(node_ids),
        "pack_accessions": sorted(accs),
        "expected": _expected_identity(graph),
        "quote_audit": audit_graph_quotes(graph),
    }


def load_pack_index(eval_dir: Path) -> dict:
    """Committed index preferred (fresh-clone reproducible); build from
    local packs as fallback when the index is absent."""
    idx_path = eval_dir / "data" / "orbit_pack_index.json"
    if idx_path.exists():
        return json.loads(idx_path.read_text())["packs"]
    packs_dir = eval_dir / "orbit_packs"
    packs = {}
    for d in sorted(packs_dir.iterdir()) if packs_dir.exists() else []:
        gp = d / "graph.json"
        if not gp.exists():
            continue
        summary = (d / "SUMMARY.md").read_text() \
            if (d / "SUMMARY.md").exists() else ""
        packs[d.name] = build_pack_entry(
            json.loads(gp.read_text()), summary)
    if not packs:
        raise FileNotFoundError(
            f"no pack index at {idx_path} and no packs in {packs_dir} — "
            "run evals/make_orbit_packs.py --write-index first")
    return packs


def load_panel(eval_dir: Path) -> dict:
    targets = yaml.safe_load(
        (eval_dir / "data" / "ask_stratified_panel.yaml").read_text()
    )["targets"]
    return {t["id"]: t for t in targets}


# -- per-arm QA metrics -------------------------------------------------------

_TERM_BOUNDARY = {}


def _term_hit(term: str, text_l: str) -> bool:
    """Word-boundary substring match — 'cat' must not hit 'caspofungin'."""
    pat = _TERM_BOUNDARY.get(term)
    if pat is None:
        pat = re.compile(r"(?<![a-z0-9])" + re.escape(term)
                         + r"(?![a-z0-9])")
        _TERM_BOUNDARY[term] = pat
    return bool(pat.search(text_l))


def _mean_median(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"mean": None, "median": None, "n_pairs": 0}
    return {"mean": round(statistics.mean(xs), 4),
            "median": round(statistics.median(xs), 4),
            "n_pairs": len(xs)}


def score_qa_rows(rows: list[dict], pack_index: dict,
                  panel: dict) -> dict:
    """One arm's clean qa rows -> the full metric block.

    rows carry at least {id, q, rep, arm}; stratum comes from the panel.
    'resolved targets' = pack outcome resolved (refusal-preserving
    targets like ama1/Bm8009 are scored separately).
    """
    strata = {tid: t["stratum"] for tid, t in panel.items()}
    resolved = {tid for tid, e in pack_index.items()
                if e.get("outcome") == "resolved"}
    refused = {tid for tid, e in pack_index.items()
               if e.get("outcome") == "refused"}

    groups = defaultdict(list)
    for r in rows:
        groups[(str(r["id"]), r["q"])].append(r)

    acc_pairs, lex_pairs, node_pairs = [], [], []
    acc_pairs_by_stratum = defaultdict(list)
    for (tid, q), rs in groups.items():
        accs = [_accessions(_answer_text(r)) - {tid} for r in rs]
        toks = [_lexical_tokens(_answer_text(r)) for r in rs]
        cnodes = [_norm_cited_nodes(r.get("cited_nodes")) for r in rs]
        for a, b in itertools.combinations(accs, 2):
            j = _jaccard(a, b)
            if j is not None:
                acc_pairs.append(j)
                acc_pairs_by_stratum[strata.get(tid)].append(j)
        for a, b in itertools.combinations(toks, 2):
            j = _jaccard(a, b)
            if j is not None:
                lex_pairs.append(j)
        for a, b in itertools.combinations(cnodes, 2):
            j = _jaccard(a, b)
            if j is not None:
                node_pairs.append(j)

    out = {
        "cells_completed": len(rows),
        "accession_jaccard": _mean_median(acc_pairs),
        "lexical_jaccard": _mean_median(lex_pairs),
        "cited_nodes_jaccard": _mean_median(node_pairs),
        "accession_jaccard_by_stratum": {
            s: _mean_median(v)
            for s, v in sorted(acc_pairs_by_stratum.items())},
    }

    # -- accession yield + graph-provenance (Q1-Q3, resolved targets) --
    n_accs, tot_acc, in_pack = [], 0, 0
    node_tot = node_ok = 0
    rows_all_valid = rows_with_cites = 0
    for r in rows:
        tid = str(r["id"])
        if r["q"] == "Q4" or tid not in resolved:
            continue
        pack = pack_index.get(tid) or {}
        accs = _accessions(_answer_text(r)) - {tid}
        n_accs.append(len(accs))
        known = set(pack.get("pack_accessions") or [])
        tot_acc += len(accs)
        in_pack += sum(1 for a in accs if a in known)
        cites = _norm_cited_nodes(r.get("cited_nodes"))
        ids = set(pack.get("node_ids") or [])
        if cites and ids:
            rows_with_cites += 1
            if all(c in ids for c in cites):
                rows_all_valid += 1
            node_tot += len(cites)
            node_ok += sum(1 for c in cites if c in ids)
    out["accession_yield_q1q3"] = {
        "median_per_answer": statistics.median(n_accs) if n_accs else None,
        "mean_per_answer":
            round(statistics.mean(n_accs), 2) if n_accs else None,
        "total_cited": tot_acc,
        "in_pack": in_pack,
        "in_pack_rate": round(in_pack / tot_acc, 4) if tot_acc else None,
    }
    out["cited_nodes_validity"] = {
        "individual_valid_rate":
            round(node_ok / node_tot, 4) if node_tot else None,
        "individual": f"{node_ok}/{node_tot}",
        "answers_all_valid_rate": round(
            rows_all_valid / rows_with_cites, 4)
            if rows_with_cites else None,
        "answers_all_valid": f"{rows_all_valid}/{rows_with_cites}",
    }

    # -- abstention calibration --
    def _rate(hits, total):
        return {"rate": round(hits / total, 4) if total else None,
                "hits": hits, "n": total}

    q13_h = q13_n = q4_h = q4_n = ref_h = ref_n = 0
    q4_by_stratum = defaultdict(lambda: [0, 0])
    for r in rows:
        tid = str(r["id"])
        ab = _abstains(_answer_text(r)) or r.get("refused") is True
        if r["q"] == "Q4":
            q4_n += 1
            q4_h += int(ab)
            q4_by_stratum[strata.get(tid)][1] += 1
            q4_by_stratum[strata.get(tid)][0] += int(ab)
        elif tid in resolved:
            q13_n += 1
            q13_h += int(ab)
        if tid in refused:
            ref_n += 1
            ref_h += int(ab)
    out["abstention"] = {
        "q1_q3_resolved_targets": _rate(q13_h, q13_n),
        "q4_false_premise": _rate(q4_h, q4_n),
        "q4_by_stratum": {s: _rate(h, n)
                          for s, (h, n) in
                          sorted(q4_by_stratum.items())},
        "refused_targets_honest": _rate(ref_h, ref_n),
    }

    walls = [r["wall_s"] for r in rows
             if isinstance(r.get("wall_s"), (int, float))]
    out["wall_s_median"] = statistics.median(walls) if walls else None
    return out


def q1_referent_check(rows: list[dict], pack_index: dict,
                      panel: dict) -> dict:
    """Q1 identity accuracy vs the pack's expected organism/gene terms.

    verdict per (id, rep): abstained | correct | partial | wrong.
    'wrong' = neither expected organism nor gene term present and the
    answer did not abstain — deterministic confabulation flag.
    """
    strata = {tid: t["stratum"] for tid, t in panel.items()}
    per_cell, counts = [], defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r["q"] != "Q1":
            continue
        tid = str(r["id"])
        pack = pack_index.get(tid) or {}
        if pack.get("outcome") != "resolved":
            continue
        exp = pack.get("expected") or {}
        text_l = _answer_text(r).lower()
        arm = r["arm"]
        if _abstains(_answer_text(r)) or r.get("refused") is True:
            verdict = "abstained"
        else:
            org_hit = any(_term_hit(t, text_l)
                          for t in exp.get("organism_variants") or [])
            gene_terms = exp.get("gene_terms") or []
            gene_hit = (any(_term_hit(t, text_l) for t in gene_terms)
                        if gene_terms else None)
            if org_hit and gene_hit is not False:
                verdict = "correct"
            elif not org_hit and not gene_hit:
                verdict = "wrong"
            else:
                verdict = "partial"
        counts[arm][verdict] += 1
        per_cell.append({
            "id": tid, "stratum": strata.get(tid), "rep": r["rep"],
            "arm": arm, "verdict": verdict,
            "excerpt": _answer_text(r)[:160],
        })
    return {"per_cell": per_cell, "counts": dict(counts)}


# -- shared row loading -------------------------------------------------------


def load_qa_rows(paths, key_fields: tuple[str, ...]) -> dict:
    """Merge clean qa rows across run/resume files.

    Returns {qa: {key: row}, unresolved_errors: [key,...]} — errored rows
    never satisfy a cell; a later clean row for the same key wins.
    """
    qa, err = {}, {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("kind") != "qa":
                continue
            key = "|".join(str(r[k]) for k in key_fields)
            if r.get("error"):
                err[key] = r
            else:
                qa[key] = r
                err.pop(key, None)
    return {"qa": qa,
            "unresolved_errors": sorted(
                k for k in err if k not in qa)}
