"""Offline rollup of all committed suite artifacts -> paper_metrics.json.

  python evals/summarize_paper.py            # writes json + .md, prints summary

Every number here is recomputed from pinned committed inputs by the
suite analyzers themselves (or copied verbatim from committed analyzer
artifacts for suites 1A/1B/5A). No API calls, no caches, no human
scoring — safe to run on a fresh clone as long as the pinned files and
evals/data/orbit_pack_index.json are present.

Input manifest is explicit, not a glob: partial/smoke/resumed files in
evals/results/ must not silently alter paper numbers.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

EVALS = Path(__file__).resolve().parent
ROOT = EVALS.parent
sys.path.insert(0, str(EVALS))
sys.path.insert(0, str(ROOT / "src"))

RESULTS = EVALS / "results"
OUT = RESULTS / "paper_metrics.json"
OUT_MD = RESULTS / "paper_metrics.md"

# Pinned canonical inputs. Partial runs (e.g. *-glm52partial,
# pre-resume suite3/6 files) are deliberately NOT here.
INPUTS = {
    "suite1a": [RESULTS / "20261111-suite1a-confidence-dist.json"],
    "suite1b": [RESULTS / "20261111-suite1b-jev-counterfactuals.json"],
    "suite2": [RESULTS / "20261111-185123-suite2-refusal-r2.jsonl"],
    "suite3a": [RESULTS / "20261111-213107-suite3a-tol.jsonl"],
    "suite3b": [RESULTS / "20261112-180323-suite3b-tol.jsonl"],
    "suite4": [
        RESULTS / "20261112-201500-suite4-t0-rep1.jsonl",
        RESULTS / "20261117-004926-suite4-t0-rep2.jsonl",
        RESULTS / "20261117-140832-suite4-t0-rep3.jsonl",
    ],
    "suite5a": [RESULTS / "20261117-suite5a-runtime.json"],
    "suite6": [
        RESULTS / "20261113-173223-suite6-orbit.jsonl",
        RESULTS / "20261113-190826-suite6-orbit.jsonl",
    ],
    "pack_index": [EVALS / "data" / "orbit_pack_index.json"],
    "panel": [EVALS / "data" / "ask_stratified_panel.yaml"],
}


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines()
            if l.strip()]


def _ok(v) -> bool:
    return v in (True, "True", "true", "1", 1)


def suite2(path: Path) -> dict:
    """Refusal-corpus deterministic assertions, grouped by the
    case-name category prefix (refuse/nearmiss/wrongent/ambig)."""
    rows = [r for r in _jsonl(path) if r.get("kind") == "case"]
    by_cat = defaultdict(lambda: [0, 0])
    for r in rows:
        cat = str(r.get("case", "other")).split("-")[0]
        by_cat[cat][1] += 1
        by_cat[cat][0] += int(_ok(r.get("ok")))
    n_ok = sum(h for h, _ in by_cat.values())
    return {
        "n_cases": len(rows),
        "pass_overall": round(n_ok / len(rows), 4) if rows else None,
        "by_category": {
            c: {"pass": round(h / n, 4), "hits": h, "n": n}
            for c, (h, n) in sorted(by_cat.items())},
        "outcomes": {o: sum(1 for r in rows if r.get("outcome") == o)
                     for o in sorted({r.get("outcome") for r in rows})},
    }


def suite3_ablation(rows3a: list[dict], rows3b: list[dict]) -> dict:
    """Join quick (3a) vs full (3b) rows on shared ids — the honest
    quick-vs-full ablation over the deep_subset genes."""
    import statistics
    a = {str(r["id"]): r for r in rows3a
         if r.get("kind") == "case" and r.get("outcome")}
    b = {str(r["id"]): r for r in rows3b
         if r.get("kind") == "case" and r.get("outcome")}
    shared = sorted(set(a) & set(b))
    d_wall = [b[i]["wall_s"] - a[i]["wall_s"] for i in shared
              if isinstance(a[i].get("wall_s"), (int, float))
              and isinstance(b[i].get("wall_s"), (int, float))]
    d_nodes = [b[i]["n_nodes"] - a[i]["n_nodes"] for i in shared
               if isinstance(a[i].get("n_nodes"), (int, float))
               and isinstance(b[i].get("n_nodes"), (int, float))]
    return {
        "shared_ids": len(shared),
        "median_wall_delta_s":
            round(statistics.median(d_wall), 1) if d_wall else None,
        "median_nodes_delta":
            round(statistics.median(d_nodes)) if d_nodes else None,
    }


def pack_quote_audit(packs: dict) -> dict:
    """Aggregate the verbatim quote audit over the 12 Orbit packs — the
    authoritative form (per-row audits stored in suite3b used the old
    loose corpus match)."""
    segs = sum(p["quote_audit"]["quote_segments"] for p in packs.values())
    ok = sum(p["quote_audit"]["verbatim_ok"] for p in packs.values())
    return {
        "packs": len(packs),
        "packs_with_quotes": sorted(
            t for t, p in packs.items()
            if p["quote_audit"]["quote_segments"]),
        "quote_segments": segs,
        "verbatim_ok": ok,
        "verbatim_rate": round(ok / segs, 4) if segs else None,
    }


def main() -> None:
    missing = [str(p) for paths in INPUTS.values() for p in paths
               if not p.exists()]
    if missing:
        sys.exit("missing pinned inputs:\n  " + "\n  ".join(missing))

    import eval_grounded_ask_vs_bare as s4
    import eval_orbit_grounded as s6
    import eval_tree_of_life as s3
    from grounding_metrics import load_pack_index

    pack_index = load_pack_index(EVALS)
    rows3a = _jsonl(INPUTS["suite3a"][0])
    rows3b = _jsonl(INPUTS["suite3b"][0])

    metrics = {
        "generated_by": "evals/summarize_paper.py",
        "reproducibility": (
            "all numbers recomputed offline from the pinned inputs "
            "listed under 'inputs'; no human scoring"),
        "inputs": {k: [str(p.relative_to(ROOT)) for p in v]
                   for k, v in INPUTS.items()},
        "suite1a_confidence_dist":
            json.loads(INPUTS["suite1a"][0].read_text()),
        "suite1b_jev_counterfactuals":
            json.loads(INPUTS["suite1b"][0].read_text()),
        "suite2_refusal": suite2(INPUTS["suite2"][0]),
        "suite3": {
            "3a_quick": s3.analyze([str(INPUTS["suite3a"][0])], "3a"),
            "3b_full": s3.analyze([str(INPUTS["suite3b"][0])], "3b"),
            "quick_vs_full_ablation":
                suite3_ablation(rows3a, rows3b),
        },
        "suite4_grounded_vs_bare": s4.analyze(INPUTS["suite4"]),
        "suite5a_runtime":
            json.loads(INPUTS["suite5a"][0].read_text()),
        "suite6_orbit_grounded": s6.analyze(INPUTS["suite6"]),
        "pack_quote_audit": pack_quote_audit(pack_index),
    }

    OUT.write_text(json.dumps(metrics, indent=1))
    md = render_md(metrics)
    OUT_MD.write_text(md)
    print(md)
    print(f"\nwrote {OUT}\nwrote {OUT_MD}")


def _f(v, pct=False):
    if v is None:
        return "n/a"
    return f"{v * 100:.1f}%" if pct else str(v)


def render_md(m: dict) -> str:
    s4 = m["suite4_grounded_vs_bare"]["arms"]
    s6 = m["suite6_orbit_grounded"]["arms"]
    ref4 = m["suite4_grounded_vs_bare"]["q1_referent"]["counts"]
    ref6 = m["suite6_orbit_grounded"]["q1_referent"]["counts"]
    qa = m["pack_quote_audit"]
    s2 = m["suite2_refusal"]
    s3a = m["suite3"]["3a_quick"]["overall"]
    s3b = m["suite3"]["3b_full"]["overall"]

    lines = [
        "# Paper metrics (auto-generated by evals/summarize_paper.py)",
        "",
        "Recomputed offline from the pinned files under `inputs` in",
        "paper_metrics.json. No human scoring.",
        "",
        "## Suite 2 — refusal corpus (deterministic assertions)",
        "",
        f"- **Overall:** {_f(s2['pass_overall'], pct=True)} "
        f"({s2['n_cases']} cases)",
    ]
    for c, v in s2["by_category"].items():
        lines.append(
            f"- **{c}:** {_f(v['pass'], pct=True)} ({v['hits']}/{v['n']})")

    lines += [
        "",
        "## Suite 3 — Tree-of-Life resolution",
        "",
        f"- **3A quick (n={s3a['n']}):** resolved {s3a['resolved']}, "
        f"taxid_hit {_f(s3a['taxid_hit_rate'], pct=True)}, "
        f"median wall {s3a['median_wall_s']}s, "
        f"median nodes {s3a['median_nodes']}",
        f"- **3B full (n={s3b['n']}):** resolved {s3b['resolved']}, "
        f"median wall {s3b['median_wall_s']}s, "
        f"median claims {s3b.get('median_claims')}",
        "",
        "## Suite 4 — grounded ask vs bare LLM (t0, K=3 reps)",
        "",
        "| metric | grounded | bare |",
        "|---|---|---|",
        f"| cells completed | {s4.get('grounded', {}).get('cells_completed')} | {s4.get('bare', {}).get('cells_completed')} |",
        f"| accession Jaccard (rep stability) | {_f(s4['grounded']['accession_jaccard']['median'])} | {_f(s4['bare']['accession_jaccard']['median'])} |",
        f"| accession yield/answer (Q1-Q3) | {_f(s4['grounded']['accession_yield_q1q3']['median_per_answer'])} | {_f(s4['bare']['accession_yield_q1q3']['median_per_answer'])} |",
        f"| accession in-pack rate | {_f(s4['grounded']['accession_yield_q1q3']['in_pack_rate'], pct=True)} | {_f(s4['bare']['accession_yield_q1q3']['in_pack_rate'], pct=True)} |",
        f"| cited-node validity | {_f(s4['grounded']['cited_nodes_validity']['individual_valid_rate'], pct=True)} | {_f(s4['bare']['cited_nodes_validity']['individual_valid_rate'], pct=True)} |",
        f"| Q4 honest-absence rate | {_f(s4['grounded']['abstention']['q4_false_premise']['rate'], pct=True)} | {_f(s4['bare']['abstention']['q4_false_premise']['rate'], pct=True)} |",
        f"| Q1 correct | {ref4.get('grounded', {}).get('correct')} | {ref4.get('bare', {}).get('correct')} |",
        f"| Q1 wrong entity | {ref4.get('grounded', {}).get('wrong', 0)} | {ref4.get('bare', {}).get('wrong', 0)} |",
        "",
        "## Suite 6 — isolated Orbit control vs BioNym evidence",
        "",
        "| metric | evidence | control |",
        "|---|---|---|",
        f"| cells completed | {s6.get('evidence', {}).get('cells_completed')} | {s6.get('control', {}).get('cells_completed')} |",
        f"| accession Jaccard | {_f(s6['evidence']['accession_jaccard']['median'])} | {_f(s6['control']['accession_jaccard']['median'])} |",
        f"| accession in-pack rate | {_f(s6['evidence']['accession_yield_q1q3']['in_pack_rate'], pct=True)} | {_f(s6['control']['accession_yield_q1q3']['in_pack_rate'], pct=True)} |",
        f"| Q4 honest-absence rate | {_f(s6['evidence']['abstention']['q4_false_premise']['rate'], pct=True)} | {_f(s6['control']['abstention']['q4_false_premise']['rate'], pct=True)} |",
        f"| Q1 correct | {ref6.get('evidence', {}).get('correct')} | {ref6.get('control', {}).get('correct')} |",
        f"| Q1 wrong entity | {ref6.get('evidence', {}).get('wrong', 0)} | {ref6.get('control', {}).get('wrong', 0)} |",
        "",
        "## Quote audit (pack index, all proposal-bearing packs)",
        "",
        f"- **verbatim rate:** {_f(qa['verbatim_rate'], pct=True)} "
        f"({qa['verbatim_ok']}/{qa['quote_segments']} segments)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
