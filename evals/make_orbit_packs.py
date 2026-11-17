"""Build Orbit evidence packs from the Suite-4 panel.

One directory per target under evals/orbit_packs/<id>/ containing:

  graph.json   — the KnowledgeGraph exactly as the Suite-4 grounded arm
                 resolves it (depth=6, propose+summarize except
                 refuse_expected targets).
  SUMMARY.md   — a digest an agent can skim first: outcome, resolved
                 identity, verified summary claims with quotes, and
                 node/edge counts. The raw graph stays available for
                 drill-down.

Resolves run under the SHARED evals/.cache so JEV/DB calls already paid
by Suites 3B/4 are reused.

  python evals/make_orbit_packs.py            # all targets
  python evals/make_orbit_packs.py --id ama1  # one target
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from bionym.clients.ncbi import NcbiClient  # noqa: E402
from bionym.clients.veupathdb import VEuPathDBClient  # noqa: E402
from bionym.jev import JevClient  # noqa: E402
from bionym.llm import LlmClient  # noqa: E402
from bionym.resolver import Resolver  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from grounding_metrics import build_pack_entry  # noqa: E402

PANEL = Path(__file__).parent / "data" / "ask_stratified_panel.yaml"
PACKS = Path(__file__).parent / "orbit_packs"
EVAL_CACHE = Path(__file__).parent / ".cache"
INDEX = Path(__file__).parent / "data" / "orbit_pack_index.json"


def write_index() -> None:
    """Offline: rebuild the committed pack index from existing packs.

    The 32MB of graph.json files are gitignored; the ~1MB index carries
    every field the metrics need (outcome, node ids, pack accessions,
    expected referent terms, verbatim quote audit) so
    summarize_paper.py reproduces on a fresh clone. Run this whenever
    packs are rebuilt or regenerated.
    """
    packs = {}
    for d in sorted(PACKS.iterdir()):
        gp = d / "graph.json"
        if not gp.exists():
            continue
        summary = (d / "SUMMARY.md").read_text() \
            if (d / "SUMMARY.md").exists() else ""
        packs[d.name] = build_pack_entry(
            json.loads(gp.read_text()), summary)
        print(f"[index] {d.name}: outcome={packs[d.name]['outcome']} "
              f"nodes={packs[d.name]['n_nodes']} "
              f"accs={len(packs[d.name]['pack_accessions'])} "
              f"quote_rate={packs[d.name]['quote_audit']['verbatim_rate']}",
              flush=True)
    if not packs:
        sys.exit(f"no packs found under {PACKS}")
    INDEX.write_text(json.dumps(
        {"generated_by": "evals/make_orbit_packs.py --write-index",
         "packs": packs}, indent=1))
    print(f"[done] wrote {INDEX} ({len(packs)} packs)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", help="only build the pack for this panel id")
    ap.add_argument("--write-index", action="store_true",
                    help="offline: write evals/data/orbit_pack_index.json "
                         "from existing packs, then exit")
    args = ap.parse_args()

    if args.write_index:
        write_index()
        return

    panel = yaml.safe_load(PANEL.read_text())["targets"]
    if args.id:
        panel = [t for t in panel if t["id"] == args.id]
        if not panel:
            sys.exit(f"no panel target with id {args.id!r}")

    shared = EVAL_CACHE / "shared"
    resolver = Resolver(
        jev=JevClient(cache_dir=shared),
        ncbi=NcbiClient(cache_dir=shared),
        veupathdb=VEuPathDBClient(cache_dir=shared),
        llm=LlmClient(cache_dir=shared),
    )

    for target in panel:
        ident = target["id"]
        out_dir = PACKS / ident
        out_dir.mkdir(parents=True, exist_ok=True)
        graph = resolver.resolve(
            ident, depth=6,
            propose=not target.get("refuse_expected"),
            summarize=not target.get("refuse_expected"),
        )
        graph.to_json(out_dir / "graph.json")
        (out_dir / "SUMMARY.md").write_text(_summary_md(ident, graph))
        print(f"[pack] {ident}: outcome={graph.metadata.get('outcome')} "
              f"nodes={len(graph.nodes)} edges={len(graph.edges)}",
              flush=True)


def _summary_md(ident: str, graph) -> str:
    """Skimmable digest of a resolved (or refused) graph."""
    md = graph.metadata
    lines = [
        f"# BioNym evidence pack: {ident}",
        "",
        f"- query: `{md.get('input', ident)}`",
        f"- outcome: **{md.get('outcome', 'unknown')}**",
        f"- nodes: {len(graph.nodes)}  edges: {len(graph.edges)}",
    ]
    anchor = md.get("anchor") or md.get("match") or {}
    if isinstance(anchor, dict) and anchor:
        lines.append(f"- resolved as: {anchor}")
    refused = md.get("outcome") == "refused"
    if refused:
        lines += [
            "",
            "BioNym could not confidently resolve this identifier to a",
            "single gene. Any answer should preserve that ambiguity",
            "rather than picking one referent.",
        ]
    summary = md.get("summary") or []
    if summary:
        lines += ["", "## Verified claims", ""]
        for i, item in enumerate(summary, 1):
            if not isinstance(item, dict):
                continue
            lines.append(f"{i}. {item.get('claim', '').strip()}")
            quote = (item.get("quote") or "").strip()
            if quote:
                lines.append(f"   > {quote}")
    lines += [
        "",
        "Full evidence graph: `graph.json` in this directory "
        "(nodes with attrs, edges with evidence/confidence).",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
