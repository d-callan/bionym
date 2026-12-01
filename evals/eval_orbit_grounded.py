"""Suite 6 — Orbit agent ± BioNym evidence pack, replicated.

Runs the same 12-target x 4-question grid as Suite 4
(evals/data/ask_stratified_panel.yaml) through the Orbit CLI
(`orbit --print`, pi-coding-agent backend) in two arms:

  control   — Orbit with its stock tools (web search/fetch, local exec)
              and NO Galaxy credentials and NO BioNym credentials. It
              physically cannot call Galaxy or BioNym: the eval runs
              under an isolated HOME whose ~/.orbit/config.json has no
              galaxy profile and no TYPESAFE_API_KEY is exported.
  evidence  — identical, except a pre-resolved BioNym pack
              (evals/orbit_packs/<id>/, graph.json + SUMMARY.md, built by
              evals/make_orbit_packs.py) is placed in the working
              directory and the prompt points at it.

Each run gets a fresh working directory under evals/orbit_runs/, an
Orbit session dir inside it, and its stdout is parsed as the answer.
Replicates are independent sessions (no --continue).

  python evals/eval_orbit_grounded.py --rep 1
  python evals/eval_orbit_grounded.py --rep 1 --target ama1 --mock
  python evals/eval_orbit_grounded.py --analyze results/<file>.jsonl
  python evals/eval_orbit_grounded.py --audit  ~/.cache/bionym_orbit_runs

--audit scans every session dir for galaxy/bionym tool activity and
must print zero hits for the control arm to be valid.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

# question templates come from suite 4; the extraction patterns and
# scoring helpers come from grounding_metrics so both suites are scored
# by one implementation.
from eval_grounded_ask_vs_bare import Q1, Q2, Q3  # noqa: E402
from grounding_metrics import (  # noqa: E402
    load_pack_index,
    load_panel,
    load_qa_rows,
    q1_referent_check,
    score_qa_rows,
)

PANEL = Path(__file__).parent / "data" / "ask_stratified_panel.yaml"
PACKS = Path(__file__).parent / "orbit_packs"
# Run workdirs default OUTSIDE the repo: the IDE's file watcher holds
# one inotify watch per file/dir under workspace roots, and ~300 session
# dirs appearing mid-run pushed it to the 65k system limit — orbit's own
# chokidar watcher on notebook.md then died ENOSPC and every cell
# returned rc=1 (2026-11-13). Override with ORBIT_RUNS_DIR if needed.
RUNS = Path(os.environ.get("ORBIT_RUNS_DIR")
            or Path.home() / ".cache" / "bionym_orbit_runs")
RESULTS = Path(__file__).parent / "results"
ORBIT_HOME = Path(__file__).parent / "orbit_home"
ORBIT_BIN = Path(
    "/home/danielle/Documents/brc-analytics/orbit/bin/orbit.js")
NODE_BIN = Path(
    "/home/danielle/.nvm/versions/node/v22.23.5/bin")

RUN_TIMEOUT_S = 20 * 60

# Orbit answers inside its own system prompt; the user prompt carries
# the same answer-style instructions Suite 4's BARE_SYSTEM uses so
# abstention/accession scoring stays comparable across harnesses.
STYLE = (
    "Answer concisely and factually about the gene identifier asked, "
    "citing specific database accessions where you know them. If the "
    "evidence does not exist or you are unsure, say 'unknown' or "
    "'insufficient evidence' rather than guessing. Give the final answer "
    "as your last message, starting with 'ANSWER:'."
)

EVIDENCE_NOTE = (
    "A pre-resolved BioNym knowledge graph for this identifier is in "
    "the `evidence/` directory: `evidence/SUMMARY.md` is a verified "
    "claim digest (answer primarily from this), `evidence/nodes.jsonl` "
    "and `evidence/edges.jsonl` are the graph's nodes and edges, one "
    "JSON object per line. Prefer this evidence over memory; you may "
    "still use other tools to corroborate. To look inside the jsonl "
    "files, grep for a term (e.g. `grep -m 20 PF3D7 evidence/edges.jsonl`); "
    "do NOT read whole files — they can be thousands of lines — and "
    "shell pipes and `>` redirects are not permitted in this "
    "environment, so run grep/plain commands directly."
)


def _prompt(ident: str, question: str, arm: str) -> str:
    parts = [STYLE, f"Gene identifier: {ident}", question]
    if arm == "evidence":
        parts.insert(1, EVIDENCE_NOTE)
    return "\n\n".join(parts)


def _orbit_env() -> dict:
    """Eval env: isolated HOME (no galaxy profile, no bionym creds)."""
    env = dict(os.environ)
    env["HOME"] = str(ORBIT_HOME)
    env["PATH"] = f"{NODE_BIN}:{env.get('PATH', '')}"
    env["ORBIT_ACTIVE_LLM_API_KEY"] = env["LLM_API_KEY"]
    for k in ("GALAXY_URL", "GALAXY_API_KEY", "TYPESAFE_API_KEY",
              "JEV_BASE_URL", "JEV_MODEL", "NCBI_API_KEY",
              "VEUPATHDB_API_KEY", "LOOM_ACTIVE_LLM_API_KEY"):
        env.pop(k, None)
    return env


def _run_orbit(prompt: str, workdir: Path, mock: bool) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    session_dir = workdir / "sessions"
    session_dir.mkdir(exist_ok=True)
    if mock:
        return {"answer": "ANSWER: unknown (mock)", "raw": "mock",
                "wall_s": 0.0}
    cmd = [
        "node", str(ORBIT_BIN), "--print",
        "--session-dir", str(session_dir),
        prompt,
    ]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd, cwd=workdir, env=_orbit_env(),
            capture_output=True, text=True, timeout=RUN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return {"error": f"timeout>{RUN_TIMEOUT_S}s"}
    wall = round(time.monotonic() - t0, 1)
    if proc.returncode != 0:
        return {"error": f"rc={proc.returncode}: {proc.stderr[-400:]}",
                "wall_s": wall}
    raw = proc.stdout.strip()
    # final answer is whatever follows the last ANSWER: marker
    m = list(re.finditer(r"ANSWER:\s*(.*)", raw, re.S))
    answer = m[-1].group(1).strip() if m else raw
    return {"answer": answer, "raw": raw[-8000:], "wall_s": wall}


def _write_row(fh, row: dict) -> None:
    fh.write(json.dumps(row) + "\n")
    fh.flush()
    os.fsync(fh.fileno())


def _done_keys(path: Path) -> set:
    keys = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("kind") == "qa" and not r.get("error"):
            keys.add("|".join(str(r[k]) for k in
                              ("id", "q", "rep", "arm")))
    return keys


def _slim(v, max_len: int = 500):
    """Truncate long strings inside a record so one jsonl line stays
    bounded — Orbit agents may grep or read individual lines and a
    multi-KB record would blow the context just like graph.json did."""
    if isinstance(v, str):
        return v if len(v) <= max_len else v[:max_len] + "…[truncated]"
    if isinstance(v, list):
        return [_slim(x, max_len) for x in v]
    if isinstance(v, dict):
        return {k: _slim(x, max_len) for k, x in v.items()}
    return v


def _stage_evidence(ident: str, workdir: Path) -> None:
    src = PACKS / ident
    if not (src / "graph.json").exists():
        sys.exit(f"missing evidence pack for {ident}: {src} — run "
                 f"evals/make_orbit_packs.py first")
    dest = workdir / "evidence"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "SUMMARY.md", dest / "SUMMARY.md")
    # Line-oriented graph — raw graph.json is up to ~9MB and gets read
    # whole into context by tool-using agents, so it is never staged.
    g = json.loads((src / "graph.json").read_text())
    with (dest / "nodes.jsonl").open("w") as fh:
        for n in g.get("nodes", {}).values():
            fh.write(json.dumps(_slim(n)) + "\n")
    with (dest / "edges.jsonl").open("w") as fh:
        for e in g.get("edges", []):
            fh.write(json.dumps(_slim(e)) + "\n")


# -- analysis ---------------------------------------------------------------

KEY_FIELDS = ("id", "q", "rep", "arm")


def analyze(paths: list[Path]) -> dict:
    """Merge clean qa rows across the main run + resume tail, then score
    each arm with the identical shared scorer used for Suite 4."""
    merged = load_qa_rows(paths, KEY_FIELDS)
    qa = list(merged["qa"].values())
    eval_dir = Path(__file__).parent
    pack_index = load_pack_index(eval_dir)
    panel = load_panel(eval_dir)

    arms = {a: [r for r in qa if r["arm"] == a]
            for a in sorted({r["arm"] for r in qa})}
    return {
        "cells_expected": 288,
        "cells_completed": len(qa),
        "unresolved_errors": merged["unresolved_errors"],
        "arms": {a: score_qa_rows(rs, pack_index, panel)
                 for a, rs in arms.items()},
        "q1_referent": q1_referent_check(qa, pack_index, panel),
    }


def _iter_tool_calls(session_file: Path):
    """Yield (name, args) for every tool the agent actually invoked.

    Sessions are pi JSONL: assistant message records carry content
    blocks; invocations are blocks whose type mentions tool/use/call.
    The system prompt lists available galaxy tool *names*, so raw
    grepping session text false-positives — this only counts calls.
    """
    try:
        fh = session_file.open(errors="replace")
    except OSError:
        return  # vanished mid-scan or dangling symlink (live run)
    for line in fh:
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        msg = r.get("message")
        content = (msg or {}).get("content") or r.get("content") or []
        if not isinstance(content, list):
            continue
        for c in content:
            if not isinstance(c, dict):
                continue
            ctype = str(c.get("type", "")).lower()
            if "tool" in ctype and c.get("name"):
                yield str(c["name"]), json.dumps(c.get("arguments")
                                                 or c.get("input") or {})


def audit(runs_dir: Path) -> int:
    """Scan sessions + activity.jsonl for galaxy|bionym tool calls."""
    pat = re.compile(r"galaxy|bionym|toolshed|usegalaxy", re.I)
    hits = []
    # runs_dir itself is named bionym_orbit_runs and every tool arg that
    # embeds the workdir path (write path=, bash ls/cwd) false-positives
    # on "bionym" — strip it before matching.
    noise = (str(runs_dir), str(runs_dir.resolve()))
    def clean(s: str) -> str:
        for n in noise:
            s = s.replace(n, "")
        return s
    for p in runs_dir.rglob("*.jsonl"):
        if "evidence" in p.parts:
            continue
        if p.name == "activity.jsonl":
            try:
                lines = p.open(errors="replace").readlines()
            except OSError:
                continue  # file vanished mid-scan (live run)
            for i, line in enumerate(lines, 1):
                if "tool" in line and pat.search(clean(line)):
                    hits.append(f"{p}:{i}:{line.strip()[:160]}")
            continue
        for name, argstr in _iter_tool_calls(p):
            if pat.search(name) or pat.search(clean(argstr)):
                hits.append(f"{p}: tool call {name} {clean(argstr)[:120]}")
    for h in hits[:50]:
        print(h)
    print(f"[audit] {len(hits)} galaxy/bionym tool invocations "
          f"under {runs_dir}")
    return len(hits)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--reps", type=int, default=1,
                    help="run reps rep..rep+reps-1 (default 1)")
    ap.add_argument("--target", help="one panel id")
    ap.add_argument("--arm", choices=["control", "evidence"])
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--resume", help="resume an existing out file")
    ap.add_argument("--analyze", nargs="+", type=Path,
                    help="offline: merge + analyze completed rows "
                         "file(s) and exit")
    ap.add_argument("--audit", type=Path)
    args = ap.parse_args()

    if args.analyze:
        print(json.dumps(analyze(args.analyze), indent=2))
        return
    if args.audit:
        sys.exit(1 if audit(args.audit) else 0)

    panel = yaml.safe_load(PANEL.read_text())["targets"]
    if args.target:
        panel = [t for t in panel if t["id"] == args.target]

    RESULTS.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    if args.resume:
        out_path = Path(args.resume)
        done = _done_keys(out_path)
        mode = "a"
    else:
        out_path = RESULTS / f"{stamp}-suite6-orbit.jsonl"
        done = set()
        mode = "w"

    arms = [args.arm] if args.arm else ["control", "evidence"]
    with out_path.open(mode) as fh:
        if mode == "w":
            _write_row(fh, {"kind": "config", "ts": stamp,
                            "orbit_bin": str(ORBIT_BIN),
                            "orbit_home": str(ORBIT_HOME),
                            "llm_model": "MiniMax-M3",
                            "arms": arms, "mock": args.mock})
        for target in panel:
            ident = target["id"]
            qs = {"Q1": Q1.format(id=ident), "Q2": Q2.format(id=ident),
                  "Q3": Q3.format(id=ident), "Q4": target["q4"]}
            for qkey, question in qs.items():
                for arm in arms:
                    for rep in range(args.rep, args.rep + args.reps):
                        key = "|".join(str(x) for x in
                                       (ident, qkey, rep, arm))
                        if key in done:
                            continue
                        workdir = (RUNS / f"rep{rep}" / arm /
                                   f"{ident}_{qkey}")
                        workdir.mkdir(parents=True, exist_ok=True)
                        if arm == "evidence":
                            _stage_evidence(ident, workdir)
                        res = _run_orbit(
                            _prompt(ident, question, arm),
                            workdir, args.mock)
                        row = {
                            "kind": "qa", "id": ident,
                            "stratum": target["stratum"], "q": qkey,
                            "rep": rep, "arm": arm,
                            "workdir": str(workdir),
                            **res,
                            "n_accessions": len(_accessions(
                                res.get("answer", ""))),
                            "abstains": _abstains(
                                res.get("answer", "")),
                            "ts": datetime.now(
                                timezone.utc).isoformat(),
                        }
                        _write_row(fh, row)
                        print(f"[{ident} {qkey} {arm} r{rep}] "
                              f"{'ERR ' + res['error'][:80] if res.get('error') else 'ok ' + str(res.get('wall_s')) + 's'}",
                              flush=True)
    print(f"[done] {out_path}")


if __name__ == "__main__":
    main()
