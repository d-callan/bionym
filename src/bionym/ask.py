"""Ask-the-graph orchestration: classify -> slice -> LLM answers -> JEV scores.

The question is first bucketed into graph categories (JEV noul flags —
see questions/ask.CATEGORIES); the LLM and the judging JEV ask then see
only that slice, because whole-graph states overflow JEV's context.
When no category matches (`other`), the projection is the anchor
identity closure alone — still judged as usual, so completeness
correctly scores low.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from .graph import KnowledgeGraph
from .jev import JevClient, JevError, JevQuotaError
from .llm import LlmClient, LlmError
from .questions import ask as ask_q

log = logging.getLogger(__name__)

# Category noul >= this counts the question as "about" that category.
CAT_THRESHOLD = 0.5


def _categories(
    answers: dict[str, Any],
) -> tuple[list[str], dict[str, float]]:
    flags = {
        qid.removeprefix("cat_"): (v.get("noul") if isinstance(v, dict) else v)
        for qid, v in answers.items()
    }
    picked = [k for k, v in flags.items() if (v or 0) >= CAT_THRESHOLD]
    # stable order = CATEGORIES declaration order
    picked.sort(key=list(ask_q.CATEGORIES).index)
    return picked, flags


def _parse_payload(text: str) -> dict | None:
    """Strict JSON, else the outermost {...} span — models often wrap
    the payload in a ```json fence or add prose around it."""
    try:
        v = json.loads(text)
    except json.JSONDecodeError:
        try:
            v = json.loads(text[text.index("{"):text.rindex("}") + 1])
        except (json.JSONDecodeError, ValueError):
            return None
    return v if isinstance(v, dict) else None


def _llm_answer(
    llm: LlmClient, projection: dict, question: str, excerpt: bool
) -> tuple[str, list]:
    system, user = ask_q.build_answer_messages(
        json.dumps(projection), question, excerpt=excerpt
    )
    raw = llm.complete(system, user)
    payload = _parse_payload(raw)
    if payload is None:
        # model ignored the JSON contract — keep the prose, flag no cites
        return raw, []
    answer = payload.get("answer") or ""
    if isinstance(answer, str):
        # tolerate double-encoding: answer is itself a JSON string
        inner = _parse_payload(answer)
        if inner and isinstance(inner.get("answer"), str) and inner["answer"]:
            answer = inner["answer"]
    else:
        answer = json.dumps(answer)
    cited = payload.get("cited_nodes")
    return answer, cited if isinstance(cited, list) else []


def ask_graph(
    jev: JevClient,
    llm: LlmClient,
    question: str,
    graph: KnowledgeGraph,
) -> dict[str, Any]:
    """Answer `question` over `graph`; return answer + JEV scores."""
    if not llm.enabled:
        raise LlmError("LLM not configured (LLM_API_KEY/LLM_MODEL)")

    cls = jev.ask(
        ask_q.build_classify_state(question),
        ask_q.build_classify_questions(),
        stage="ask_classify",
    )
    categories, flags = _categories(cls)

    # `other` (no categories): the slice is just the anchor identity
    # closure — enough to ground "the graph resolved X to this gene"
    # and judged as usual (completeness correctly scores low).
    proj = ask_q.slice_graph(graph, categories, scores=flags)
    answer, cited = _llm_answer(llm, proj, question, excerpt=True)
    # Citation fidelity is checked deterministically against the FULL
    # graph — a cite to a real node outside the slice is still a real id.
    invalid = [c for c in cited if str(c) not in graph.nodes]
    fidelity = (len(cited) - len(invalid)) / len(cited) if cited else None
    # Each judge criterion embeds only the state it scores. Questions
    # sharing an identical state still batch into one jev.ask call; a
    # state that overflows JEV's cap then fails only its own group.
    states = ask_q.build_states(question, answer, proj, categories)
    questions = ask_q.build_questions()
    groups: dict[str, tuple[dict, list[str]]] = {}
    for qid, st in states.items():
        key = json.dumps(st, sort_keys=True)
        groups.setdefault(key, (st, []))[1].append(qid)
    try:
        answers: dict[str, dict] = {}
        for st, qids in groups.values():
            answers.update(
                jev.ask(st, {q: questions[q] for q in qids}, stage="ask")
            )
    except JevQuotaError:
        # Out of budget — an "unscored" flag would hide corruption.
        raise
    except JevError as e:
        # Judge failed after the answer was generated — keep the answer,
        # flag it unscored.
        return {
            "question": question,
            "answer": answer,
            "cited_nodes": cited,
            "invalid_cited_nodes": invalid,
            "categories": categories,
            "category_scores": flags,
            "edges_total": proj["edges_total"],
            "scored": False,
            "warning": f"JEV scoring failed ({e}) — answer returned unscored.",
            "scores": {"citation_fidelity": fidelity},
        }
    return {
        "question": question,
        "answer": answer,
        "cited_nodes": cited,
        "invalid_cited_nodes": invalid,
        "categories": categories,
        "category_scores": flags,
        "edges_total": proj["edges_total"],
        "scored": True,
        "warning": None,
        "scores": {
            "citation_fidelity": fidelity,
            **{
                k: (v.get("noul") if isinstance(v, dict) else v)
                for k, v in answers.items()
            },
        },
    }
