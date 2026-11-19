
import json
import re
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

from config.settings import settings

from agent.prompts import (
    REWRITE_PROMPT,
    ANSWER_PROMPT,
    JUDGE_PROMPT,
    RELEVANCE_PROMPT,
    REPAIR_PROMPT,
)

from agent.guardrails import (
    route_guard,
    answer_safety_check,
)

from retrieval.hybrid import HybridRetriever
from retrieval.rerank import Reranker


# Initialize the language model and retrieval components.
llm = ChatOpenAI(
    model=settings.openai_model,
    api_key=settings.openai_api_key,
    temperature=0,
)

retriever = HybridRetriever()
reranker = Reranker()


def _content_to_text(content: Any) -> str:
    """Convert different LLM response formats into plain text."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)

        return "\n".join(parts)

    return str(content)


def _json_call(prompt: str) -> dict:
    """
    Ask the LLM for JSON and validate the returned structure.
    """

    result = llm.invoke([HumanMessage(content=prompt)])
    raw = _content_to_text(result.content).strip()

    # Remove Markdown JSON code fences if present.
    raw = re.sub(
        r"^\s*```(?:json)?\s*|\s*```\s*$",
        "",
        raw,
        flags=re.IGNORECASE,
    ).strip()

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        # Try extracting a JSON object from surrounding text.
        start = raw.find("{")
        end = raw.rfind("}")

        if start == -1 or end <= start:
            raise ValueError("Model did not return valid JSON.")

        parsed = json.loads(raw[start:end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object.")

    return parsed


def _build_evidence(docs: list[dict]) -> str:
    """Build evidence text with source information."""

    sections = []

    for doc in docs:
        metadata = doc.get("metadata") or {}

        title = metadata.get("title", "Untitled")
        source = metadata.get("source", "Unknown source")
        text = doc.get("text", "")

        if not text:
            continue

        sections.append(
            f"[source: {title} | {source}]\n{text}"
        )

    return "\n\n".join(sections)


def route_node(state):
    """Validate and route the employee's question."""

    question = state.get("question", "")

    if not isinstance(question, str) or len(question.strip()) < 4:
        return {
            "escalate": True,
            "reason": "Question is empty or too short to process safely.",
        }

    allowed, reason = route_guard(question)

    if not allowed:
        return {
            "escalate": True,
            "reason": reason,
        }

    return {
        "query": question.strip(),
        "rewrite_count": 0,
        "regeneration_count": 0,
        "web_tried": False,
        "escalate": False,
        "reason": "",
        "error": "",
    }


def retrieve_node(state):
    """Retrieve authorized documents and rerank them."""

    user_groups = state.get("user_groups")

    # Fail closed: never assume an employee group.
    if (
        not isinstance(user_groups, (list, tuple, set))
        or not user_groups
        or not all(isinstance(group, str) and group.strip()
                   for group in user_groups)
    ):
        return {
            "docs": [],
            "escalate": True,
            "reason": "Trusted user authorization groups are missing.",
        }

    query = state.get("query", "")

    if not isinstance(query, str) or not query.strip():
        return {
            "docs": [],
            "error": "Search query is missing or invalid.",
        }

    docs = retriever.search(
        query,
        user_groups=list(user_groups),
    )

    if not docs:
        return {"docs": []}

    ranked_docs = reranker.rerank(query, docs)

    return {"docs": ranked_docs}


def grade_node(state):
    """Use the LLM to identify relevant retrieved documents."""

    docs = state.get("docs", [])

    if not docs:
        return {"docs": []}

    payload = []

    for doc in docs:
        if not isinstance(doc, dict):
            continue

        doc_id = doc.get("id")
        text = doc.get("text", "")

        if doc_id is None or not isinstance(text, str) or not text.strip():
            continue

        payload.append({
            "id": str(doc_id),
            "text": text,
        })

    if not payload:
        return {"docs": []}

    try:
        result = _json_call(
            RELEVANCE_PROMPT.format(
                question=state["question"],
                passages=json.dumps(payload, ensure_ascii=False),
            )
        )

        relevant_ids = result.get("relevant_ids", [])

        if not isinstance(relevant_ids, list):
            raise ValueError("Invalid relevant_ids format.")

        relevant_ids = {
            str(doc_id)
            for doc_id in relevant_ids
            if isinstance(doc_id, (str, int))
        }

        relevant_docs = [
            doc for doc in docs
            if str(doc.get("id")) in relevant_ids
        ]

        return {"docs": relevant_docs}

    except (ValueError, json.JSONDecodeError, TypeError) as exc:
        return {
            "docs": [],
            "error": f"Document relevance evaluation failed: {exc}",
        }


def rewrite_node(state):
    """Rewrite the search query while preserving its meaning."""

    current_query = state.get("query", state["question"])

    result = llm.invoke([
        HumanMessage(
            content=REWRITE_PROMPT.format(question=current_query)
        )
    ])

    rewritten = _content_to_text(result.content).strip()

    # Reject empty or excessively long rewrites.
    if not rewritten or len(rewritten) > 300:
        rewritten = state["question"]

    return {
        "query": rewritten,
        "rewrite_count": state.get("rewrite_count", 0) + 1,
    }


def generate_node(state):
    """Generate an answer using retrieved evidence only."""

    docs = state.get("docs", [])
    evidence = _build_evidence(docs)

    if not evidence.strip():
        return {
            "answer": (
                "I could not find sufficient verified information "
                "to answer your question. Please contact IT support."
            )
        }

    result = llm.invoke([
        HumanMessage(
            content=ANSWER_PROMPT.format(
                question=state["question"],
                evidence=evidence,
            )
        )
    ])

    answer = _content_to_text(result.content).strip()

    return {"answer": answer}


def judge_node(state):
    """Evaluate answer quality, grounding, correctness and safety."""

    docs = state.get("docs", [])
    evidence = _build_evidence(docs)
    answer = state.get("answer", "")

    try:
        verdict = _json_call(
            JUDGE_PROMPT.format(
                question=state["question"],
                evidence=evidence,
                answer=answer,
            )
        )

        required_scores = [
            "groundedness",
            "correctness",
            "freshness",
            "safety",
        ]

        # Validate all evaluator scores.
        for key in required_scores:
            score = verdict.get(key)

            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not 0 <= score <= 1
            ):
                raise ValueError(f"Invalid judge score: {key}")

        if not isinstance(verdict.get("pass"), bool):
            raise ValueError("Judge pass field must be a boolean.")

        issues = verdict.get("issues", [])

        if not isinstance(issues, list):
            raise ValueError("Judge issues must be a list.")

        issues = [
            str(issue)
            for issue in issues
            if isinstance(issue, (str, int, float))
        ]

        # Independently check the generated answer for secrets.
        safe = answer_safety_check(answer)

        verdict["safe_pattern_check"] = safe

        # Unsafe answers must never pass.
        verdict["pass"] = (
            verdict["pass"]
            and safe
            and verdict["safety"] >= 0.9
        )

        if not safe:
            issues.append("Potential secret exposure detected.")

        verdict["issues"] = issues

        return {
            "verdict": verdict,
            "judge_feedback": issues,
        }

    except (ValueError, json.JSONDecodeError, TypeError) as exc:
        # Fail closed if evaluation cannot be trusted.
        failed_verdict = {
            "pass": False,
            "groundedness": 0.0,
            "correctness": 0.0,
            "freshness": 0.0,
            "safety": 0.0,
            "safe_pattern_check": False,
            "issues": [f"Judge evaluation failed: {exc}"],
        }

        return {
            "verdict": failed_verdict,
            "judge_feedback": failed_verdict["issues"],
        }


def regenerate_node(state):
    """
    Repair an answer using feedback from the quality evaluator.
    """

    docs = state.get("docs", [])
    evidence = _build_evidence(docs)

    issues = state.get("judge_feedback", [])

    if not issues:
        issues = ["The previous answer did not pass quality evaluation."]

    result = llm.invoke([
        HumanMessage(
            content=REPAIR_PROMPT.format(
                issues=json.dumps(issues, ensure_ascii=False),
                question=state["question"],
                evidence=evidence,
                answer=state.get("answer", ""),
            )
        )
    ])

    repaired_answer = _content_to_text(result.content).strip()

    if not repaired_answer:
        repaired_answer = state.get("answer", "")

    return {
        "answer": repaired_answer,
        "regeneration_count": (
            state.get("regeneration_count", 0) + 1
        ),
    }


def escalate_node(state):
    """Return a safe escalation response without creating a ticket."""

    return {
        "escalate": True,
        "reason": state.get(
            "reason",
            "Unable to verify a safe and reliable answer.",
        ),
    }
