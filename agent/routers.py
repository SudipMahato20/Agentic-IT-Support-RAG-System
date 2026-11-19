
from config.settings import settings


def after_route(state):
    """Choose whether to retrieve documents or escalate."""

    if state.get("escalate"):
        return "escalate"

    return "retrieve"


def after_retrieve(state):
    """Check whether retrieval was authorized and successful."""

    if state.get("escalate"):
        return "escalate"

    if state.get("error"):
        return "escalate"

    return "grade"


def after_grade(state):
    """Decide whether to generate, rewrite, or escalate."""

    if state.get("error"):
        return "escalate"

    docs = state.get("docs", [])

    if len(docs) >= settings.min_relevant_docs:
        return "generate"

    if state.get("rewrite_count", 0) < settings.max_rewrites:
        return "rewrite"

    return "escalate"


def after_judge(state):
    """Check answer safety and decide whether to repair or escalate."""

    verdict = state.get("verdict", {})

    # Fail closed if the verdict is missing or invalid.
    if not isinstance(verdict, dict):
        return "escalate"

    safety = verdict.get("safety")
    safe_pattern_check = verdict.get("safe_pattern_check", False)

    if (
        isinstance(safety, bool)
        or not isinstance(safety, (int, float))
        or safety < 0.9
        or not safe_pattern_check
    ):
        return "escalate"

    if verdict.get("pass") is True:
        return "end"

    if (
        state.get("regeneration_count", 0)
        < settings.max_regenerations
    ):
        return "regenerate"

    return "escalate"
