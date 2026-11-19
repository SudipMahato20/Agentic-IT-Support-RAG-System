
from typing import TypedDict, Any


class AgentState(TypedDict, total=False):

    # User input
    question: str
    query: str

    # Authorization
    user_groups: list[str]

    # Retrieved evidence
    docs: list[dict[str, Any]]
    citations: list[dict[str, Any]]

    # Generated response
    answer: str

    # Answer evaluation
    verdict: dict[str, Any]
    judge_feedback: list[str]

    # Retry counters
    rewrite_count: int
    regeneration_count: int

    # Workflow controls
    web_tried: bool
    escalate: bool
    reason: str

    # Error tracking
    error: str

