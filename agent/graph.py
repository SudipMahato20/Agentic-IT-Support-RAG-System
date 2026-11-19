
from langgraph.graph import StateGraph, END

from agent.state import AgentState

from agent.nodes import (
    route_node,
    retrieve_node,
    grade_node,
    rewrite_node,
    generate_node,
    judge_node,
    regenerate_node,
    escalate_node,
)

from agent.routers import (
    after_route,
    after_retrieve,
    after_grade,
    after_judge,
)


def build_graph():
    graph = StateGraph(AgentState)

    # Register workflow nodes.
    graph.add_node("route", route_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("generate", generate_node)
    graph.add_node("judge", judge_node)
    graph.add_node("regenerate", regenerate_node)
    graph.add_node("escalate", escalate_node)

    # Starting point.
    graph.set_entry_point("route")

    # Route the question.
    graph.add_conditional_edges(
        "route",
        after_route,
        {
            "retrieve": "retrieve",
            "escalate": "escalate",
        },
    )

    # Check retrieval result.
    graph.add_conditional_edges(
        "retrieve",
        after_retrieve,
        {
            "grade": "grade",
            "escalate": "escalate",
        },
    )

    # Grade retrieved documents.
    graph.add_conditional_edges(
        "grade",
        after_grade,
        {
            "generate": "generate",
            "rewrite": "rewrite",
            "escalate": "escalate",
        },
    )

    # Search again using rewritten query.
    graph.add_edge("rewrite", "retrieve")

    # Generate and evaluate answer.
    graph.add_edge("generate", "judge")

    # Decide whether to finish, repair, or escalate.
    graph.add_conditional_edges(
        "judge",
        after_judge,
        {
            "end": END,
            "regenerate": "regenerate",
            "escalate": "escalate",
        },
    )

    # Send repaired answer back for evaluation.
    graph.add_edge("regenerate", "judge")

    # Escalation ends the workflow.
    graph.add_edge("escalate", END)

    return graph.compile()


app_graph = build_graph()
