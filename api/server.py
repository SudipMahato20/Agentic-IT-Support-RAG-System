
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent.graph import app_graph


app = FastAPI(
    title="Agentic IT Support RAG",
    version="0.2.0"
)


# DEVELOPMENT ONLY:
# These groups are assigned by the server, not the API client.
#
# Before production deployment, replace this with groups
# obtained from authenticated SSO identity.
DEV_USER_GROUPS = ["employees"]


class AskRequest(BaseModel):
    question: str = Field(
        min_length=4,
        max_length=2000
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "Agentic IT Support RAG"
    }


@app.post("/ask")
def ask(request: AskRequest):

    try:

        result = app_graph.invoke({
            "question": request.question,
            "user_groups": DEV_USER_GROUPS.copy()
        })

        if result.get("escalate"):

            return {
                "status": "escalated",
                "message": (
                    "I could not verify a safe, reliable answer. "
                    "Please contact IT support."
                ),
                "reason": result.get("reason")
            }

        return {
            "status": "answered",
            "answer": result.get("answer"),
            "sources": [
                {
                    "title": doc.get("metadata", {}).get("title"),
                    "source": doc.get("metadata", {}).get("source")
                }
                for doc in result.get("docs", [])
            ],
            "judge": result.get("verdict")
        }

    except Exception:

        raise HTTPException(
            status_code=500,
            detail=(
                "The support assistant encountered "
                "an internal error."
            )
        )
