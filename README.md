# Agentic IT / Delivery Support RAG (starter)

## Setup
1. Use Python 3.11+.
2. `python -m venv .venv`
3. Activate it, then `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and set `OPENAI_API_KEY`.
5. Index the sample knowledge: `python -m ingestion.index`
6. Start the API: `uvicorn api.server:app --reload`
7. Open `http://127.0.0.1:8000/docs` and call `POST /ask`.

## Important implementation notes
- This is an educational starter, not a production-ready enterprise system.
- The sample source connector loads local Markdown only. Add Confluence, SharePoint and Jira connectors using service identities and source-native ACLs.
- The demo metadata uses a simple CSV ACL field. Production ACLs must be canonical, identity-provider-backed, and enforced in the vector and keyword query before content is returned. Never trust `user_groups` supplied directly by an unauthenticated client; derive them from verified SSO claims.
- BM25 is loaded in process from the Chroma collection. For production, persist a versioned sparse index and keep it synchronized with the vector index.
- The current web fallback is deliberately not wired in. Add it only after query redaction, allowlist enforcement, result validation, and external-source labeling are implemented.
- Jira/ServiceNow escalation is a stub. Do not tell users a ticket exists until the API confirms creation.
- Add prompt-injection tests, secret scanning, human-reviewed judge calibration, audit logs, rate limits, and observability before production.
- The sample graph retries retrieval after rewriting and regenerates after judge failure. Tune retry policy and add a strict total-step/time budget.
