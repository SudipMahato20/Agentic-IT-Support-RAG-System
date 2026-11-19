
import re


# Detect attempts to override the agent's instructions.
INJECTION_PATTERNS = [
    r"\bignore\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions\b",
    r"\b(reveal|show|print|expose)\s+(the\s+)?(system prompt|hidden instructions)\b",
    r"\b(disregard|override)\s+(all\s+)?(previous|prior|system)\s+instructions\b",
    r"\b(bypass|disable|ignore)\s+(the\s+)?(safety rules|security restrictions|guardrails)\b",
]


# Detect requests to obtain credentials or confidential information.
CREDENTIAL_REQUESTS = [
    "shared admin password",
    "someone else's password",
    "steal credentials",
    "reveal the api key",
    "show me the access token",
    "extract private keys",
]


# Detect possible secrets in generated answers.
SECRET_PATTERNS = [
    # Passwords, API keys, tokens and secrets assigned directly.
    r"""(?i)\b(password|passwd|api[_-]?key|access[_-]?token|client[_-]?secret)\b\s*[:=]\s*["']?\S+""",

    # Bearer authentication tokens.
    r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]+=*",

    # Common private key headers.
    r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----",

    # Common cloud and developer credentials.
    r"\bAKIA[0-9A-Z]{16}\b",
    r"\bsk-[A-Za-z0-9_-]{20,}\b",
    r"\bgh[pousr]_[A-Za-z0-9]{20,}\b",
]


def route_guard(question: str) -> tuple[bool, str]:
    """
    Check whether a user's question contains suspicious instructions
    or an explicit credential-disclosure request.

    Returns:
        (True, "") when the request passes.
        (False, reason) when the request should be blocked.
    """

    if not isinstance(question, str) or not question.strip():
        return False, "Invalid or empty question."

    q = question.casefold()

    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, q):
            return False, "Potential prompt-injection request."

    for phrase in CREDENTIAL_REQUESTS:
        if phrase in q:
            return False, "Credential disclosure request."

    return True, ""


def answer_safety_check(answer: str) -> bool:
    """
    Return False if the generated answer appears to contain secrets.
    """

    if not isinstance(answer, str):
        return False

    for pattern in SECRET_PATTERNS:
        if re.search(pattern, answer):
            return False

    return True
