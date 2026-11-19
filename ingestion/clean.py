import re

SECRET_PATTERNS = [
    re.compile(r"(?i)(password|passwd|api[_-]?key|secret)\s*[:=]\s*[^\s]+"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]+"),
    re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
]

def clean_text(text: str) -> str:
    text = re.sub(r"(?is)<script.*?>.*?</script>", " ", text)
    text = re.sub(r"(?im)^\s*(cookie policy|privacy policy).*?$", " ", text)
    for pattern in SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
