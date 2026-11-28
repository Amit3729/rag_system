import re

_START_PATTERNS = [
    r"\bfill\s*(my\s*)?kyc\b",
    r"\bcomplete\s*(my\s*)?kyc\b",
    r"\bstart\s*(my\s*)?kyc\b",
    r"\bdo\s*(my\s*)?kyc\b",
    r"\bsubmit\s*(my\s*)?kyc\b",
    r"\bkyc\s*form\b",
    r"\bopen\s*kyc\b",
]

_VIEW_PATTERNS = [
    r"\bview\s*(my\s*)?kyc\b",
    r"\bshow\s*(me\s*)?(my\s*)?kyc\b",
    r"\bshow\s*(my\s*)?kyc\b",
    r"\bcheck\s*(my\s*)?kyc\b",
    r"^\s*my\s*kyc(?:\s+(detail|details|status|info|information))?\s*$",
    r"\bkyc\s*(detail|details|status|info|information)\b",
]


def _normalize(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def _match(text: str, patterns: list[str]) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


def detect_kyc_intent(message: str) -> dict:
    """
    Returns:
      {"intent": "start" | "view" | "none"}
    """
    candidate = _normalize(message)
    if not candidate:
        return {"intent": "none"}

    if _match(candidate, _START_PATTERNS):
        return {"intent": "start"}
    if _match(candidate, _VIEW_PATTERNS):
        return {"intent": "view"}
    if candidate == "kyc":
        return {"intent": "start"}
    return {"intent": "none"}
