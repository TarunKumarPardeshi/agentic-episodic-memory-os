"""Ebbinghaus temporal decay math and contradiction superseding engine."""

import math
import re
from datetime import datetime, timezone
from typing import Optional, Tuple

_RELATION_PATTERNS = [
    re.compile(r"\b(?P<subj>[A-Za-z0-9_-]+)\s+(?:lives?\s+in|relocated\s+to|moved\s+to)\s+(?P<obj>[A-Za-z0-9_\s-]+)", re.IGNORECASE),
    re.compile(r"\b(?P<subj>[A-Za-z0-9_-]+)\s+(?:works?\s+at|joined|employed\s+at)\s+(?P<obj>[A-Za-z0-9_\s-]+)", re.IGNORECASE),
    re.compile(r"\b(?P<subj>[A-Za-z0-9_-]+)\s+(?:prefers?|uses?)\s+(?P<obj>[A-Za-z0-9_\s-]+)", re.IGNORECASE),
    re.compile(r"\b(?P<subj>[A-Za-z0-9_-]+)\s+(?:role\s+is|title\s+is|is\s+a)\s+(?P<obj>[A-Za-z0-9_\s-]+)", re.IGNORECASE),
]

_PREDICATE_CANON = {
    "lives in": "location",
    "live in": "location",
    "relocated to": "location",
    "moved to": "location",
    "works at": "employer",
    "work at": "employer",
    "joined": "employer",
    "employed at": "employer",
    "prefers": "preference",
    "prefer": "preference",
    "uses": "tooling",
    "use": "tooling",
    "role is": "role",
    "title is": "role",
    "is a": "role",
}


def compute_retention(
    last_accessed_at: datetime,
    strength_hours: float,
    now: Optional[datetime] = None,
) -> float:
    """Calculate Ebbinghaus retention R = exp(-elapsed_hours / strength_hours)."""
    current = now or datetime.now(timezone.utc)
    if last_accessed_at.tzinfo is None:
        last_accessed_at = last_accessed_at.replace(tzinfo=timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)

    elapsed_hours = max(0.0, (current - last_accessed_at).total_seconds() / 3600.0)
    return math.exp(-elapsed_hours / max(strength_hours, 1e-6))


def extract_spo_triple(statement: str) -> Tuple[str, str, str]:
    """Parse lightweight (subject, predicate, object) structure for conflict checks."""
    cleaned = statement.strip().rstrip(".!?")
    lower = cleaned.lower()

    for pattern in _RELATION_PATTERNS:
        match = pattern.search(cleaned)
        if match:
            subj = match.group("subj").strip().lower()
            obj = match.group("obj").strip()
            matched_phrase = match.group(0).lower()
            predicate = "attribute"
            for phrase, canon in _PREDICATE_CANON.items():
                if phrase in matched_phrase:
                    predicate = canon
                    break
            return subj, predicate, obj

    words = lower.split()
    subj = words[0] if words else "entity"
    return subj, "assertion", cleaned
