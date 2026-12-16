"""Evidence gates for broad labels that are prone to semantic-prior leakage.

SBERT is useful for contextual skills, but several broad labels (notably SQL,
AI/ML and Statistical Analysis) can score highly from role/domain similarity
alone. These labels represent concrete technical requirements and are only
returned when the original job description contains direct supporting
evidence. Keep this policy deliberately narrow so contextual prediction for
other labels is not globally disabled.
"""
from __future__ import annotations

import re
from typing import Iterable

# Match complete terms/phrases, not substrings (e.g. "SQL" must not match
# "SQLAlchemy"; "AI" must not match "daily").
_LABEL_EVIDENCE: dict[str, re.Pattern[str]] = {
    "sql": re.compile(
        r"(?<![a-z0-9])(?:sql|mysql|postgres(?:ql)?|sqlite|"
        r"sql\s+server|mssql|t[- ]?sql|pl[/ ]sql)(?![a-z0-9])",
        re.IGNORECASE,
    ),
    "statistical analysis": re.compile(
        r"(?<![a-z0-9])(?:statistical(?:\s+(?:analysis|analyses|methods?|"
        r"modelling|modeling|inference|testing|techniques|expertise|"
        r"foundations?))?|"
        r"statistics|statistician|hypothesis\s+tests?|"
        r"regression\s+(?:analysis|modelling|modeling)|"
        r"probability\s+distributions?)(?![a-z0-9])",
        re.IGNORECASE,
    ),
    "ai/ml": re.compile(
        r"(?<![a-z0-9])(?:ai\s*/\s*ml|artificial\s+intelligence|"
        r"machine\s+learning|deep\s+learning|generative\s+ai|"
        r"genai|agentic\s+ai|large\s+language\s+models?|llms?|"
        r"natural\s+language\s+processing|nlp|computer\s+vision|neural\s+networks?|"
        r"ai[- ](?:enabled|powered|driven|related|based|assisted|accelerated|"
        r"tools?|workflows?|technologies|systems|applications?))(?![a-z0-9])|"
        r"(?<![a-z0-9])ml(?![a-z0-9])",
        re.IGNORECASE,
    ),
}


def has_label_evidence(label: str, job_description: str) -> bool:
    """Whether the raw JD explicitly supports a guarded broad label."""
    pattern = _LABEL_EVIDENCE.get(str(label or "").strip().casefold())
    if pattern is None:
        return True
    return bool(pattern.search(str(job_description or "")))


def filter_unsupported_broad_labels(
    predictions: Iterable[tuple[str, float]],
    job_description: str,
) -> list[tuple[str, float]]:
    """Remove unsupported SQL/AI-ML/statistics predictions; preserve all others."""
    return [
        (label, score)
        for label, score in predictions
        if has_label_evidence(label, job_description)
    ]
