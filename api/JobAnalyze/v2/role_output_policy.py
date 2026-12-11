"""Role-aware output consolidation for SBERT predictions.

Keep the shared vocabulary intact across job families. Apply these narrow
presentation rules only when the requested role is a UI/UX design role.
"""
from __future__ import annotations

import re


_UIUX_ROLE_RE = re.compile(r"\b(?:ui\s*/\s*ux|ux|user experience)\b", re.IGNORECASE)

_UIUX_RESEARCH_EVIDENCE = re.compile(
    r"\b(?:user research|ux research|user experience research|research synthesis|"
    r"usability research|user interviews)\b",
    re.IGNORECASE,
)
_AI_TOOLING_EVIDENCE = re.compile(
    r"\b(?:ai[- ]powered workflows?|ai[- ]accelerated|ai tools?|ai technologies|"
    r"generative ai|chatgpt|claude|midjourney|lovable|relume|figma ai)\b"
    r"|\bv0\b",
    re.IGNORECASE,
)

# These predictions are not relevant to a UI/UX Designer JD unless the JD
# explicitly mentions the corresponding skill. This is a precision guard,
# not a global deletion from the taxonomy.
_EXPLICIT_EVIDENCE = {
    "sql": re.compile(
        r"\b(?:sql|mysql|postgres(?:ql)?|sqlite|sql server|mssql|nosql)\b",
        re.IGNORECASE,
    ),
    "apis": re.compile(
        r"\b(?:apis?|application programming interfaces?|rest(?:ful)? apis?)\b",
        re.IGNORECASE,
    ),
    "statistical analysis": re.compile(
        r"\b(?:statistical analysis|statistical methods?|statistical modelling|"
        r"statistical modeling|hypothesis testing|regression analysis)\b",
        re.IGNORECASE,
    ),
}


def apply_uiux_role_output_policy(
    output: list[tuple[str, float]],
    *,
    role: str,
    job_desc: str,
    label_vocab: list[str],
    thresholds,
) -> list[tuple[str, float]]:
    """Consolidate noisy predictions for UI/UX roles using existing labels.

    - Research is folded into UI/UX only when user-research evidence exists.
    - AI/ML is folded into AI Tooling only when AI-tool/workflow evidence exists.
    - SQL, APIs and Statistical Analysis are suppressed unless explicitly named.
    - Independent competencies such as Accessibility, Copywriting,
      Documentation and Cross-Functional Collaboration are preserved.
    """
    if not _UIUX_ROLE_RE.search(str(role or "")):
        return output

    text = str(job_desc or "")
    scores = {str(label).casefold(): float(score) for label, score in output}
    display_names = {str(label).casefold(): str(label) for label in label_vocab}
    label_indices = {str(label).casefold(): index for index, label in enumerate(label_vocab)}

    def consolidate(source: str, target: str, evidence: re.Pattern) -> None:
        source_key = source.casefold()
        target_key = target.casefold()
        if source_key not in scores or not evidence.search(text):
            return

        target_index = label_indices.get(target_key)
        if target_index is None:
            return

        target_threshold = float(thresholds[target_index])
        # A disabled target must not be re-enabled by this presentation layer.
        if target_threshold > 1.0:
            return

        # The target's own calibrated threshold is respected. The small margin
        # marks explicit evidence without reusing another label's probability.
        evidence_score = min(1.0, target_threshold + 0.01)
        scores[target_key] = max(scores.get(target_key, 0.0), evidence_score)
        scores.pop(source_key, None)

    consolidate("Research", "UI/UX", _UIUX_RESEARCH_EVIDENCE)
    consolidate("AI/ML", "AI Tooling", _AI_TOOLING_EVIDENCE)

    for label, evidence in _EXPLICIT_EVIDENCE.items():
        if label in scores and not evidence.search(text):
            scores.pop(label, None)

    return sorted(
        [
            (display_names.get(label, label), score)
            for label, score in scores.items()
        ],
        key=lambda item: -item[1],
    )
