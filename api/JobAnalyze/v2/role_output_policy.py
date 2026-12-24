"""Role-aware output consolidation for SBERT predictions.

Keep the shared vocabulary intact across job families. Apply narrow
presentation rules only to matching UI/UX, Service Desk and Civil Engineer roles.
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


_SERVICE_DESK_ROLE_RE = re.compile(
    r"\b(?:service[ -]?desk|help[ -]?desk|it support|desktop support)\b",
    re.IGNORECASE,
)
_SQL_EVIDENCE = re.compile(
    r"\b(?:sql|mysql|postgres(?:ql)?|sqlite|sql server|mssql|nosql)\b",
    re.IGNORECASE,
)
_WINDOWS_EVIDENCE = re.compile(
    r"\b(?:windows(?:\s+(?:10|11))?|microsoft windows|windows os|operating systems?)\b",
    re.IGNORECASE,
)
_CHAT_EVIDENCE = re.compile(
    r"\b(?:chat|live chat|chat support|instant messaging)\b",
    re.IGNORECASE,
)


def apply_service_desk_role_output_policy(
    output: list[tuple[str, float]],
    *,
    role: str,
    job_desc: str,
    label_vocab: list[str],
    thresholds,
) -> list[tuple[str, float]]:
    """Consolidate Service Desk predictions without changing shared labels.

    Windows variants roll into the existing Operating Systems label and chat
    channels roll into Communication, but only when the JD contains evidence.
    SQL is removed unless the JD explicitly names a SQL technology.
    """
    if not _SERVICE_DESK_ROLE_RE.search(f"{role or ''} {job_desc or ''}"):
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
        if target_threshold > 1.0:
            return
        evidence_score = min(1.0, target_threshold + 0.01)
        scores[target_key] = max(scores.get(target_key, 0.0), evidence_score)
        scores.pop(source_key, None)

    consolidate("Windows", "Operating Systems", _WINDOWS_EVIDENCE)
    consolidate("Chat", "Communication", _CHAT_EVIDENCE)

    # Suppress unrelated SQL noise only when no SQL-family term is present.
    if "sql" in scores and not _SQL_EVIDENCE.search(text):
        scores.pop("sql", None)

    return sorted(
        [(display_names.get(label, label), score) for label, score in scores.items()],
        key=lambda item: -item[1],
    )

_CIVIL_ENGINEERING_ROLE_RE = re.compile(
    r"\b(?:senior\s+|junior\s+)?(?:civil|construction)\s+engineer\b",
    re.IGNORECASE,
)
_CONSTRUCTION_DELIVERY_EVIDENCE = re.compile(
    r"\b(?:civil construction|construction management|construction activities|"
    r"construction work|site supervision|site execution|project execution|"
    r"contractors?|subcontractors?|construction projects?)\b",
    re.IGNORECASE,
)
_QUALITY_EVIDENCE = re.compile(
    r"\b(?:qa\s*/?\s*qc|quality assurance|quality control|quality workmanship|"
    r"site inspections?|material testing|construction testing|testing and approvals?)\b",
    re.IGNORECASE,
)
_CIVIL_EXPLICIT_EVIDENCE = {
    "sql": re.compile(
        r"\b(?:sql|mysql|postgres(?:ql)?|sqlite|sql server|mssql|nosql)\b",
        re.IGNORECASE,
    ),
    "ai/ml": re.compile(
        r"\b(?:artificial intelligence|machine learning|deep learning|ai\s*/\s*ml)\b",
        re.IGNORECASE,
    ),
    "statistical analysis": re.compile(
        r"\b(?:statistical analysis|statistical methods?|statistical modelling|"
        r"statistical modeling|hypothesis testing|regression analysis)\b",
        re.IGNORECASE,
    ),
}


def apply_civil_engineering_role_output_policy(
    output: list[tuple[str, float]],
    *,
    role: str,
    job_desc: str,
    label_vocab: list[str],
    thresholds,
) -> list[tuple[str, float]]:
    """Collapse overlapping construction-delivery predictions for Civil Engineers.

    This is an output-only, role-scoped policy. It never changes shared labels
    or training targets: project-planning sublabels roll into the existing
    Construction Management label, while unrelated technical false positives
    are removed unless the JD explicitly names them.
    """
    if not _CIVIL_ENGINEERING_ROLE_RE.search(str(role or "")):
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
        # Never revive a target that calibration deliberately disabled.
        if target_threshold > 1.0:
            return
        evidence_score = min(1.0, target_threshold + 0.01)
        scores[target_key] = max(scores.get(target_key, 0.0), evidence_score)
        scores.pop(source_key, None)

    # These are overlapping parts/tools of construction project delivery,
    # not five independent competencies for this particular Civil Engineer JD.
    for source in ("Scheduling", "Ms Project", "Project Planning", "Budget Management", "Billing"):
        consolidate(source, "Construction Management", _CONSTRUCTION_DELIVERY_EVIDENCE)

    # Generic Testing is represented by the existing quality competency when
    # the JD discusses QA/QC, inspections or construction/material testing.
    consolidate("Testing", "Quality Engineering", _QUALITY_EVIDENCE)
    # If the quality parent is disabled by calibration, do not leave the vague
    # generic Testing label behind for this construction-quality context.
    if "testing" in scores and _QUALITY_EVIDENCE.search(text):
        scores.pop("testing", None)

    # Do not let broad technical labels leak into a civil-construction result
    # unless the JD explicitly asks for that technology/domain.
    for label, evidence in _CIVIL_EXPLICIT_EVIDENCE.items():
        if label in scores and not evidence.search(text):
            scores.pop(label, None)

    return sorted(
        [(display_names.get(label, label), score) for label, score in scores.items()],
        key=lambda item: -item[1],
    )

# Role-scoped recovery for two job families where broad semantic labels were
# disabled by calibration. These rules emit only existing taxonomy labels and
# require direct phrases in the original job description.
_EDUCATION_ROLE_RE = re.compile(
    r"\\b(?:english\\s+)?teacher\\b|\\b(?:educator|instructor)\\b",
    re.IGNORECASE,
)
_HEALTHCARE_ADMIN_ROLE_RE = re.compile(
    r"\\bhealthcare\\s+administrator\\b|\\bhealth\\s+care\\s+administrator\\b",
    re.IGNORECASE,
)

_EDUCATION_EVIDENCE = {
    "Training": re.compile(
        r"\\b(?:teach(?:ing)?|lesson\\s+planning|curriculum(?:[- ]aligned)?|"
        r"classroom\\s+instruction|instructional\\s+strategies|"
        r"professional\\s+development|learning\\s+outcomes)\\b",
        re.IGNORECASE,
    ),
    "Communication": re.compile(
        r"\\b(?:communication\\s+skills?|communicat(?:e|es|ed|ing)|"
        r"provide\\s+feedback|parent\\s+communication|student\\s+feedback|"
        r"collaborat(?:e|es|ed|ing|ion)|liais(?:e|ing))\\b",
        re.IGNORECASE,
    ),
    "Documentation": re.compile(
        r"\\b(?:document(?:ation|ing)?|maintain\\s+records?|"
        r"report(?:ing)?\\s+(?:on\\s+)?student\\s+progress|"
        r"progress\\s+reports?|assessment\\s+records?)\\b",
        re.IGNORECASE,
    ),
}

_HEALTHCARE_ADMIN_EVIDENCE = {
    "Leadership": re.compile(
        r"\\b(?:leadership|lead(?:ing)?\\s+(?:a\\s+)?team|"
        r"supervis(?:e|ing)\\s+(?:staff|teams?)|manage(?:ment)?\\s+of\\s+staff|"
        r"staff\\s+leadership)\\b",
        re.IGNORECASE,
    ),
    "Problem Solving": re.compile(
        r"\\b(?:problem[ -]solving|solve\\s+(?:complex\\s+)?problems?|"
        r"troubleshoot(?:ing)?)\\b",
        re.IGNORECASE,
    ),
    "Process Improvement": re.compile(
        r"\\b(?:process\\s+improvement|operational\\s+efficien(?:cy|t)|"
        r"improv(?:e|ing)\\s+(?:operational\\s+)?workflows?|"
        r"streamlin(?:e|ing)\\s+operations?)\\b",
        re.IGNORECASE,
    ),
    "Communication": re.compile(
        r"\\b(?:communication\\s+skills?|communicat(?:e|es|ed|ing)|"
        r"liais(?:e|ing)|coordinate\\s+with\\s+(?:staff|clinicians|teams?))\\b",
        re.IGNORECASE,
    ),
    "Documentation": re.compile(
        r"\\b(?:documentation|maintain\\s+(?:patient\\s+)?records?|"
        r"record[ -]keeping|reporting\\s+requirements?)\\b",
        re.IGNORECASE,
    ),
    "Customer Service": re.compile(
        r"\\b(?:customer\\s+service|patient\\s+(?:experience|satisfaction|relations?)|"
        r"patient[ -]centred\\s+service)\\b",
        re.IGNORECASE,
    ),
}


def apply_education_healthcare_role_evidence(
    output: list[tuple[str, float]],
    *,
    role: str,
    job_desc: str,
    label_vocab: list[str],
) -> list[tuple[str, float]]:
    """Recover directly evidenced existing labels for education/healthcare roles.

    Only explicit evidence phrases activate a label, and only for the matching
    role family. A 1.0 score is used as a deterministic-evidence marker, in
    line with the existing exact-keyword fallback; this is not an SBERT score.
    """
    role_text = str(role or "")
    description = str(job_desc or "")
    if _EDUCATION_ROLE_RE.search(role_text):
        evidence_map = _EDUCATION_EVIDENCE
    elif _HEALTHCARE_ADMIN_ROLE_RE.search(role_text):
        evidence_map = _HEALTHCARE_ADMIN_EVIDENCE
    else:
        return output

    available = {str(label).casefold(): str(label) for label in label_vocab}
    scores = {str(label).casefold(): float(score) for label, score in output}
    for label, pattern in evidence_map.items():
        key = label.casefold()
        canonical = available.get(key)
        if canonical and pattern.search(description):
            scores[key] = max(scores.get(key, 0.0), 1.0)

    return [
        (available.get(label, label), score)
        for label, score in scores.items()
    ]

