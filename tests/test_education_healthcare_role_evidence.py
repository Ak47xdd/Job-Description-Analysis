from api.JobAnalyze.v2.role_output_policy import apply_education_healthcare_role_evidence


LABELS = [
    "Communication",
    "Training",
    "Documentation",
    "Leadership",
    "Problem Solving",
    "Process Improvement",
    "Customer Service",
]


def test_english_teacher_recovers_explicit_education_competencies():
    description = """
    Teach English Language and Literature for IGCSE and AS/A Levels.
    Responsibilities include lesson planning, curriculum-aligned assessments,
    classroom materials, teaching strategies, monitoring and reporting student
    progress, feedback, collaboration, professional development, communication
    and classroom management.
    """
    result = apply_education_healthcare_role_evidence(
        [],
        role="English Teacher (IGCSE & AS/A Levels)",
        job_desc=description,
        label_vocab=LABELS,
    )

    assert {label for label, _ in result} == {
        "Training",
        "Communication",
        "Documentation",
    }
    assert all(score == 1.0 for _, score in result)


def test_healthcare_administrator_recovers_explicit_operational_competencies():
    description = """
    Manage healthcare programs, ensure regulatory compliance, coordinate staff,
    improve operational efficiency and patient care, provide leadership,
    demonstrate teamwork and service delivery, and apply problem solving.
    """
    result = apply_education_healthcare_role_evidence(
        [],
        role="Healthcare Administrator",
        job_desc=description,
        label_vocab=LABELS,
    )

    assert {label for label, _ in result} == {
        "Leadership",
        "Problem Solving",
        "Process Improvement",
    }
    assert all(score == 1.0 for _, score in result)


def test_role_evidence_does_not_activate_for_unrelated_roles():
    description = "Teaching, lesson planning, communication and problem solving."
    original = [("Python", 0.82)]
    result = apply_education_healthcare_role_evidence(
        original,
        role="Software Engineer",
        job_desc=description,
        label_vocab=LABELS,
    )

    assert result == original


def test_teacher_role_does_not_receive_labels_without_matching_evidence():
    result = apply_education_healthcare_role_evidence(
        [],
        role="English Teacher",
        job_desc="The school is hiring an experienced English teacher.",
        label_vocab=LABELS,
    )

    assert result == []
