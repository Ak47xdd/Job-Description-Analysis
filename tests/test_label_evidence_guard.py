import pytest

from api.JobAnalyze.v2.label_evidence_guard import (
    filter_unsupported_broad_labels,
    has_label_evidence,
)


@pytest.mark.parametrize(
    "description",
    [
        "We need advanced SQL and PostgreSQL experience.",
        "Experience with MySQL, SQLite and SQL Server.",
        "Strong T-SQL and PL/SQL development skills.",
    ],
)
def test_sql_label_requires_and_accepts_explicit_sql_family_evidence(description):
    assert has_label_evidence("SQL", description)


@pytest.mark.parametrize(
    "description",
    [
        "Maintain accurate financial records and prepare invoices.",
        "Build Android and iOS applications using Kotlin and Swift.",
        "Strong experience in branding, graphic design and Adobe tools.",
        "Healthcare program coordination and patient care operations.",
        "Experience with SQLAlchemy is preferred, but no SQL requirement is stated.",
    ],
)
def test_sql_label_is_suppressed_without_explicit_sql_evidence(description):
    assert not has_label_evidence("SQL", description)


@pytest.mark.parametrize(
    "description",
    [
        "Perform statistical analysis and hypothesis testing.",
        "Strong statistical foundations and regression analysis.",
        "Apply statistical methods to uncover trends and anomalies.",
        "Use probability distributions and statistical modelling.",
    ],
)
def test_statistical_analysis_accepts_explicit_statistical_evidence(description):
    assert has_label_evidence("Statistical Analysis", description)


@pytest.mark.parametrize(
    "description",
    [
        "Prepare financial models, forecasts and budgets.",
        "Coordinate recruitment, onboarding and employee relations.",
        "Design mobile applications and integrate backend APIs.",
        "Create visual concepts for branding and advertising campaigns.",
        "Analyze operational efficiency and improve patient services.",
    ],
)
def test_statistical_analysis_is_suppressed_without_statistical_evidence(description):
    assert not has_label_evidence("Statistical Analysis", description)


@pytest.mark.parametrize(
    "description",
    [
        "Experience in AI/ML and deep learning.",
        "Machine learning pipelines and artificial intelligence systems.",
        "Exposure to NLP, LLMs and Generative AI.",
        "Support AI-enabled workflows and AI-related business requirements.",
        "Build agentic AI applications.",
    ],
)
def test_ai_ml_accepts_explicit_ai_domain_evidence(description):
    assert has_label_evidence("AI/ML", description)


@pytest.mark.parametrize(
    "description",
    [
        "Develop enterprise Java applications on cloud infrastructure.",
        "Manage Android and iOS applications using Kotlin and Swift.",
        "Lead cybersecurity audits, vulnerability remediation and compliance.",
        "Create product roadmaps, supplier plans and marketing campaigns.",
        "Design mechanical components using SolidWorks and Creo.",
        "Teach English literature and classroom assessment.",
    ],
)
def test_ai_ml_is_suppressed_without_explicit_ai_domain_evidence(description):
    assert not has_label_evidence("AI/ML", description)


def test_guard_removes_only_unsupported_broad_labels():
    predictions = [
        ("SQL", 0.91),
        ("AI/ML", 0.88),
        ("Statistical Analysis", 0.84),
        ("Python", 0.82),
        ("Kubernetes", 0.79),
    ]

    result = filter_unsupported_broad_labels(
        predictions,
        "Build Android applications using Kotlin and Swift.",
    )

    assert result == [
        ("Python", 0.82),
        ("Kubernetes", 0.79),
    ]


def test_guard_preserves_explicit_labels_and_other_semantic_predictions():
    predictions = [
        ("SQL", 0.91),
        ("AI/ML", 0.88),
        ("Statistical Analysis", 0.84),
        ("Python", 0.82),
    ]

    result = filter_unsupported_broad_labels(
        predictions,
        "Use Python and SQL to perform statistical analysis and build machine learning models.",
    )

    assert result == predictions
