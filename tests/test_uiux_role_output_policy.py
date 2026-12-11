from api.JobAnalyze.v2.role_output_policy import apply_uiux_role_output_policy


def test_uiux_predictions_consolidate_research_and_ai_ml():
    vocab = ["UI/UX", "AI Tooling", "Research", "AI/ML", "Accessibility"]
    thresholds = [0.50, 0.40, 0.45, 0.55, 0.35]
    output = [
        ("Research", 0.91),
        ("AI/ML", 0.594),
        ("UI/UX", 0.505),
        ("Accessibility", 1.0),
    ]
    result = apply_uiux_role_output_policy(
        output,
        role="Senior UI/UX Designer",
        job_desc=(
            "Lead user research and use AI-powered workflows, Figma AI, "
            "ChatGPT and Claude."
        ),
        label_vocab=vocab,
        thresholds=thresholds,
    )
    labels = [label for label, _ in result]
    assert "Research" not in labels
    assert "AI/ML" not in labels
    assert "UI/UX" in labels
    assert "AI Tooling" in labels
    assert "Accessibility" in labels


def test_uiux_predictions_remove_unmentioned_technical_noise():
    vocab = ["UI/UX", "SQL", "APIs", "Statistical Analysis", "Copywriting"]
    thresholds = [0.50, 0.40, 0.40, 0.40, 0.35]
    output = [
        ("UI/UX", 0.505),
        ("SQL", 0.569),
        ("APIs", 0.397),
        ("Statistical Analysis", 0.454),
        ("Copywriting", 1.0),
    ]
    result = apply_uiux_role_output_policy(
        output,
        role="Senior UI/UX Designer",
        job_desc="Create polished interfaces and write UX copy.",
        label_vocab=vocab,
        thresholds=thresholds,
    )
    labels = [label for label, _ in result]
    assert "SQL" not in labels
    assert "APIs" not in labels
    assert "Statistical Analysis" not in labels
    assert "Copywriting" in labels


def test_explicit_api_and_sql_skills_are_preserved():
    vocab = ["UI/UX", "SQL", "APIs"]
    thresholds = [0.50, 0.40, 0.40]
    output = [("UI/UX", 0.505), ("SQL", 0.569), ("APIs", 0.397)]
    result = apply_uiux_role_output_policy(
        output,
        role="Senior UI/UX Designer",
        job_desc="Integrate REST APIs and query data with SQL.",
        label_vocab=vocab,
        thresholds=thresholds,
    )
    labels = [label for label, _ in result]
    assert "SQL" in labels
    assert "APIs" in labels


def test_non_uiux_roles_are_unchanged():
    output = [("Research", 0.91), ("SQL", 0.569)]
    result = apply_uiux_role_output_policy(
        output,
        role="Senior Data Analyst",
        job_desc="Analyze business data.",
        label_vocab=["Research", "SQL", "UI/UX", "AI Tooling"],
        thresholds=[0.4, 0.4, 0.5, 0.4],
    )
    assert result == output
