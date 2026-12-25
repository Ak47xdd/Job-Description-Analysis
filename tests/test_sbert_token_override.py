import numpy as np
import pytest

from api.JobAnalyze.v2.token_override import (
    apply_token_matching_override,
    detect_exact_keyword_matches,
    detect_regex_fallback_matches,
    select_regex_fallback_labels,
    skill_is_explicitly_present,
)


def test_exact_tokens_are_case_insensitive():
    assert skill_is_explicitly_present("sql", "Experience with SQL and FastAPI.")
    assert skill_is_explicitly_present("fastapi", "Built services with FastAPI.")
    assert skill_is_explicitly_present("jmeter", "Performance testing with JMeter.")
    assert skill_is_explicitly_present("figma", "Designs created in Figma.")


def test_substrings_inside_words_do_not_match():
    assert not skill_is_explicitly_present("git", "GitHub Actions are required.")
    assert not skill_is_explicitly_present("sql", "SQLAlchemy is required.")
    assert not skill_is_explicitly_present("c", "Experience with cloud systems.")


def test_room_requires_android_or_kotlin_context():
    labels = ["Room"]

    assert detect_exact_keyword_matches(labels, "This role offers room to grow.") == []
    assert detect_exact_keyword_matches(labels, "Experience with Room persistence in Android.") == ["Room"]
    assert detect_exact_keyword_matches(labels, "Built a Kotlin app using Room.") == ["Room"]
    assert not skill_is_explicitly_present("Room", "The team has plenty of room to grow.")
    assert skill_is_explicitly_present("Room", "Android Room database experience.")


def test_exact_keyword_layer_detects_tools_but_not_abstract_skills():
    labels = ["python", "jmeter", "figma", "git", "fastapi", "system design", "agile development"]
    matches = detect_exact_keyword_matches(
        labels,
        "Use Python, JMeter, Figma, Git and FastAPI. Strong system design and agile development skills.",
    )
    assert matches == ["fastapi", "figma", "git", "jmeter", "python"]


def test_exact_matches_are_promoted_above_their_calibrated_threshold():
    labels = ["python", "jmeter", "figma", "git"]
    probabilities = np.array([0.91, 0.02, 0.03, 0.08], dtype=np.float32)
    thresholds = np.array([0.50, 0.65, 0.70, 0.60], dtype=np.float32)

    updated, matched = apply_token_matching_override(
        probabilities,
        labels,
        "JMeter, Figma and Git are explicitly required.",
        thresholds=thresholds,
    )

    assert matched == ["figma", "git", "jmeter"]
    assert updated[0] == probabilities[0]
    assert updated[1] > thresholds[1]
    assert updated[2] > thresholds[2]
    assert updated[3] > thresholds[3]
    assert np.all(updated <= 1.0)


def test_semantic_only_labels_are_not_forced_by_exact_layer():
    labels = ["system design", "agile development", "infrastructure operations"]
    probabilities = np.array([0.2, 0.3, 0.1], dtype=np.float32)
    thresholds = np.array([0.6, 0.6, 0.6], dtype=np.float32)

    updated, matched = apply_token_matching_override(
        probabilities,
        labels,
        "System design, agile development and infrastructure operations.",
        thresholds=thresholds,
    )

    assert matched == []
    assert np.array_equal(updated, probabilities)


def test_empty_or_unmatched_text_leaves_scores_unchanged():
    labels = ["python", "sql"]
    probabilities = np.array([0.42, 0.37], dtype=np.float32)

    updated, matched = apply_token_matching_override(
        probabilities,
        labels,
        "Experience with JavaScript.",
    )

    assert matched == []
    assert np.array_equal(updated, probabilities)



def test_rare_fallback_selects_disabled_and_zero_f1_rare_labels_only():
    labels = ["disabled_tool", "rare_zero_f1", "rare_working", "common_zero_f1", "system design"]
    payload = {
        "rare_support_cutoff": 5,
        "dataset_support": {
            "disabled_tool": 100,
            "rare_zero_f1": 3,
            "rare_working": 4,
            "common_zero_f1": 100,
            "system design": 1,
        },
        "labels": {
            "disabled_tool": {"status": "disabled", "best_f1": 0.0},
            "rare_zero_f1": {"status": "active", "best_f1": 0.0},
            "rare_working": {"status": "active", "best_f1": 0.25},
            "common_zero_f1": {"status": "active", "best_f1": 0.0},
            "system design": {"status": "disabled", "best_f1": 0.0},
        },
    }

    selected = select_regex_fallback_labels(labels, payload)

    assert selected == ["disabled_tool", "rare_zero_f1"]


def test_rare_fallback_requires_exact_explicit_skill_name():
    fallback_labels = ["jmeter", "fastapi", "sql"]
    assert detect_regex_fallback_matches(
        fallback_labels,
        "JMeter and FastAPI are required; SQLAlchemy is used elsewhere.",
    ) == ["fastapi", "jmeter"]



def test_vector_db_alias_and_high_signal_probability_boost():
    labels = ["mcp", "vectordb", "python"]
    probabilities = np.array([0.10, 0.10, 0.50], dtype=np.float32)
    thresholds = np.array([0.60, 0.55, 0.40], dtype=np.float32)

    updated, matched = apply_token_matching_override(
        probabilities,
        labels,
        "MCP and Vector DB are required.",
        thresholds=thresholds,
    )

    assert matched == ["mcp", "vectordb"]
    assert updated[0] >= thresholds[0]
    assert updated[1] >= thresholds[1]
    assert updated[0] > thresholds[0] + 0.15 - 1e-6
    assert updated[1] > thresholds[1] + 0.15 - 1e-6
    assert updated[2] == probabilities[2]


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("MCP", ["mcp"]),
        ("model context protocol", ["mcp"]),
        ("vectordb", ["vectordb"]),
        ("vector db", ["vectordb"]),
        ("vector database", ["vectordb"]),
        ("pgvector", ["vectordb"]),
    ],
)
def test_mcp_and_vector_database_aliases(phrase, expected):
    labels = ["mcp", "vectordb", "python"]
    assert detect_exact_keyword_matches(labels, f"Experience with {phrase}.") == expected


def test_high_signal_boost_can_be_disabled_with_zero_boost():
    labels = ["mcp"]
    probabilities = np.array([0.10], dtype=np.float32)
    thresholds = np.array([0.60], dtype=np.float32)

    updated, _ = apply_token_matching_override(
        probabilities,
        labels,
        "MCP",
        thresholds=thresholds,
        high_signal_boost=0.0,
    )

    assert updated[0] == pytest.approx(0.62, abs=1e-6)



def test_unmentioned_programming_languages_are_filtered_but_named_ones_remain():
    from api.JobAnalyze.v2.token_override import filter_unmentioned_programming_languages

    predictions = [
        ("java", 0.91),
        ("python", 0.88),
        ("go", 0.82),
        ("apis", 0.79),
        ("kubernetes", 0.75),
    ]
    filtered = filter_unmentioned_programming_languages(
        predictions,
        "Required: Java, REST APIs and Kubernetes. Good understanding of SQL.",
    )
    assert filtered == [
        ("java", 0.91),
        ("apis", 0.79),
        ("kubernetes", 0.75),
    ]


def test_programming_language_guard_accepts_explicit_go_token():
    from api.JobAnalyze.v2.token_override import filter_unmentioned_programming_languages

    assert filter_unmentioned_programming_languages(
        [("go", 0.8), ("python", 0.7)],
        "Experience developing services in Go.",
    ) == [("go", 0.8)]



def test_short_language_names_do_not_match_business_or_language_variants():
    from api.JobAnalyze.v2.token_override import (
        detect_exact_keyword_matches,
        filter_unmentioned_programming_languages,
    )

    labels = ["go", "r", "c", "c++", "c#"]
    text = "Own Go-To-Market strategy, collaborate with R&D, and build C# and C++ applications."
    assert detect_exact_keyword_matches(labels, text) == ["c#", "c++"]

    predictions = [
        ("go", 0.9),
        ("r", 0.8),
        ("c", 0.7),
        ("c++", 0.6),
        ("c#", 0.5),
    ]
    assert filter_unmentioned_programming_languages(predictions, text) == [
        ("c++", 0.6),
        ("c#", 0.5),
    ]


def test_short_language_names_are_kept_when_explicitly_named():
    from api.JobAnalyze.v2.token_override import (
        detect_exact_keyword_matches,
        filter_unmentioned_programming_languages,
    )

    labels = ["go", "r", "c"]
    text = "Experience with Go, R/Scala and C programming."
    assert detect_exact_keyword_matches(labels, text) == ["c", "go", "r"]
    assert filter_unmentioned_programming_languages(
        [("go", 0.9), ("r", 0.8), ("c", 0.7)],
        text,
    ) == [("go", 0.9), ("r", 0.8), ("c", 0.7)]



def test_go_and_r_language_mentions_survive_alongside_business_and_rd_phrases():
    from api.JobAnalyze.v2.token_override import filter_unmentioned_programming_languages

    predictions = [("go", 0.9), ("r", 0.8)]
    text = "Own Go-To-Market strategy and R&D; also build services in Go and R/Scala."
    assert filter_unmentioned_programming_languages(predictions, text) == predictions
