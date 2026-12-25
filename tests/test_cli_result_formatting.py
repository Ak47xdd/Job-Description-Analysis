from cli.tui import format_skill_result_line


def test_skill_result_line_preserves_long_labels_and_separates_columns():
    label = "Cross-Functional Collaboration"

    rendered = format_skill_result_line(label, 0.875, label_width=36, bar_width=20)

    assert label in rendered
    assert "   " in rendered
    assert "87.5%" in rendered
    assert "Cross-Functional Colla " not in rendered


def test_skill_result_line_keeps_short_labels_aligned():
    rendered = format_skill_result_line("Python", 0.5, label_width=36, bar_width=20)

    assert rendered.startswith("Python" + " " * 30 + "   ")
    assert "50.0%" in rendered
