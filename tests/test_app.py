"""Streamlit smoke, controls, empty-state and reset checks."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_app_opens_populated_without_exception() -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    app.run()
    assert not app.exception
    assert app.title[0].value == "Citation Galaxy"
    assert len(app.metric) == 4
    assert app.session_state["seed"] == 42
    assert app.session_state["cutoff_a"] == 2020
    labels = [button.label for button in app.button]
    assert "View Case Study" in labels
    assert "Reset to default scenario" in labels


def test_controls_and_reset_restore_default_scenario() -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    app.run()
    app.slider(key="cutoff_a").set_value(2019).run()
    assert app.session_state["cutoff_a"] == 2019
    assert not app.exception
    app.number_input(key="seed").set_value(43)
    app.selectbox(key="dataset_scale").set_value("Small · 60 papers × 6 years").run()
    assert app.session_state["seed"] == 43
    assert app.session_state["dataset_scale"] == "Small · 60 papers × 6 years"
    assert len(app.metric) == 4
    assert not app.exception
    app.button(key="default_scenario_main").click().run()
    assert app.session_state["seed"] == 42
    assert app.session_state["dataset_scale"] == "Default · 180 papers × 12 years"
    assert app.session_state["cutoff_a"] == 2020
    assert app.session_state["cutoff_b"] == 2025
    assert app.session_state["selected_paper"] == "P-002"
    assert not app.exception


def test_empty_topic_filter_has_helpful_state() -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    app.run()
    app.multiselect(key="topics").set_value([]).run()
    assert not app.exception
    assert any("No papers are visible" in warning.value for warning in app.warning)
