"""Offline loading and Streamlit smoke tests for the local dashboard."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.dashboard_data import load_dashboard_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_data_loads_existing_outputs_and_comparison():
    data = load_dashboard_data(PROJECT_ROOT / "outputs")

    assert len(data["matches"]) == 10_000
    assert len(data["misses"]) == 10_000
    assert len(data["baseline"]) == 20_000
    assert len(data["experimental"]) == 20_000
    assert len(data["comparison"]) == 20_000
    assert list(data["recommendations"].columns) == [
        "target", "action", "level", "score", "url_count", "sampled_count", "reason"
    ]
    assert data["feedback"].empty


def test_streamlit_app_starts_and_loads_local_outputs_without_http(monkeypatch):
    import requests

    def block_http(*args, **kwargs):
        raise AssertionError("The offline dashboard must not make HTTP requests")

    monkeypatch.setattr(requests.sessions.Session, "request", block_http)
    app_path = PROJECT_ROOT / "dashboard" / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=60)

    assert not app.exception
    assert any("Contextual Targeting Intelligence" in title.value for title in app.title)
    assert any("Overview" in radio.options for radio in app.radio)
    for page in ("Match & miss", "Score comparison", "Explainability", "Review & history"):
        navigation = next(radio for radio in app.radio if radio.label == "Navigate")
        navigation.set_value(page).run(timeout=60)
        assert not app.exception, f"Dashboard page failed: {page}"
