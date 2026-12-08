"""Dashboard smoke test (same check used before deployment).  Run:  python -m pytest -q"""
from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_runs_without_exceptions():
    at = st_testing.AppTest.from_file(APP, default_timeout=240)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 6
    for sb in at.selectbox:                      # exercise the Rx-failure path of the DOA tab
        if sb.label.startswith("Array "):
            sb.set_value("unit_failed").run()
    assert not at.exception
