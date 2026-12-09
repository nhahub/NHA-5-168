"""
Smoke test of the demo interface (app/streamlit_app.py) with Streamlit's AppTest, in local mode.
Skipped when Streamlit or the trained baseline is not on this machine.
Run from the project root:  pytest tests/test_streamlit_app.py
"""

from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
pytest.importorskip("streamlit")
pytestmark = pytest.mark.skipif(not (PROJECT_ROOT / "models" / "baseline" / "department" / "pipeline.joblib").exists(),
                                reason="baseline models not trained on this machine")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(PROJECT_ROOT / "app" / "streamlit_app.py")


def local_app():
    app = AppTest.from_file(APP, default_timeout=120)
    app.run()
    app.sidebar.radio[0].set_value("🖥️ Local (predict())").run()
    return app


def test_local_prediction_shows_type_and_three_departments():
    app = local_app()
    predict_button = [button for button in app.button if button.label == "Predict"][0]
    predict_button.click().run()
    assert not app.exception
    assert any("HTTP 200" in caption.value for caption in app.caption)
    assert len(app.get("progress")) == 3                       # top-3 departments
    assert app.metric[0].label == "Document type"


def test_empty_body_shows_a_400_error_not_a_crash():
    app = local_app()
    empty_example = [button for button in app.button if button.label == "Empty body (error)"][0]
    empty_example.click().run()
    predict_button = [button for button in app.button if button.label == "Predict"][0]
    predict_button.click().run()
    assert not app.exception
    assert any("HTTP 400" in error.value for error in app.error)
