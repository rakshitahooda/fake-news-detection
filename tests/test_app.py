from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_initial_load_does_not_predict():
    app = AppTest.from_file(str(APP)).run()
    assert not app.exception
    assert not app.info


def test_empty_input_is_guarded():
    app = AppTest.from_file(str(APP)).run()
    app.text_area[0].input("  ")
    app.button[0].click().run()
    assert not app.exception
    assert app.warning[0].value == "Please enter some text."


def test_prediction_uses_packaged_artifacts_from_other_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(APP)).run()
    app.text_area[0].input("The government announced a new policy today.")
    app.button[0].click().run(timeout=30)
    assert not app.exception
    assert not app.error
    assert app.info[0].value in ("Model label: REAL", "Model label: FAKE")
