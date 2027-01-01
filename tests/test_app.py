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


def test_label_for_prediction_accepts_only_exact_zero_or_one():
    import importlib.util

    import pytest

    spec = importlib.util.spec_from_file_location("news_app", APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.label_for_prediction(0) == "REAL"
    assert module.label_for_prediction(1) == "FAKE"
    for bad in (2, -1, 0.7, 1.0, 0.0, "1", True, None):
        with pytest.raises(ValueError):
            module.label_for_prediction(bad)


def _load_news_app_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("news_app", APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_error_message_shows_the_prediction_problem(tmp_path):
    import pickle
    import shutil

    local_app = tmp_path / "app.py"
    local_app.write_text(
        APP.read_text().replace(
            'if __name__ == "__main__":',
            'load_artifacts.clear()\n\nif __name__ == "__main__":',
        )
    )
    (tmp_path / "model.pkl").write_bytes(pickle.dumps(42))
    (tmp_path / "tfidf.pkl").write_bytes(pickle.dumps(42))
    app = AppTest.from_file(str(local_app)).run()
    app.text_area[0].input("Some headline")
    app.button[0].click().run()
    assert not app.exception
    assert "must provide predict and transform" in app.error[0].value
    assert "unsupported label" not in app.error[0].value


def test_predict_label_accepts_exactly_one_prediction():
    module = _load_news_app_module()

    class Vectorizer:
        def transform(self, texts):
            assert texts == ["Some headline"]
            return texts

    class Model:
        def predict(self, rows):
            return [1]

    assert module.predict_label(Model(), Vectorizer(), "Some headline") == "FAKE"


def test_predict_label_rejects_bad_text_and_prediction_counts():
    import pytest

    module = _load_news_app_module()

    class Vectorizer:
        def transform(self, texts):
            return texts

    class Model:
        def __init__(self, predictions):
            self.predictions = predictions

        def predict(self, rows):
            return self.predictions

    for bad_text in ("", "   ", None, 42, "x" * (module.MAX_INPUT_CHARS + 1)):
        with pytest.raises(ValueError):
            module.predict_label(Model([0]), Vectorizer(), bad_text)
    assert module.predict_label(
        Model([0]), Vectorizer(), "x" * module.MAX_INPUT_CHARS
    ) == "REAL"
    for bad_predictions in ([], [0, 1], 0, ["1"], [None]):
        with pytest.raises(ValueError):
            module.predict_label(Model(bad_predictions), Vectorizer(), "Some headline")


def test_label_for_prediction_accepts_numpy_integers_only():
    import numpy as np

    import pytest

    module = _load_news_app_module()
    assert module.label_for_prediction(np.int64(0)) == "REAL"
    assert module.label_for_prediction(np.int64(1)) == "FAKE"
    for bad in (np.bool_(True), np.bool_(False), np.float64(1.0), np.float32(0.0)):
        with pytest.raises(ValueError):
            module.label_for_prediction(bad)


def test_predict_label_rejects_missing_model_or_vectorizer():
    import pytest

    module = _load_news_app_module()

    class Vectorizer:
        def transform(self, texts):
            return texts

    class Model:
        def predict(self, rows):
            return [0]

    class NoPredict:
        pass

    class NoTransform:
        pass

    for bad_model, bad_vectorizer in (
        (None, Vectorizer()),
        (NoPredict(), Vectorizer()),
        (Model(), None),
        (Model(), NoTransform()),
        (Model(), SimpleNamespaceLike()),
    ):
        with pytest.raises(ValueError, match="predict and transform"):
            module.predict_label(bad_model, bad_vectorizer, "Some headline")


class SimpleNamespaceLike:
    transform = "not callable"


def test_predict_label_normalizes_transform_and_predict_failures():
    import pytest

    module = _load_news_app_module()

    class GoodVectorizer:
        def transform(self, texts):
            return texts

    class ValueErrorVectorizer:
        def transform(self, texts):
            raise ValueError("feature mismatch")

    class TypeErrorVectorizer:
        def transform(self, texts):
            raise TypeError("bad input")

    class GoodModel:
        def predict(self, rows):
            return [0]

    class ValueErrorModel:
        def predict(self, rows):
            raise ValueError("bad rows")

    with pytest.raises(ValueError, match="vectorizer must transform"):
        module.predict_label(GoodModel(), ValueErrorVectorizer(), "Some headline")
    with pytest.raises(ValueError, match="vectorizer must transform"):
        module.predict_label(GoodModel(), TypeErrorVectorizer(), "Some headline")
    with pytest.raises(ValueError, match="exactly one prediction"):
        module.predict_label(ValueErrorModel(), GoodVectorizer(), "Some headline")
    assert module.predict_label(GoodModel(), GoodVectorizer(), "Some headline") == "REAL"


def test_predict_label_strips_padding_before_limit_and_transform():
    import pytest

    module = _load_news_app_module()
    seen = []

    class Vectorizer:
        def transform(self, texts):
            seen.extend(texts)
            return texts

    class Model:
        def predict(self, rows):
            return [0]

    assert module.predict_label(Model(), Vectorizer(), "  Some headline  ") == "REAL"
    assert seen == ["Some headline"]
    padded_at_limit = "  " + "x" * module.MAX_INPUT_CHARS + "  "
    assert module.predict_label(Model(), Vectorizer(), padded_at_limit) == "REAL"
    assert seen[-1] == "x" * module.MAX_INPUT_CHARS
    with pytest.raises(ValueError):
        module.predict_label(
            Model(), Vectorizer(), "  " + "x" * (module.MAX_INPUT_CHARS + 1) + "  "
        )


def test_load_artifacts_reports_missing_or_corrupt_artifacts(tmp_path, monkeypatch):
    import pickle

    import pytest

    module = _load_news_app_module()
    monkeypatch.setattr(module, "BASE_DIR", tmp_path)
    clear = getattr(module.load_artifacts, "clear", None)
    if callable(clear):
        clear()
    try:
        with pytest.raises(ValueError, match="could not be loaded") as missing:
            module.load_artifacts()
        assert missing.value.__cause__ is not None
        (tmp_path / "model.pkl").write_bytes(b"not a pickle")
        (tmp_path / "tfidf.pkl").write_bytes(b"not a pickle")
        with pytest.raises(ValueError, match="could not be loaded") as corrupt:
            module.load_artifacts()
        assert corrupt.value.__cause__ is not None
        (tmp_path / "model.pkl").write_bytes(pickle.dumps(42))
        (tmp_path / "tfidf.pkl").write_bytes(pickle.dumps(42))
        assert module.load_artifacts() == (42, 42)
    finally:
        if callable(clear):
            clear()
