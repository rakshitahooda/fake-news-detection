"""Local text-classification demo; predictions are not factual verification."""
import numbers
from pathlib import Path
import pickle

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MAX_INPUT_CHARS = 20_000


@st.cache_resource
def load_artifacts():
    # Only load the trusted artifacts shipped with this project: pickle can run code.
    try:
        with (BASE_DIR / "model.pkl").open("rb") as handle:
            model = pickle.load(handle)
        with (BASE_DIR / "tfidf.pkl").open("rb") as handle:
            vectorizer = pickle.load(handle)
    except Exception as exc:
        raise ValueError("trusted model artifacts could not be loaded") from exc
    return model, vectorizer


def label_for_prediction(value):
    """Map a model label to REAL or FAKE, accepting only integer 0 or 1."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) not in (0, 1):
        raise ValueError("model label must be exactly 0 or 1")
    return "REAL" if int(value) == 0 else "FAKE"


def predict_label(model, vectorizer, text):
    """Return the label for one text, requiring exactly one model prediction."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    cleaned = text.strip()
    if len(cleaned) > MAX_INPUT_CHARS:
        raise ValueError(f"text must be at most {MAX_INPUT_CHARS} characters")
    if not callable(getattr(model, "predict", None)) or not callable(getattr(vectorizer, "transform", None)):
        raise ValueError("model and vectorizer must provide predict and transform")
    try:
        transformed = vectorizer.transform([cleaned])
    except (TypeError, ValueError) as exc:
        raise ValueError("vectorizer must transform the input text") from exc
    try:
        values = list(model.predict(transformed))
    except (TypeError, ValueError) as exc:
        raise ValueError("model must return exactly one prediction") from exc
    if len(values) != 1:
        raise ValueError("model must return exactly one prediction")
    return label_for_prediction(values[0])


def main():
    st.set_page_config(page_title="News text classifier", layout="centered")
    st.title("News text classifier")
    st.write("Explore how a TF-IDF / logistic-regression model classifies news text.")
    st.caption("A model prediction is not a fact-check. Verify claims against independent sources.")
    user_input = st.text_area("Paste a headline or article:", max_chars=MAX_INPUT_CHARS)
    if st.button("Predict"):
        text = user_input.strip()
        if not text:
            st.warning("Please enter some text.")
            return
        if len(text) > MAX_INPUT_CHARS:
            st.warning(f"Please keep the input under {MAX_INPUT_CHARS:,} characters.")
            return
        try:
            model, vectorizer = load_artifacts()
            label = predict_label(model, vectorizer, text)
        except ValueError as exc:
            st.error(f"Prediction could not run: {exc}")
            return
        except Exception:
            st.error("The model could not run. Check the trusted model.pkl and tfidf.pkl files and the Python dependencies.")
            return
        st.info(f"Model label: {label}")
        st.caption("Labels follow this project's training code (0 = REAL, 1 = FAKE); this does not establish whether the claim is true.")


if __name__ == "__main__":
    main()
