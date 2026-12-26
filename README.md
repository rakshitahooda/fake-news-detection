# Fake news text classifier

[![Checks](https://github.com/rakshitahooda/fake-news-detection/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/rakshitahooda/fake-news-detection/actions/workflows/checks.yml)

A small Streamlit demo using logistic regression and TF-IDF. It assigns the labels learned by the supplied model; it does not verify facts or establish that a story is true or false.

## Run locally

Use Python 3.11 or 3.12. The serialized artifacts were created with scikit-learn 1.6.1, so use the pinned dependency rather than upgrading it independently.

```sh
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Keep `model.pkl` and `tfidf.pkl` beside `app.py`. Paths are resolved relative to the app, not the current working directory. Only load trusted pickle files: they can execute Python code.

Enter text and select Predict. Blank input is rejected; prediction only runs after a click. Input is limited to 20,000 characters, and surrounding whitespace does not count toward that limit. The training code maps 0 to REAL and 1 to FAKE. The displayed label is a statistical pattern classification, not evidence about the truth of the claim.

## Tests

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover initial startup, blank input and prediction with the shipped artifacts from a different working directory. They test software behavior, not model accuracy.

## Training and evaluation

The repository includes its original notebook and serialized artifacts. The original README reported approximately 94% accuracy; that result has not been independently reproduced in this repair. A reproducible dataset split and evaluation should accompany any current accuracy claim.

- [Original Colab notebook](https://colab.research.google.com/drive/1wocX-N8nXPuMW_Cwa-F0ITQF4rEoP1Gl?usp=sharing)
- [Kaggle Fake and Real News dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
- [Previously referenced news.csv](https://raw.githubusercontent.com/krishnaik06/Fake-News-Detection/master/news.csv)

## Security and limitations

The app no longer calls NewsAPI or embeds an API credential. If a credential was previously published, remove/revoke it at the provider; removing it from the current file does not erase Git history. Matching a headline to a search result would not prove it true, so that shortcut has been removed.

Labels in the notebook are derived from dataset categories, which is a potential source of label errors and leakage. Audit the training data before relying on the model, and verify real-world claims with independent reporting.

Created by Rakshita Hooda: [GitHub](https://github.com/rakshitahooda).

## Project files

- `app.py`: the Streamlit app. Artifacts are loaded lazily on Predict, resolved relative to the app file rather than the current working directory.
- `model.pkl` and `tfidf.pkl`: the shipped logistic regression model and TF-IDF vectorizer, kept beside `app.py`.
- `FakeNewsDetection.ipynb`: the original training notebook.
- `tests/test_app.py`: startup, blank-input and prediction tests using the shipped artifacts.
- `requirements.txt`: runtime dependencies, including the pinned `scikit-learn==1.6.1` recorded in the artifacts.
- `requirements-dev.txt`: test dependencies.

## License

This software is released under the MIT License. See [LICENSE](LICENSE) for the full text. The shipped model artifacts and the underlying news dataset remain subject to their own provenance and terms; see Training and evaluation above.
