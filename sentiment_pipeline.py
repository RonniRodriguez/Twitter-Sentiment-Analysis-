import glob
import html
import os
import random
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, List, Tuple

import kagglehub
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


NLTK_RESOURCES: Tuple[Tuple[str, str], ...] = (
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("omw-1.4", "omw-1.4"),
)


@dataclass
class TrainingArtifacts:
    train: pd.DataFrame
    valid: pd.DataFrame
    vectorizer: TfidfVectorizer
    label_encoder: LabelEncoder
    model: object
    accuracy: float
    results: Dict[str, float]
    markov_models: Dict[str, Dict[str, List[str]]]


def ensure_nltk_resources() -> None:
    for resource_path, resource_name in NLTK_RESOURCES:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(resource_name)


@lru_cache(maxsize=1)
def get_stop_words() -> Iterable[str]:
    ensure_nltk_resources()
    return set(stopwords.words("english"))


@lru_cache(maxsize=1)
def get_lemmatizer() -> WordNetLemmatizer:
    ensure_nltk_resources()
    return WordNetLemmatizer()


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = html.unescape(text)
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    tokens = nltk.word_tokenize(text)
    stop_words = get_stop_words()
    lemmatizer = get_lemmatizer()

    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def resolve_dataset_file(base_path: str, filename: str) -> str:
    direct_path = os.path.join(base_path, filename)
    if os.path.exists(direct_path):
        return direct_path

    matches = glob.glob(os.path.join(base_path, "**", filename), recursive=True)
    if matches:
        return matches[0]

    raise FileNotFoundError(f"Could not locate {filename} under {base_path}")


def download_dataset() -> str:
    return kagglehub.dataset_download("jp797498e/twitter-entity-sentiment-analysis")


def load_datasets(base_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(
        resolve_dataset_file(base_path, "twitter_training.csv"),
        header=None,
        names=["ID", "Topic", "Sentiment", "Text"],
    )

    valid = pd.read_csv(
        resolve_dataset_file(base_path, "twitter_validation.csv"),
        header=None,
        names=["ID", "Topic", "Sentiment", "Text"],
    )
    return train, valid


def add_clean_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["clean_text"] = df["Text"].apply(clean_text)
    return df


def prepare_label_encoder(train: pd.DataFrame, valid: pd.DataFrame) -> LabelEncoder:
    le = LabelEncoder()
    le.fit(pd.concat([train["Sentiment"], valid["Sentiment"]], axis=0))
    return le


def vectorize_text(
    train_text: pd.Series, valid_text: pd.Series
) -> Tuple[TfidfVectorizer, np.ndarray, np.ndarray]:
    tfv = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words="english")
    X_train = tfv.fit_transform(train_text)
    X_valid = tfv.transform(valid_text)
    return tfv, X_train, X_valid


def build_models() -> Dict[str, object]:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Naive Bayes": MultinomialNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Linear SVM": LinearSVC(random_state=42),
    }


def train_and_evaluate_models(
    X_train, y_train, X_valid, y_valid
) -> Tuple[Dict[str, float], object]:
    models = build_models()
    results: Dict[str, float] = {}
    best_model_name = None
    best_accuracy = -1.0
    best_model = None

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_valid)
        acc = accuracy_score(y_valid, preds)
        results[name] = acc
        if acc > best_accuracy:
            best_accuracy = acc
            best_model_name = name
            best_model = model

    if best_model is None or best_model_name is None:
        raise RuntimeError("No model could be trained successfully.")

    return results, best_model


def build_markov_models(train_df: pd.DataFrame) -> Dict[str, Dict[str, List[str]]]:
    sentiment_models: Dict[str, Dict[str, List[str]]] = {}
    for sentiment, subset in train_df.groupby("Sentiment"):
        transitions: Dict[str, List[str]] = {}
        for text in subset["clean_text"]:
            tokens = text.split()
            if len(tokens) < 2:
                continue
            for current_token, next_token in zip(tokens[:-1], tokens[1:]):
                transitions.setdefault(current_token, []).append(next_token)
        sentiment_models[sentiment] = transitions
    return sentiment_models


def generate_markov_text(
    transitions: Dict[str, List[str]], max_tokens: int = 25
) -> str:
    if not transitions:
        return ""

    start_word = random.choice(list(transitions.keys()))
    tokens = [start_word]

    while len(tokens) < max_tokens:
        current = tokens[-1]
        next_options = transitions.get(current)
        if not next_options:
            break
        tokens.append(random.choice(next_options))

    text = " ".join(tokens)
    text = text.capitalize()
    if not text.endswith((".", "!", "?")):
        text += "."
    return text


def prepare_training_artifacts() -> TrainingArtifacts:
    ensure_nltk_resources()
    dataset_path = download_dataset()
    train_df, valid_df = load_datasets(dataset_path)

    train_df = add_clean_text_columns(train_df)
    valid_df = add_clean_text_columns(valid_df)

    label_encoder = prepare_label_encoder(train_df, valid_df)
    train_df["label_enc"] = label_encoder.transform(train_df["Sentiment"])
    valid_df["label_enc"] = label_encoder.transform(valid_df["Sentiment"])

    vectorizer, X_train, X_valid = vectorize_text(
        train_df["clean_text"], valid_df["clean_text"]
    )

    results, best_model = train_and_evaluate_models(
        X_train, train_df["label_enc"], X_valid, valid_df["label_enc"]
    )

    best_accuracy = max(results.values())
    markov_models = build_markov_models(train_df)

    return TrainingArtifacts(
        train=train_df,
        valid=valid_df,
        vectorizer=vectorizer,
        label_encoder=label_encoder,
        model=best_model,
        accuracy=best_accuracy,
        results=results,
        markov_models=markov_models,
    )


def predict_sentiment(
    artifacts: TrainingArtifacts, text: str
) -> Tuple[str, Dict[str, float]]:
    cleaned = clean_text(text)
    vector = artifacts.vectorizer.transform([cleaned])
    prediction = artifacts.model.predict(vector)
    sentiment = artifacts.label_encoder.inverse_transform(prediction)[0]
    probabilities: Dict[str, float] = {}
    if hasattr(artifacts.model, "predict_proba"):
        proba = artifacts.model.predict_proba(vector)[0]
        probabilities = {
            label: float(prob)
            for label, prob in zip(artifacts.label_encoder.classes_, proba)
        }
    return sentiment, probabilities


def generate_similar_tweet(
    artifacts: TrainingArtifacts, sentiment: str
) -> str:
    markov_model = artifacts.markov_models.get(sentiment, {})
    generated = generate_markov_text(markov_model)

    if generated.strip():
        return generated

    candidates = artifacts.train.loc[
        artifacts.train["Sentiment"] == sentiment, "Text"
    ].dropna()
    if not candidates.empty:
        return random.choice(candidates.tolist())

    return "Unable to generate a similar tweet at this time."


