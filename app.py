import random
from typing import Dict, Optional

import pandas as pd
import streamlit as st

from sentiment_pipeline import (
    TrainingArtifacts,
    generate_similar_tweet,
    prepare_training_artifacts,
    predict_sentiment,
)

st.set_page_config(
    page_title="Twitter Sentiment Explorer",
    page_icon="🗨️",
    layout="centered",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner=True)
def load_artifacts() -> TrainingArtifacts:
    return prepare_training_artifacts()


def pick_random_tweet(artifacts: TrainingArtifacts) -> Dict[str, str]:
    dataset = artifacts.valid.dropna(subset=["Text"])
    if dataset.empty:
        dataset = artifacts.train.dropna(subset=["Text"])
    row = dataset.sample(1, random_state=random.randint(0, 10_000)).iloc[0]
    return {
        "id": int(row["ID"]),
        "topic": row["Topic"],
        "text": row["Text"],
        "sentiment": row["Sentiment"],
    }


def avatar_seed(topic: str, tweet_id: int) -> str:
    seed = abs(hash((topic, tweet_id))) % 9999
    return f"user{seed:04d}"


def render_tweet_card(tweet: Dict[str, str]) -> None:
    st.markdown(
        """
        <style>
        .tweet-card {
            border: 1px solid #E1E8ED;
            border-radius: 18px;
            padding: 18px;
            background: white;
            box-shadow: 0 8px 24px rgba(15, 20, 25, 0.08);
            margin-bottom: 1.5rem;
            max-width: 650px;
        }
        .tweet-header {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .tweet-avatar {
            width: 48px;
            height: 48px;
            border-radius: 50%;
            background: linear-gradient(135deg, #1DA1F2, #794BC4);
            color: #fff;
            font-weight: 600;
            display: flex;
            align-items: center;
            justify-content: center;
            text-transform: uppercase;
        }
        .tweet-meta {
            display: flex;
            flex-direction: column;
        }
        .tweet-name {
            font-weight: 700;
            color: #0F1419;
        }
        .tweet-handle {
            color: #536471;
            font-size: 0.9rem;
        }
        .tweet-topic {
            color: #1DA1F2;
            font-size: 0.85rem;
            margin-top: -2px;
        }
        .tweet-body {
            margin-top: 12px;
            font-size: 1.1rem;
            line-height: 1.5;
            color: #0F1419;
        }
        .tweet-footer {
            margin-top: 18px;
            color: #536471;
            font-size: 0.85rem;
        }
        .sentiment-pill {
            display: inline-block;
            padding: 6px 14px;
            border-radius: 999px;
            font-weight: 600;
            margin-top: 12px;
            color: white;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    initials = "".join([word[0] for word in tweet["topic"].split()[:2]]).upper() or "T"
    handle_seed = avatar_seed(tweet["topic"], tweet["id"])

    st.markdown(
        f"""
        <div class="tweet-card">
            <div class="tweet-header">
                <div class="tweet-avatar">{initials}</div>
                <div class="tweet-meta">
                    <div class="tweet-name">{tweet["topic"][:24]}</div>
                    <div class="tweet-handle">@{handle_seed}</div>
                    <div class="tweet-topic">Topic · {tweet["topic"]}</div>
                </div>
            </div>
            <div class="tweet-body">{tweet["text"]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sentiment(result: Dict[str, float], label: str) -> None:
    colors = {
        "Positive": "#00ba7c",
        "Negative": "#f91880",
        "Neutral": "#ffd400",
        "Irrelevant": "#657786",
    }
    color = colors.get(label, "#1DA1F2")

    st.markdown(
        f"""
        <div class="sentiment-pill" style="background-color:{color};">
            Sentiment: {label}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result:
        st.subheader("Confidence by class")
        chart_data = pd.DataFrame(
            {"Sentiment": list(result.keys()), "Confidence": list(result.values())}
        ).sort_values("Confidence", ascending=False)
        st.bar_chart(chart_data.set_index("Sentiment"), height=220)


def initialize_state(artifacts: TrainingArtifacts) -> None:
    if "current_tweet" not in st.session_state:
        st.session_state.current_tweet = pick_random_tweet(artifacts)
    if "analysis_result" not in st.session_state:
        st.session_state.analysis_result: Optional[Dict[str, float]] = None
    if "analysis_label" not in st.session_state:
        st.session_state.analysis_label: Optional[str] = None
    if "generated_tweet" not in st.session_state:
        st.session_state.generated_tweet: Optional[str] = None


def main() -> None:
    st.title("Twitter Sentiment Explorer")
    st.caption(
        "Browse real tweets, predict their sentiment, and ask the model to craft new ones with a similar vibe."
    )

    artifacts = load_artifacts()
    initialize_state(artifacts)

    tweet = st.session_state.current_tweet
    render_tweet_card(tweet)

    if st.session_state.analysis_label:
        render_sentiment(
            st.session_state.analysis_result or {},
            st.session_state.analysis_label,
        )

    if st.session_state.generated_tweet:
        st.markdown("#### Generated in the same spirit")
        st.info(st.session_state.generated_tweet)

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("Analyze Sentiment", use_container_width=True):
            label, probabilities = predict_sentiment(artifacts, tweet["text"])
            st.session_state.analysis_label = label
            st.session_state.analysis_result = probabilities
            st.session_state.generated_tweet = None
            st.toast(f"Predicted sentiment: {label}", icon="✅")

    with col2:
        if st.button("Next Tweet", use_container_width=True):
            st.session_state.current_tweet = pick_random_tweet(artifacts)
            st.session_state.analysis_label = None
            st.session_state.analysis_result = None
            st.session_state.generated_tweet = None

    with col3:
        if st.button("Generate Similar Tweet", use_container_width=True):
            if not st.session_state.analysis_label:
                st.warning("Analyze the tweet first to determine its sentiment.")
            else:
                generated = generate_similar_tweet(
                    artifacts, st.session_state.analysis_label
                )
                st.session_state.generated_tweet = generated
                st.success("Created a tweet with a similar sentiment!")

    with st.expander("Peek behind the scenes"):
        st.markdown(
            f"""
            - Ground truth label in dataset: **{tweet['sentiment']}**
            - Topic: **{tweet['topic']}**
            - Model validation accuracy: **{artifacts.accuracy:.2%}**
            """
        )


if __name__ == "__main__":
    main()

