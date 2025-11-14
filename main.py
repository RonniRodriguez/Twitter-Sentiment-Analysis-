from sentiment_pipeline import (
    TrainingArtifacts,
    clean_text,
    generate_similar_tweet,
    prepare_training_artifacts,
    predict_sentiment,
)


def summarize_results(artifacts: TrainingArtifacts) -> None:
    print("--- Model Accuracies on Validation Set ---")
    for name, score in sorted(
        artifacts.results.items(), key=lambda item: item[1], reverse=True
    ):
        print(f"{name:>20}: {score:.4f}")

    print("\nBest model selected:", type(artifacts.model).__name__)
    print(f"Validation accuracy: {artifacts.accuracy:.4f}")


def demo_predictions(artifacts: TrainingArtifacts) -> None:
    sample_tweets = [
        "I love this game, it's so much fun!",
        "This update is terrible, it ruined everything.",
        "Just bought a new controller, it's okay I guess.",
        "That company is the worst.",
        "I don't really have an opinion on this.",
    ]

    print("\n--- Demo Predictions ---")
    for tweet in sample_tweets:
        sentiment, _ = predict_sentiment(artifacts, tweet)
        print(f"Tweet: {tweet}")
        print(f"Predicted sentiment: {sentiment}\n")


def demo_generation(artifacts: TrainingArtifacts) -> None:
    print("\n--- Generated Tweets (Markov Approximation) ---")
    for sentiment_label in artifacts.label_encoder.classes_:
        generated = generate_similar_tweet(artifacts, sentiment_label)
        print(f"[{sentiment_label}] {generated}")


def main() -> None:
    artifacts = prepare_training_artifacts()
    summarize_results(artifacts)
    demo_predictions(artifacts)
    demo_generation(artifacts)


if __name__ == "__main__":
    main()
