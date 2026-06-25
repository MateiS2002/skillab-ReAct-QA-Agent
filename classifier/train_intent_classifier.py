import argparse
import csv
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def load_examples(path: Path) -> list[dict[str, str]]:
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))

    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    raise ValueError("Training data must be a .json or .csv file.")


def validate_examples(examples: list[dict[str, str]]) -> tuple[list[str], list[str]]:
    queries: list[str] = []
    labels: list[str] = []

    for index, example in enumerate(examples, start=1):
        query = (example.get("query") or "").strip()
        intent = (example.get("intent") or "").strip()

        if not query or not intent:
            raise ValueError(
                f"Invalid training row {index}. Each row needs query and intent."
            )

        queries.append(query)
        labels.append(intent)

    if len(set(labels)) < 2:
        raise ValueError("Training needs at least two different intent labels.")

    return queries, labels


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=1,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def train(data_path: Path, output_path: Path, test_size: float) -> None:
    examples = load_examples(data_path)
    queries, labels = validate_examples(examples)
    pipeline = build_pipeline()

    if len(queries) >= 10:
        x_train, x_test, y_train, y_test = train_test_split(
            queries,
            labels,
            test_size=test_size,
            random_state=42,
            stratify=labels if min(labels.count(label) for label in set(labels)) > 1 else None,
        )
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        print(f"Validation accuracy: {accuracy_score(y_test, predictions):.2f}")
        print(classification_report(y_test, predictions, zero_division=0))
    else:
        pipeline.fit(queries, labels)
        print("Dataset is small, so the model was trained without a validation split.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)
    print(f"Saved classifier to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the intent classifier.")
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="Path to a CSV or JSON file with query and intent fields.",
    )
    parser.add_argument(
        "--output",
        default=Path("models/intent_classifier.joblib"),
        type=Path,
        help="Where to save the trained classifier.",
    )
    parser.add_argument(
        "--test-size",
        default=0.25,
        type=float,
        help="Validation split size for larger datasets.",
    )

    args = parser.parse_args()
    train(args.data, args.output, args.test_size)


if __name__ == "__main__":
    main()
