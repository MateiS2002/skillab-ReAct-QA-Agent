import argparse
import csv
import json
import time
from pathlib import Path
from statistics import mean
from typing import Any

from agent import call_llm, llm_client, parse_agent_response
from classifier.intent_classifier import SklearnIntentClassifier
from prompts.registry import PromptRegistry


def load_examples(path: Path) -> list[dict[str, str]]:
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))

    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    raise ValueError("Evaluation data must be a .json or .csv file.")


def validate_examples(examples: list[dict[str, str]]) -> list[dict[str, str]]:
    validated = []

    for index, example in enumerate(examples, start=1):
        query = (example.get("query") or "").strip()
        intent = (example.get("intent") or "").strip()

        if not query or not intent:
            raise ValueError(
                f"Invalid evaluation row {index}. Each row needs query and intent."
            )

        validated.append({"query": query, "intent": intent})

    return validated


def classify_with_llm(
    prompt_registry: PromptRegistry,
    query: str,
) -> tuple[str | None, float, dict[str, Any]]:
    prompt = prompt_registry.render("intent_detector", query=query, history="")
    started_at = time.perf_counter()
    response = call_llm([{"role": "user", "content": prompt}])
    elapsed = time.perf_counter() - started_at

    data = parse_agent_response(response.content)
    return data.get("intent"), elapsed, response.usage


def classify_with_sklearn(
    classifier: SklearnIntentClassifier,
    query: str,
) -> tuple[str | None, float, float | None]:
    started_at = time.perf_counter()
    prediction = classifier.predict(query)
    elapsed = time.perf_counter() - started_at

    if not prediction:
        return None, elapsed, None

    return prediction.label, elapsed, prediction.confidence


def accuracy(expected: list[str], predicted: list[str | None]) -> float:
    if not expected:
        return 0.0

    correct = sum(1 for exp, pred in zip(expected, predicted, strict=True) if exp == pred)
    return correct / len(expected)


def run_comparison(data_path: Path) -> None:
    examples = validate_examples(load_examples(data_path))
    prompt_registry = PromptRegistry("prompts")
    classifier = SklearnIntentClassifier(
        allowed_labels={"search", "extract", "summarize", "unknown"}
    )

    if not classifier.is_available:
        raise FileNotFoundError(
            f"No sklearn model found at {classifier.model_path}. "
            "Train it first with classifier/train_intent_classifier.py."
        )

    expected_labels = [example["intent"] for example in examples]

    sklearn_labels: list[str | None] = []
    sklearn_latencies: list[float] = []
    sklearn_confidences: list[float] = []
    sklearn_confident_expected: list[str] = []
    sklearn_confident_labels: list[str | None] = []
    sklearn_fallback_count = 0

    llm_labels: list[str | None] = []
    llm_latencies: list[float] = []
    llm_prompt_tokens = 0
    llm_completion_tokens = 0
    llm_total_tokens = 0

    for example in examples:
        query = example["query"]

        sklearn_label, sklearn_elapsed, sklearn_confidence = classify_with_sklearn(
            classifier,
            query,
        )
        sklearn_labels.append(sklearn_label)
        sklearn_latencies.append(sklearn_elapsed)

        if sklearn_confidence is not None:
            sklearn_confidences.append(sklearn_confidence)

        if (
            sklearn_confidence is not None
            and sklearn_confidence >= classifier.min_confidence
        ):
            sklearn_confident_expected.append(example["intent"])
            sklearn_confident_labels.append(sklearn_label)
        else:
            sklearn_fallback_count += 1

        llm_label, llm_elapsed, llm_usage = classify_with_llm(prompt_registry, query)
        llm_labels.append(llm_label)
        llm_latencies.append(llm_elapsed)
        llm_prompt_tokens += int(llm_usage.get("prompt_tokens", 0) or 0)
        llm_completion_tokens += int(llm_usage.get("completion_tokens", 0) or 0)
        llm_total_tokens += int(llm_usage.get("total_tokens", 0) or 0)

    model_name = getattr(llm_client, "model", "unknown")

    print("Intent classifier comparison")
    print(f"Examples: {len(examples)}")
    print(f"LLM model: {model_name}")
    print()
    print("sklearn TF-IDF + LogisticRegression")
    print(f"- accuracy: {accuracy(expected_labels, sklearn_labels):.2f}")
    print(f"- average latency: {mean(sklearn_latencies):.4f}s")
    if sklearn_confidences:
        print(f"- average confidence: {mean(sklearn_confidences):.2f}")
    print(f"- confidence threshold: {classifier.min_confidence:.2f}")
    print(f"- confident predictions: {len(sklearn_confident_labels)}")
    print(f"- LLM fallback predictions: {sklearn_fallback_count}")
    if sklearn_confident_labels:
        print(
            "- confident-only accuracy: "
            f"{accuracy(sklearn_confident_expected, sklearn_confident_labels):.2f}"
        )
    print("- token cost: 0")
    print()
    print("LLM classifier")
    print(f"- accuracy: {accuracy(expected_labels, llm_labels):.2f}")
    print(f"- average latency: {mean(llm_latencies):.4f}s")
    print(f"- prompt tokens: {llm_prompt_tokens}")
    print(f"- completion tokens: {llm_completion_tokens}")
    print(f"- total tokens: {llm_total_tokens}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare sklearn and LLM intent classifiers."
    )
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="Path to a CSV or JSON file with query and intent fields.",
    )

    args = parser.parse_args()
    run_comparison(args.data)


if __name__ == "__main__":
    main()
