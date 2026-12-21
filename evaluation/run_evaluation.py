import json
import sys
import os

from pathlib import Path
from collections import Counter
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env", override=True)



from app.api.tickets import get_draft_provider
from app.services.ticket_draft import verify_draft_claims



DATASET_PATH = PROJECT_ROOT / "eval_cases.jsonl"


def load_evaluation_cases():
    cases = []

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                cases.append(json.loads(line))

    return cases


def calculate_metrics(expected_labels, predicted_labels):
    labels = [
        "Supported",
        "Contradicted",
        "Unsupported",
        "Uncertain",
    ]

    if len(expected_labels) != len(predicted_labels):
        raise ValueError(
            "Expected and predicted labels must have equal length"
        )

    if not expected_labels:
        raise ValueError(
            "Evaluation dataset cannot be empty"
        )

    confusion_matrix = {
        actual: {predicted: 0 for predicted in labels}
        for actual in labels
    }

    for actual, predicted in zip(expected_labels, predicted_labels):
        if actual not in labels or predicted not in labels:
            raise ValueError("Unknown evaluation label")

        confusion_matrix[actual][predicted] += 1

    correct = sum(
        confusion_matrix[label][label]
        for label in labels
    )

    total = len(expected_labels)

    expected_distribution = Counter(expected_labels)
    predicted_distribution = Counter(predicted_labels)
    
    # for calculating precision, recall, and F1-score for each class 
    
    class_metrics = {}

    for label in labels:
        true_positive = confusion_matrix[label][label]

        false_positive = sum(
            confusion_matrix[actual][label]
            for actual in labels
            if actual != label
        )

        false_negative = sum(
            confusion_matrix[label][predicted]
            for predicted in labels
            if predicted != label
        )

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive > 0
            else 0
        )

        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative > 0
            else 0
        )

        f1_score = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0
        )

        class_metrics[label] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
        }

    return {
        "accuracy": correct / total,
        "correct": correct,
        "total": total,
        "expected_distribution": dict(expected_distribution),
        "predicted_distribution": dict(predicted_distribution),
        "confusion_matrix": confusion_matrix,
        "class_metrics": class_metrics,
    }





def evaluate_cases(cases):
    provider = get_draft_provider()

    if provider is None:
        raise RuntimeError(
            "Gemini provider unavailable. Check GEMINI_API_KEY in .env"
        )

    expected_labels = []
    predicted_labels = []

    for index, case in enumerate(cases, start=1):
        source = {
            "passage_id": index,
            "document_id": index,
            "title": f"Evaluation Evidence {case['case_id']}",
            "passage_index": 0,
            "content": case["evidence"],
            "tier": "T1",
        }

        result = verify_draft_claims(
            draft=case["claim"],
            sources=[source],
            provider=provider,
        )

        claims = result["claims"]

        if len(claims) != 1:
            raise ValueError(
                f"{case['case_id']}: Expected 1 claim, "
                f"but verifier returned {len(claims)}"
            )

        predicted = claims[0]["verdict"]
        expected = case["expected_label"]

        expected_labels.append(expected)
        predicted_labels.append(predicted)

        print(
            f"{case['case_id']}: "
            f"Expected={expected}, Predicted={predicted}"
        )

    return expected_labels, predicted_labels

    
if __name__ == "__main__":
    evaluation_cases = load_evaluation_cases()

    print(f"Total evaluation cases: {len(evaluation_cases)}")

    for case in evaluation_cases:
        print(case["case_id"], "->", case["expected_label"])

    expected_labels, predicted_labels = evaluate_cases(evaluation_cases)

    metrics = calculate_metrics(expected_labels, predicted_labels)

    print("\nEvaluation metrics:")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Correct: {metrics['correct']}/{metrics['total']}")
    print("Expected labels:", metrics["expected_distribution"])
    print("Predicted labels:", metrics["predicted_distribution"])
    
    #  Confusion Matrix
    labels = [
        "Supported",
        "Contradicted",
        "Unsupported",
        "Uncertain",
    ]
    
    print("\nConfusion Matrix:")
    print(f"{'Actual / Predicted':<20}", end="")

    for label in labels:
        print(f"{label:<15}", end="")

    print()

    for actual in labels:
        print(f"{actual:<20}", end="")

        for predicted in labels:
            value = metrics["confusion_matrix"][actual][predicted]
            print(f"{value:<15}", end="")

        print()
        
    # Per-class metrics
    print("\nPer-Class Metrics:")

    for label, values in metrics["class_metrics"].items():
        print(f"\n{label}")
        print(f"Precision: {values['precision']:.2%}")
        print(f"Recall:    {values['recall']:.2%}")
        print(f"F1-score:  {values['f1_score']:.2%}")


