import json
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.services.ticket_draft import verify_draft_claims

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "eval_cases.jsonl"


def load_evaluation_cases():
    cases = []

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                cases.append(json.loads(line))

    return cases

from collections import Counter


def calculate_metrics(expected_labels, predicted_labels):
    total = len(expected_labels)

    if total == 0:
        return {"accuracy": 0.0, "total": 0}

    correct = sum(
        expected == predicted
        for expected, predicted in zip(
            expected_labels, predicted_labels
        )
    )

    return {
        "accuracy": correct / total,
        "correct": correct,
        "total": total,
        "expected_distribution": dict(Counter(expected_labels)),
        "predicted_distribution": dict(Counter(predicted_labels)),
    }


def evaluate_cases(cases):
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

        # Temporary controlled provider for testing integration.
        def test_provider(prompt):
            return json.dumps({
                "claims": [{
                    "claim": case["claim"],
                    "verdict": case["expected_label"],
                    "rationale": "Controlled test response.",
                    "references": [index],
                }]
            })

        result = verify_draft_claims(
            draft=case["claim"],
            sources=[source],
            provider=test_provider,
        )

        expected_labels.append(case["expected_label"])
        predicted_labels.append(result["claims"][0]["verdict"])

        print(
            f"{case['case_id']}: "
            f"Expected={case['expected_label']}, "
            f"Predicted={result['claims'][0]['verdict']}"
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


