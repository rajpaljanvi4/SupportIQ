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


