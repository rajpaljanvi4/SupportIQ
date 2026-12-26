import argparse
import json
import sys
from datetime import datetime, timezone
import os

from pathlib import Path
from collections import Counter
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env", override=True)



from app.api.tickets import get_draft_provider
from app.services.ticket_draft import (
    DraftProviderError,
    verify_draft_claims,
)



DATASET_PATH = PROJECT_ROOT / "eval_cases.jsonl"

OFFLINE_PREDICTIONS_PATH = (
    PROJECT_ROOT / "evaluation" / "offline_predictions.jsonl"
)

VALID_LABELS = {
    "Supported",
    "Contradicted",
    "Unsupported",
    "Uncertain",
}


def load_evaluation_cases():
    cases = []

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                cases.append(json.loads(line))

    return cases

def load_offline_predictions(cases):
    predictions = {}

    with OFFLINE_PREDICTIONS_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                prediction = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {exc}"
                ) from exc

            case_id = prediction.get("case_id")

            if not case_id:
                raise ValueError(
                    f"Missing case_id at line {line_number}"
                )

            if case_id in predictions:
                raise ValueError(
                    f"Duplicate prediction for {case_id}"
                )

            label = prediction.get("predicted_label")

            if label not in VALID_LABELS:
                raise ValueError(
                    f"Invalid predicted label for {case_id}: {label}"
                )

            rationale = prediction.get("rationale")

            if not isinstance(rationale, str) or not rationale.strip():
                raise ValueError(
                    f"Missing rationale for {case_id}"
                )

            references = prediction.get("references")

            if not isinstance(references, list):
                raise ValueError(
                    f"References must be a list for {case_id}"
                )

            predictions[case_id] = prediction

    expected_ids = {case["case_id"] for case in cases}
    actual_ids = set(predictions)

    missing_ids = expected_ids - actual_ids
    extra_ids = actual_ids - expected_ids

    if missing_ids:
        raise ValueError(
            f"Missing offline predictions: {sorted(missing_ids)}"
        )

    if extra_ids:
        raise ValueError(
            f"Unknown offline case IDs: {sorted(extra_ids)}"
        )

    return predictions


def evaluate_cases_offline(cases):
    predictions = load_offline_predictions(cases)

    expected_labels = []
    predicted_labels = []
    case_results = []

    for case in cases:
        prediction = predictions[case["case_id"]]

        expected = case["expected_label"]
        predicted = prediction["predicted_label"]

        is_correct = predicted == expected

        expected_labels.append(expected)
        predicted_labels.append(predicted)

        case_result = {
            "case_id": case["case_id"],
            "evidence": case["evidence"],
            "claim": case["claim"],
            "expected_label": expected,
            "predicted_label": predicted,
            "correct": is_correct,
            "rationale": prediction["rationale"],
            "references": prediction["references"],
        }

        case_results.append(case_result)

        print(
            f"{case['case_id']}: "
            f"Expected={expected}, "
            f"Predicted={predicted}, "
            f"Correct={is_correct}"
        )

    print("\nOffline evaluation completed.")

    return (
        expected_labels,
        predicted_labels,
        case_results,
        [],
        [],
    )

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



def save_evaluation_report(
    case_results,
    metrics,
    failed_cases,
    not_run_cases,
    total_dataset_cases,
    mode="live",
):
    reports_dir = PROJECT_ROOT / "evaluation" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc)

    filename = (
        f"evaluation_{timestamp.strftime('%Y%m%d_%H%M%S')}.json"
    )

    report = {
        "evaluation_timestamp": timestamp.isoformat(),
        "evaluation_mode": mode,
        "model_evaluated": mode == "live",
        "offline_simulation": mode == "offline",
        "dataset": DATASET_PATH.name,
        "status": (
            "completed"
            if not failed_cases and not not_run_cases
            else "partial"
        ),
        "total_dataset_cases": total_dataset_cases,
        "completed_cases": len(case_results),
        "evaluated_cases": len(case_results),
        "failed_cases_count": len(failed_cases),
        "not_run_cases_count": len(not_run_cases),
        "metrics_scope": "evaluated_cases_only",
        "metrics": metrics,
        "case_results": case_results,
        "failed_cases": failed_cases,
        "not_run_cases": not_run_cases,
    }

    report_path = reports_dir / filename

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print(f"\nEvaluation report saved: {report_path}")

    return report_path




def evaluate_cases(cases):
    provider = get_draft_provider()

    if provider is None:
        failed_cases = [
            {
                "case_id": case["case_id"],
                "error": "Gemini provider unavailable",
                "reason": "Provider configuration unavailable",
            }
            for case in cases
        ]
        return (
            [],
            [],
            [],
            failed_cases,
            [],
        )

    expected_labels = []
    predicted_labels = []
    case_results = []
    failed_cases = []
    not_run_cases = []

    for index, case in enumerate(cases, start=1):
        source = {
            "passage_id": index,
            "document_id": index,
            "title": f"Evaluation Evidence {case['case_id']}",
            "passage_index": 0,
            "content": case["evidence"],
            "tier": "T1",
        }

        try:
            result = verify_draft_claims(
                draft=case["claim"],
                sources=[source],
                provider=provider,
            )

            claims = result["claims"]

            if len(claims) != 1:
                raise ValueError(
                    f"Expected 1 claim, but verifier returned {len(claims)}"
                )

            verified_claim = claims[0]

            predicted = verified_claim["verdict"]
            expected = case["expected_label"]

            is_correct = predicted == expected

            expected_labels.append(expected)
            predicted_labels.append(predicted)

            case_result = {
                "case_id": case["case_id"],
                "evidence": case["evidence"],
                "claim": case["claim"],
                "expected_label": expected,
                "predicted_label": predicted,
                "correct": is_correct,
                "rationale": verified_claim["rationale"],
                "references": verified_claim["references"],
            }

            case_results.append(case_result)

            print(
                f"{case['case_id']}: "
                f"Expected={expected}, "
                f"Predicted={predicted}, "
                f"Correct={is_correct}"
            )

        except (DraftProviderError, ValueError) as exc:
            reason = (
                "Provider failure"
                if isinstance(exc, DraftProviderError)
                else "Evaluation result failure"
            )
            failed_cases.append({
                "case_id": case["case_id"],
                "error": str(exc),
                "reason": reason,
            })

            print(
                f"{case['case_id']}: FAILED - {reason}."
            )

            not_run_cases = [
                {
                    "case_id": not_run_case["case_id"],
                    "reason": "Evaluation stopped after a failed case",
                }
                for not_run_case in cases[index:]
            ]
            print(
                "Stopping evaluation; remaining cases are recorded as not run."
            )
            break

    return (
        expected_labels,
        predicted_labels,
        case_results,
        failed_cases,
        not_run_cases,
    )


    


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SupportIQ Evaluation Runner"
    )

    parser.add_argument(
        "--mode",
        choices=["live", "offline"],
        default="live",
        help="Choose live Gemini or offline evaluation",
    )

    args = parser.parse_args()

    evaluation_cases = load_evaluation_cases()

    print(f"\nEvaluation Mode: {args.mode.upper()}")
    print(f"Total evaluation cases: {len(evaluation_cases)}")

    for case in evaluation_cases:
        print(case["case_id"], "->", case["expected_label"])

    if args.mode == "offline":
        (
            expected_labels,
            predicted_labels,
            case_results,
            failed_cases,
            not_run_cases,
        ) = evaluate_cases_offline(evaluation_cases)

    else:
        (
            expected_labels,
            predicted_labels,
            case_results,
            failed_cases,
            not_run_cases,
        ) = evaluate_cases(evaluation_cases)

    metrics = None

    if expected_labels:
        metrics = calculate_metrics(
            expected_labels,
            predicted_labels,
        )

    save_evaluation_report(
        case_results,
        metrics,
        failed_cases,
        not_run_cases,
        len(evaluation_cases),
        args.mode,
    )

    if metrics is not None:
        print("\nEvaluation metrics:")
        print(f"Accuracy: {metrics['accuracy']:.2%}")
        print(
            f"Correct: {metrics['correct']}/{metrics['total']}"
        )

        print(
            "Expected labels:",
            metrics["expected_distribution"],
        )

        print(
            "Predicted labels:",
            metrics["predicted_distribution"],
        )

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

        print("\nPer-Class Metrics:")

        for label, values in metrics["class_metrics"].items():
            print(f"\n{label}")
            print(f"Precision: {values['precision']:.2%}")
            print(f"Recall:    {values['recall']:.2%}")
            print(f"F1-score:  {values['f1_score']:.2%}")

    else:
        print("\nNo cases completed. Metrics could not be calculated.")

    print(
        f"\nEvaluation finished: "
        f"{len(case_results)}/{len(evaluation_cases)} cases evaluated."
    )

    print(f"Failed cases: {len(failed_cases)}")
    print(f"Not-run cases: {len(not_run_cases)}")

    if failed_cases or not_run_cases:
        raise SystemExit(1)
