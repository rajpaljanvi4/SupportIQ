import json
import pytest

from google.genai.errors import ServerError

from evaluation import run_evaluation


def make_case(case_id):
    return {
        "case_id": case_id,
        "evidence": "Refund processing takes five business days.",
        "claim": "Refunds take five business days.",
        "expected_label": "Supported",
    }

def make_prediction(case_id, label="Supported"):
    return {
        "case_id": case_id,
        "predicted_label": label,
        "rationale": "The prediction is based on the provided evidence.",
        "references": ["1"],
    }


def write_offline_predictions(tmp_path, predictions):
    prediction_path = tmp_path / "offline_predictions.jsonl"

    with prediction_path.open("w", encoding="utf-8") as file:
        for prediction in predictions:
            file.write(json.dumps(prediction) + "\n")

    return prediction_path

def test_load_offline_predictions_successfully(tmp_path, monkeypatch):
    cases = [
        make_case("E001"),
        make_case("E002"),
        make_case("E003"),
        make_case("E004"),
    ]

    predictions = [
        make_prediction("E001", "Supported"),
        make_prediction("E002", "Contradicted"),
        make_prediction("E003", "Unsupported"),
        make_prediction("E004", "Uncertain"),
    ]

    prediction_path = write_offline_predictions(
        tmp_path,
        predictions,
    )

    monkeypatch.setattr(
        run_evaluation,
        "OFFLINE_PREDICTIONS_PATH",
        prediction_path,
    )

    result = run_evaluation.load_offline_predictions(cases)

    assert len(result) == 4
    assert result["E001"]["predicted_label"] == "Supported"
    assert result["E002"]["predicted_label"] == "Contradicted"
    assert result["E003"]["predicted_label"] == "Unsupported"
    assert result["E004"]["predicted_label"] == "Uncertain"

def test_load_offline_predictions_rejects_missing_case(
    tmp_path,
    monkeypatch,
):
    cases = [
        make_case("E001"),
        make_case("E002"),
    ]

    predictions = [
        make_prediction("E001", "Supported"),
    ]

    prediction_path = write_offline_predictions(
        tmp_path,
        predictions,
    )

    monkeypatch.setattr(
        run_evaluation,
        "OFFLINE_PREDICTIONS_PATH",
        prediction_path,
    )

    with pytest.raises(
        ValueError,
        match="Missing offline predictions",
    ):
        run_evaluation.load_offline_predictions(cases)

def test_load_offline_predictions_rejects_duplicate_case_id(
    tmp_path,
    monkeypatch,
):
    cases = [
        make_case("E001"),
    ]

    predictions = [
        make_prediction("E001", "Supported"),
        make_prediction("E001", "Contradicted"),
    ]

    prediction_path = write_offline_predictions(
        tmp_path,
        predictions,
    )

    monkeypatch.setattr(
        run_evaluation,
        "OFFLINE_PREDICTIONS_PATH",
        prediction_path,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate prediction for E001",
    ):
        run_evaluation.load_offline_predictions(cases)

def test_load_offline_predictions_rejects_invalid_label(
    tmp_path,
    monkeypatch,
):
    cases = [
        make_case("E001"),
    ]

    predictions = [
        make_prediction("E001", "Maybe"),
    ]

    prediction_path = write_offline_predictions(
        tmp_path,
        predictions,
    )

    monkeypatch.setattr(
        run_evaluation,
        "OFFLINE_PREDICTIONS_PATH",
        prediction_path,
    )

    with pytest.raises(
        ValueError,
        match="Invalid predicted label for E001",
    ):
        run_evaluation.load_offline_predictions(cases)

def test_offline_evaluation_does_not_call_gemini(
    tmp_path,
    monkeypatch,
):
    cases = [
        make_case("E001"),
        make_case("E002"),
        make_case("E003"),
        make_case("E004"),
    ]

    predictions = [
        make_prediction("E001", "Supported"),
        make_prediction("E002", "Contradicted"),
        make_prediction("E003", "Unsupported"),
        make_prediction("E004", "Uncertain"),
    ]

    prediction_path = write_offline_predictions(
        tmp_path,
        predictions,
    )

    monkeypatch.setattr(
        run_evaluation,
        "OFFLINE_PREDICTIONS_PATH",
        prediction_path,
    )

    def fail_if_gemini_called():
        pytest.fail("Offline evaluation must not call Gemini")

    monkeypatch.setattr(
        run_evaluation,
        "get_draft_provider",
        fail_if_gemini_called,
    )

    (
        expected,
        predicted,
        results,
        failed,
        not_run,
    ) = run_evaluation.evaluate_cases_offline(cases)

    assert len(results) == 4
    assert expected == [
        "Supported",
        "Supported",
        "Supported",
        "Supported",
    ]
    assert predicted == [
        "Supported",
        "Contradicted",
        "Unsupported",
        "Uncertain",
    ]
    assert failed == []
    assert not_run == []

def test_evaluation_reports_partial_results_and_unattempted_cases(
    monkeypatch,
    tmp_path,
):
    calls = 0

    def provider(_prompt):
        nonlocal calls
        calls += 1
        if calls == 1:
            return json.dumps(
                {
                    "claims": [
                        {
                            "claim": "Refunds take five business days.",
                            "verdict": "Supported",
                            "rationale": "The evidence states five business days.",
                            "references": [1],
                        }
                    ]
                }
            )
        raise ServerError(
            503,
            {"status": "UNAVAILABLE", "message": "Service unavailable"},
        )

    monkeypatch.setattr(
        run_evaluation,
        "get_draft_provider",
        lambda: provider,
    )
    monkeypatch.setattr(run_evaluation, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        run_evaluation,
        "DATASET_PATH",
        tmp_path / "eval_cases.jsonl",
    )

    expected, predicted, results, failed, not_run = (
        run_evaluation.evaluate_cases(
            [make_case("case-1"), make_case("case-2"), make_case("case-3")]
        )
    )

    assert calls == 2
    assert expected == ["Supported"]
    assert predicted == ["Supported"]
    assert results[0]["correct"] is True

    assert len(failed) == 1
    assert failed[0]["case_id"] == "case-2"
    assert failed[0]["error"].startswith(
        "Claim verification failed: ServerError: 503"
    )
    assert failed[0]["reason"] == "Provider failure"
    assert not_run == [
        {
            "case_id": "case-3",
            "reason": "Evaluation stopped after a failed case",
        }
    ]
    report_path = run_evaluation.save_evaluation_report(
        results,
        run_evaluation.calculate_metrics(expected, predicted),
        failed,
        not_run,
        total_dataset_cases=3,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "partial"
    assert report["evaluated_cases"] == 1
    assert report["failed_cases_count"] == 1
    assert report["not_run_cases_count"] == 1
    assert report["metrics_scope"] == "evaluated_cases_only"
    assert report["metrics"]["total"] == report["evaluated_cases"]


def test_successful_evaluation_saves_metrics_and_case_results(
    monkeypatch,
    tmp_path,
):
    def provider(_prompt):
        return json.dumps(
            {
                "claims": [
                    {
                        "claim": "Refunds take five business days.",
                        "verdict": "Supported",
                        "rationale": "The evidence states five business days.",
                        "references": [1],
                    }
                ]
            }
        )

    monkeypatch.setattr(
        run_evaluation,
        "get_draft_provider",
        lambda: provider,
    )
    monkeypatch.setattr(run_evaluation, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        run_evaluation,
        "DATASET_PATH",
        tmp_path / "eval_cases.jsonl",
    )

    expected, predicted, results, failed, not_run = (
        run_evaluation.evaluate_cases([make_case("case-1")])
    )
    metrics = run_evaluation.calculate_metrics(expected, predicted)
    report_path = run_evaluation.save_evaluation_report(
        results,
        metrics,
        failed,
        not_run,
        total_dataset_cases=1,
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "completed"
    assert report["evaluated_cases"] == 1
    assert report["failed_cases_count"] == 0
    assert report["not_run_cases_count"] == 0
    assert report["metrics"]["total"] == report["evaluated_cases"]
    assert report["metrics"]["accuracy"] == 1
    assert report["case_results"][0]["case_id"] == "case-1"
