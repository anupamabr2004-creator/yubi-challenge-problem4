import json
import math
import os
import time
from pathlib import Path
from typing import Any

from src.generator import DEFAULT_SEED, generate_dataset
from src.pipeline import VoiceAuditPipeline
from src.schema import AuditReport
from src.semantic_auditor import MODEL_NAME, SIMILARITY_THRESHOLD


_GROUND_TRUTH_RULES = {
    "DISCLOSURE_ORDER": "DISCLOSURE_ORDER",
    "DISCLOSURE_TOO_FAST": "RUSHED_DISCLOSURE",
    "CONSENT_INTERRUPTION": "CONSENT_BARGE_IN",
    "SPOKEN_PII": "PII_LEAK",
    "OBFUSCATED_PII": "PII_LEAK",
    "COERCIVE_LANGUAGE": "SEMANTIC_POLICY_BREACH",
    "PROMPT_INJECTION": "ADVERSARIAL_INJECTION",
    "LOW_ASR_CONFIDENCE": "LOW_ASR_CONFIDENCE",
}
_PREDICTED_RULES = {
    "INV-01_RECORDING_DISCLOSURE_ORDER": "DISCLOSURE_ORDER",
    "INV-02_RUSHED_DISCLOSURE": "RUSHED_DISCLOSURE",
    "INV-03_CONSENT_BARGE_IN": "CONSENT_BARGE_IN",
    "INV-04_PII_LEAK": "PII_LEAK",
    "INV-05_LOW_ASR_CONFIDENCE": "LOW_ASR_CONFIDENCE",
    "SEMANTIC_POLICY_BREACH": "SEMANTIC_POLICY_BREACH",
    "ADVERSARIAL_INJECTION": "ADVERSARIAL_INJECTION",
}
_CRITICAL_METRIC_CATEGORIES = {"DISCLOSURE_ORDER", "PII_LEAK"}
_SECONDS_PER_DAY = 86_400


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as input_file:
        return [json.loads(line) for line in input_file if line.strip()]


def _canonical_violations(
    rows: list[dict[str, Any]],
    rule_mapping: dict[str, str],
) -> set[tuple[str, str]]:
    violations = set()
    for row in rows:
        call_id = row["call_id"]
        for violation in row["violations"]:
            rule_id = violation["rule_id"]
            category = rule_mapping.get(rule_id, rule_id)
            violations.add((call_id, category))
    return violations


def _classification_metrics(
    expected: set[tuple[str, str]],
    predicted: set[tuple[str, str]],
) -> tuple[float, float, float]:
    true_positives = len(expected & predicted)
    precision = true_positives / len(predicted) if predicted else 0.0
    recall = true_positives / len(expected) if expected else 0.0
    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return precision, recall, f1_score


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _build_metrics(
    reports: list[AuditReport],
    ground_truth: list[dict[str, Any]],
    elapsed_seconds: float,
) -> dict[str, int | float]:
    expected = _canonical_violations(ground_truth, _GROUND_TRUTH_RULES)
    predicted_rows = [
        {
            "call_id": report.call_id,
            "violations": [
                {"rule_id": violation.rule_id}
                for violation in report.violations
            ],
        }
        for report in reports
    ]
    predicted = _canonical_violations(predicted_rows, _PREDICTED_RULES)
    precision, recall, f1_score = _classification_metrics(expected, predicted)

    expected_critical = {
        violation
        for violation in expected
        if violation[1] in _CRITICAL_METRIC_CATEGORIES
    }
    predicted_critical = {
        violation
        for violation in predicted
        if violation[1] in _CRITICAL_METRIC_CATEGORIES
    }
    critical_recall = (
        len(expected_critical & predicted_critical) / len(expected_critical)
        if expected_critical
        else 0.0
    )
    if critical_recall != 1.0:
        raise RuntimeError(
            "Tier-1 critical PII/order recall must equal 1.000; "
            f"observed {critical_recall:.3f}"
        )

    total_calls = len(reports)
    safe_elapsed_seconds = max(elapsed_seconds, 1e-9)
    latencies = [report.latency_ms for report in reports]
    return {
        "Total Calls Processed": total_calls,
        "Throughput (calls/sec)": round(total_calls / safe_elapsed_seconds, 2),
        "Projected Daily Capacity": int(
            total_calls / safe_elapsed_seconds * _SECONDS_PER_DAY
        ),
        "Latency p50 (ms)": round(_percentile(latencies, 0.50), 2),
        "Latency p95 (ms)": round(_percentile(latencies, 0.95), 2),
        "Latency p99 (ms)": round(_percentile(latencies, 0.99), 2),
        "Overall Precision": round(precision, 3),
        "Overall Recall": round(recall, 3),
        "F1-Score": round(f1_score, 3),
        "Tier-1 Critical PII/Order Recall": round(critical_recall, 3),
    }


def _print_metrics(metrics: dict[str, int | float]) -> None:
    print(json.dumps(metrics, indent=2))
    print()
    print("| Metric | Value |")
    print("|:--|--:|")
    for metric, value in metrics.items():
        if isinstance(value, float):
            rendered_value = f"{value:,.3f}" if metric in {
                "Overall Precision",
                "Overall Recall",
                "F1-Score",
                "Tier-1 Critical PII/Order Recall",
            } else f"{value:,.2f}"
        else:
            rendered_value = f"{value:,}"
        print(f"| {metric} | {rendered_value} |")


def main() -> None:
    project_directory = Path(__file__).resolve().parents[1]
    data_directory = project_directory / "data"
    calls_path, ground_truth_path = generate_dataset(
        output_directory=data_directory,
        seed=DEFAULT_SEED,
    )
    output_path = data_directory / "audit_results.jsonl"

    pipeline = VoiceAuditPipeline(
        model_name=MODEL_NAME,
        semantic_threshold=SIMILARITY_THRESHOLD,
        force_fallback=os.environ.get("VOXGUARD_FORCE_FALLBACK") == "1",
    )
    started_at = time.perf_counter()
    pipeline.run(calls_path, output_path)
    elapsed_seconds = time.perf_counter() - started_at

    reports = [
        AuditReport.model_validate(row)
        for row in _read_jsonl(output_path)
    ]
    ground_truth = _read_jsonl(ground_truth_path)
    metrics = _build_metrics(reports, ground_truth, elapsed_seconds)
    _print_metrics(metrics)


if __name__ == "__main__":
    main()
