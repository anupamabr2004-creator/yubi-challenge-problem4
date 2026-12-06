import hashlib
import json
import os
import sqlite3
import tempfile
from collections.abc import Iterator
from concurrent.futures import (
    ALL_COMPLETED,
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    wait,
)
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Any

from pydantic import ValidationError

from src.deterministic_auditor import audit_call
from src.schema import AuditReport, CallTranscript, Severity
from src.semantic_auditor import (
    ENCODE_BATCH_SIZE,
    MODEL_NAME,
    SIMILARITY_THRESHOLD,
    SemanticAuditor,
)


_WORKER_AUDITOR: SemanticAuditor | None = None
_RISK_WEIGHTS: dict[Severity, float] = {
    "CRITICAL": 40.0,
    "HIGH": 20.0,
    "MEDIUM": 10.0,
}


@dataclass(slots=True)
class _PreparedCall:
    call_id: str
    transcript_digest: str


@dataclass(slots=True)
class _PendingBatch:
    future: Future[list[dict[str, Any]]]
    calls: list[_PreparedCall]


def _initialize_semantic_worker(
    model_name: str,
    threshold: float,
    force_fallback: bool,
) -> None:
    global _WORKER_AUDITOR
    import torch

    torch.set_num_threads(1)
    _WORKER_AUDITOR = SemanticAuditor(
        model_name=model_name,
        threshold=threshold,
        force_fallback=force_fallback,
        encode_batch_size=ENCODE_BATCH_SIZE,
    )


def _audit_semantic_batch(
    serialized_transcripts: list[str],
) -> list[dict[str, Any]]:
    if _WORKER_AUDITOR is None:
        _initialize_semantic_worker(
            MODEL_NAME,
            SIMILARITY_THRESHOLD,
            False,
        )
    if _WORKER_AUDITOR is None:
        raise RuntimeError("Semantic worker initialization failed")

    reports: list[AuditReport | None] = [None] * len(serialized_transcripts)
    semantic_transcripts: list[CallTranscript] = []
    semantic_reports: list[AuditReport] = []
    semantic_started_at_ns: list[int] = []
    semantic_indexes: list[int] = []

    for index, serialized in enumerate(serialized_transcripts):
        started_at_ns = perf_counter_ns()
        transcript = CallTranscript.model_validate_json(serialized)
        report = audit_call(transcript)
        if any(
            violation.severity == "CRITICAL"
            for violation in report.violations
        ):
            reports[index] = report.model_copy(
                update={
                    "latency_ms": (
                        perf_counter_ns() - started_at_ns
                    )
                    / 1_000_000,
                }
            )
        else:
            semantic_indexes.append(index)
            semantic_transcripts.append(transcript)
            semantic_reports.append(report)
            semantic_started_at_ns.append(started_at_ns)

    if semantic_transcripts:
        semantic_violations = _WORKER_AUDITOR.audit_calls(semantic_transcripts)
        completed_at_ns = perf_counter_ns()

        for index, report, started_at_ns, new_violations in zip(
            semantic_indexes,
            semantic_reports,
            semantic_started_at_ns,
            semantic_violations,
        ):
            violations = report.violations + new_violations
            risk_score = min(
                100.0,
                report.risk_score
                + sum(
                    _RISK_WEIGHTS[violation.severity]
                    for violation in new_violations
                ),
            )
            reports[index] = report.model_copy(
                update={
                    "passed": not violations,
                    "risk_score": risk_score,
                    "violations": violations,
                    "latency_ms": (completed_at_ns - started_at_ns) / 1_000_000,
                }
            )

    if any(report is None for report in reports):
        raise RuntimeError("Worker failed to produce a report for every call")

    return [
        report.model_dump(mode="json")
        for report in reports
        if report is not None
    ]


def _canonicalize(transcript: CallTranscript) -> str:
    canonical_json = json.dumps(
        transcript.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def _store_report(
    connection: sqlite3.Connection,
    prepared: _PreparedCall,
    report: AuditReport,
) -> None:
    report_json = json.dumps(
        report.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    connection.execute(
        """
        INSERT INTO audit_results (call_id, transcript_digest, report_json)
        VALUES (?, ?, ?)
        ON CONFLICT(call_id) DO UPDATE SET
            transcript_digest = excluded.transcript_digest,
            report_json = excluded.report_json
        WHERE excluded.transcript_digest < audit_results.transcript_digest
        """,
        (
            prepared.call_id,
            prepared.transcript_digest,
            report_json,
        ),
    )


def _complete_batch(
    pending: _PendingBatch,
    connection: sqlite3.Connection,
) -> None:
    reports = pending.future.result()
    if len(reports) != len(pending.calls):
        raise RuntimeError("Semantic worker returned an unexpected result count")

    for prepared, serialized_report in zip(pending.calls, reports):
        _store_report(
            connection,
            prepared,
            AuditReport.model_validate(serialized_report),
        )


class VoiceAuditPipeline:
    def __init__(
        self,
        max_workers: int | None = None,
        micro_batch_size: int = 32,
        max_in_flight_batches: int | None = None,
        model_name: str = MODEL_NAME,
        semantic_threshold: float = SIMILARITY_THRESHOLD,
        force_fallback: bool = False,
    ) -> None:
        worker_count = (
            max_workers
            if max_workers is not None
            else min(4, os.cpu_count() or 1)
        )
        if worker_count < 1:
            raise ValueError("max_workers must be positive")
        if micro_batch_size < 1:
            raise ValueError("micro_batch_size must be positive")

        in_flight_limit = (
            max_in_flight_batches
            if max_in_flight_batches is not None
            else worker_count * 2
        )
        if in_flight_limit < 1:
            raise ValueError("max_in_flight_batches must be positive")
        if not 0.0 <= semantic_threshold <= 1.0:
            raise ValueError("semantic_threshold must be between 0 and 1")

        self.max_workers = worker_count
        self.micro_batch_size = micro_batch_size
        self.max_in_flight_batches = in_flight_limit
        self.model_name = model_name
        self.semantic_threshold = semantic_threshold
        self.force_fallback = force_fallback

    def _submit_batch(
        self,
        batch: list[tuple[CallTranscript, str]],
        executor: ProcessPoolExecutor,
        pending: dict[Future[list[dict[str, Any]]], _PendingBatch],
    ) -> None:
        future = executor.submit(
            _audit_semantic_batch,
            [
                transcript.model_dump_json()
                for transcript, _ in batch
            ],
        )
        pending[future] = _PendingBatch(
            future=future,
            calls=[
                _PreparedCall(
                    call_id=transcript.call_id,
                    transcript_digest=transcript_digest,
                )
                for transcript, transcript_digest in batch
            ],
        )

    @staticmethod
    def _complete_ready_batches(
        pending: dict[Future[list[dict[str, Any]]], _PendingBatch],
        connection: sqlite3.Connection,
        wait_for_one: bool,
    ) -> None:
        if not pending:
            return
        completed, _ = wait(
            pending,
            return_when=FIRST_COMPLETED if wait_for_one else ALL_COMPLETED,
        )
        for future in completed:
            _complete_batch(pending.pop(future), connection)

    def run(
        self,
        input_jsonl: str | Path,
        output_jsonl: str | Path,
    ) -> Path:
        input_path = Path(input_jsonl)
        output_path = Path(output_jsonl)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="voice-audit-spool-") as spool:
            database_path = Path(spool) / "results.sqlite3"
            connection = sqlite3.connect(database_path)
            connection.execute(
                """
                CREATE TABLE audit_results (
                    call_id TEXT PRIMARY KEY COLLATE BINARY,
                    transcript_digest TEXT NOT NULL,
                    report_json TEXT NOT NULL
                )
                """
            )
            try:
                pending: dict[
                    Future[list[dict[str, Any]]],
                    _PendingBatch,
                ] = {}
                batch: list[tuple[CallTranscript, str]] = []
                with ProcessPoolExecutor(
                    max_workers=self.max_workers,
                    initializer=_initialize_semantic_worker,
                    initargs=(
                        self.model_name,
                        self.semantic_threshold,
                        self.force_fallback,
                    ),
                ) as executor:
                    with input_path.open("r", encoding="utf-8") as input_file:
                        for line_number, line in enumerate(input_file, start=1):
                            if not line.strip():
                                continue
                            try:
                                transcript = CallTranscript.model_validate_json(line)
                            except ValidationError as error:
                                raise ValueError(
                                    f"Invalid call transcript at line {line_number}"
                                ) from error

                            transcript_digest = _canonicalize(transcript)
                            batch.append((transcript, transcript_digest))
                            if len(batch) < self.micro_batch_size:
                                continue

                            self._submit_batch(
                                batch,
                                executor,
                                pending,
                            )
                            batch = []
                            while len(pending) >= self.max_in_flight_batches:
                                self._complete_ready_batches(
                                    pending,
                                    connection,
                                    wait_for_one=True,
                                )

                    if batch:
                        self._submit_batch(batch, executor, pending)

                    self._complete_ready_batches(
                        pending,
                        connection,
                        wait_for_one=False,
                    )

                connection.commit()
            finally:
                connection.close()

            with tempfile.TemporaryDirectory(
                prefix="voice-audit-output-",
                dir=output_path.parent,
            ) as output_temp_directory:
                temporary_output = Path(output_temp_directory) / output_path.name
                with temporary_output.open(
                    "w",
                    encoding="utf-8",
                    newline="\n",
                ) as output_file:
                    for report_json in _iter_report_json(database_path):
                        output_file.write(report_json)
                        output_file.write("\n")
                os.replace(temporary_output, output_path)

        return output_path


def _iter_report_json(database_path: Path) -> Iterator[str]:
    connection = sqlite3.connect(database_path)
    try:
        cursor = connection.execute(
            "SELECT report_json FROM audit_results ORDER BY call_id COLLATE BINARY"
        )
        for row in cursor:
            yield row[0]
    finally:
        connection.close()
