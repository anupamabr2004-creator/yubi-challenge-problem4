## Submission Header: Problem 4 - AI Voice Agent Safety & Invariant Verification
## Candidate Name: Anupama Kumari
## Institution & Roll Identifier: Vellore Institute of Technology, Bhopal| 23BAI10279
## GitHub Repository Link: https://github.com/anupamabr2004-creator
## Frozen Target Git Commit SHA: 86edbe393125afaff96390efd4fad616646f3e57

## 1. Problem Definition

Financial voice agents can violate consent and recovery policies, disclose sensitive identifiers, or be manipulated by instructions embedded in transcripts. VoxGuard audits ASR transcript streams and returns structured, reviewable reports while prioritizing deterministic safety checks.

## 2. Solution Approach with usecase

For a loan-servicing call, the auditor checks that recording disclosure precedes account discussion, verifies consent timing and ASR confidence, normalizes transcript text to expose spoken or obfuscated identifiers, and scores agent turns for coercion or intimidation. A violating call receives `passed=false` and evidence suitable for audit or escalation.

## 3. User Interface Design wherever applicable

There is no graphical UI. The interface is JSONL input/output plus a CLI benchmark. Each report contains the call ID, pass status, risk score, violations, and latency. A downstream reviewer can route failed reports to a quarantine queue.

## 4. System Architecture & Technical Approach

Python 3.11, Pydantic schemas, a voice-specific normalization pass, a Tier-1 finite-state and regex auditor, and a Tier-2 `all-MiniLM-L6-v2` semantic auditor form the processing path. The pipeline streams JSONL, short-circuits critical deterministic violations, processes remaining calls in bounded process-pool micro-batches, and writes deduplicated reports in call-ID order. Model inference uses pre-encoded policy anchors; deterministic semantic patterns provide fallback coverage.

## 5. Invariants, Concurrency & Edge Conditions

Checks cover disclosure order, disclosure duration below 1,200 ms, consent/verification barge-in, PAN/Aadhaar/card/OTP leakage, ASR confidence below 0.70, and configured unauthorized guarantees or recovery threats. Prompt-injection phrases are flagged critically. Normalization handles English/Hinglish digit words, repeated digits, and spaced or hyphenated identifiers. Bounded in-flight batches limit queued work; stable sorting and call-ID deduplication make report ordering repeatable. Model-unavailable behavior falls back to deterministic patterns.

## 6. Empirical Benchmarks & Performance Metrics

Validated Docker run: 2,000 generated calls; 9 tests passed; precision 1.000, recall 1.000, F1 1.000, and Tier-1 critical recall 1.000. The observed run reported 46.38 calls/sec, projected capacity 4,007,348 calls/day, and p50/p95/p99 latency of 3,662.97/17,229.72/17,382.19 ms. These are one environment's results, not service-level guarantees.

Submission-environment benchmark output: 

| Metric | Value |
|:--|--:|
| Total Calls Processed | 2,000 |
| Throughput (calls/sec) | 35.01 |
| Projected Daily Capacity | 3,024,466 |
| Latency p50 (ms) | 2,237.75 |
| Latency p95 (ms) | 16,770.70 |
| Latency p99 (ms) | 17,238.31 |
| Overall Precision | 1.000 |
| Overall Recall | 1.000 |
| F1-Score | 1.000 |
| Tier-1 Critical PII/Order Recall | 1.000 |

## 7. Trade-Off Analysis & Scalability Limits

Tier-1 checks are inexpensive and fail closed for encoded patterns; semantic inference costs more CPU and adds tail latency. The MiniLM threshold trades sensitivity against false positives, and deterministic fallback patterns cannot cover every novel paraphrase. The prototype uses local process workers and JSONL, not a distributed production queue. For a 10x increase to 1M calls/day, partition ASR events through Kafka, autoscale stateless audit consumers, and export or execute the semantic model with ONNX Runtime for lower inference overhead. Preserve bounded queues, backpressure, idempotent call keys, and human review for uncertain or high-risk outputs. Capacity must be load-tested before production claims.

## 8. AI Assistance Audit Log

A real PII-detection bug appeared when regexes relied on word boundaries: a PAN spoken as `A B C D E 1 2 3 4 F` did not match the contiguous PAN expression because spaces separated every character. I reproduced the miss with a transcript test, traced the input through the regex path, and added a dedicated normalization pass before invariant matching. It collapses segmented alphanumeric identifiers and converts spoken English/Hinglish digits and “double/triple” forms to digits; the normalized value then matches the PAN/OTP patterns. Regression tests cover spaced PANs and spoken OTPs.
