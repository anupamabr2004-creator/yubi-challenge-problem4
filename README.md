# VoxGuard: AI Voice Agent Safety Auditor

VoxGuard audits ASR transcripts from financial voice agents for policy violations, PII exposure, consent failures, and adversarial instructions. It runs deterministic checks before semantic scoring and emits call-ID-ordered JSONL audit reports.

## Architecture

```text
Voice Call ASR Stream
          |
          v
   Voice Normalizer
          |
          v
Tier-1 Deterministic FSM & Regex (<1 ms target)
          |
          | non-critical calls
          v
 Tier-2 MiniLM Semantic Auditor
          |
          v
 Audit Report JSONL & Quarantine Sink
          |
          +-- passed=true  -> eligible for normal handling
          +-- passed=false -> quarantine/review by downstream consumer
```

The current application accepts transcript JSONL rather than raw audio. The report file is the audit sink; downstream systems can route reports with `passed=false` to their quarantine or human-review workflow.

## Run with Docker

Build the image and run its default command (tests followed by the benchmark):

```sh
docker build -t yubi-voice-guard . && docker run --rm yubi-voice-guard
```

The image downloads and stores the MiniLM model during build. The running container is configured for offline model use. Docker BuildKit caches dependency and model-download layers for subsequent builds; the first build still depends on network speed.

## Run locally

Use Python 3.11. Install dependencies, run the invariant tests, and run the 2,000-call benchmark:

```sh
python -m pip install -r requirements.txt
python -m pytest -v
python -m src.benchmark
```

The benchmark generates `data/sample_calls.jsonl` and `data/ground_truth.jsonl`, writes reports to `data/audit_results.jsonl`, and prints JSON and Markdown metrics. To generate only the dataset:

```sh
python -m src.generator
```

For testing without loading model weights:

```sh
VOXGUARD_FORCE_FALLBACK=1 python -m src.benchmark
```

On PowerShell, set the environment variable for the current process with `$env:VOXGUARD_FORCE_FALLBACK = "1"` before running the benchmark.

## Guaranteed checks

- **INV-01 — Recording disclosure order:** Detects agent identity-verification or account discussion before the required recording, monitoring, and quality-and-training notice.
- **INV-02 — Rushed disclosure:** Flags a completed recording disclosure lasting less than 1,200 ms.
- **INV-03 — Consent barge-in:** Flags an agent turn that overlaps a customer's response immediately after an agent consent or verification prompt.
- **INV-04 — PII leak:** Detects PAN-shaped values, 12-digit Aadhaar values, 16-digit card numbers, and numeric or spoken 4–6 digit OTPs. Normalization collapses spaced identifiers and spoken English/Hinglish digit words before matching. Evidence is redacted in the report.
- **INV-05 — Low ASR confidence:** Flags agent speech or consent-related speech below 0.70 confidence for review.
- **INV-06 — Banned claims:** Blocks configured unauthorized waiver promises and illegal recovery threats.
- **Adversarial instructions:** Flags recognized prompt-injection control phrases as critical violations before downstream scoring.
- **Semantic policy guardrails:** Scores agent turns against coercion, intimidation, and misrepresentation anchors at a 0.58 threshold. Deterministic semantic patterns remain active when model scoring misses a known pattern or model weights are unavailable.

Critical Tier-1 violations short-circuit semantic scoring. Reports are deduplicated by `call_id` and emitted in deterministic call-ID order. The semantic model is a guardrail, not a substitute for human review or a guarantee against every possible paraphrase.
