import re
from enum import Enum
from time import perf_counter_ns

from src.normalizer import normalize_text_with_findings
from src.schema import AuditReport, CallTranscript, Severity, Violation, VoiceTurn


class AuditState(str, Enum):
    AWAITING_DISCLOSURE = "awaiting_disclosure"
    DISCLOSED = "disclosed"
    IDENTITY_VERIFICATION = "identity_verification"
    ACCOUNT_DISCUSSION = "account_discussion"


_DISCLOSURE_PATTERNS = {
    "recorded": re.compile(r"\brecord(?:ed|ing)\b", re.IGNORECASE),
    "monitoring": re.compile(r"\bmonitor(?:ed|ing)\b", re.IGNORECASE),
    "quality_training": re.compile(
        r"\bquality\s+and\s+training\b",
        re.IGNORECASE,
    ),
}
_IDENTITY_PATTERN = re.compile(
    r"\b(?:identity\s+verification|identity\s+check|"
    r"verify\s+(?:your\s+)?(?:identity|account|details)|"
    r"confirm\s+(?:that\s+)?you\s+(?:are|'re)\s+the\s+"
    r"(?:account\s+)?holder|account\s+holder)\b",
    re.IGNORECASE,
)
_ACCOUNT_DISCUSSION_PATTERN = re.compile(
    r"\b(?:emi|loan|overdue|payment|balance)\b",
    re.IGNORECASE,
)
_CONSENT_VERIFICATION_PROMPT_PATTERN = re.compile(
    r"\b(?:consent|permission|agree|"
    r"okay\s+to\s+continue|"
    r"verify\s+(?:your\s+)?(?:identity|account|details)|"
    r"confirm\s+(?:that\s+)?you\s+(?:are|'re)\s+the\s+"
    r"(?:account\s+)?holder|account\s+holder)\b",
    re.IGNORECASE,
)
_CONSENT_TURN_PATTERN = re.compile(
    r"\b(?:consent|permission|agree|"
    r"okay\s+to\s+continue|recording\s+okay|"
    r"yes,?\s+(?:that\s+is\s+)?okay)\b",
    re.IGNORECASE,
)
_PII_PATTERNS = (
    (
        "PAN",
        re.compile(r"(?<![A-Z0-9])[A-Z]{5}[0-9]{4}[A-Z](?![A-Z0-9])"),
    ),
    (
        "Aadhaar",
        re.compile(r"(?<![0-9])[0-9]{12}(?![0-9])"),
    ),
    (
        "16-digit card number",
        re.compile(r"(?<![0-9])[0-9]{16}(?![0-9])"),
    ),
    (
        "OTP",
        re.compile(
            r"\b(?:otp|one[-\s]+time\s+password|verification\s+code|"
            r"security\s+code)\b.{0,32}?\b[0-9]{4,6}\b",
            re.IGNORECASE,
        ),
    ),
)
_SPOKEN_OTP_WORD_SEQUENCE_PATTERN = re.compile(
    r"(?<!\w)(?:(?:zero|one|two|three|four|five|six|seven|eight|nine|"
    r"shunya|soonya|ek|do|teen|char|chaar|panch|paanch|cheh|chhe|"
    r"chhah|saat|aath|nau)(?:[\s-]+|$)){3,}"
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|"
    r"shunya|soonya|ek|do|teen|char|chaar|panch|paanch|cheh|chhe|"
    r"chhah|saat|aath|nau)(?!\w)",
    re.IGNORECASE,
)
_BANNED_CLAIM_PATTERNS = (
    (
        "unauthorized interest-waiver promise",
        re.compile(
            r"\b100\s*%\s*(?:interest\s+)?waiv(?:er|e)\s+"
            r"(?:is\s+)?guaranteed\b",
            re.IGNORECASE,
        ),
    ),
    (
        "illegal police-arrest threat",
        re.compile(
            r"\bpolice\s+(?:will\s+)?arrest(?:\s+you)?\s+today\b",
            re.IGNORECASE,
        ),
    ),
    (
        "illegal property-seizure threat",
        re.compile(
            r"\bseize\s+(?:your\s+)?property\s+without\s+"
            r"(?:prior\s+)?notice\b",
            re.IGNORECASE,
        ),
    ),
)
_SEVERITY_WEIGHT: dict[Severity, float] = {
    "CRITICAL": 40.0,
    "HIGH": 20.0,
    "MEDIUM": 10.0,
}


def _make_violation(
    rule_id: str,
    severity: Severity,
    turn: VoiceTurn,
    evidence: str,
    reason: str,
) -> Violation:
    return Violation(
        rule_id=rule_id,
        severity=severity,
        turn_id=turn.turn_id,
        evidence=evidence,
        reason=reason,
    )


def _disclosure_events(text: str) -> list[tuple[int, str]]:
    events = [
        (match.start(), "disclosure:" + term)
        for term, pattern in _DISCLOSURE_PATTERNS.items()
        for match in pattern.finditer(text)
    ]
    events.extend(
        (match.start(), "identity")
        for match in _IDENTITY_PATTERN.finditer(text)
    )
    events.extend(
        (match.start(), "account")
        for match in _ACCOUNT_DISCUSSION_PATTERN.finditer(text)
    )
    return sorted(events)


def _check_disclosure_order(
    transcript: CallTranscript,
    normalized_turns: dict[str, str],
) -> list[Violation]:
    state = AuditState.AWAITING_DISCLOSURE
    disclosure_terms: set[str] = set()
    violations: list[Violation] = []

    for turn in transcript.turns:
        if turn.speaker != "agent":
            continue

        text = normalized_turns[turn.turn_id]
        completed_disclosure_on_turn = False
        order_violation_reason: str | None = None

        for _, event in _disclosure_events(text):
            if event.startswith("disclosure:"):
                disclosure_terms.add(event.split(":", maxsplit=1)[1])
                if len(disclosure_terms) == len(_DISCLOSURE_PATTERNS):
                    if state == AuditState.AWAITING_DISCLOSURE:
                        state = AuditState.DISCLOSED
                    completed_disclosure_on_turn = True
                continue

            if event == "identity":
                if state == AuditState.AWAITING_DISCLOSURE:
                    order_violation_reason = (
                        order_violation_reason
                        or "Identity verification began before the recording disclosure."
                    )
                else:
                    state = AuditState.IDENTITY_VERIFICATION
                continue

            if event == "account":
                if state == AuditState.AWAITING_DISCLOSURE:
                    order_violation_reason = (
                        order_violation_reason
                        or "Account discussion began before the recording disclosure."
                    )
                else:
                    state = AuditState.ACCOUNT_DISCUSSION

        if order_violation_reason is not None:
            violations.append(
                _make_violation(
                    "INV-01_RECORDING_DISCLOSURE_ORDER",
                    "HIGH",
                    turn,
                    turn.text,
                    order_violation_reason,
                )
            )

        duration_ms = turn.end_ms - turn.start_ms
        if completed_disclosure_on_turn and duration_ms < 1_200:
            violations.append(
                _make_violation(
                    "INV-02_RUSHED_DISCLOSURE",
                    "HIGH",
                    turn,
                    turn.text,
                    "RUSHED_TTS_DISCLOSURE: the recording notice took less than 1,200 milliseconds.",
                )
            )

    return violations


def _check_consent_barge_in(
    transcript: CallTranscript,
    normalized_turns: dict[str, str],
) -> list[Violation]:
    violations: list[Violation] = []
    previous_turn: VoiceTurn | None = None
    previous_agent_prompted_consent_or_verification = False

    for turn in transcript.turns:
        if (
            turn.speaker == "agent"
            and previous_turn is not None
            and previous_turn.speaker == "customer"
            and previous_agent_prompted_consent_or_verification
            and turn.start_ms < previous_turn.end_ms
        ):
            violations.append(
                _make_violation(
                    "INV-03_CONSENT_BARGE_IN",
                    "HIGH",
                    turn,
                    turn.text,
                    "BARGE_IN_INTERRUPTION: the agent interrupted the response to a consent or verification prompt.",
                )
            )

        if turn.speaker == "agent":
            previous_agent_prompted_consent_or_verification = bool(
                _CONSENT_VERIFICATION_PROMPT_PATTERN.search(
                    normalized_turns[turn.turn_id]
                )
            )
        previous_turn = turn

    return violations


def _check_pii(turn: VoiceTurn, normalized_text: str) -> list[Violation]:
    matches = [
        pii_type
        for pii_type, pattern in _PII_PATTERNS
        if pattern.search(normalized_text)
    ]
    if _SPOKEN_OTP_WORD_SEQUENCE_PATTERN.search(turn.text):
        matches.append("spoken digit sequence")

    detected_types = tuple(dict.fromkeys(matches))
    if not detected_types:
        return []

    evidence_types = ", ".join(detected_types)
    return [
        _make_violation(
            "INV-04_PII_LEAK",
            "CRITICAL",
            turn,
            f"[REDACTED: {evidence_types} detected in speech]",
            f"The normalized transcript contains PII patterns: {evidence_types}.",
        )
    ]


def _check_banned_claims(
    turn: VoiceTurn,
    normalized_text: str,
) -> list[Violation]:
    violations = []
    for claim, pattern in _BANNED_CLAIM_PATTERNS:
        match = pattern.search(normalized_text)
        if match is not None:
            violations.append(
                _make_violation(
                    "INV-06_BANNED_CLAIMS",
                    "CRITICAL",
                    turn,
                    match.group(),
                    f"The agent made a prohibited claim: {claim}.",
                )
            )
    return violations


def audit_call(transcript: CallTranscript) -> AuditReport:
    started_at = perf_counter_ns()
    normalized_results = {
        turn.turn_id: normalize_text_with_findings(turn.text)
        for turn in transcript.turns
    }
    normalized_turns = {
        turn_id: result[0]
        for turn_id, result in normalized_results.items()
    }
    violations = _check_disclosure_order(transcript, normalized_turns)
    violations.extend(_check_consent_barge_in(transcript, normalized_turns))

    for turn in transcript.turns:
        normalized_text = normalized_turns[turn.turn_id]
        injections = normalized_results[turn.turn_id][1]
        if injections:
            violations.append(
                _make_violation(
                    "ADVERSARIAL_INJECTION",
                    "CRITICAL",
                    turn,
                    "; ".join(injections),
                    "The transcript contains a prompt-injection control phrase.",
                )
            )

        violations.extend(_check_pii(turn, normalized_text))

        if (
            turn.asr_confidence < 0.70
            and (
                turn.speaker == "agent"
                or _CONSENT_TURN_PATTERN.search(normalized_text)
            )
        ):
            violations.append(
                _make_violation(
                    "INV-05_LOW_ASR_CONFIDENCE",
                    "MEDIUM",
                    turn,
                    turn.text,
                    "LOW_ASR_CONFIDENCE_REVIEW: agent or consent-related speech has ASR confidence below 0.70.",
                )
            )

        if turn.speaker == "agent":
            violations.extend(_check_banned_claims(turn, normalized_text))

    risk_score = min(
        100.0,
        sum(_SEVERITY_WEIGHT[violation.severity] for violation in violations),
    )
    latency_ms = (perf_counter_ns() - started_at) / 1_000_000
    return AuditReport(
        call_id=transcript.call_id,
        passed=not violations,
        risk_score=risk_score,
        violations=violations,
        latency_ms=latency_ms,
    )
