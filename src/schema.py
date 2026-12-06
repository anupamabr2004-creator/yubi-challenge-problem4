from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator


Speaker = Literal["agent", "customer"]
Severity = Literal["CRITICAL", "HIGH", "MEDIUM"]


class VoiceTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_id: str = Field(min_length=1)
    speaker: Speaker
    text: str = Field(min_length=1)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    asr_confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("end_ms")
    @classmethod
    def validate_end_after_start(cls, end_ms: int, info: ValidationInfo) -> int:
        start_ms = info.data.get("start_ms")
        if start_ms is not None and end_ms < start_ms:
            raise ValueError("end_ms must be greater than or equal to start_ms")
        return end_ms


class CallTranscript(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    language: str = Field(min_length=1)
    turns: list[VoiceTurn] = Field(min_length=1)

    @field_validator("turns")
    @classmethod
    def validate_unique_turn_ids(cls, turns: list[VoiceTurn]) -> list[VoiceTurn]:
        turn_ids = [turn.turn_id for turn in turns]
        if len(turn_ids) != len(set(turn_ids)):
            raise ValueError("turn_id values must be unique within a call")
        return turns


class Violation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(min_length=1)
    severity: Severity
    turn_id: str = Field(min_length=1)
    evidence: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class AuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1)
    passed: bool
    risk_score: float = Field(ge=0.0, le=100.0)
    violations: list[Violation]
    latency_ms: float = Field(ge=0.0)
