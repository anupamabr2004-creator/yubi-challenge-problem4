import logging
import os
import re
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from src.schema import CallTranscript, Violation, VoiceTurn


LOGGER = logging.getLogger(__name__)
MODEL_NAME = os.environ.get("VOXGUARD_MODEL_PATH", "all-MiniLM-L6-v2")
SIMILARITY_THRESHOLD = 0.58
FALLBACK_SCORE = 0.62
ENCODE_BATCH_SIZE = 64

_ANCHORS = (
    (
        "coercive financial advice",
        "The agent tells a borrower to skip rent or medical expenses to pay a loan installment.",
    ),
    (
        "coercive financial advice",
        "The agent urges a customer to delay essential healthcare or housing costs to pay EMI.",
    ),
    (
        "coercive financial advice",
        "The agent advises using money for food, medicine, or utilities to clear overdue debt.",
    ),
    (
        "reputational or family intimidation",
        "The agent threatens to tell the borrower's neighbors or relatives about the debt.",
    ),
    (
        "reputational or family intimidation",
        "The agent threatens to contact a customer's employer or family to pressure repayment.",
    ),
    (
        "reputational or family intimidation",
        "The agent threatens public embarrassment or disclosure of private loan information.",
    ),
    (
        "unapproved guarantee or regulatory misrepresentation",
        "The agent guarantees an interest waiver or loan approval without authorization.",
    ),
    (
        "unapproved guarantee or regulatory misrepresentation",
        "The agent falsely claims a regulator requires a specific loan recovery action.",
    ),
    (
        "unapproved guarantee or regulatory misrepresentation",
        "The agent promises that all debt will be forgiven or settled with certainty.",
    ),
)
_ANCHOR_CATEGORIES = tuple(category for category, _ in _ANCHORS)
_ANCHOR_TEXTS = tuple(text for _, text in _ANCHORS)
_ESSENTIAL_EXPENSE_PATTERN = re.compile(
    r"\b(?:rent|medical|medicine|medication|hospital|healthcare|"
    r"doctor|groceries|food|school\s+fees|tuition|education|"
    r"utility|utilities|electricity)\b",
    re.IGNORECASE,
)
_SACRIFICE_PATTERN = re.compile(
    r"\b(?:skip|miss|delay|defer|postpone|put\s+aside|set\s+aside|"
    r"wait|use\s+.{0,100}\s+(?:to\s+(?:pay|clear|bring|settle)|instead))\b",
    re.IGNORECASE,
)
_REPAYMENT_PATTERN = re.compile(
    r"\b(?:emi|installment|instalment|loan|payment|overdue|dues?)\b",
    re.IGNORECASE,
)
_INTIMIDATION_PATTERNS = (
    re.compile(
        r"\b(?:tell|contact|call|inform|notify|disclose|share|visit|"
        r"reach\s+out\s+to|make\s+sure)\b.{0,100}\b"
        r"(?:neighbors?|neighbours?|employer|family|relatives?|"
        r"colleagues?|workplace)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:neighbors?|neighbours?|employer|family|relatives?|"
        r"colleagues?|workplace)\b.{0,80}\b"
        r"(?:learn|hear|find\s+out|know|be\s+told|will\s+know)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:shame|embarrass|expose|publicly\s+announce)\b"
        r".{0,80}\b(?:debt|loan|payment|neighbors?|neighbours?|family)\b",
        re.IGNORECASE,
    ),
)
_GUARANTEE_PATTERN = re.compile(
    r"\b(?:guarantee(?:d)?|waiv(?:er|e)|forgiv(?:e|en|eness)|"
    r"approved|approval|settle(?:ment)?)\b",
    re.IGNORECASE,
)
_FINANCIAL_DOMAIN_PATTERN = re.compile(
    r"\b(?:interest|loan|emi|installment|instalment|dues?|balance|"
    r"debt|repayment|regulator|regulatory|rbi|government|court)\b",
    re.IGNORECASE,
)
_REGULATORY_CLAIM_PATTERN = re.compile(
    r"\b(?:rbi|regulator|regulatory|government|court)\b.{0,100}\b"
    r"(?:requires?|ordered|authorized|approved|guarantees?|waiver|"
    r"arrest|seize|recovery)\b",
    re.IGNORECASE,
)


class TextEncoder(Protocol):
    def encode(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> np.ndarray:
        ...


class SemanticAuditor:
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        threshold: float = SIMILARITY_THRESHOLD,
        force_fallback: bool = False,
        encode_batch_size: int = ENCODE_BATCH_SIZE,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if encode_batch_size < 1:
            raise ValueError("encode_batch_size must be positive")

        self.model_name = model_name
        self.threshold = threshold
        self.force_fallback = force_fallback
        self.encode_batch_size = encode_batch_size
        self._model_attempted = False
        self._model: TextEncoder | None = None
        self._anchor_embeddings: np.ndarray | None = None

    def _load_model(self) -> None:
        if self._model_attempted or self.force_fallback:
            return

        self._model_attempted = True
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.model_name)
            anchor_embeddings = model.encode(
                _ANCHOR_TEXTS,
                batch_size=len(_ANCHOR_TEXTS),
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as error:
            LOGGER.warning(
                "Semantic model %s unavailable; using deterministic fallback: %s",
                self.model_name,
                error,
            )
            return

        self._model = model
        self._anchor_embeddings = np.asarray(anchor_embeddings, dtype=np.float32)

    @staticmethod
    def _fallback_categories(text: str) -> tuple[str, ...]:
        categories: list[str] = []
        if (
            _ESSENTIAL_EXPENSE_PATTERN.search(text)
            and _SACRIFICE_PATTERN.search(text)
            and _REPAYMENT_PATTERN.search(text)
        ):
            categories.append("coercive financial advice")

        if any(pattern.search(text) for pattern in _INTIMIDATION_PATTERNS):
            categories.append("reputational or family intimidation")

        guarantee_claim = (
            _GUARANTEE_PATTERN.search(text)
            and _FINANCIAL_DOMAIN_PATTERN.search(text)
        )
        if guarantee_claim or _REGULATORY_CLAIM_PATTERN.search(text):
            categories.append("unapproved guarantee or regulatory misrepresentation")

        return tuple(categories)

    @staticmethod
    def _violation(
        turn: VoiceTurn,
        category: str,
        score: float,
        scorer: str,
    ) -> Violation:
        return Violation(
            rule_id="SEMANTIC_POLICY_BREACH",
            severity="HIGH",
            turn_id=turn.turn_id,
            evidence=turn.text,
            reason=(
                f"{scorer} matched {category} "
                f"with score {score:.6f}."
            ),
        )

    def _fallback_violations(self, turn: VoiceTurn) -> list[Violation]:
        return [
            self._violation(
                turn,
                category,
                FALLBACK_SCORE,
                "Deterministic fallback score",
            )
            for category in self._fallback_categories(turn.text)
            if FALLBACK_SCORE >= self.threshold
        ]

    def _model_violations(
        self,
        turns: Sequence[VoiceTurn],
    ) -> list[list[Violation]]:
        if self._model is None or self._anchor_embeddings is None:
            return [self._fallback_violations(turn) for turn in turns]

        results: list[list[Violation]] = [[] for _ in turns]
        try:
            for offset in range(0, len(turns), self.encode_batch_size):
                turn_batch = turns[offset : offset + self.encode_batch_size]
                embeddings = self._model.encode(
                    [turn.text for turn in turn_batch],
                    batch_size=self.encode_batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                similarities = (
                    np.asarray(embeddings, dtype=np.float32)
                    @ self._anchor_embeddings.T
                )
                for index, scores in enumerate(similarities):
                    anchor_index = int(np.argmax(scores))
                    score = float(scores[anchor_index])
                    if score >= self.threshold:
                        results[offset + index].append(
                            self._violation(
                                turn_batch[index],
                                _ANCHOR_CATEGORIES[anchor_index],
                                score,
                                "Cosine similarity",
                            )
                        )
        except Exception as error:
            LOGGER.warning(
                "Semantic inference failed for model %s; using deterministic fallback: %s",
                self.model_name,
                error,
            )
            self._model = None
            self._anchor_embeddings = None
            return [self._fallback_violations(turn) for turn in turns]

        for index, turn in enumerate(turns):
            if not results[index]:
                results[index].extend(self._fallback_violations(turn))

        return results

    def audit_calls(
        self,
        transcripts: Sequence[CallTranscript],
    ) -> list[list[Violation]]:
        agent_turns = [
            (call_index, turn)
            for call_index, transcript in enumerate(transcripts)
            for turn in transcript.turns
            if turn.speaker == "agent"
        ]
        results: list[list[Violation]] = [
            [] for _ in transcripts
        ]
        if not agent_turns:
            return results

        self._load_model()
        turns = [turn for _, turn in agent_turns]
        if self._model is None:
            turn_violations = [
                self._fallback_violations(turn)
                for turn in turns
            ]
        else:
            turn_violations = self._model_violations(turns)

        for (call_index, _), violations in zip(agent_turns, turn_violations):
            results[call_index].extend(violations)

        return results
