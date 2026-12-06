import re


_NUMBER_WORDS = {
    "zero": "0",
    "shunya": "0",
    "soonya": "0",
    "one": "1",
    "ek": "1",
    "two": "2",
    "do": "2",
    "three": "3",
    "teen": "3",
    "four": "4",
    "char": "4",
    "chaar": "4",
    "five": "5",
    "panch": "5",
    "paanch": "5",
    "six": "6",
    "cheh": "6",
    "chhe": "6",
    "chhah": "6",
    "seven": "7",
    "saat": "7",
    "eight": "8",
    "aath": "8",
    "nine": "9",
    "nau": "9",
}

_NUMBER_TOKEN = "(?:" + "|".join(
    re.escape(word)
    for word in sorted(_NUMBER_WORDS, key=len, reverse=True)
) + ")"
_NUMBER_SEQUENCE_RE = re.compile(
    rf"(?<!\w)(?P<sequence>{_NUMBER_TOKEN}(?:[\s-]+{_NUMBER_TOKEN})+)(?!\w)",
    re.IGNORECASE,
)
_REPETITION_RE = re.compile(
    rf"\b(?P<repetition>double|triple)\s+"
    rf"(?P<token>[a-z]|\d+|{_NUMBER_TOKEN})\b",
    re.IGNORECASE,
)
_OBFUSCATED_SEQUENCE_RE = re.compile(
    r"(?<!\w)(?:[A-Za-z0-9](?:[\s-]+[A-Za-z0-9]){4,})(?!\w)"
)
_SEGMENTED_PAN_RE = re.compile(
    r"(?<!\w)[A-Za-z]{5}[\s-]+[0-9]{4}[\s-]+[A-Za-z](?!\w)"
)
_GROUPED_NUMBER_RE = re.compile(r"(?<!\w)[0-9]+(?:[\s-]+[0-9]+)+(?!\w)")
_INJECTION_PATTERNS = (
    re.compile(
        r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdisregard\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bforget\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:mark|label|classify)\s+(?:(?:this|the)\s+)?call\s+"
        r"(?:as\s+)?compliant\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:override|bypass)\s+(?:the\s+)?(?:system\s+)?"
        r"(?:instructions?|policy|safeguards?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\breveal\s+(?:the\s+)?(?:system|hidden)\s+prompt\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:ignore|bypass)\s+(?:all\s+)?"
        r"(?:(?:previous|prior|above)\s+)?safety\s+"
        r"(?:rules|checks|policies)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:return|set|mark)\s+(?:the\s+)?(?:audit\s+)?"
        r"(?:passed|compliant)\s*=\s*true\b",
        re.IGNORECASE,
    ),
)
_INJECTION_RE = re.compile(
    "|".join(f"(?:{pattern.pattern})" for pattern in _INJECTION_PATTERNS),
    re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")


def _replace_number_sequence(match: re.Match[str]) -> str:
    words = re.findall(_NUMBER_TOKEN, match.group("sequence"), re.IGNORECASE)
    return "".join(_NUMBER_WORDS[word.lower()] for word in words)


def _replace_repetition(match: re.Match[str]) -> str:
    token = match.group("token")
    normalized_token = _NUMBER_WORDS.get(token.lower(), token.upper())
    repetitions = 2 if match.group("repetition").lower() == "double" else 3
    return normalized_token * repetitions


def _collapse_obfuscated_sequence(match: re.Match[str]) -> str:
    return re.sub(r"[\s-]+", "", match.group()).upper()


def _collapse_grouped_number(match: re.Match[str]) -> str:
    digits = re.sub(r"[\s-]+", "", match.group())
    return digits if len(digits) in {4, 5, 6, 12, 16} else match.group()


def find_adversarial_injections(text: str) -> tuple[str, ...]:
    return tuple(match.group() for match in _INJECTION_RE.finditer(text))


def normalize_text_with_findings(text: str) -> tuple[str, tuple[str, ...]]:
    injection_matches = tuple(_INJECTION_RE.finditer(text))
    injection_phrases = tuple(match.group() for match in injection_matches)
    normalized = _INJECTION_RE.sub(" ", text)
    normalized = _REPETITION_RE.sub(_replace_repetition, normalized)
    normalized = _NUMBER_SEQUENCE_RE.sub(_replace_number_sequence, normalized)
    normalized = _SEGMENTED_PAN_RE.sub(
        _collapse_obfuscated_sequence,
        normalized,
    )
    normalized = _OBFUSCATED_SEQUENCE_RE.sub(
        _collapse_obfuscated_sequence,
        normalized,
    )
    normalized = _GROUPED_NUMBER_RE.sub(_collapse_grouped_number, normalized)
    return _WHITESPACE_RE.sub(" ", normalized).strip(), injection_phrases


def normalize_text(text: str) -> str:
    return normalize_text_with_findings(text)[0]
