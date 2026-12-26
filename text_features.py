"""Text encoding and tiny training dataset for NOVA 0.3."""

# NOVA 0.3 starts with a deliberately small, fixed Japanese character set.
VOCAB = tuple(dict.fromkeys("こんにちはおはようこんばんはありがとうありがとどうもさようならまたねバイバイ"))

LABELS = ["あいさつ", "感謝", "別れ"]

# These examples teach simple character-pattern classification, not general language understanding.
TRAINING_DATA = [
    ("こんにちは", 0),
    ("おはよう", 0),
    ("こんばんは", 0),
    ("ありがとう", 1),
    ("ありがと", 1),
    ("どうも", 1),
    ("さようなら", 2),
    ("またね", 2),
    ("バイバイ", 2),
]


def encode_text(text: str) -> list[float]:
    """Encode text as a binary character-presence vector."""
    return [1.0 if character in text else 0.0 for character in VOCAB]


def has_known_character(text: str) -> bool:
    """Return True if at least one character is in NOVA's current vocabulary."""
    return any(character in VOCAB for character in text)
