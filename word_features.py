"""Word-level features and a tiny training set for NOVA 0.4.

Japanese text is segmented by longest matching entries in a small, fixed
vocabulary. This is a teaching experiment, not a general Japanese tokenizer.
"""

VOCAB = (
    "りんご", "バナナ", "おにぎり", "パン",
    "ねこ", "いぬ", "うさぎ", "とり",
    "でんしゃ", "くるま", "ひこうき", "じてんしゃ",
)

LABELS = ["食べ物", "動物", "乗り物"]

TRAINING_DATA = [
    ("りんご", 0),
    ("バナナ", 0),
    ("おにぎり", 0),
    ("パン", 0),
    ("ねこ", 1),
    ("いぬ", 1),
    ("うさぎ", 1),
    ("とり", 1),
    ("でんしゃ", 2),
    ("くるま", 2),
    ("ひこうき", 2),
    ("じてんしゃ", 2),
]


def tokenize_words(text: str) -> list[str]:
    """Split text using longest matches from the fixed vocabulary.

    Spaces are optional. Unknown characters are skipped, so callers should
    use has_known_word() to check whether at least one known token was found.
    """
    remaining = text.replace(" ", "").replace("　", "")
    tokens = []
    while remaining:
        match = next(
            (word for word in sorted(VOCAB, key=len, reverse=True)
             if remaining.startswith(word)),
            None,
        )
        if match is None:
            remaining = remaining[1:]
        else:
            tokens.append(match)
            remaining = remaining[len(match):]
    return tokens


def encode_words(text: str) -> list[float]:
    """Encode known word presence as a binary feature vector."""
    tokens = set(tokenize_words(text))
    return [1.0 if word in tokens else 0.0 for word in VOCAB]


def has_known_word(text: str) -> bool:
    """Return True if the text contains at least one known vocabulary word."""
    return bool(tokenize_words(text))
