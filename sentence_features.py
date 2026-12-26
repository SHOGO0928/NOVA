"""Bag-of-words features for the NOVA 0.5 short-text experiment.

Only words from the small NOVA vocabulary are recognized. Word order and
unknown particles/punctuation are ignored; this is not general Japanese NLP.
"""

from word_features import LABELS, VOCAB, has_known_word, tokenize_words


def encode_sentence(text: str) -> list[float]:
    """Return a word-count vector in the fixed vocabulary order.

    Counts are capped at 3 so repeated known words can contribute without
    allowing very long input to create arbitrarily large feature values.
    """
    tokens = tokenize_words(text)
    return [float(min(tokens.count(word), 3)) for word in VOCAB]


__all__ = ["LABELS", "VOCAB", "encode_sentence", "has_known_word", "tokenize_words"]
