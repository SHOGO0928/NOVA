"""Phrase-level lexical features for the NOVA 0.6 experiment.

This version recognizes a small set of known nouns and action words.
It is a controlled phrase-pattern experiment, not general Japanese language
understanding or a full grammar parser.
"""

from word_features import LABELS, VOCAB, has_known_word, tokenize_words

VERB_FEATURES = ("いる", "食べる", "乗る", "好き", "鳴く", "走る")
PARTICLE_FEATURES = ("が", "を", "に")


def encode_phrase(text: str) -> list[float]:
    """Encode known nouns, selected verbs, and particles as binary/count features."""
    tokens = tokenize_words(text)
    word_features = [float(min(tokens.count(word), 3)) for word in VOCAB]
    verb_features = [1.0 if verb in text else 0.0 for verb in VERB_FEATURES]
    particle_features = [1.0 if particle in text else 0.0 for particle in PARTICLE_FEATURES]
    return word_features + verb_features + particle_features


__all__ = [
    "LABELS", "VOCAB", "VERB_FEATURES", "PARTICLE_FEATURES",
    "encode_phrase", "has_known_word", "tokenize_words",
]
