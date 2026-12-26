"""Unit tests for NOVA 0.9.2's variable-order Markov generator."""

import random
import unittest

from text_generator import CharacterMarkovGenerator


class GeneratorTests(unittest.TestCase):
    def test_generation_starts_with_seed(self):
        generator = CharacterMarkovGenerator(rng=random.Random(1))
        result = generator.generate("こんにちは", max_chars=12)
        self.assertTrue(result.startswith("こんにちは"))

    def test_generation_respects_character_limit(self):
        generator = CharacterMarkovGenerator(rng=random.Random(2))
        result = generator.generate("今日は", max_chars=7)
        self.assertLessEqual(len(result), len("今日は") + 7)

    def test_empty_seed_uses_a_corpus_start(self):
        generator = CharacterMarkovGenerator(rng=random.Random(3))
        result = generator.generate(max_chars=10)
        self.assertGreaterEqual(len(result), 3)

    def test_non_positive_limit_returns_empty(self):
        generator = CharacterMarkovGenerator(rng=random.Random(4))
        self.assertEqual(generator.generate("こんにちは", max_chars=0), "")

    def test_backoff_uses_shorter_known_context(self):
        generator = CharacterMarkovGenerator(
            corpus=["abcX", "qxyY"],
            order=3,
            rng=random.Random(5),
        )
        result = generator.generate("zzxy", max_chars=1)
        self.assertEqual(result, "zzxyY")

    def test_programming_seed_has_a_continuation(self):
        generator = CharacterMarkovGenerator(rng=random.Random(6))
        result = generator.generate("プログラミング", max_chars=12)
        self.assertGreater(len(result), len("プログラミング"))


if __name__ == "__main__":
    unittest.main()
