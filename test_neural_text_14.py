""""Unit tests for NOVA 1.4 top-k sampling."""

import random
import unittest

from neural_text_model import CharacterNeuralGenerator


class NeuralText14Tests(unittest.TestCase):
    def setUp(self):
        self.model = CharacterNeuralGenerator(
            ["あ", "い", "う", "え"], context_size=2, hidden_size=4
        )

    def test_top_k_keeps_only_highest_probabilities(self):
        result = self.model._apply_top_k([0.1, 0.4, 0.3, 0.2], 2)
        expected = [0.0, 4 / 7, 3 / 7, 0.0]
        for actual, target in zip(result, expected):
            self.assertAlmostEqual(actual, target)
        self.assertAlmostEqual(sum(result), 1.0)

    def test_top_k_one_is_greedy(self):
        result = self.model._apply_top_k([0.1, 0.4, 0.3, 0.2], 1)
        self.assertEqual(result, [0.0, 1.0, 0.0, 0.0])

    def test_top_k_at_least_vocab_size_keeps_distribution(self):
        original = [0.1, 0.4, 0.3, 0.2]
        self.assertEqual(self.model._apply_top_k(original, 4), original)
        self.assertEqual(self.model._apply_top_k(original, 10), original)

    def test_invalid_top_k_is_rejected(self):
        for value in (0, -1, 1.5, True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.model._apply_top_k([0.5, 0.5], value)

    def test_generation_with_top_k_preserves_seed(self):
        corpus = ["あいうえお", "あいあうえ"]
        vocab = sorted(set("".join(corpus)))
        model = CharacterNeuralGenerator(vocab, context_size=2, hidden_size=4)
        model.train(corpus, epochs=1, learning_rate=0.05)
        result = model.generate(
            seed="あい", max_chars=5, rng=random.Random(3), top_k=2
        )
        self.assertTrue(result.startswith("あい"))


if __name__ == "__main__":
    unittest.main()
