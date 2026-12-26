"""Unit tests for NOVA 1.3 generation controls and corpus."""

import tempfile
import unittest
from pathlib import Path

from neural_text_corpus_13 import CORPUS_1_3
from neural_text_model import CharacterNeuralGenerator


class NeuralText13Tests(unittest.TestCase):
    def test_corpus_contains_150_sentences(self):
        self.assertEqual(len(CORPUS_1_3), 150)

    def test_ngram_penalty_reduces_repeated_continuation(self):
        model = CharacterNeuralGenerator(["あ", "い", "う"], context_size=4, hidden_size=8)
        original = [0.5, 0.3, 0.2]
        adjusted = model._apply_ngram_repeat_penalty(
            original, "あいうあい", ngram_size=3, repeat_penalty=0.5
        )
        self.assertLess(adjusted[2], original[2])
        self.assertAlmostEqual(sum(adjusted), 1.0, places=7)

    def test_ngram_penalty_validation(self):
        model = CharacterNeuralGenerator(["あ", "い"], context_size=4, hidden_size=8)
        with self.assertRaises(ValueError):
            model._apply_ngram_repeat_penalty([0.5, 0.5], "あい", ngram_size=1)
        with self.assertRaises(ValueError):
            model._apply_ngram_repeat_penalty(
                [0.5, 0.5], "あい", ngram_size=2, repeat_penalty=0
            )

    def test_training_save_load_and_generation(self):
        corpus = ["あいうえおあいう", "あいあうえおあい"]
        vocab = sorted(set("".join(corpus)))
        model = CharacterNeuralGenerator(vocab, context_size=4, hidden_size=8, seed=13)
        model.train(corpus, epochs=2, learning_rate=0.05)
        result = model.generate(
            "あいう", max_chars=5, repeat_penalty=0.5,
            ngram_repeat_penalty=0.7, ngram_size=3
        )
        self.assertTrue(result.startswith("あいう"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            model.save(path)
            loaded = CharacterNeuralGenerator.load(path)
        self.assertEqual(loaded.context_size, 4)
        self.assertEqual(loaded.hidden_size, 8)


if __name__ == "__main__":
    unittest.main()
