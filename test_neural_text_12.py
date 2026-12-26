"""Unit tests for NOVA 1.2."""

import tempfile
import unittest
from pathlib import Path

from neural_text_model import CharacterNeuralGenerator
from neural_text_corpus import CORPUS_1_1


class NeuralText12Tests(unittest.TestCase):
    def test_expanded_corpus_is_available(self):
        self.assertEqual(len(CORPUS_1_1), 100)

    def test_repeat_penalty_reduces_immediate_repeat(self):
        model = CharacterNeuralGenerator(["あ", "い", "う"], context_size=4, hidden_size=8)
        original = [0.5, 0.3, 0.2]
        adjusted = model._apply_repeat_penalty(original, "あ", 0.5)
        self.assertLess(adjusted[0], original[0])
        self.assertAlmostEqual(sum(adjusted), 1.0, places=7)

    def test_repeat_penalty_validation(self):
        model = CharacterNeuralGenerator(["あ", "い"], context_size=4, hidden_size=8)
        with self.assertRaises(ValueError):
            model._apply_repeat_penalty([0.5, 0.5], "あ", 0)

    def test_training_save_load_and_generation(self):
        corpus = ["あいうえおあいう", "あいあうえおあい"]
        vocab = sorted(set("".join(corpus)))
        model = CharacterNeuralGenerator(vocab, context_size=4, hidden_size=8, seed=7)
        model.train(corpus, epochs=2, learning_rate=0.05)
        result = model.generate("あいう", max_chars=5, repeat_penalty=0.5)
        self.assertTrue(result.startswith("あいう"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            model.save(path)
            loaded = CharacterNeuralGenerator.load(path)
        self.assertEqual(loaded.context_size, 4)
        self.assertEqual(loaded.hidden_size, 8)


if __name__ == "__main__":
    unittest.main()
