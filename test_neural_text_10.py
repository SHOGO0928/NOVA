"""Unit tests for NOVA 1.0's character neural text generator."""

import tempfile
import unittest
from pathlib import Path

from neural_text_model import CharacterNeuralGenerator


class NeuralTextGeneratorTests(unittest.TestCase):
    def make_model(self):
        return CharacterNeuralGenerator(
            ["あ", "い", "う"],
            context_size=2,
            hidden_size=5,
            seed=3,
        )

    def test_probabilities_sum_to_one(self):
        model = self.make_model()
        probabilities = model.predict_probs([0, 1])
        self.assertAlmostEqual(sum(probabilities), 1.0, places=7)

    def test_training_step_reduces_repeated_example_loss(self):
        model = self.make_model()
        context = [model.bos_id, model.input_to_id["あ"]]
        target = model.char_to_id["い"]
        before = model.train_step(context, target)
        for _ in range(20):
            model.train_step(context, target)
        after = -__import__("math").log(
            max(model.predict_probs(context)[target], 1e-12)
        )
        self.assertLess(after, before)

    def test_save_and_load_preserves_predictions(self):
        model = self.make_model()
        context = [model.bos_id, model.input_to_id["あ"]]
        before = model.predict_probs(context)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            model.save(path)
            loaded = CharacterNeuralGenerator.load(path)
        after = loaded.predict_probs(context)
        for left, right in zip(before, after):
            self.assertAlmostEqual(left, right, places=10)

    def test_training_and_generation_keep_seed(self):
        corpus = ["あいうあいう", "あいあうあい"]
        vocab = sorted(set("".join(corpus)))
        model = CharacterNeuralGenerator(vocab, hidden_size=6, seed=4)
        model.train(corpus, epochs=2, learning_rate=0.08)
        result = model.generate("あい", max_chars=5)
        self.assertTrue(result.startswith("あい"))
        self.assertGreater(len(result), 2)


if __name__ == "__main__":
    unittest.main()
