"""Unit tests for NOVA 1.1."""

import tempfile
import unittest
from pathlib import Path

from neural_text_model import CharacterNeuralGenerator
from neural_text_corpus import CORPUS_1_1


class NeuralText11Tests(unittest.TestCase):
    def make_model(self):
        vocab = sorted(set("".join(CORPUS_1_1)))
        return CharacterNeuralGenerator(vocab, context_size=4, hidden_size=8, seed=21)

    def test_corpus_is_expanded(self):
        self.assertGreaterEqual(len(CORPUS_1_1), 95)
        self.assertGreater(len(CORPUS_1_1), 60)

    def test_four_character_context_prediction(self):
        model = self.make_model()
        context = [model.input_to_id[ch] for ch in "こん"]
        context = [model.bos_id, model.bos_id] + context
        probabilities = model.predict_probs(context)
        self.assertEqual(len(probabilities), len(model.vocab))
        self.assertAlmostEqual(sum(probabilities), 1.0, places=7)

    def test_training_save_load_and_seed(self):
        corpus = ["あいうえおあいう", "あいあうえおあい"]
        vocab = sorted(set("".join(corpus)))
        model = CharacterNeuralGenerator(vocab, context_size=4, hidden_size=8, seed=5)
        model.train(corpus, epochs=2, learning_rate=0.05)
        result = model.generate("あいう", max_chars=5)
        self.assertTrue(result.startswith("あいう"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            model.save(path)
            loaded = CharacterNeuralGenerator.load(path)
        self.assertEqual(loaded.context_size, 4)
        self.assertEqual(loaded.hidden_size, 8)


if __name__ == "__main__":
    unittest.main()
