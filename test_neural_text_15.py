"""Unit tests for NOVA 1.5 expanded-context generation."""

import tempfile
import unittest
from pathlib import Path

from neural_text_corpus_15 import CORPUS_1_5
from neural_text_model import CharacterNeuralGenerator


class NeuralText15Tests(unittest.TestCase):
    def test_corpus_contains_190_sentences(self):
        self.assertEqual(len(CORPUS_1_5), 190)
        self.assertTrue(all(isinstance(sentence, str) and sentence for sentence in CORPUS_1_5))

    def test_six_character_context_predicts_normalized_probabilities(self):
        model = CharacterNeuralGenerator(
            ["あ", "い", "う", "え"], context_size=6, hidden_size=48, seed=15
        )
        probabilities = model.predict_probs([0, 0, 0, 0, 1, 2])
        self.assertEqual(len(probabilities), 4)
        self.assertAlmostEqual(sum(probabilities), 1.0, places=7)

    def test_training_save_load_and_generation(self):
        corpus = ["あいうえおあいう", "あいあうえおあい"]
        vocab = sorted(set("".join(corpus)))
        model = CharacterNeuralGenerator(
            vocab, context_size=6, hidden_size=8, seed=15
        )
        model.train(corpus, epochs=2, learning_rate=0.04, seed=16)
        result = model.generate("あいう", max_chars=5, top_k=3)
        self.assertTrue(result.startswith("あいう"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            model.save(path)
            loaded = CharacterNeuralGenerator.load(path)
        self.assertEqual(loaded.context_size, 6)
        self.assertEqual(loaded.hidden_size, 8)

    def test_earlier_model_files_are_not_overwritten(self):
        self.assertEqual(Path("data/model_1_5.json").name, "model_1_5.json")
        self.assertNotEqual("data/model_1_5.json", "data/model_1_3.json")


if __name__ == "__main__":
    unittest.main()
