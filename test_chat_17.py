"""Tests for the NOVA 1.7 multi-task generation experiment."""

import unittest

from dialogue_corpus_17 import GENERATION_CORPUS_1_7, TASK_LABELS_1_7
from main_chat_17 import build_prompt, extract_reply
from neural_text_model import CharacterNeuralGenerator


class NOVA17Tests(unittest.TestCase):
    def test_corpus_has_multiple_examples_and_task_types(self):
        self.assertGreaterEqual(len(GENERATION_CORPUS_1_7), 30)
        self.assertTrue(all("ユーザー:" in item and "\nNOVA:" in item
                            for item in GENERATION_CORPUS_1_7))
        self.assertGreaterEqual(len(TASK_LABELS_1_7), 4)
        self.assertTrue(any("要約して：" in item for item in GENERATION_CORPUS_1_7))
        self.assertTrue(any("アイデアを出して：" in item for item in GENERATION_CORPUS_1_7))
        self.assertTrue(any("文章を作って：" in item for item in GENERATION_CORPUS_1_7))

    def test_prompt_preserves_user_text_near_generation_boundary(self):
        prompt = build_prompt("要約して：今日は本を読んだ")
        self.assertEqual(prompt, "ユーザー:要約して：今日は本を読んだ\nNOVA:")
        self.assertIn("今日は本を読んだ", prompt)

    def test_extract_reply(self):
        prompt = build_prompt("こんにちは")
        self.assertEqual(
            extract_reply(prompt + "こんにちは！\nユーザー:次の入力", prompt),
            "こんにちは！",
        )
        self.assertEqual(extract_reply("別の文字列", prompt), "")

    def test_training_and_generation(self):
        corpus = [
            "ユーザー:こんにちは\nNOVA:こんにちは！",
            "ユーザー:要約して：今日は雨。\nNOVA:今日は雨だった。",
            "ユーザー:アイデアを出して：宇宙\nNOVA:宇宙を探索するゲームはどうかな。",
        ]
        vocab = sorted(set("".join(corpus)))
        model = CharacterNeuralGenerator(vocab, context_size=12, hidden_size=8, seed=20)
        model.train(corpus, epochs=2, learning_rate=0.03, seed=21)
        prompt = build_prompt("アイデアを出して：宇宙")
        generated = model.generate(prompt, max_chars=12, top_k=4)
        self.assertTrue(generated.startswith(prompt))
        self.assertIsInstance(extract_reply(generated, prompt), str)


if __name__ == "__main__":
    unittest.main()
