"""Tests for the NOVA 1.6 dialogue prototype."""

import unittest

from dialogue_corpus_16 import DIALOGUE_CORPUS_1_6
from main_chat_16 import build_prompt, extract_reply
from neural_text_model import CharacterNeuralGenerator


class NOVA16ChatTests(unittest.TestCase):
    def test_dialogue_corpus_has_nonempty_examples(self):
        self.assertGreaterEqual(len(DIALOGUE_CORPUS_1_6), 30)
        self.assertTrue(all("ユーザー:" in item and "\nNOVA:" in item
                            for item in DIALOGUE_CORPUS_1_6))

    def test_prompt_contains_user_message_and_reply_marker(self):
        self.assertEqual(build_prompt("こんにちは"), "ユーザー:こんにちは\nNOVA:")

    def test_extract_reply_removes_prompt_and_next_turn(self):
        prompt = build_prompt("こんにちは")
        generated = prompt + "こんにちは！\nユーザー:次の質問"
        self.assertEqual(extract_reply(generated, prompt), "こんにちは！")

    def test_training_and_generation_preserve_dialogue_prompt(self):
        corpus = [
            "ユーザー:こんにちは\nNOVA:こんにちは！",
            "ユーザー:ありがとう\nNOVA:どういたしまして！",
        ]
        vocab = sorted(set("".join(corpus)))
        model = CharacterNeuralGenerator(
            vocab, context_size=6, hidden_size=8, seed=18
        )
        model.train(corpus, epochs=2, learning_rate=0.04, seed=19)
        prompt = build_prompt("こんにちは")
        generated = model.generate(prompt, max_chars=8, top_k=3)
        self.assertTrue(generated.startswith(prompt))
        self.assertIsInstance(extract_reply(generated, prompt), str)


if __name__ == "__main__":
    unittest.main()
