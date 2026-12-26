"""Basic tests for NOVA 0.8 conversation flow."""

import random
import unittest

from main_chat_08 import Conversation


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.chat = Conversation(rng=random.Random(1))

    def test_greeting_then_status_question(self):
        first = self.chat.respond("こんにちは", "あいさつ", 0.99)
        self.assertIn(first, (
            "こんにちは！",
            "やあ！今日はどうしたの？",
            "こんにちは！何か話そう！",
        ))

        second = self.chat.respond("元気？")
        self.assertIn("そっちは元気？", second)
        self.assertTrue(self.chat.awaiting_user_status)

        third = self.chat.respond("元気だよ")
        self.assertIn("教えてくれてありがとう", third)
        self.assertFalse(self.chat.awaiting_user_status)

    def test_history_is_kept_and_limited(self):
        for number in range(12):
            self.chat.remember(f"入力{number}", f"返答{number}")
        self.assertEqual(len(self.chat.history), 10)
        self.assertEqual(self.chat.history[0]["user"], "入力2")

    def test_reset_clears_context_and_history(self):
        self.chat.respond("こんにちは", "あいさつ", 0.99)
        self.chat.reset()
        self.assertEqual(self.chat.history, [])
        self.assertIsNone(self.chat.last_category)
        self.assertFalse(self.chat.awaiting_user_status)


if __name__ == "__main__":
    unittest.main()
