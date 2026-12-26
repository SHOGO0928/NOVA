"""NOVA 0.8 — a tiny context-aware conversation prototype.

This version keeps a short in-memory conversation history during one run.
It uses the NOVA 0.3 classifier for the three known intent categories and
small explicit rules for a follow-up about how someone is doing.

It is a controlled prototype, not general language understanding.
"""

import random
from pathlib import Path

from neural_network import NeuralNetwork
from text_features import LABELS, VOCAB, encode_text, has_known_character

MODEL_PATH = Path(__file__).parent / "data" / "model.json"
CONFIDENCE_THRESHOLD = 0.65
MAX_HISTORY = 10

RESPONSES = {
    "あいさつ": [
        "こんにちは！",
        "やあ！今日はどうしたの？",
        "こんにちは！何か話そう！",
    ],
    "感謝": [
        "どういたしまして！",
        "こちらこそ、ありがとう！",
        "役に立ててよかった！",
    ],
    "別れ": [
        "またね！",
        "話してくれてありがとう。またいつでもどうぞ！",
        "じゃあね！",
    ],
}


class Conversation:
    """Keep a short session history and use it for simple follow-up replies."""

    def __init__(self, rng=None):
        self.rng = rng or random.Random()
        self.history = []
        self.last_category = None
        self.awaiting_user_status = False

    def remember(self, user_text, reply):
        self.history.append({"user": user_text, "nova": reply})
        self.history = self.history[-MAX_HISTORY:]

    def respond(self, user_text, category=None, confidence=0.0):
        text = user_text.strip()
        normalized = text.replace(" ", "").replace("　", "").replace("？", "").replace("?", "")

        if not normalized:
            return "何か入力してね。"

        # Use the previous turn: NOVA asked how the user is doing.
        if self.awaiting_user_status and any(
            word in normalized for word in ("元気", "げんき", "大丈夫", "まあまあ", "疲れた")
        ):
            self.awaiting_user_status = False
            reply = "教えてくれてありがとう！今日はどんなことをしていたの？"
            self.last_category = "近況"
            self.remember(text, reply)
            return reply

        # A follow-up question is interpreted in the context of a greeting.
        if self.last_category == "あいさつ" and any(
            word in normalized for word in ("元気", "げんき", "調子")
        ):
            self.awaiting_user_status = True
            reply = "元気だよ！話せてうれしいよ。そっちは元気？"
            self.remember(text, reply)
            return reply

        if category is None or confidence < CONFIDENCE_THRESHOLD:
            reply = "まだうまく分からないみたい。別の言い方でもう少し教えてね。"
            self.remember(text, reply)
            return reply

        self.last_category = category
        reply = self.rng.choice(RESPONSES[category])
        self.remember(text, reply)
        return reply

    def show_history(self):
        if not self.history:
            return "まだ会話の履歴はないよ。"
        lines = ["--- NOVA session history ---"]
        for item in self.history:
            lines.append(f"You: {item['user']}")
            lines.append(f"NOVA: {item['nova']}")
        return "\\n".join(lines)

    def reset(self):
        self.history.clear()
        self.last_category = None
        self.awaiting_user_status = False


def main():
    if not MODEL_PATH.exists():
        print("NOVA 0.3 model is missing. In Codespaces, run: python train.py")
        return

    network = NeuralNetwork.load(MODEL_PATH)
    if network.input_size != len(VOCAB) or network.output_size != len(LABELS):
        print("The saved model is not compatible. Run: python train.py")
        return

    chat = Conversation()
    print("NOVA 0.8 — context-aware conversation prototype")
    print("Try: こんにちは → 元気？ → 元気だよ")
    print("Commands: /history (show this session), /reset (clear session), q (quit)")

    while True:
        user_text = input("\\nYou: ").strip()
        if user_text.lower() == "q":
            break
        if user_text == "/history":
            print(chat.show_history())
            continue
        if user_text == "/reset":
            chat.reset()
            print("NOVA: 会話の流れをリセットしたよ。")
            continue
        if not user_text:
            print("NOVA: 何か入力してね。")
            continue

        # Context-specific follow-ups are handled before the fixed-vocabulary
        # classifier, because words such as 元気 are not in its vocabulary.
        normalized = user_text.replace(" ", "").replace("　", "")
        is_context_followup = (
            (chat.last_category == "あいさつ" and any(w in normalized for w in ("元気", "げんき", "調子")))
            or (chat.awaiting_user_status and any(w in normalized for w in ("元気", "げんき", "大丈夫", "まあまあ", "疲れた")))
        )

        category = None
        confidence = 0.0
        if not is_context_followup and has_known_character(user_text):
            scores = network.predict(encode_text(user_text))
            best_index = max(range(len(scores)), key=scores.__getitem__)
            category = LABELS[best_index]
            confidence = scores[best_index]
            print(f"NOVA detected: {category} ({confidence:.4f})")

        reply = chat.respond(user_text, category, confidence)
        print(f"NOVA: {reply}")

    print("NOVA 0.8 session ended. This session history is not saved after quitting.")


if __name__ == "__main__":
    main()
