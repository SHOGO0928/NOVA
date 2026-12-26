"""Run NOVA 0.7: choose a simple reply from the 0.3 text classifier.

This is a small response-selection prototype. It does not generate arbitrary
sentences or understand unrestricted questions.
"""

import random
from pathlib import Path

from neural_network import NeuralNetwork
from text_features import LABELS, VOCAB, encode_text, has_known_character

MODEL_PATH = Path(__file__).parent / "data" / "model.json"
CONFIDENCE_THRESHOLD = 0.65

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


def choose_reply(category: str, rng: random.Random | None = None) -> str:
    """Choose one prepared reply for the predicted category."""
    chooser = rng or random
    return chooser.choice(RESPONSES[category])


def main() -> None:
    if not MODEL_PATH.exists():
        print("NOVA 0.3 model is missing. In Codespaces, run: python train.py")
        return

    network = NeuralNetwork.load(MODEL_PATH)
    if network.input_size != len(VOCAB) or network.output_size != len(LABELS):
        print("The saved model is not compatible with NOVA 0.7.")
        print("Run: python train.py")
        return

    print("NOVA 0.7 — response selection prototype")
    print("Try: こんにちは / ありがとう / さようなら")
    print("NOVA selects a prepared reply using its 0.3 text classifier.")
    print("It does not understand arbitrary questions yet.")
    print("Type q to quit.")

    while True:
        user_text = input("\nYou: ").strip()
        if user_text.lower() == "q":
            break
        if not user_text:
            print("NOVA: 何か入力してね。")
            continue
        if not has_known_character(user_text):
            print("NOVA: まだその言葉は知らないよ。別の言葉で試してね。")
            continue

        scores = network.predict(encode_text(user_text))
        best_index = max(range(len(scores)), key=scores.__getitem__)
        category = LABELS[best_index]
        confidence = scores[best_index]

        print(f"NOVA detected: {category} ({confidence:.4f})")
        if confidence < CONFIDENCE_THRESHOLD:
            print("NOVA: まだうまく判断できないみたい。別の言い方で試してね。")
            continue

        print(f"NOVA: {choose_reply(category)}")

    print("NOVA 0.7 session ended.")


if __name__ == "__main__":
    main()
