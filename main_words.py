"""Run the NOVA 0.4.1 multi-label word-category classifier."""

from pathlib import Path

from neural_network import NeuralNetwork
from word_features import LABELS, VOCAB, encode_words, has_known_word, tokenize_words

MODEL_PATH = Path(__file__).parent / "data" / "model_0_4_1.json"
THRESHOLD = 0.5


def main() -> None:
    if not MODEL_PATH.exists():
        print("NOVA 0.4.1 model is not trained yet. Run: python train_words.py")
        return

    network = NeuralNetwork.load(MODEL_PATH)
    if network.input_size != len(VOCAB) or network.output_size != len(LABELS):
        print("The saved model is not a NOVA 0.4.1 word model.")
        print("Run: python train_words.py")
        return

    print("NOVA 0.4.1 — multi-label word-category classifier")
    print("Try: りんご / ねこ / でんしゃ / りんごねこ")
    print("A text can belong to more than one category.")
    print("Type q to quit.")

    while True:
        text = input("\nYou: ").strip()
        if text.lower() == "q":
            break
        if not text:
            print("Please enter a word or short text.")
            continue
        if not has_known_word(text):
            print("NOVA: まだ知らない単語だよ。例の単語を試してみてね。")
            continue

        tokens = tokenize_words(text)
        scores = network.predict(encode_words(text))
        active_labels = [
            label for label, score in zip(LABELS, scores) if score >= THRESHOLD
        ]
        if not active_labels:
            active_labels = [LABELS[max(range(len(scores)), key=scores.__getitem__)]]

        print(f"NOVA detected: {', '.join(tokens)}")
        print(f"NOVA categories: {' + '.join(active_labels)}")
        for label, score in zip(LABELS, scores):
            marker = "  *" if label in active_labels else "   "
            print(f"{marker} {label}: {score:.4f}")

    print("NOVA 0.4.1 session ended.")


if __name__ == "__main__":
    main()
