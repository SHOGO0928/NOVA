"""Run the NOVA 0.6 Japanese phrase-pattern classifier."""

from pathlib import Path

from neural_network import NeuralNetwork
from phrase_features import LABELS, VOCAB, encode_phrase, has_known_word, tokenize_words

MODEL_PATH = Path(__file__).parent / "data" / "model_0_6.json"
THRESHOLD = 0.5


def main() -> None:
    if not MODEL_PATH.exists():
        print("NOVA 0.6 model is not trained yet. Run: python train_phrases.py")
        return

    network = NeuralNetwork.load(MODEL_PATH)
    expected_input_size = len(encode_phrase(""))
    if network.input_size != expected_input_size or network.output_size != len(LABELS):
        print("The saved model is not a NOVA 0.6 model.")
        print("Run: python train_phrases.py")
        return

    print("NOVA 0.6 — Japanese phrase-pattern classifier")
    print("Try: ねこがいる / りんごを食べる / でんしゃに乗る")
    print("Only the registered 12 nouns and selected action words are recognized.")
    print("Type q to quit.")

    while True:
        text = input("\nYou: ").strip()
        if text.lower() == "q":
            break
        if not text:
            print("Please enter a short phrase.")
            continue
        if not has_known_word(text):
            print("NOVA: まだ知らない単語だよ。登録済みの単語を試してみてね。")
            continue

        tokens = tokenize_words(text)
        scores = network.predict(encode_phrase(text))
        active_labels = [
            label for label, score in zip(LABELS, scores) if score >= THRESHOLD
        ]
        if not active_labels:
            active_labels = [LABELS[max(range(len(scores)), key=scores.__getitem__)]]

        print(f"NOVA detected: {', '.join(tokens)}")
        print(f"NOVA categories: {' + '.join(active_labels)}")
        for label, score in zip(LABELS, scores):
            marker = "*" if label in active_labels else " "
            print(f" {marker} {label}: {score:.4f}")

    print("NOVA 0.6 session ended.")


if __name__ == "__main__":
    main()
