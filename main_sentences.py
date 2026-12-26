"""Run the NOVA 0.5 short-text multi-label classifier."""

from pathlib import Path

from neural_network import NeuralNetwork
from sentence_features import LABELS, VOCAB, encode_sentence, has_known_word, tokenize_words

MODEL_PATH = Path(__file__).parent / "data" / "model_0_5.json"
THRESHOLD = 0.5


def main() -> None:
    if not MODEL_PATH.exists():
        print("NOVA 0.5 model is not trained yet. Run: python train_sentences.py")
        return

    network = NeuralNetwork.load(MODEL_PATH)
    if network.input_size != len(VOCAB) or network.output_size != len(LABELS):
        print("The saved model is not a NOVA 0.5 model.")
        print("Run: python train_sentences.py")
        return

    print("NOVA 0.5 — short-text multi-label classifier")
    print("Try: りんごとねこ / ねことでんしゃ / りんご、ねこ、でんしゃ")
    print("Only known vocabulary words are recognized; word order is ignored.")
    print("Type q to quit.")

    while True:
        text = input("\nYou: ").strip()
        if text.lower() == "q":
            break
        if not text:
            print("Please enter a short text.")
            continue
        if not has_known_word(text):
            print("NOVA: まだ知らない単語だよ。登録済みの単語を試してみてね。")
            continue

        tokens = tokenize_words(text)
        scores = network.predict(encode_sentence(text))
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

    print("NOVA 0.5 session ended.")


if __name__ == "__main__":
    main()
