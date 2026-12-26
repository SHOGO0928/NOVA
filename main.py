"""Run the trained NOVA 0.3 text-pattern classifier."""

from pathlib import Path

from neural_network import NeuralNetwork
from text_features import LABELS, VOCAB, encode_text, has_known_character

MODEL_PATH = Path(__file__).parent / "data" / "model.json"


def main() -> None:
    if not MODEL_PATH.exists():
        print("NOVA has not been trained yet. Run: python train.py")
        return

    network = NeuralNetwork.load(MODEL_PATH)
    if network.input_size != len(VOCAB) or network.output_size != len(LABELS):
        print("The saved model is not a NOVA 0.3 text model.")
        print("Run: python train.py")
        return

    print("NOVA 0.3 — Japanese text-pattern classifier")
    print("Try a short phrase such as こんにちは, ありがとう, or またね.")
    print("This is a small pattern-classification experiment, not a general chat AI.")
    print("Type q to quit.")

    while True:
        text = input("\nYou: ").strip()
        if text.lower() == "q":
            break
        if not text:
            print("Please enter a short phrase.")
            continue
        if not has_known_character(text):
            print("NOVA: I don't know those characters yet. Try one of the example phrases.")
            continue

        scores = network.predict(encode_text(text))
        best_index = max(range(len(scores)), key=scores.__getitem__)
        print(f"NOVA: {LABELS[best_index]}")
        for label, score in zip(LABELS, scores):
            print(f"  {label}: {score:.4f}")

    print("NOVA session ended.")


if __name__ == "__main__":
    main()
