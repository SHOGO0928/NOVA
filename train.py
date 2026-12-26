"""Train NOVA 0.3 to classify a few simple Japanese text patterns."""

import random
from pathlib import Path

from neural_network import NeuralNetwork
from text_features import LABELS, TRAINING_DATA, VOCAB, encode_text

MODEL_PATH = Path(__file__).parent / "data" / "model.json"


def main() -> None:
    network = NeuralNetwork(input_size=len(VOCAB), hidden_size=12, output_size=len(LABELS))
    epochs = 12_000
    learning_rate = 0.5
    rng = random.Random(7)

    print("Training NOVA 0.3: simple Japanese text patterns")
    print(f"Vocabulary: {len(VOCAB)} characters | Labels: {', '.join(LABELS)}")

    for epoch in range(1, epochs + 1):
        examples = TRAINING_DATA[:]
        rng.shuffle(examples)
        total_loss = 0.0
        for text, label_index in examples:
            targets = [1.0 if i == label_index else 0.0 for i in range(len(LABELS))]
            total_loss += network.train_step(encode_text(text), targets, learning_rate)
        if epoch % 1_200 == 0:
            print(f"Epoch {epoch:>5}/{epochs} | loss: {total_loss / len(examples):.6f}")

    network.save(MODEL_PATH)
    print(f"\nTraining complete. Model saved to: {MODEL_PATH}")

    print("\nTraining example checks:")
    for text, expected_index in TRAINING_DATA:
        scores = network.predict(encode_text(text))
        predicted_index = max(range(len(scores)), key=scores.__getitem__)
        print(
            f"{text} -> {LABELS[predicted_index]} "
            f"(score {scores[predicted_index]:.4f}, expected {LABELS[expected_index]})"
        )


if __name__ == "__main__":
    main()
