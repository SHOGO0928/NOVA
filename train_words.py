"""Train the NOVA 0.4 word-category classifier."""

import random
from pathlib import Path

from neural_network import NeuralNetwork
from word_features import LABELS, TRAINING_DATA, VOCAB, encode_words

MODEL_PATH = Path(__file__).parent / "data" / "model_0_4.json"


def main() -> None:
    network = NeuralNetwork(input_size=len(VOCAB), hidden_size=10, output_size=len(LABELS), seed=24)
    epochs = 12_000
    learning_rate = 0.5
    rng = random.Random(24)

    print("Training NOVA 0.4: word-level category patterns")
    print(f"Vocabulary: {len(VOCAB)} words | Labels: {', '.join(LABELS)}")

    for epoch in range(1, epochs + 1):
        examples = TRAINING_DATA[:]
        rng.shuffle(examples)
        total_loss = 0.0
        for word, label_index in examples:
            targets = [1.0 if i == label_index else 0.0 for i in range(len(LABELS))]
            total_loss += network.train_step(encode_words(word), targets, learning_rate)
        if epoch % 1_200 == 0:
            print(f"Epoch {epoch:>5}/{epochs} | loss: {total_loss / len(examples):.6f}")

    network.save(MODEL_PATH)
    print(f"\nTraining complete. Model saved to: {MODEL_PATH}")

    print("\nTraining example checks:")
    correct = 0
    for word, expected_index in TRAINING_DATA:
        scores = network.predict(encode_words(word))
        predicted_index = max(range(len(scores)), key=scores.__getitem__)
        is_correct = predicted_index == expected_index
        correct += int(is_correct)
        print(
            f"{word} -> {LABELS[predicted_index]} "
            f"(score {scores[predicted_index]:.4f}, expected {LABELS[expected_index]}) "
            f"{'OK' if is_correct else 'CHECK'}"
        )
    print(f"\nTraining examples correct: {correct}/{len(TRAINING_DATA)}")


if __name__ == "__main__":
    main()
