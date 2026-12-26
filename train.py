"""Train NOVA 0.2 to learn AND, OR, and XOR together."""

from pathlib import Path

from neural_network import NeuralNetwork

# Each target contains [AND, OR, XOR] for the two inputs.
DATA = [
    ([0.0, 0.0], [0.0, 0.0, 0.0]),
    ([0.0, 1.0], [0.0, 1.0, 1.0]),
    ([1.0, 0.0], [0.0, 1.0, 1.0]),
    ([1.0, 1.0], [1.0, 1.0, 0.0]),
]
MODEL_PATH = Path(__file__).parent / "data" / "model.json"


def main() -> None:
    network = NeuralNetwork(input_size=2, hidden_size=6, output_size=3)
    epochs = 15_000

    print("Training NOVA 0.2: AND, OR, XOR")
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for inputs, targets in DATA:
            total_loss += network.train_step(inputs, targets, learning_rate=0.8)
        if epoch % 1_500 == 0:
            print(f"Epoch {epoch:>5}/{epochs} | loss: {total_loss / len(DATA):.6f}")

    network.save(MODEL_PATH)
    print(f"\nTraining complete. Model saved to: {MODEL_PATH}")

    print("\nTest results (AND, OR, XOR):")
    names = ["AND", "OR", "XOR"]
    for inputs, targets in DATA:
        predictions = network.predict(inputs)
        values = []
        for name, prediction, target in zip(names, predictions, targets):
            answer = 1 if prediction >= 0.5 else 0
            values.append(f"{name}={answer} ({prediction:.4f}, expected {int(target)})")
        print(f"Input {int(inputs[0])}, {int(inputs[1])} -> " + " | ".join(values))


if __name__ == "__main__":
    main()
