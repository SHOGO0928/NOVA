"""Train NOVA 0.1 on the XOR truth table."""

from pathlib import Path

from neural_network import NeuralNetwork

DATA = [
    ([0.0, 0.0], [0.0]),
    ([0.0, 1.0], [1.0]),
    ([1.0, 0.0], [1.0]),
    ([1.0, 1.0], [0.0]),
]
MODEL_PATH = Path(__file__).parent / "data" / "model.json"


def main() -> None:
    network = NeuralNetwork()
    epochs = 10_000

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for inputs, targets in DATA:
            total_loss += network.train_step(inputs, targets)
        if epoch % 1_000 == 0:
            print(f"Epoch {epoch:>5}/{epochs} | loss: {total_loss / len(DATA):.6f}")

    network.save(MODEL_PATH)
    print(f"\nTraining complete. Model saved to: {MODEL_PATH}")

    print("\nTest results:")
    for inputs, targets in DATA:
        prediction = network.predict(inputs)[0]
        print(f"{int(inputs[0])} XOR {int(inputs[1])} = {prediction:.4f} "
              f"(expected {int(targets[0])})")


if __name__ == "__main__":
    main()
