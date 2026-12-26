"""Run the trained NOVA 0.1 XOR model."""

from pathlib import Path

from neural_network import NeuralNetwork

MODEL_PATH = Path(__file__).parent / "data" / "model.json"


def main() -> None:
    if not MODEL_PATH.exists():
        print("NOVA has not been trained yet.")
        print("Run: python train.py")
        return

    network = NeuralNetwork.load(MODEL_PATH)
    print("NOVA 0.1 — tiny from-scratch neural network")
    print("Enter two binary inputs (0 or 1). Type q to quit.")

    while True:
        first = input("\nFirst input (0/1): ").strip().lower()
        if first == "q":
            break
        second = input("Second input (0/1): ").strip().lower()
        if second == "q":
            break

        if first not in {"0", "1"} or second not in {"0", "1"}:
            print("Please enter only 0 or 1.")
            continue

        result = network.predict([float(first), float(second)])[0]
        answer = 1 if result >= 0.5 else 0
        print(f"NOVA output: {result:.4f} -> {answer}")

    print("NOVA session ended.")


if __name__ == "__main__":
    main()
