"""Run the trained NOVA 0.2 logic model."""

from pathlib import Path

from neural_network import NeuralNetwork

MODEL_PATH = Path(__file__).parent / "data" / "model.json"
LOGIC_NAMES = ["AND", "OR", "XOR"]


def main() -> None:
    if not MODEL_PATH.exists():
        print("NOVA has not been trained yet.")
        print("Run: python train.py")
        return

    network = NeuralNetwork.load(MODEL_PATH)
    if network.output_size != len(LOGIC_NAMES):
        print("This model is from an older NOVA version.")
        print("Run: python train.py")
        return

    print("NOVA 0.2 — AND / OR / XOR neural network")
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

        predictions = network.predict([float(first), float(second)])
        print(f"Input: {first}, {second}")
        for name, score in zip(LOGIC_NAMES, predictions):
            answer = 1 if score >= 0.5 else 0
            print(f"{name}: {answer} (confidence score: {score:.4f})")

    print("NOVA session ended.")


if __name__ == "__main__":
    main()
