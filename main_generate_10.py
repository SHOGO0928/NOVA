"""Interactive text generation with the NOVA 1.0 neural model."""

from pathlib import Path

from neural_text_model import CharacterNeuralGenerator


MODEL_PATH = Path("data/model_1_0.json")


def main():
    if not MODEL_PATH.exists():
        print("NOVA 1.0 model not found.")
        print("Run: python train_text_10.py")
        return

    model = CharacterNeuralGenerator.load(MODEL_PATH)
    print("NOVA 1.0 — Neural character text generation")
    print("Enter a starting phrase. Type q to quit.")

    while True:
        try:
            seed = input("\nYou (starting phrase): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nNOVA: Bye!")
            break
        if seed.lower() == "q":
            print("NOVA: Bye!")
            break

        try:
            result = model.generate(seed=seed, max_chars=40, temperature=0.8)
            print("NOVA generated:", result)
        except (ValueError, IndexError) as error:
            print("NOVA could not generate text:", error)


if __name__ == "__main__":
    main()
