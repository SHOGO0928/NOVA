"""NOVA 1.4 interactive generation using the trained NOVA 1.3 weights.

No retraining is required: this version changes sampling, not model weights.
"""

from pathlib import Path

from neural_text_model import CharacterNeuralGenerator

MODEL_PATH = Path("data/model_1_3.json")


def main():
    if not MODEL_PATH.exists():
        print("NOVA 1.3 model not found.")
        print("Run: python train_text_13.py")
        return

    model = CharacterNeuralGenerator.load(MODEL_PATH)
    print("NOVA 1.4 - Top-k character text generation")
    print("Base model: NOVA 1.3 | Top-k: 8")
    print("Immediate-repeat penalty: 0.5 | Trigram-repeat penalty: 0.7")
    print("Type q to quit.")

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
            print("NOVA generated:", model.generate(
                seed=seed,
                max_chars=40,
                temperature=0.75,
                repeat_penalty=0.5,
                ngram_repeat_penalty=0.7,
                ngram_size=3,
                top_k=8,
            ))
        except (ValueError, IndexError) as error:
            print("NOVA could not generate text:", error)


if __name__ == "__main__":
    main()
