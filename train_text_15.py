"""Train the NOVA 1.5 expanded-context character model."""

from neural_text_corpus_15 import CORPUS_1_5
from neural_text_model import CharacterNeuralGenerator


def main():
    vocab = sorted(set("".join(CORPUS_1_5)))
    model = CharacterNeuralGenerator(
        vocab,
        context_size=6,
        hidden_size=48,
        seed=15,
    )
    print("NOVA 1.5 - Expanded-context neural text generation")
    print(f"Training sentences: {len(CORPUS_1_5)}")
    print(f"Character vocabulary: {len(vocab)}")
    print("Context size: 6 characters")
    print("Hidden size: 48")
    print("Training epochs: 30")
    print("Training...")

    losses = model.train(CORPUS_1_5, epochs=30, learning_rate=0.04, seed=16)
    for index, loss in enumerate(losses, start=1):
        if index == 1 or index % 5 == 0 or index == len(losses):
            print(f"Epoch {index:02d}/{len(losses)} - loss: {loss:.4f}")

    model.save("data/model_1_5.json")
    print("Saved model: data/model_1_5.json")
    print("Training finished. Run python main_generate_15.py")


if __name__ == "__main__":
    main()
