"""Train the NOVA 1.2 neural character model."""

from neural_text_corpus import CORPUS_1_1
from neural_text_model import CharacterNeuralGenerator


def main():
    vocab = sorted(set("".join(CORPUS_1_1)))
    model = CharacterNeuralGenerator(
        vocab,
        context_size=4,
        hidden_size=32,
        seed=12,
    )
    print("NOVA 1.2 - repetition-aware neural text training")
    print(f"Training sentences: {len(CORPUS_1_1)}")
    print(f"Character vocabulary: {len(vocab)}")
    print("Context size: 4 characters")
    print("Hidden size: 32")
    print("Training...")

    losses = model.train(CORPUS_1_1, epochs=25, learning_rate=0.055, seed=13)
    for index, loss in enumerate(losses, start=1):
        if index == 1 or index % 5 == 0 or index == len(losses):
            print(f"Epoch {index:02d}/{len(losses)} - loss: {loss:.4f}")

    model.save("data/model_1_2.json")
    print("Saved model: data/model_1_2.json")
    print("Training finished. Run python main_generate_12.py")


if __name__ == "__main__":
    main()
