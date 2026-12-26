"""Train the NOVA 1.1 neural character model."""

from neural_text_corpus import CORPUS_1_1
from neural_text_model import CharacterNeuralGenerator


def main():
    vocab = sorted(set("".join(CORPUS_1_1)))
    model = CharacterNeuralGenerator(
        vocab,
        context_size=4,
        hidden_size=24,
        seed=11,
    )
    print("NOVA 1.1 - expanded-context neural text training")
    print(f"Training sentences: {len(CORPUS_1_1)}")
    print(f"Character vocabulary: {len(vocab)}")
    print("Context size: 4 characters")
    print("Training...")

    losses = model.train(CORPUS_1_1, epochs=20, learning_rate=0.06, seed=12)
    for index, loss in enumerate(losses, start=1):
        if index == 1 or index % 5 == 0 or index == len(losses):
            print(f"Epoch {index:02d}/{len(losses)} - loss: {loss:.4f}")

    model.save("data/model_1_1.json")
    print("Saved model: data/model_1_1.json")
    print("Training finished. Run python main_generate_11.py")


if __name__ == "__main__":
    main()
