"""Train the NOVA 1.0 character-level neural text model."""

from text_generator import CORPUS
from neural_text_model import CharacterNeuralGenerator


def main():
    vocab = sorted(set("".join(CORPUS)))
    model = CharacterNeuralGenerator(
        vocab,
        context_size=2,
        hidden_size=24,
        seed=10,
    )
    print("NOVA 1.0 — character neural network training")
    print(f"Training sentences: {len(CORPUS)}")
    print(f"Character vocabulary: {len(vocab)}")
    print("Training...")

    losses = model.train(CORPUS, epochs=25, learning_rate=0.08, seed=11)
    for index, loss in enumerate(losses, start=1):
        if index == 1 or index % 5 == 0 or index == len(losses):
            print(f"Epoch {index:02d}/{len(losses)} - loss: {loss:.4f}")

    model.save("data/model_1_0.json")
    print("Saved model: data/model_1_0.json")
    print("Training finished. Run python main_generate_10.py")


if __name__ == "__main__":
    main()
