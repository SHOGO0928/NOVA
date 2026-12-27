"""Train the NOVA 1.6 dialogue-style character model."""

from dialogue_corpus_16 import DIALOGUE_CORPUS_1_6
from neural_text_model import CharacterNeuralGenerator


def main():
    vocab = sorted(set("".join(DIALOGUE_CORPUS_1_6)))
    model = CharacterNeuralGenerator(
        vocab,
        context_size=6,
        hidden_size=24,
        seed=16,
    )
    print("NOVA 1.6 - Dialogue-style model")
    print(f"Dialogue examples: {len(DIALOGUE_CORPUS_1_6)}")
    print(f"Character vocabulary: {len(vocab)}")
    print("Context size: 6 | Hidden size: 24 | Epochs: 12")
    print("Training...")
    losses = model.train(
        DIALOGUE_CORPUS_1_6,
        epochs=12,
        learning_rate=0.04,
        seed=17,
    )
    for index, loss in enumerate(losses, start=1):
        if index == 1 or index % 3 == 0 or index == len(losses):
            print(f"Epoch {index:02d}/{len(losses)} - loss: {loss:.4f}")
    model.save("data/model_1_6.json")
    print("Saved model: data/model_1_6.json")
    print("Training finished. Run python main_chat_16.py")


if __name__ == "__main__":
    main()
