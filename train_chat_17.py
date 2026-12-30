"""Train the NOVA 1.7 multi-task character generator."""

from dialogue_corpus_17 import GENERATION_CORPUS_1_7
from neural_text_model import CharacterNeuralGenerator


def main():
    vocab = sorted(set("".join(GENERATION_CORPUS_1_7)))
    model = CharacterNeuralGenerator(
        vocab,
        context_size=24,
        hidden_size=48,
        seed=17,
    )
    print("NOVA 1.7 - Multi-task generation experiment")
    print(f"Training examples: {len(GENERATION_CORPUS_1_7)}")
    print(f"Character vocabulary: {len(vocab)}")
    print("Context size: 24 | Hidden size: 48 | Epochs: 25")
    print("Training...")
    losses = model.train(
        GENERATION_CORPUS_1_7,
        epochs=25,
        learning_rate=0.035,
        seed=18,
    )
    for index, loss in enumerate(losses, start=1):
        if index == 1 or index % 5 == 0 or index == len(losses):
            print(f"Epoch {index:02d}/{len(losses)} - loss: {loss:.4f}")
    model.save("data/model_1_7.json")
    print("Saved model: data/model_1_7.json")
    print("Training finished. Run python main_chat_17.py")


if __name__ == "__main__":
    main()
