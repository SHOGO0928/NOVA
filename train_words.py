"""Train the NOVA 0.4.1 multi-label word-category classifier."""

import itertools
import random
from pathlib import Path

from neural_network import NeuralNetwork
from word_features import LABELS, VOCAB, encode_words

MODEL_PATH = Path(__file__).parent / "data" / "model_0_4_1.json"
WORD_CATEGORY = {
    "りんご": "食べ物", "バナナ": "食べ物", "おにぎり": "食べ物", "パン": "食べ物",
    "ねこ": "動物", "いぬ": "動物", "うさぎ": "動物", "とり": "動物",
    "でんしゃ": "乗り物", "くるま": "乗り物", "ひこうき": "乗り物", "じてんしゃ": "乗り物",
}


def make_training_data():
    """Create single-word and every two-word combination as multi-hot targets."""
    examples = []
    for count in (1, 2):
        for words in itertools.combinations(VOCAB, count):
            active_categories = {WORD_CATEGORY[word] for word in words}
            targets = [1.0 if label in active_categories else 0.0 for label in LABELS]
            examples.append(("".join(words), targets))
    return examples


def main() -> None:
    examples = make_training_data()
    network = NeuralNetwork(input_size=len(VOCAB), hidden_size=10, output_size=len(LABELS), seed=41)
    epochs = 12_000
    learning_rate = 0.5
    rng = random.Random(41)

    print("Training NOVA 0.4.1: multi-label word categories")
    print(f"Vocabulary: {len(VOCAB)} words | Training examples: {len(examples)}")
    print("Targets can contain more than one active category.")

    for epoch in range(1, epochs + 1):
        shuffled = examples[:]
        rng.shuffle(shuffled)
        total_loss = 0.0
        for text, targets in shuffled:
            total_loss += network.train_step(encode_words(text), targets, learning_rate)
        if epoch % 1_200 == 0:
            print(f"Epoch {epoch:>5}/{epochs} | loss: {total_loss / len(examples):.6f}")

    network.save(MODEL_PATH)
    print(f"\nTraining complete. Model saved to: {MODEL_PATH}")

    print("\nKey checks (scores above 0.5 count as active categories):")
    checks = ["りんご", "ねこ", "でんしゃ", "りんごねこ", "りんごでんしゃ", "ねこでんしゃ"]
    for text in checks:
        scores = network.predict(encode_words(text))
        active = [label for label, score in zip(LABELS, scores) if score >= 0.5]
        print(f"{text} -> {', '.join(active) if active else 'no category'}")
        for label, score in zip(LABELS, scores):
            print(f"  {label}: {score:.4f}")


if __name__ == "__main__":
    main()
