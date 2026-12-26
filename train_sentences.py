"""Train NOVA 0.5 on short text made from known vocabulary words."""

import itertools
import random
from pathlib import Path

from neural_network import NeuralNetwork
from sentence_features import LABELS, VOCAB, encode_sentence

MODEL_PATH = Path(__file__).parent / "data" / "model_0_5.json"
WORD_CATEGORY = {
    "りんご": "食べ物", "バナナ": "食べ物", "おにぎり": "食べ物", "パン": "食べ物",
    "ねこ": "動物", "いぬ": "動物", "うさぎ": "動物", "とり": "動物",
    "でんしゃ": "乗り物", "くるま": "乗り物", "ひこうき": "乗り物", "じてんしゃ": "乗り物",
}


def make_training_data():
    """Create all 1-, 2-, and 3-word multisets with multi-label targets."""
    examples = []
    for count in (1, 2, 3):
        for words in itertools.combinations_with_replacement(VOCAB, count):
            active_categories = {WORD_CATEGORY[word] for word in words}
            targets = [1.0 if label in active_categories else 0.0 for label in LABELS]
            examples.append(("".join(words), targets))
    return examples


def main() -> None:
    examples = make_training_data()
    network = NeuralNetwork(
        input_size=len(VOCAB),
        hidden_size=18,
        output_size=len(LABELS),
        seed=50,
    )
    epochs = 2_500
    learning_rate = 0.4
    rng = random.Random(50)

    print("Training NOVA 0.5: short-text multi-label classifier")
    print(f"Vocabulary: {len(VOCAB)} words | Training examples: {len(examples)}")
    print("Training includes texts containing one, two, or three known words.")

    for epoch in range(1, epochs + 1):
        shuffled = examples[:]
        rng.shuffle(shuffled)
        total_loss = 0.0
        for text, targets in shuffled:
            total_loss += network.train_step(
                encode_sentence(text), targets, learning_rate
            )
        if epoch % 250 == 0:
            print(f"Epoch {epoch:>4}/{epochs} | loss: {total_loss / len(examples):.6f}")

    network.save(MODEL_PATH)
    print(f"\nTraining complete. Model saved to: {MODEL_PATH}")

    checks = [
        "りんご",
        "ねこ",
        "でんしゃ",
        "りんごとねこ",
        "ねことでんしゃ",
        "りんご、ねこ、でんしゃ",
        "パンとバナナ",
    ]
    print("\nShort-text checks (scores >= 0.5 are active):")
    for text in checks:
        scores = network.predict(encode_sentence(text))
        active = [label for label, score in zip(LABELS, scores) if score >= 0.5]
        print(f"{text} -> {' + '.join(active) if active else 'no category'}")
        for label, score in zip(LABELS, scores):
            print(f"  {label}: {score:.4f}")


if __name__ == "__main__":
    main()
