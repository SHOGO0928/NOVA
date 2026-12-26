"""Train NOVA 0.6 on short Japanese phrase patterns."""

import random
from pathlib import Path

from neural_network import NeuralNetwork
from phrase_features import LABELS, VOCAB, encode_phrase

MODEL_PATH = Path(__file__).parent / "data" / "model_0_6.json"

WORD_CATEGORY = {
    "りんご": "食べ物", "バナナ": "食べ物", "おにぎり": "食べ物", "パン": "食べ物",
    "ねこ": "動物", "いぬ": "動物", "うさぎ": "動物", "とり": "動物",
    "でんしゃ": "乗り物", "くるま": "乗り物", "ひこうき": "乗り物", "じてんしゃ": "乗り物",
}

PHRASE_TEMPLATES = {
    "食べ物": ("{word}を食べる", "{word}が好き"),
    "動物": ("{word}がいる", "{word}が鳴く"),
    "乗り物": ("{word}に乗る", "{word}が走る"),
}


def make_training_data():
    """Create noun-only and simple category-appropriate phrase examples."""
    examples = []
    for word in VOCAB:
        category = WORD_CATEGORY[word]
        targets = [1.0 if label == category else 0.0 for label in LABELS]
        examples.append((word, targets))
        for template in PHRASE_TEMPLATES[category]:
            examples.append((template.format(word=word), targets))
    return examples


def main() -> None:
    examples = make_training_data()
    network = NeuralNetwork(
        input_size=len(encode_phrase("")),
        hidden_size=24,
        output_size=len(LABELS),
        seed=60,
    )
    epochs = 5_000
    learning_rate = 0.35
    rng = random.Random(60)

    print("Training NOVA 0.6: Japanese phrase-pattern classifier")
    print(f"Vocabulary: {len(VOCAB)} words | Features: {len(encode_phrase(''))}")
    print(f"Training examples: {len(examples)} (noun-only + phrase patterns)")

    for epoch in range(1, epochs + 1):
        shuffled = examples[:]
        rng.shuffle(shuffled)
        total_loss = 0.0
        for text, targets in shuffled:
            total_loss += network.train_step(
                encode_phrase(text), targets, learning_rate
            )
        if epoch % 500 == 0:
            print(f"Epoch {epoch:>4}/{epochs} | loss: {total_loss / len(examples):.6f}")

    network.save(MODEL_PATH)
    print(f"\nTraining complete. Model saved to: {MODEL_PATH}")

    checks = [
        "ねこがいる",
        "りんごを食べる",
        "でんしゃに乗る",
        "いぬが鳴く",
        "くるまが走る",
        "パンが好き",
    ]
    print("\nPhrase checks (scores >= 0.5 are active):")
    for text in checks:
        scores = network.predict(encode_phrase(text))
        active = [label for label, score in zip(LABELS, scores) if score >= 0.5]
        print(f"{text} -> {' + '.join(active) if active else 'no category'}")
        for label, score in zip(LABELS, scores):
            print(f"  {label}: {score:.4f}")


if __name__ == "__main__":
    main()
