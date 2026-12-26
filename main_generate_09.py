"""Run NOVA 0.9's small character-level text-generation experiment."""

import random

from text_generator import CharacterMarkovGenerator


def main():
    generator = CharacterMarkovGenerator()
    print("NOVA 0.9 — character Markov text-generation experiment")
    print("Enter a short Japanese starting phrase, or press Enter for a random start.")
    print("Type q to quit. Each response is sampled from a tiny example corpus.")

    while True:
        seed = input("\nYou (starting phrase): ").strip()
        if seed.lower() == "q":
            break
        reply = generator.generate(seed=seed, max_chars=40)
        print(f"NOVA generated: {reply}")

    print("NOVA 0.9 session ended.")


if __name__ == "__main__":
    main()
