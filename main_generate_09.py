"""Run NOVA 0.9.2's variable-order Markov text-generation experiment."""

from text_generator import CharacterMarkovGenerator


def main():
    generator = CharacterMarkovGenerator()
    print("NOVA 0.9.2 — variable-order character Markov generation")
    print("Enter a short Japanese starting phrase, or press Enter for a random start.")
    print("Type q to quit. NOVA samples continuations from its small example corpus.")

    while True:
        seed = input("\nYou (starting phrase): ").strip()
        if seed.lower() == "q":
            break
        reply = generator.generate(seed=seed, max_chars=40)
        print(f"NOVA generated: {reply}")

    print("NOVA 0.9.2 session ended.")


if __name__ == "__main__":
    main()
