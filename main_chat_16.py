"""Interactive NOVA 1.6 chat prototype."""

from pathlib import Path

from neural_text_model import CharacterNeuralGenerator

MODEL_PATH = Path("data/model_1_6.json")


def build_prompt(user_text):
    return f"ユーザー:{user_text}\nNOVA:"


def extract_reply(generated_text, prompt):
    reply = generated_text[len(prompt):]
    return reply.split("\n", 1)[0].strip()


def main():
    if not MODEL_PATH.exists():
        print("NOVA 1.6 model not found.")
        print("Run: python train_chat_16.py")
        return

    model = CharacterNeuralGenerator.load(MODEL_PATH)
    print("NOVA 1.6 - Chat prototype")
    print("Enter a message. Type q to quit.")
    print("Note: replies are generated from a small dialogue dataset.")

    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nNOVA: またね！")
            break
        if user_text.lower() == "q":
            print("NOVA: またね！")
            break
        if not user_text:
            print("NOVA: メッセージを入力してね。")
            continue

        prompt = build_prompt(user_text)
        try:
            generated = model.generate(
                seed=prompt,
                max_chars=60,
                temperature=0.85,
                repeat_penalty=0.6,
                ngram_repeat_penalty=0.75,
                ngram_size=3,
                top_k=8,
            )
            reply = extract_reply(generated, prompt)
            if not reply:
                reply = "うまく返事を作れなかったよ。別の言い方で試してね。"
            print("NOVA:", reply)
        except (ValueError, IndexError) as error:
            print("NOVA could not reply:", error)


if __name__ == "__main__":
    main()
