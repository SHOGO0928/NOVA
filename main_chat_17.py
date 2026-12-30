"""Interactive NOVA 1.7 multi-task generation experiment."""

from pathlib import Path

from neural_text_model import CharacterNeuralGenerator

MODEL_PATH = Path("data/model_1_7.json")


def build_prompt(user_text):
    return f"ユーザー:{user_text}\nNOVA:"


def extract_reply(generated_text, prompt):
    if not generated_text.startswith(prompt):
        return ""
    return generated_text[len(prompt):].split("\n", 1)[0].strip()


def main():
    if not MODEL_PATH.exists():
        print("NOVA 1.7 model not found.")
        print("Run: python train_chat_17.py")
        return

    model = CharacterNeuralGenerator.load(MODEL_PATH)
    print("NOVA 1.7 - Multi-task generation experiment")
    print("Try: 質問：Pythonとは？ / 要約して：... / アイデアを出して：...")
    print("Type q to quit. Output may be inaccurate or malformed.")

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
                max_chars=100,
                temperature=0.75,
                repeat_penalty=0.65,
                ngram_repeat_penalty=0.8,
                ngram_size=3,
                top_k=8,
            )
            reply = extract_reply(generated, prompt)
            if not reply:
                reply = "うまく文章を作れなかったよ。別の言い方で試してね。"
            print("NOVA:", reply)
        except (ValueError, IndexError) as error:
            print("NOVA could not reply:", error)


if __name__ == "__main__":
    main()
