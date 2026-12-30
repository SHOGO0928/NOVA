"""NOVA 1.8 chat runner with explicit web-search command."""
from pathlib import Path

from neural_text_model import CharacterNeuralGenerator
from web_search import search_web

MODEL_PATH = Path("data/model_1_7.json")


def print_results(query, results):
    print(f"\nNOVA: 「{query}」をウェブ検索しました。")
    print("※以下は検索エンジンが返した情報です。内容の正確性は各ページで確認してください。")
    for index, item in enumerate(results, start=1):
        print(f"\n{index}. {item['title']}")
        if item["snippet"]:
            print(f"   {item['snippet']}")
        print(f"   URL: {item['url']}")


def main():
    model = None
    if MODEL_PATH.exists():
        model = CharacterNeuralGenerator.load(MODEL_PATH)

    print("NOVA 1.8 - Web Search Preview")
    print("検索するには「検索して：キーワード」と入力してください。")
    print("通常の会話はNOVA 1.7の生成モデルを使用します。")
    print("Type q to quit.")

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
            continue

        if user_text.startswith("検索して：") or user_text.startswith("検索して:"):
            query = user_text.split("：", 1)[-1] if "：" in user_text else user_text.split(":", 1)[-1]
            try:
                print("NOVA: ウェブを検索しています...")
                print_results(query.strip(), search_web(query, limit=5))
            except (ValueError, RuntimeError) as error:
                print("NOVA:", error)
            continue

        if model is None:
            print("NOVA: 会話モデルがありません。先に python train_chat_17.py を実行してください。")
            continue
        prompt = f"ユーザー:{user_text}\nNOVA:"
        try:
            generated = model.generate(
                seed=prompt, max_chars=100, temperature=0.75,
                repeat_penalty=0.65, ngram_repeat_penalty=0.8,
                ngram_size=3, top_k=8,
            )
            reply = generated[len(prompt):].split("\n", 1)[0].strip()
            print("NOVA:", reply or "うまく文章を作れなかったよ。")
        except (ValueError, IndexError) as error:
            print("NOVA: 応答を生成できませんでした:", error)


if __name__ == "__main__":
    main()
