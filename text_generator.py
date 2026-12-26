"""NOVA 0.9.2 — variable-order character Markov text generation.

The generator learns character transitions for context lengths from 1 to
`order`. At generation time it uses the longest context with a known
continuation, then backs off to shorter contexts when necessary.

This is a statistical text-generation experiment, not semantic understanding.
"""

import random
from collections import defaultdict

CORPUS = [
    "こんにちは！今日はいい天気だね。",
    "やあ！今日は何をしていたの？",
    "元気だよ！そっちは元気？",
    "ありがとう！話せてうれしいよ。",
    "今日は学校で勉強したよ。",
    "ゲームをして楽しく過ごしたよ。",
    "新しいことを学ぶのは面白いね。",
    "少しずつ練習していこう！",
    "ねこはとてもかわいいね。",
    "りんごを食べるのが好きだよ。",
    "電車に乗って出かけよう。",
    "また一緒に話そうね！",
    "わからないことは一つずつ調べよう。",
    "今日はどんなことを話そうか？",
    "すごいね！その調子で進めよう。",
    "おはよう！よく眠れたかな？",
    "こんばんは！今日も一日おつかれさま。",
    "おやすみなさい。また明日話そうね。",
    "好きな音楽を聞くと気分が明るくなるね。",
    "雨の日は家で本を読むのもいいね。",
    "公園では鳥の声が聞こえてくるよ。",
    "青い空に白い雲が浮かんでいる。",
    "春になると花がたくさん咲くね。",
    "夏の夜には星がきれいに見えるよ。",
    "秋には木の葉が赤や黄色に変わる。",
    "冬は温かい飲み物がほしくなるね。",
    "朝ごはんを食べて元気に出発しよう。",
    "宿題は少しずつ進めると安心だね。",
    "新しい問題に挑戦してみよう。",
    "失敗しても、そこから学べることがあるよ。",
    "答えがわからないときは調べてみよう。",
    "一度休憩してから、もう一度考えよう。",
    "今日は何か新しい発見があった？",
    "面白いアイデアを思いついたよ。",
    "小さな工夫で使いやすくなることがある。",
    "プログラムを少しずつ改善していこう。",
    "コードを書いたら動作を確認しよう。",
    "テストに合格すると達成感があるね。",
    "予想と違う結果が出たら原因を探そう。",
    "記録を残すと変化がわかりやすいよ。",
    "ねこが窓の外を眺めている。",
    "いぬは公園を元気に走っている。",
    "小鳥が木の枝にとまった。",
    "電車が駅にゆっくり到着した。",
    "自転車で近くの店まで出かけた。",
    "おいしいパンの香りが広がっている。",
    "温かいスープをゆっくり飲もう。",
    "今日は少し疲れたから早めに休もう。",
    "焦らず自分のペースで進めばいいよ。",
    "次はどんなことに挑戦しようかな？",
    "プログラミングを少しずつ学んでいこう。",
    "プログラミングは試しながら覚えるといいね。",
    "コードの間違いを見つけて直してみよう。",
    "今日は新しいプログラムを作ってみたよ。",
    "学校で友達と新しいことを勉強した。",
    "ねこが窓の外を眺めていた。",
    "今日はゆっくり休んで、明日また挑戦しよう。",
    "文章を何度も読んで、自然な表現を考えよう。",
    "小さなプログラムから作ってみよう。",
    "わからない部分を一つずつ確認しよう。",
]


class CharacterMarkovGenerator:
    """Generate text by sampling learned character transitions."""

    def __init__(self, corpus=None, order=3, rng=None):
        if order < 1:
            raise ValueError("order must be at least 1")
        self.order = order
        self.rng = rng or random.Random()
        self.transitions = defaultdict(list)
        self.starts = []
        self.train(CORPUS if corpus is None else corpus)

    def train(self, corpus):
        self.transitions.clear()
        self.starts.clear()
        for sentence in corpus:
            if len(sentence) <= self.order:
                continue
            self.starts.append(sentence[: self.order])
            for index in range(len(sentence)):
                next_index = index + 1
                if next_index >= len(sentence):
                    continue
                next_char = sentence[next_index]
                for size in range(1, min(self.order, index + 1) + 1):
                    context = sentence[index - size + 1 : index + 1]
                    self.transitions[context].append(next_char)
        if not self.transitions:
            raise ValueError("corpus must contain text longer than the model order")

    def _next_choices(self, text):
        max_size = min(self.order, len(text))
        for size in range(max_size, 0, -1):
            context = text[-size:]
            choices = self.transitions.get(context)
            if choices:
                return choices
        return None

    def generate(self, seed="", max_chars=40):
        if max_chars <= 0:
            return ""
        text = seed
        if not text:
            text = self.rng.choice(self.starts)

        for _ in range(max_chars):
            choices = self._next_choices(text)
            if not choices:
                break
            next_char = self.rng.choice(choices)
            text += next_char
            if next_char in "。！？" and len(text) >= len(seed) + 8:
                break
        return text
