"""NOVA 0.9 — a tiny character-level Markov text-generation experiment.

This is a statistical baseline, separate from NOVA's neural-network classifier.
It learns which character can follow a two-character context in a small corpus.
It does not understand meaning.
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
]


class CharacterMarkovGenerator:
    """Generate text by sampling characters learned from a small corpus."""

    def __init__(self, corpus=None, order=2, rng=None):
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
            for index in range(len(sentence) - self.order):
                context = sentence[index : index + self.order]
                next_char = sentence[index + self.order]
                self.transitions[context].append(next_char)
        if not self.transitions:
            raise ValueError("corpus must contain text longer than the model order")

    def generate(self, seed="", max_chars=40):
        if max_chars <= 0:
            return ""
        text = seed
        if not text:
            text = self.rng.choice(self.starts)

        for _ in range(max_chars):
            context = text[-self.order :]
            choices = self.transitions.get(context)
            if not choices and self.order > 1:
                choices = self.transitions.get(context[-1:])
            if not choices:
                break
            next_char = self.rng.choice(choices)
            text += next_char
            if next_char in "。！？" and len(text) >= self.order + 8:
                break
        return text
