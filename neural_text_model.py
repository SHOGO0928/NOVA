"""NOVA 1.0 — a tiny character-level neural text generator.

A one-hidden-layer network learns to predict the next character from the
previous two characters. This is an educational baseline, not a Transformer
or a general-purpose language model.
"""

import json
import math
import random
from pathlib import Path


class CharacterNeuralGenerator:
    def __init__(self, vocab, context_size=2, hidden_size=24, seed=10):
        if not vocab:
            raise ValueError("vocab must not be empty")
        if context_size < 1:
            raise ValueError("context_size must be at least 1")
        if hidden_size < 1:
            raise ValueError("hidden_size must be at least 1")

        self.vocab = list(vocab)
        self.char_to_id = {char: index for index, char in enumerate(self.vocab)}
        self.bos_token = "<BOS>"
        self.input_vocab = [self.bos_token] + self.vocab
        self.input_to_id = {token: index for index, token in enumerate(self.input_vocab)}
        self.bos_id = 0
        self.context_size = context_size
        self.hidden_size = hidden_size
        self.starts = []
        rng = random.Random(seed)

        input_size = len(self.input_vocab)
        output_size = len(self.vocab)
        scale_in = 1.0 / math.sqrt(max(1, input_size))
        scale_out = 1.0 / math.sqrt(max(1, hidden_size))
        self.weights_input_hidden = [
            [[rng.uniform(-scale_in, scale_in) for _ in range(hidden_size)]
             for _ in range(input_size)]
            for _ in range(context_size)
        ]
        self.bias_hidden = [0.0] * hidden_size
        self.weights_hidden_output = [
            [rng.uniform(-scale_out, scale_out) for _ in range(output_size)]
            for _ in range(hidden_size)
        ]
        self.bias_output = [0.0] * output_size

    def _softmax(self, logits, temperature=1.0):
        temperature = max(0.05, float(temperature))
        scaled = [value / temperature for value in logits]
        peak = max(scaled)
        exps = [math.exp(max(-60.0, value - peak)) for value in scaled]
        total = sum(exps)
        return [value / total for value in exps]

    def _forward(self, context_ids):
        if len(context_ids) != self.context_size:
            raise ValueError(f"Expected {self.context_size} context IDs.")

        hidden = []
        for h in range(self.hidden_size):
            total = self.bias_hidden[h]
            for position, token_id in enumerate(context_ids):
                total += self.weights_input_hidden[position][token_id][h]
            hidden.append(math.tanh(total))

        logits = []
        for output_id in range(len(self.vocab)):
            total = self.bias_output[output_id]
            for h in range(self.hidden_size):
                total += hidden[h] * self.weights_hidden_output[h][output_id]
            logits.append(total)
        return hidden, logits

    def predict_probs(self, context_ids, temperature=1.0):
        _, logits = self._forward(context_ids)
        return self._softmax(logits, temperature)

    def train_step(self, context_ids, target_id, learning_rate=0.08):
        hidden, logits = self._forward(context_ids)
        probabilities = self._softmax(logits)
        if target_id < 0 or target_id >= len(self.vocab):
            raise ValueError("target_id is outside the output vocabulary")

        loss = -math.log(max(probabilities[target_id], 1e-12))
        output_deltas = probabilities[:]
        output_deltas[target_id] -= 1.0

        # Calculate hidden-layer gradients before changing output weights.
        hidden_deltas = []
        for h in range(self.hidden_size):
            propagated = sum(
                output_deltas[o] * self.weights_hidden_output[h][o]
                for o in range(len(self.vocab))
            )
            hidden_deltas.append(propagated * (1.0 - hidden[h] * hidden[h]))

        for h in range(self.hidden_size):
            for o in range(len(self.vocab)):
                self.weights_hidden_output[h][o] -= (
                    learning_rate * hidden[h] * output_deltas[o]
                )
        for o in range(len(self.vocab)):
            self.bias_output[o] -= learning_rate * output_deltas[o]

        for position, token_id in enumerate(context_ids):
            row = self.weights_input_hidden[position][token_id]
            for h in range(self.hidden_size):
                row[h] -= learning_rate * hidden_deltas[h]
        for h in range(self.hidden_size):
            self.bias_hidden[h] -= learning_rate * hidden_deltas[h]

        return loss

    def train(self, corpus, epochs=25, learning_rate=0.08, seed=11):
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        examples = []
        self.starts = [sentence[:self.context_size] for sentence in corpus
                       if len(sentence) >= self.context_size]
        for sentence in corpus:
            input_ids = [self.input_to_id[ch] for ch in sentence if ch in self.char_to_id]
            target_ids = [self.char_to_id[ch] for ch in sentence if ch in self.char_to_id]
            padded = [self.bos_id] * self.context_size + input_ids
            for index in range(self.context_size, len(padded)):
                context = padded[index - self.context_size:index]
                target = target_ids[index - self.context_size]
                examples.append((context, target))
        if not examples:
            raise ValueError("corpus has no usable training examples")

        rng = random.Random(seed)
        history = []
        for epoch in range(epochs):
            rng.shuffle(examples)
            total_loss = 0.0
            for context, target in examples:
                total_loss += self.train_step(context, target, learning_rate)
            history.append(total_loss / len(examples))
        return history

    def _apply_repeat_penalty(self, probabilities, previous_char, repeat_penalty):
        """Reduce the chance of immediately repeating the previous character."""
        if not 0 < repeat_penalty <= 1:
            raise ValueError("repeat_penalty must be greater than 0 and at most 1")
        adjusted = list(probabilities)
        previous_id = self.char_to_id.get(previous_char)
        if previous_id is None or repeat_penalty == 1:
            return adjusted
        adjusted[previous_id] *= repeat_penalty
        total = sum(adjusted)
        if total <= 0:
            return list(probabilities)
        return [value / total for value in adjusted]

    def _apply_ngram_repeat_penalty(self, probabilities, text, ngram_size=3,
                                    repeat_penalty=1.0):
        """Discourage a character that would repeat an earlier n-gram."""
        if ngram_size < 2:
            raise ValueError("ngram_size must be at least 2")
        if not 0 < repeat_penalty <= 1:
            raise ValueError("ngram repeat_penalty must be greater than 0 and at most 1")
        if repeat_penalty == 1.0 or len(text) < ngram_size - 1:
            return list(probabilities)

        prefix = text[-(ngram_size - 1):]
        repeated_ids = set()
        last_start = len(text) - ngram_size
        for start in range(max(0, last_start + 1)):
            if text[start:start + ngram_size - 1] == prefix:
                next_char = text[start + ngram_size - 1]
                next_id = self.char_to_id.get(next_char)
                if next_id is not None:
                    repeated_ids.add(next_id)

        adjusted = list(probabilities)
        for token_id in repeated_ids:
            adjusted[token_id] *= repeat_penalty
        total = sum(adjusted)
        if total <= 0:
            return list(probabilities)
        return [value / total for value in adjusted]

    def _apply_top_k(self, probabilities, top_k):
        """Keep only the top-k next-character choices and renormalize."""
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if top_k >= len(probabilities):
            return list(probabilities)
        keep = set(sorted(range(len(probabilities)),
                          key=lambda index: probabilities[index],
                          reverse=True)[:top_k])
        adjusted = [value if index in keep else 0.0
                    for index, value in enumerate(probabilities)]
        total = sum(adjusted)
        if total <= 0:
            return list(probabilities)
        return [value / total for value in adjusted]

    def generate(self, seed="", max_chars=40, temperature=0.8, rng=None,
                 repeat_penalty=1.0, ngram_repeat_penalty=1.0, ngram_size=3,
                 top_k=None):
        if max_chars <= 0:
            return ""
        rng = rng or random.Random()
        text = seed
        if not text:
            if not self.starts:
                raise ValueError("No starting phrases available; train the model first")
            text = rng.choice(self.starts)

        recent = list(text[-self.context_size:])
        context_ids = [self.input_to_id.get(ch, self.bos_id) for ch in recent]
        while len(context_ids) < self.context_size:
            context_ids.insert(0, self.bos_id)

        for _ in range(max_chars):
            probabilities = self.predict_probs(context_ids, temperature)
            if text and repeat_penalty != 1.0:
                probabilities = self._apply_repeat_penalty(
                    probabilities, text[-1], repeat_penalty
                )
            if text and ngram_repeat_penalty != 1.0:
                probabilities = self._apply_ngram_repeat_penalty(
                    probabilities, text, ngram_size, ngram_repeat_penalty
                )
            if top_k is not None:
                probabilities = self._apply_top_k(probabilities, top_k)
            next_id = self._sample(probabilities, rng)
            next_char = self.vocab[next_id]
            text += next_char
            context_ids = context_ids[1:] + [self.input_to_id[next_char]]
            if next_char in "。！？" and len(text) >= len(seed) + 8:
                break
        return text

    @staticmethod
    def _sample(probabilities, rng):
        point = rng.random()
        cumulative = 0.0
        for index, probability in enumerate(probabilities):
            cumulative += probability
            if point <= cumulative:
                return index
        return len(probabilities) - 1

    def save(self, path):
        payload = {
            "version": "1.0",
            "vocab": self.vocab,
            "context_size": self.context_size,
            "hidden_size": self.hidden_size,
            "starts": self.starts,
            "weights_input_hidden": self.weights_input_hidden,
            "bias_hidden": self.bias_hidden,
            "weights_hidden_output": self.weights_hidden_output,
            "bias_output": self.bias_output,
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(
            payload["vocab"],
            context_size=payload["context_size"],
            hidden_size=payload["hidden_size"],
        )
        model.starts = payload.get("starts", [])
        model.weights_input_hidden = payload["weights_input_hidden"]
        model.bias_hidden = payload["bias_hidden"]
        model.weights_hidden_output = payload["weights_hidden_output"]
        model.bias_output = payload["bias_output"]
        return model
