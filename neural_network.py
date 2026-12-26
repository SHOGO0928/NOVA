"""A small fully connected neural network using only Python's standard library."""

import json
import math
import random
from pathlib import Path


def sigmoid(value: float) -> float:
    # Clamp the input to avoid overflow in exp().
    value = max(-60.0, min(60.0, value))
    return 1.0 / (1.0 + math.exp(-value))


class NeuralNetwork:
    """A 2-layer network: input -> hidden sigmoid -> output sigmoid."""

    def __init__(self, input_size: int = 2, hidden_size: int = 4, output_size: int = 1,
                 seed: int = 42) -> None:
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        rng = random.Random(seed)

        self.weights_input_hidden = [
            [rng.uniform(-1.0, 1.0) for _ in range(hidden_size)]
            for _ in range(input_size)
        ]
        self.bias_hidden = [0.0 for _ in range(hidden_size)]
        self.weights_hidden_output = [
            [rng.uniform(-1.0, 1.0) for _ in range(output_size)]
            for _ in range(hidden_size)
        ]
        self.bias_output = [0.0 for _ in range(output_size)]

    def forward(self, inputs: list[float]) -> tuple[list[float], list[float]]:
        if len(inputs) != self.input_size:
            raise ValueError(f"Expected {self.input_size} inputs.")

        hidden = []
        for j in range(self.hidden_size):
            total = self.bias_hidden[j]
            for i in range(self.input_size):
                total += inputs[i] * self.weights_input_hidden[i][j]
            hidden.append(sigmoid(total))

        outputs = []
        for k in range(self.output_size):
            total = self.bias_output[k]
            for j in range(self.hidden_size):
                total += hidden[j] * self.weights_hidden_output[j][k]
            outputs.append(sigmoid(total))

        return hidden, outputs

    def predict(self, inputs: list[float]) -> list[float]:
        return self.forward(inputs)[1]

    def train_step(self, inputs: list[float], targets: list[float],
                   learning_rate: float = 0.8) -> float:
        if len(targets) != self.output_size:
            raise ValueError(f"Expected {self.output_size} target values.")

        hidden, outputs = self.forward(inputs)

        output_deltas = []
        loss = 0.0
        for k, output in enumerate(outputs):
            error = output - targets[k]
            loss += 0.5 * error * error
            output_deltas.append(error * output * (1.0 - output))

        hidden_deltas = []
        for j, value in enumerate(hidden):
            propagated = sum(
                output_deltas[k] * self.weights_hidden_output[j][k]
                for k in range(self.output_size)
            )
            hidden_deltas.append(propagated * value * (1.0 - value))

        # Update hidden-to-output weights and biases.
        for j in range(self.hidden_size):
            for k in range(self.output_size):
                self.weights_hidden_output[j][k] -= (
                    learning_rate * hidden[j] * output_deltas[k]
                )
        for k in range(self.output_size):
            self.bias_output[k] -= learning_rate * output_deltas[k]

        # Update input-to-hidden weights and biases.
        for i in range(self.input_size):
            for j in range(self.hidden_size):
                self.weights_input_hidden[i][j] -= (
                    learning_rate * inputs[i] * hidden_deltas[j]
                )
        for j in range(self.hidden_size):
            self.bias_hidden[j] -= learning_rate * hidden_deltas[j]

        return loss / self.output_size

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "output_size": self.output_size,
            "weights_input_hidden": self.weights_input_hidden,
            "bias_hidden": self.bias_hidden,
            "weights_hidden_output": self.weights_hidden_output,
            "bias_output": self.bias_output,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NeuralNetwork":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        network = cls(
            payload["input_size"],
            payload["hidden_size"],
            payload["output_size"],
        )
        network.weights_input_hidden = payload["weights_input_hidden"]
        network.bias_hidden = payload["bias_hidden"]
        network.weights_hidden_output = payload["weights_hidden_output"]
        network.bias_output = payload["bias_output"]
        return network
