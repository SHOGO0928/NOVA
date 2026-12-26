# NOVA

**NOVA** is an experimental, from-scratch AI project.

It uses a small neural network implemented with **plain Python**:
- no external AI APIs
- no pretrained models
- no machine-learning frameworks
- forward propagation, backpropagation, and gradient descent implemented in this repository

## NOVA 0.3

NOVA 0.3 is a small Japanese text-pattern classification experiment.

It learns to classify short phrases into three groups:
- あいさつ
- 感謝
- 別れ

The text is encoded as a fixed character-presence vector, then processed by the same from-scratch neural network. This is not general language understanding or a conversational language model; it is a first step toward text processing.

## Requirements

- Python 3.10 or newer
- No third-party packages

## Run

```bash
python train.py
python main.py
```

Training writes the NOVA 0.3 parameters to `data/model.json`. The previous 0.2 model is preserved as `data/model_0_2.json`.

## Project structure

```
NOVA/
├── data/
│   ├── .gitkeep
│   ├── model.json
│   └── model_0_2.json
├── index.html
├── main.py
├── neural_network.py
├── text_features.py
└── train.py
```

## Roadmap

1. Build and understand a neural network from basic Python.
2. Add more training tasks and evaluation.
3. Explore text tokenization and language modeling.
4. Work toward a small, independently trained text-generation model.

NOVA is a learning project. Its early versions will be simple and limited by design.
