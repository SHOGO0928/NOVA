# NOVA

**NOVA** is an experimental, from-scratch AI project.

It uses a small neural network implemented with **plain Python**:
- no external AI APIs
- no pretrained models
- no machine-learning frameworks
- forward propagation, backpropagation, and gradient descent implemented in this repository

## NOVA 0.2

NOVA 0.2 learns three Boolean logic operations at the same time:
- AND
- OR
- XOR

The network has two inputs, a hidden layer, and three output neurons. Each output neuron learns one logic operation.

This is a learning experiment, not yet a conversational language model.

## Requirements

- Python 3.10 or newer
- No third-party packages

## Run

```bash
python train.py
python main.py
```

Training writes the learned parameters to `data/model.json`. Run training again whenever you want to create a fresh model.

## Project structure

```
NOVA/
├── data/
│   ├── .gitkeep
│   └── model.json
├── index.html
├── main.py
├── neural_network.py
└── train.py
```

## Roadmap

1. Build and understand a neural network from basic Python.
2. Add more training tasks and evaluation.
3. Explore text tokenization and language modeling.
4. Work toward a small, independently trained text-generation model.

NOVA is a learning project. Its early versions will be simple and limited by design.
