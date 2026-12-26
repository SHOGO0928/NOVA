# NOVA

**NOVA** is an experimental, from-scratch AI project.

The first milestone is a tiny neural network implemented with **plain Python**:
- no external AI APIs
- no pretrained models
- no machine-learning frameworks
- forward propagation, backpropagation, and gradient descent implemented in this repository

## NOVA 0.1

Version 0.1 learns the XOR problem (two inputs, one output). This is a small learning experiment, not yet a conversational language model.

## Requirements

- Python 3.10 or newer
- No third-party packages

## Run

```bash
python train.py
python main.py
```

Training writes the learned parameters to `data/model.json`. Run training again if you want NOVA to learn from a fresh initialization.

## Project structure

```
NOVA/
├── data/
│   └── .gitkeep
├── main.py
├── neural_network.py
├── train.py
└── README.md
```

## Roadmap

1. Build and understand a neural network from basic Python.
2. Add training data and evaluation.
3. Explore text tokenization and language modeling.
4. Work toward a small, independently trained text-generation model.

NOVA is a learning project. Its early versions will be simple and limited by design.
