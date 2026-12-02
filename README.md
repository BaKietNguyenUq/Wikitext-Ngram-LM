# Wikitext N-gram Language Modelling

## Overview

This project implements word-level language models on WikiText-2, moving from a simple unigram baseline to a smoothed count-based n-gram model and a PyTorch feedforward neural n-gram model. Each model predicts the next word given prior context, evaluates validation perplexity, generates sample text, and exports truncated next-word probability distributions for evaluation.

## Dataset

The dataset is **WikiText-2** (`wikitext-2-v1`), a collection of pre-tokenized English Wikipedia articles where rare words are replaced with `<unk>`. It is stored locally under `wikitext/wikitext-2-v1/` as HuggingFace `.arrow` files with a single `text` string column:

| Split      | File                        | Rows   |
| ---------- | --------------------------- | ------ |
| Train      | `wikitext-train.arrow`      | 36,718 |
| Validation | `wikitext-validation.arrow` | 3,760  |
| Test       | `wikitext-test.arrow`       | 4,358  |

Each non-empty row is a Wikipedia heading or paragraph already split by spaces (empty rows are skipped). For example, the start of the validation split looks like:

```text
['=', 'Homarus', 'gammarus', '=', 'Homarus', 'gammarus', ',', 'known', 'as', 'the', 'European', 'lobster', ...]
```

All non-empty rows in a split are whitespace-tokenized and flattened into one token list. The vocabulary (`33,279` tokens, including `<unk>`, `<eos>`, and `<pad>`) is built from the training split only.

## Models & Formulas

### Unigram

$$P(w) = \frac{C(w)}{N}$$

### N-gram (Add-$\alpha$ Smoothing)

For context $w_1, \dots, w_{n-1}$ and next word $w_n$ (default $\alpha = 3 \times 10^{-3}$, vocabulary size $|V|$):

$$P(w_n \mid w_1, \dots, w_{n-1}) = \frac{C(w_1, \dots, w_n) + \alpha}{C(w_1, \dots, w_{n-1}) + |V|\alpha}$$

When fewer than $n - 1$ context tokens are available at the start of a sequence, it falls back to a uniform distribution $\frac{1}{|V|}$.

### Neural N-gram

A 4-layer feedforward network taking the previous $n - 1$ tokens (default $n = 3$, left-padded with `<eos>` at the start):

1. Look up embeddings of size `128` (weight-tied with the final linear layer) and flatten to $(n - 1) \times 128$.
2. Two hidden layers of size `1024`, each followed by ReLU and dropout (`0.1`).
3. Linear projection down to `128` (no activation).
4. Output linear layer to $|V|$ followed by `log_softmax`.

Trained for 10 epochs with Adam (`lr=1e-3`, cosine annealing down to `1e-4`, `batch_size=128`) using NLL loss, keeping the checkpoint with the lowest validation perplexity.

### Perplexity

```math
\text{PPL} = 2^{-\frac{1}{M}\sum_{i=1}^{M} \log_2 P(w_i \mid w_{< i})}
```

## How to Run

Run from the `NGram/` directory. Pass `--download-eval` on the first run to fetch the evaluation files into `eval_data/`.

```bash
# Unigram baseline
python3 main.py --model unigram --download-eval

# Smoothed n-gram (n=2 for bigram, n=3 for trigram)
python3 main.py --model ngram --n 2
python3 main.py --model ngram --n 3

# Neural trigram (requires CUDA GPU)
python3 main.py --model neural --n 3
```

## Results

| Model                  | Validation Perplexity | Target |
| ---------------------- | --------------------- | ------ |
| Unigram                | - 996.5032            | -      |
| Bigram (`n=2`)         | - 542.5534            | < 550  |
| Trigram (`n=3`)        | - 3289.8822           | -      |
| Neural Trigram (`n=3`) | - 219.5950            | < 230  |

## References

- UC Berkeley CS 288 (Spring 2026): https://cal-cs288.github.io/sp26/
