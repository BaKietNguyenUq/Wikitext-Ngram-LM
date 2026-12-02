# NGram

Language modeling on WikiText-2 using unigram, smoothed n-gram, and feedforward neural n-gram models.

## Overview

- `data.py` — loads the WikiText-2 arrow files and builds the vocabulary (`<unk>`, `<eos>`, `<pad>`).
- `unigram.py` — basic unigram baseline.
- `ngram.py` — count-based n-gram model with add-$\alpha$ smoothing.
- `neural_ngram.py` — PyTorch feedforward neural n-gram model with weight tying.
- `utils.py` — validity checks, text generation, and truncated distribution export.
- `main.py` — CLI entry point to run each model.
- `eval_data/` — downloaded evaluation prefix/vocab files.
- `outputs/` — saved `.npy` prediction files.

## Dataset

WikiText-2 stored locally under `wikitext/wikitext-2-v1/` (`wikitext-train.arrow`, `wikitext-validation.arrow`, `wikitext-test.arrow`).
Tokens are whitespace-split and flattened into a single stream per split. The vocabulary is built from the training split only.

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

$$\text{PPL} = 2^{-\frac{1}{M}\sum_{i=1}^{M} \log_2 P(w_i \mid w_{<i})}$$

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

| Model | Validation Perplexity | Target |
| --- | --- | --- |
| Unigram | - | - |
| Bigram (`n=2`) | - | < 550 |
| Trigram (`n=3`) | - | - |
| Neural Trigram (`n=3`) | - | < 230 |

## References

- UC Berkeley CS 288 (Spring 2026): https://cal-cs288.github.io/sp26/
