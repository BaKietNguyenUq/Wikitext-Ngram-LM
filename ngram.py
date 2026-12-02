from collections import Counter
import math
import numpy as np


class NGramModel:
    def __init__(self, train_text, vocab, n=2, alpha=3e-3):
        # get counts and perform any other setup
        self.n = n
        self.smoothing = alpha
        self.vocab = vocab

        self.n_gram_counts = Counter(
            tuple(train_text[i : i + n]) for i in range(len(train_text) - n + 1)
        )
        self.previous_n_gram_counts = Counter()
        for ngram, count in self.n_gram_counts.items():
            self.previous_n_gram_counts[ngram[:-1]] += count

    def n_gram_probability(self, n_gram):
        """Return the probability of the last word in an n-gram.

        Args:
            n_gram (list): A list of string tokens representing the n-gram.

        Returns:
            float: The probability of the last word in the n-gram.
        """
        assert len(n_gram) == self.n

        n_gram_tuple = tuple(n_gram)
        prefix_tuple = n_gram_tuple[:-1]
        numerator = self.n_gram_counts[n_gram_tuple] + self.smoothing
        denominator = (
            self.previous_n_gram_counts[prefix_tuple]
            + len(self.vocab) * self.smoothing
        )
        return numerator / denominator

    def next_word_probabilities(self, text_prefix):
        """Return a probability distribution over the vocabulary for the next word.

        Args:
            text_prefix (list[str]): Tokens seen so far before the next word.

        Returns:
            list[float]: Probability for each word in `self.vocab.itos`.
        """
        vocab_size = len(self.vocab)

        # Not enough context words yet 
        # fall back to a uniform distribution over the vocabulary.
        if len(text_prefix) < self.n - 1:
            return [1.0 / vocab_size] * vocab_size

        # Take the last (n - 1) tokens as context; unigrams (n=1) use an empty context.
        if self.n == 1:
            context = []
        else:
            context = list(text_prefix[-(self.n - 1) :])

        probabilities = []
        for word in self.vocab.itos:
            n_gram = context + [word]
            probabilities.append(self.n_gram_probability(n_gram))
        return probabilities

    def perplexity(self, full_text):
        """Compute the perplexity of the model on a sequence of tokens.

        Args:
            full_text (list[str]): Sequence of string tokens to evaluate.

        Returns:
            float: Perplexity of `full_text` under the n-gram model.
        """
        log_probabilities = []
        vocab_size = len(self.vocab)

        for i in range(len(full_text)):
            # First (n - 1) tokens lack full context, so use uniform probability
            # to match `next_word_probabilities`.
            if i < self.n - 1:
                prob = 1.0 / vocab_size
            else:
                n_gram = full_text[i - self.n + 1 : i + 1]
                prob = self.n_gram_probability(n_gram)

            log_probabilities.append(math.log(prob, 2))

        return float(2 ** -np.mean(log_probabilities))
