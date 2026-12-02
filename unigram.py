from collections import Counter
import math
import numpy as np


class UnigramModel:
    """A simple unigram language model.
    
    Args:
        train_text (list): A list of string tokens used for training the model.
        vocab (Vocab): An instance of the Vocab class containing the vocabulary.
    """
    def __init__(self, train_text, vocab):
        self.counts = Counter(train_text)
        self.total_count = len(train_text)
        self.vocab = vocab

    def probability(self, word):
        """Return the probability of a word in the model.
        
        Args:
            word (str): The word for which to calculate the probability.
            
        Returns:
            float: The probability of the word in the model.
        """
        return self.counts[word] / self.total_count

    def next_word_probabilities(self, text_prefix):
        """Return a list of probabilities for each word in the vocabulary.
        
        Returns:
            list: A list of probabilities corresponding to each word in the vocabulary.
        """
        return [self.probability(word) for word in self.vocab.itos]

    def perplexity(self, full_text):
        """Return the perplexity of the model on a text as a float.

        Args:
            full_text (list): A list of string tokens for which to calculate perplexity.
            
        returns:
            float: The perplexity of the model on the given text.
        """
        log_probabilities = []
        for word in full_text:
            # Note that the base of the log doesn't matter
            # as long as the log and exp use the same base.
            prob = self.probability(word)
            # Handle 0 probability by using a very small epsilon to avoid log(0)
            if prob == 0:
                prob = 1e-10
            log_probabilities.append(math.log(prob, 2))
        return 2 ** -np.mean(log_probabilities)
