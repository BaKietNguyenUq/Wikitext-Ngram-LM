from collections import Counter
import os
from datasets import Dataset


class Vocab:
    """
    A vocabulary class that maps words to indices and vice versa.
    It also stores the frequency counts of each token in the training data.
    
    Args:
        vocab_list (list): A list of unique tokens in the vocabulary.
        token_counts (Counter): A Counter object containing the frequency counts of each token.
    """
    def __init__(self, vocab_list, token_counts):
        # Index to string mapping (itos)
        self.itos = vocab_list  
        # String to index mapping (stoi)
        self.stoi = {word: idx for idx, word in enumerate(vocab_list)} 
        # Frequency counts of tokens
        self.freqs = token_counts  

    def __len__(self):
        """Return the size of the vocabulary."""
        return len(self.itos)


def get_tokens(example):
    """Extract tokens from a dataset example.
    
    Args:
        example (dict): A dictionary containing the dataset example with a "text" key.
    
    Returns:
        list: A list of string tokens extracted from the example's text.
    """
    # Split by whitespace and filter out empty strings
    tokens = example["text"].split()
    return tokens


def _extract_tokens(dataset):
    """Extract tokens from a dataset and return a list of tokens.
    
    Args:
        dataset (Dataset): A Hugging Face Dataset object containing the text data.
        
    Returns:
        list: A list of string tokens extracted from the dataset."""
    text = []
    for example in dataset:
        tokens = get_tokens(example)
        # Skip empty examples
        if tokens:  
            text.extend(tokens)
    return text


def ids(tokens, vocab):
    """Convert a list of tokens to their corresponding indices in the vocabulary.
    
    Args:
        tokens (list): A list of string tokens to be converted.
        vocab (Vocab): The vocabulary object containing the mapping of words to indices.
        
    Returns:
        list: A list of integer indices corresponding to the input tokens.
    """
    return [vocab.stoi[t] for t in tokens]


def load_data(cache_path="./wikitext/wikitext-2-v1"):
    """Load WikiText-2 splits from local arrow files and build vocabulary.
    
    Args:
        cache_path (str): The path to the directory containing the arrow files.
            If the files are not found, it will attempt to use a fallback path.
            
    Returns:
        tuple: A tuple containing:
            - train_text (list): A list of string tokens from the training set.
            - validation_text (list): A list of string tokens from the validation set.
            - test_text (list): A list of string tokens from the test set.
            - vocab (Vocab): A Vocab object containing the vocabulary and token counts.
    """
    if not os.path.exists(cache_path):
        fallback = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "cs288-sp26-a1",
            "wikitext",
            "wikitext-2-v1",
        )
        if os.path.exists(fallback):
            cache_path = fallback

    # Load the three splits from arrow files using Dataset.from_file()
    train_dataset = Dataset.from_file(os.path.join(cache_path, "wikitext-train.arrow"))
    validation_dataset = Dataset.from_file(
        os.path.join(cache_path, "wikitext-validation.arrow")
    )
    test_dataset = Dataset.from_file(os.path.join(cache_path, "wikitext-test.arrow"))

    # Get all tokens from each split
    train_text = _extract_tokens(train_dataset)
    validation_text = _extract_tokens(validation_dataset)
    test_text = _extract_tokens(test_dataset)

    # Build vocabulary from training set only
    # (Validation and test sets may contain unknown tokens, which will be mapped to <unk>)
    token_counts = Counter(train_text)

    # Create vocabulary with special tokens
    # Add special tokens: <unk> for unknown words, <eos> for end of sentence
    special_tokens = ["<unk>", "<eos>", "<pad>"]
    for token in special_tokens:
        token_counts[token] = 0
    vocab_list = sorted(token_counts.keys())

    vocab = Vocab(vocab_list, token_counts)
    return train_text, validation_text, test_text, vocab
