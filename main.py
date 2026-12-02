import argparse
import torch

from data import load_data
from unigram import UnigramModel
from ngram import NGramModel
from neural_ngram import NeuralNGramModel
from utils import (
    check_validity,
    download_eval_files,
    generate_text,
    save_truncated_distribution,
)


def run_unigram(train_text, validation_text, vocab):
    """Run the unigram model on the training and validation data.
    
    Args:
        train_text (list): A list of string tokens from the training set.
        validation_text (list): A list of string tokens from the validation set.
        vocab (Vocab): A Vocab object containing the vocabulary and token counts.
    
    Returns:
        None
    """
    unigram_demonstration_model = UnigramModel(train_text, vocab)
    print(
        "unigram validation perplexity:",
        unigram_demonstration_model.perplexity(validation_text),
    )
    check_validity(unigram_demonstration_model, validation_text, vocab)
    print(generate_text(unigram_demonstration_model, vocab))
    save_truncated_distribution(
        unigram_demonstration_model, vocab, "unigram_predictions.npy"
    )


def run_ngram(train_text, validation_text, vocab):
    """
    Run the n-gram model on the training and validation data.
    
    Args:
        train_text (list): A list of string tokens from the training set.
        validation_text (list): A list of string tokens from the validation set.
        vocab (Vocab): A Vocab object containing the vocabulary and token counts.
        
    Returns:
        None
    """
    unigram_model = NGramModel(train_text, vocab, 1)
    check_validity(unigram_model, validation_text, vocab)
    print(
        "unigram validation perplexity:",
        unigram_model.perplexity(validation_text),
    )

    bigram_model = NGramModel(train_text, vocab, n=2)
    check_validity(bigram_model, validation_text, vocab)
    print(
        "bigram validation perplexity:",
        bigram_model.perplexity(validation_text),
    )

    trigram_model = NGramModel(train_text, vocab, n=3)
    check_validity(trigram_model, validation_text, vocab)
    print(
        "trigram validation perplexity:",
        trigram_model.perplexity(validation_text),
    )

    save_truncated_distribution(bigram_model, vocab, "bigram_predictions.npy")
    print(generate_text(bigram_model, vocab))

    del bigram_model
    del trigram_model


def run_neural(train_text, validation_text, vocab):
    """Run the neural n-gram model on the training and validation data.
    
    Args:
        train_text (list): A list of string tokens from the training set.
        validation_text (list): A list of string tokens from the validation set.
        vocab (Vocab): A Vocab object containing the vocabulary and token counts.
        
    Returns:
        None
    """
    assert torch.cuda.is_available(), "no GPU found"
    neural_trigram_model = NeuralNGramModel(3, train_text, vocab)
    check_validity(neural_trigram_model, validation_text, vocab)
    neural_trigram_model.train()
    print(
        "neural trigram validation perplexity:",
        neural_trigram_model.perplexity(validation_text),
    )
    save_truncated_distribution(
        neural_trigram_model, vocab, "neural_trigram_predictions.npy", short=False
    )
    del neural_trigram_model


def main():
    parser = argparse.ArgumentParser(description="Part 1: Language Modeling")
    parser.add_argument(
        "--model",
        choices=["unigram", "ngram", "neural", "all"],
        default="unigram",
        help="Which model section to run",
    )
    parser.add_argument(
        "--download-eval",
        action="store_true",
        help="Download evaluation prefix/vocab files if missing",
    )
    args = parser.parse_args()

    if args.download_eval:
        download_eval_files()

    train_text, validation_text, _, vocab = load_data()
    print(f"Vocabulary size: {len(vocab)}")
    print(f"First 30 validation tokens: {validation_text[:30]}")

    if args.model in ("unigram", "all"):
        run_unigram(train_text, validation_text, vocab)
    if args.model in ("ngram", "all"):
        run_ngram(train_text, validation_text, vocab)
    if args.model in ("neural", "all"):
        run_neural(train_text, validation_text, vocab)


if __name__ == "__main__":
    main()
