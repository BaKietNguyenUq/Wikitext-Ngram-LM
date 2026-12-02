import argparse
import os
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
        unigram_demonstration_model,
        vocab,
        os.path.join("outputs", "unigram_predictions.npy"),
    )


def run_ngram(train_text, validation_text, vocab, n=2):
    """Run the n-gram model on the training and validation data.

    Args:
        train_text (list): A list of string tokens from the training set.
        validation_text (list): A list of string tokens from the validation set.
        vocab (Vocab): A Vocab object containing the vocabulary and token counts.
        n (int): N-gram order (e.g., 1=unigram, 2=bigram, 3=trigram).

    Returns:
        None
    """
    model_name = {1: "unigram", 2: "bigram", 3: "trigram"}.get(n, f"{n}-gram")
    model = NGramModel(train_text, vocab, n=n)
    check_validity(model, validation_text, vocab)
    print(
        f"{model_name} validation perplexity:",
        model.perplexity(validation_text),
    )

    save_truncated_distribution(
        model, vocab, os.path.join("outputs", f"{model_name}_predictions.npy")
    )
    print(generate_text(model, vocab))

    del model


def run_neural(train_text, validation_text, vocab, n=3):
    """Run the neural n-gram model on the training and validation data.

    Args:
        train_text (list): A list of string tokens from the training set.
        validation_text (list): A list of string tokens from the validation set.
        vocab (Vocab): A Vocab object containing the vocabulary and token counts.
        n (int): N-gram order (must be >= 2; default 3 for trigram).

    Returns:
        None
    """
    assert torch.cuda.is_available(), "no GPU found"
    model_name = {2: "bigram", 3: "trigram"}.get(n, f"{n}-gram")
    neural_model = NeuralNGramModel(n, train_text, vocab)
    check_validity(neural_model, validation_text, vocab)
    neural_model.train(validation_text=validation_text)
    print(
        f"neural {model_name} validation perplexity:",
        neural_model.perplexity(validation_text),
    )
    save_truncated_distribution(
        neural_model,
        vocab,
        os.path.join("outputs", f"neural_{model_name}_predictions.npy"),
        short=False,
    )
    del neural_model


def main():
    """
    Main function to run the language modeling tasks based on command-line arguments.
    Parses command-line arguments to determine which model to run (unigram, n-gram, or neural n-gram) 
    and executes the corresponding function with the provided parameters.
    """
    parser = argparse.ArgumentParser(description="Part 1: Language Modeling")
    parser.add_argument(
        "--model",
        choices=["unigram", "ngram", "neural"],
        default="unigram",
        help="Which model section to run",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=None,
        help="N-gram order (e.g., 1=unigram, 2=bigram, 3=trigram). Defaults to 2 for ngram and 3 for neural.",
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

    if args.model == "unigram":
        run_unigram(train_text, validation_text, vocab)
    elif args.model == "ngram":
        n = args.n if args.n is not None else 2
        run_ngram(train_text, validation_text, vocab, n=n)
    elif args.model == "neural":
        n = args.n if args.n is not None else 3
        run_neural(train_text, validation_text, vocab, n=n)


if __name__ == "__main__":
    main()
