import math
import os
import random
import urllib.request
import numpy as np
import tqdm


EVAL_URLS = [
    "https://cal-cs288.github.io/sp21/project_files/proj_1/eval_prefixes.txt",
    "https://cal-cs288.github.io/sp21/project_files/proj_1/eval_output_vocab.txt",
    "https://cal-cs288.github.io/sp21/project_files/proj_1/eval_prefixes_short.txt",
    "https://cal-cs288.github.io/sp21/project_files/proj_1/eval_output_vocab_short.txt",
]


def download_eval_files(output_dir="eval_data"):
    """Download evaluation prefix and vocab files if they do not exist locally.
    
    Args:
        output_dir (str): The directory where the evaluation files will be saved.
        
    Returns:
        None
    """
    os.makedirs(output_dir, exist_ok=True)
    for url in EVAL_URLS:
        filename = os.path.basename(url)
        dest = os.path.join(output_dir, filename)
        if not os.path.exists(dest):
            print(f"Downloading {filename}...")
            urllib.request.urlretrieve(url, dest)


def check_validity(model, validation_text, vocab):
    """Performs several sanity checks on your model:
    1) That next_word_probabilities returns a valid distribution
    2) That perplexity matches a perplexity calculated from next_word_probabilities

    Although it is possible to calculate perplexity from next_word_probabilities,
    it is still good to have a separate more efficient method that only computes
    the probabilities of observed words.
    
    Args:
        model: An instance of a language model (UnigramModel or NGramModel).
        validation_text: A list of string tokens to validate the model against.
        vocab: The vocabulary object containing the mapping of words to indices.
        
    Returns:
        None
    """
    log_probabilities = []
    for i in range(10):
        prefix = validation_text[:i]
        probs = model.next_word_probabilities(prefix)
        assert min(probs) >= 0, "Negative value in next_word_probabilities"
        assert max(probs) <= 1 + 1e-8, "Value larger than 1 in next_word_probabilities"
        assert abs(sum(probs) - 1) < 1e-4, "next_word_probabilities do not sum to 1"

        word_id = vocab.stoi[validation_text[i]]
        selected_prob = probs[word_id]
        # Handle 0 probability by using a very small epsilon to avoid log(0)
        if selected_prob == 0:
            selected_prob = 1e-10
        log_probabilities.append(math.log(selected_prob, 2))

    perplexity = 2 ** -np.mean(log_probabilities)
    your_perplexity = model.perplexity(validation_text[:10])
    assert abs(perplexity - your_perplexity) < 0.1, (
        "your perplexity does not "
        "match the one we calculated from `next_word_probabilities`,\n"
        "at least one of `perplexity` or `next_word_probabilities` is incorrect.\n"
        f"we calcuated {perplexity} from `next_word_probabilities`,\n"
        f"but your perplexity function returned {your_perplexity} (on a small sample)."
    )


def generate_text(model, vocab, n=20, prefix=("<eos>", "<eos>")):
    """Generate text from a model given a prefix.
    
    Args:
        model: An instance of a language model (UnigramModel or NGramModel).
        vocab: The vocabulary object containing the mapping of words to indices.
        n (int): The number of words to generate.
        prefix (tuple): The initial sequence of words.
        
    Returns:
        str: The generated text.
    """
    prefix = list(prefix)
    for _ in range(n):
        probs = model.next_word_probabilities(prefix)
        word = random.choices(vocab.itos, probs)[0]
        prefix.append(word)
    return " ".join(prefix)


def save_truncated_distribution(model, vocab, filename, short=True, eval_dir="eval_data"):
    """Generate a file of truncated distributions.

    Probability distributions over the full vocabulary are large,
    so we will truncate the distribution to a smaller vocabulary.

    Please do not edit this function
    
    Args:
        model: An instance of a language model (UnigramModel or NGramModel).
        vocab: The vocabulary object containing the mapping of words to indices.
        filename (str): The name of the file to save the truncated distributions.
        short (bool): Whether to use the short evaluation files or the full ones.
        eval_dir (str): The directory where the evaluation files are located.
        
    Returns:
        None
    """
    vocab_name = "eval_output_vocab"
    prefixes_name = "eval_prefixes"

    if short:
        vocab_name += "_short"
        prefixes_name += "_short"

    vocab_path = os.path.join(eval_dir, f"{vocab_name}.txt")
    prefixes_path = os.path.join(eval_dir, f"{prefixes_name}.txt")

    with open(vocab_path, "r") as eval_vocab_file:
        eval_vocab = [w.strip() for w in eval_vocab_file]
    # Map unknown words to <unk> token ID
    unk_id = vocab.stoi["<unk>"]
    eval_vocab_ids = [vocab.stoi.get(s, unk_id) for s in eval_vocab]

    all_selected_probabilities = []
    with open(prefixes_path, "r") as eval_prefixes_file:
        lines = eval_prefixes_file.readlines()
        for line in tqdm.tqdm(lines, leave=False):
            prefix = line.strip().split(" ")
            probs = model.next_word_probabilities(prefix)
            selected_probs = np.array(
                [probs[i] for i in eval_vocab_ids], dtype=np.float32
            )
            all_selected_probabilities.append(selected_probs)

    all_selected_probabilities = np.stack(all_selected_probabilities)
    out_dir = os.path.dirname(filename)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.save(filename, all_selected_probabilities)
    print("saved", filename)
