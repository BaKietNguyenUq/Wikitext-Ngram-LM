import math
import torch
from torch import nn
import torch.nn.functional as F
import tqdm

from data import ids


class NeuralNgramDataset(torch.utils.data.Dataset):
    """PyTorch Dataset that yields (n - 1) context token IDs and the target token ID.
    
    Args:
        text_token_ids (list[int]): List of token IDs representing the text.
        n (int): The order of the n-gram model (must be >= 2).
        vocab (Vocab): Vocabulary object containing the mapping of words to indices.
    """

    def __init__(self, text_token_ids, n, vocab):
        self.text_token_ids = text_token_ids
        self.n = n
        self.vocab = vocab

    def __len__(self):
        """
        Return the number of samples in the dataset.
        
        Returns:
            int: The number of samples in the dataset.
        """
        return len(self.text_token_ids)

    def __getitem__(self, i):
        """
        Return the (n - 1) context token IDs and the target token ID for the i-th sample.
        
        Args:
            i (int): Index of the sample to retrieve.
            
        Returns:
            tuple: A tuple containing:
                - x (torch.Tensor): Tensor of shape (n - 1,) containing context token IDs.
                - y (torch.Tensor): Tensor of shape (1,) containing the target token ID
        """
        if i < self.n - 1:
            # Left-pad with <eos> when fewer than (n - 1) prior tokens exist.
            prev_token_ids = [self.vocab.stoi["<eos>"]] * (
                self.n - i - 1
            ) + self.text_token_ids[:i]
        else:
            prev_token_ids = self.text_token_ids[i - self.n + 1 : i]

        assert len(prev_token_ids) == self.n - 1

        x = torch.tensor(prev_token_ids)
        y = torch.tensor(self.text_token_ids[i])
        return x, y


class NeuralNGramNetwork(nn.Module):
    """Feedforward neural n-gram language model with weight-tied embeddings."""

    def __init__(self, n, vocab_size, embed_dim=128, hidden_dim=1024, dropout=0.1):
        """Initialize network layers.

        Args:
            n (int): N-gram order (uses previous n - 1 tokens as input).
            vocab_size (int): Number of tokens in the vocabulary.
            embed_dim (int): Word embedding and projection dimension.
            hidden_dim (int): Hidden layer width.
            dropout (float): Dropout probability applied after the first two hidden layers.
        """
        super().__init__()
        self.n = n
        self.vocab_size = vocab_size

        # Four linear layers: (n - 1)*embed_dim -> 1024 -> 1024 -> 128 -> vocab_size.
        # Output layer weights are tied with the input embedding lookup in forward().
        self.fc1 = nn.Linear((n - 1) * embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.proj = nn.Linear(hidden_dim, embed_dim)
        self.out = nn.Linear(embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """Compute log-probabilities over the vocabulary for a batch of contexts.

        Args:
            x (torch.Tensor): Input token IDs of shape (batch, n - 1).

        Returns:
            torch.Tensor: Log-probabilities of shape (batch, vocab_size).
        """
        # Weight tying: reuse output layer weight matrix (vocab_size, embed_dim) for embedding.
        embeds = F.embedding(x, self.out.weight)  # (batch, n - 1, embed_dim)
        h = embeds.view(x.size(0), -1)  # (batch, (n - 1) * embed_dim)

        h = self.dropout(F.relu(self.fc1(h)))
        h = self.dropout(F.relu(self.fc2(h)))
        # No nonlinear activation after the dimension-reduction projection layer.
        h = self.proj(h)
        logits = self.out(h)
        return F.log_softmax(logits, dim=-1)


class NeuralNGramModel:
    """Wrapper around NeuralNGramNetwork for training, inference, and perplexity."""

    def __init__(self, n, train_text, vocab):
        """Initialize the neural n-gram model on GPU.

        Args:
            n (int): N-gram order (must be >= 2).
            train_text (list[str]): Training corpus tokens.
            vocab (Vocab): Vocabulary object with `stoi` and `itos`.
        """
        self.n = n
        self.train_text = train_text
        self.vocab = vocab
        self.network = NeuralNGramNetwork(n, len(vocab)).cuda()

    def train(self, epochs=10, batch_size=128, lr=1e-3, validation_text=None):
        """Train the neural n-gram network using Adam and negative log-likelihood loss.

        Args:
            epochs (int): Number of passes over the training set.
            batch_size (int): Mini-batch size for DataLoader.
            lr (float): Initial learning rate for Adam optimizer.
            validation_text (list[str], optional): Validation tokens for per-epoch
                perplexity tracking and best-checkpoint selection.
        """
        dataset = NeuralNgramDataset(ids(self.train_text, self.vocab), self.n, self.vocab)
        train_loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=True
        )
        optimizer = torch.optim.Adam(self.network.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-4
        )

        best_val_ppl = float("inf")
        best_state_dict = None

        for epoch in range(epochs):
            self.network.train()
            total_loss = 0.0
            progress = tqdm.tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
            for x, y in progress:
                x = x.cuda()
                y = y.cuda()

                optimizer.zero_grad()
                log_probs = self.network(x)
                # Network outputs log-probabilities, so use NLL loss directly.
                loss = F.nll_loss(log_probs, y)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * x.size(0)
                progress.set_postfix(loss=f"{loss.item():.4f}")

            scheduler.step()
            avg_loss = total_loss / len(dataset)
            current_lr = scheduler.get_last_lr()[0]

            if validation_text is not None:
                val_ppl = self.perplexity(validation_text)
                print(
                    f"Epoch {epoch + 1}/{epochs} - avg NLL: {avg_loss:.4f} - "
                    f"val ppl: {val_ppl:.2f} - lr: {current_lr:.6f}"
                )
                if val_ppl < best_val_ppl:
                    best_val_ppl = val_ppl
                    best_state_dict = {
                        k: v.detach().cpu().clone()
                        for k, v in self.network.state_dict().items()
                    }
            else:
                print(
                    f"Epoch {epoch + 1}/{epochs} - avg NLL: {avg_loss:.4f} - "
                    f"lr: {current_lr:.6f}"
                )

        if best_state_dict is not None:
            self.network.load_state_dict(
                {k: v.cuda() for k, v in best_state_dict.items()}
            )
            print(f"Restored best checkpoint with val ppl: {best_val_ppl:.2f}")

    def next_word_probabilities(self, text_prefix):
        """Return a probability distribution over the vocabulary for the next word.

        Args:
            text_prefix (list[str]): Tokens seen so far before the next word.

        Returns:
            list[float]: Probability for each word in `self.vocab.itos`.
        """
        self.network.eval()

        # Match NeuralNgramDataset padding for prefixes shorter than (n - 1).
        if len(text_prefix) < self.n - 1:
            context = ["<eos>"] * (self.n - 1 - len(text_prefix)) + list(text_prefix)
        else:
            context = list(text_prefix[-(self.n - 1) :])

        context_ids = ids(context, self.vocab)
        x = torch.tensor([context_ids], dtype=torch.long).cuda()

        with torch.no_grad():
            log_probs = self.network(x)
            probs = torch.exp(log_probs).squeeze(0).cpu().tolist()
        return probs

    def perplexity(self, text, batch_size=256):
        """Compute the perplexity of the model on a sequence of tokens.

        Args:
            text (list[str]): Sequence of string tokens to evaluate.
            batch_size (int): Mini-batch size for evaluation.

        Returns:
            float: Perplexity of `text` under the neural n-gram model.
        """
        self.network.eval()
        dataset = NeuralNgramDataset(ids(text, self.vocab), self.n, self.vocab)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=False
        )

        total_nll = 0.0
        with torch.no_grad():
            for x, y in loader:
                x = x.cuda()
                y = y.cuda()
                log_probs = self.network(x)
                total_nll += F.nll_loss(log_probs, y, reduction="sum").item()

        # Since e^(-mean(ln p)) == 2^(-mean(log2 p)), exp(avg_nll) gives exact perplexity.
        return math.exp(total_nll / len(dataset))
