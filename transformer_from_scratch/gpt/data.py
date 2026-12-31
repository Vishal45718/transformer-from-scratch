"""Character-level tokenizer and next-token prediction dataset for GPT."""
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset

# Small built-in educational corpus for immediate out-of-the-box training.
SMALL_TEXT_CORPUS = (
    "First Citizen:\n"
    "Before we proceed any further, hear me speak.\n\n"
    "All:\n"
    "Speak, speak.\n\n"
    "First Citizen:\n"
    "You are all resolved rather to die than to famish?\n\n"
    "All:\n"
    "Resolved. resolved.\n\n"
    "First Citizen:\n"
    "First, you know Caius Marcius is chief enemy to the people.\n\n"
    "All:\n"
    "We know't, we know't.\n\n"
    "First Citizen:\n"
    "Let us kill him, and we'll have corn at our own price.\n"
    "Is't a verdict?\n\n"
    "All:\n"
    "No more talking on't; let it be done: away, away!\n\n"
    "Second Citizen:\n"
    "One word, good citizens.\n\n"
    "First Citizen:\n"
    "We are accounted poor citizens, the patricians good.\n"
    "What authority surfeits on would relieve us: if they\n"
    "would yield us but the superfluity, while it were\n"
    "wholesome, we might guess they relieved us humanely;\n"
    "but they think we are too dear: the leanness that\n"
    "afflicts us, the object of our misery, is as an\n"
    "inventory to particularize their abundance; our\n"
    "sufferance is a gain to them. Let us revenge this with\n"
    "our pikes, ere we become rakes: for the gods know I\n"
    "speak this in hunger for bread, not in thirst for revenge.\n\n"
    "Second Citizen:\n"
    "Would you proceed especially against Caius Marcius?\n\n"
    "All:\n"
    "Against him first: he's a very dog to the commonalty.\n\n"
    "Second Citizen:\n"
    "Consider you what services he has done for his country?\n\n"
    "First Citizen:\n"
    "Very well; and could be content to give him good\n"
    "report for't, but that he pays himself with being proud.\n\n"
    "Second Citizen:\n"
    "Nay, but speak not maliciously.\n\n"
    "First Citizen:\n"
    "I say unto you, what he hath done famously, he did\n"
    "it to that end: though soft-conscienced men can be\n"
    "content to say it was for his country, he did it to\n"
    "please his mother, and to be partly proud; which he\n"
    "is, even till the altitude of his virtue.\n"
)


class CharTokenizer:
    """Simple character-level tokenizer mapping characters to integer IDs."""

    def __init__(self, text: str) -> None:
        chars = sorted(set(text))
        self.stoi: Dict[str, int] = {ch: idx for idx, ch in enumerate(chars)}
        self.itos: Dict[int, str] = {idx: ch for idx, ch in enumerate(chars)}
        self.vocab_size: int = len(chars)

    def encode(self, text: str) -> List[int]:
        """Convert a string into a list of character token IDs."""
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: List[int]) -> str:
        """Convert a list of token IDs back into a string."""
        return "".join(self.itos[i] for i in ids)


def shift_inputs_targets(
    tokens: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Shift a 1D or 2D token sequence into next-token (input, target) pairs.

    For a sequence [t_0, t_1, ..., t_{N-1}]:
      inputs  = [t_0, t_1, ..., t_{N-2}]
      targets = [t_1, t_2, ..., t_{N-1}]
    So at each position i, the model sees t_0..t_i and predicts t_{i+1}.
    """
    return tokens[..., :-1], tokens[..., 1:]


class TextDataset(Dataset):
    """Sliding-window dataset producing shifted (input, target) sequences."""

    def __init__(self, token_ids: List[int], block_size: int) -> None:
        if len(token_ids) <= block_size:
            raise ValueError(
                f"Token sequence length ({len(token_ids)}) must exceed block_size ({block_size})"
            )
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.data) - self.block_size

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx : idx + self.block_size + 1]
        x, y = shift_inputs_targets(chunk)
        return x, y
