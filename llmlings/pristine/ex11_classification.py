"""Exercise 11: finetuning a GPT model for text classification.

Read first: LLMs-from-scratch/ch06/01_main-chapter-code/ch06.ipynb (sections 6.2 to 6.6
and 6.8).

Run the tests: uv run pytest tests/test_ex11_classification.py
"""

import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Task 1: balance and split the data
# ---------------------------------------------------------------------------
def create_balanced_dataset(df):
    """Undersample the "ham" rows so there are as many as "spam" rows.

    Args:
        df: DataFrame with columns "Label" ("ham" or "spam") and "Text".

    Returns:
        DataFrame with all spam rows and an equal number of sampled ham rows,
        ham rows first, then spam rows.

    Hint: df[df["Label"] == "ham"].sample(n, random_state=123), then pd.concat.
    Use random_state=123 so the result matches the book.
    """
    raise NotImplementedError("TODO: Task 1")


def random_split(df, train_frac, validation_frac):
    """Shuffle `df` and split it into train, validation and test parts.

    Args:
        df: DataFrame.
        train_frac: fraction of rows for training.
        validation_frac: fraction of rows for validation. The rest is test.

    Returns:
        (train_df, validation_df, test_df).

    Hint: shuffle with df.sample(frac=1, random_state=123).reset_index(drop=True).
    Split points are int(len(df) * train_frac) and that plus
    int(len(df) * validation_frac).
    """
    raise NotImplementedError("TODO: Task 1")


# ---------------------------------------------------------------------------
# Task 2: a padded classification dataset
# ---------------------------------------------------------------------------
class SpamDataset(Dataset):
    """Tokenize texts, truncate them to `max_length` and pad with `pad_token_id`.

    Unlike the book, this takes a DataFrame instead of a CSV path.

    Args:
        data: DataFrame with a "Text" column (str) and a "Label" column (int).
        tokenizer: object with an .encode(text) method (e.g. tiktoken gpt2).
        max_length: if None, use the longest encoded text. Otherwise truncate
            every text to this length.
        pad_token_id: id used for padding (50256 is <|endoftext|>).

    Required attribute names:
        self.data: the DataFrame.
        self.encoded_texts: list of padded token id lists, all of length max_length.
        self.max_length: int.

    __getitem__(i) returns (LongTensor of shape (max_length,), LongTensor scalar label).

    Hint: pad by appending [pad_token_id] * (self.max_length - len(ids)).
    """

    def __init__(self, data, tokenizer, max_length=None, pad_token_id=50256):
        raise NotImplementedError("TODO: Task 2")

    def __getitem__(self, index):
        raise NotImplementedError("TODO: Task 2")

    def __len__(self):
        raise NotImplementedError("TODO: Task 2")


# ---------------------------------------------------------------------------
# Task 3: turn a GPTModel into a classifier
# ---------------------------------------------------------------------------
def convert_to_classifier(model, num_classes):
    """Prepare a GPTModel (llms_from_scratch.ch04) for classification finetuning, in place.

    Steps:
        1. Freeze every parameter of the model.
        2. Replace model.out_head with nn.Linear(emb_dim, num_classes) (with bias).
        3. Make the last transformer block (model.trf_blocks[-1]) and
           model.final_norm trainable again.

    Args:
        model: a GPTModel instance.
        num_classes: number of output classes.

    Returns:
        The same model object.

    Hint: emb_dim is model.out_head.in_features. A freshly created nn.Linear
    is trainable by default, so create it after freezing.
    """
    raise NotImplementedError("TODO: Task 3")


# ---------------------------------------------------------------------------
# Task 4: last-token loss and accuracy
# ---------------------------------------------------------------------------
def calc_loss_batch(input_batch, target_batch, model, device):
    """Cross-entropy loss using only the logits of the last token.

    Args:
        input_batch: LongTensor (batch, seq_len).
        target_batch: LongTensor (batch,) of class labels.
        model: classifier model returning (batch, seq_len, num_classes).
        device: torch device.

    Returns:
        Scalar loss tensor (keep the graph, it is used for training).

    Hint: model(input_batch)[:, -1, :]. The last token attends to all
    earlier tokens, so it carries the most information.
    """
    raise NotImplementedError("TODO: Task 4")


def calc_accuracy_loader(data_loader, model, device, num_batches=None):
    """Fraction of correctly classified examples in `data_loader`.

    Args:
        data_loader: yields (input_batch, target_batch).
        model: classifier model.
        device: torch device.
        num_batches: if given, only use the first min(num_batches, len(data_loader)) batches.

    Returns:
        Python float in [0, 1].

    Hint: put the model in eval mode, use torch.no_grad(), argmax of the
    last-token logits is the prediction.
    """
    raise NotImplementedError("TODO: Task 4")


# ---------------------------------------------------------------------------
# Task 5: classify a single text
# ---------------------------------------------------------------------------
def classify_text(text, model, tokenizer, device, max_length, pad_token_id=50256):
    """Classify one text as "spam" (label 1) or "not spam" (label 0).

    Args:
        text: input string.
        model: classifier GPTModel.
        tokenizer: tokenizer with .encode.
        device: torch device.
        max_length: pad (or truncate) to this many tokens, like during training.
        pad_token_id: padding id.

    Returns:
        "spam" or "not spam".

    Hint: truncate to min(max_length, model.pos_emb.weight.shape[0]) tokens,
    pad to max_length, add a batch dimension with unsqueeze(0).
    """
    raise NotImplementedError("TODO: Task 5")
