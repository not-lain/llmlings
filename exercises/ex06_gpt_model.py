"""Exercise 06: the GPT model architecture.

Read first: LLMs-from-scratch/ch04/01_main-chapter-code/ch04.ipynb (sections 4.1 to 4.7).

Run the tests: uv run pytest tests/test_ex06_gpt_model.py

Every config dict `cfg` has the keys used in the book:
    vocab_size, context_length, emb_dim, n_heads, n_layers, drop_rate, qkv_bias
"""

import torch
import torch.nn as nn

from llms_from_scratch.ch03 import MultiHeadAttention


# ---------------------------------------------------------------------------
# Task 1: layer normalization and GELU
# ---------------------------------------------------------------------------
class LayerNorm(nn.Module):
    """Normalize the last dimension to zero mean and unit variance.

    Required attribute names (the tests copy weights by name):
        self.eps = 1e-5
        self.scale: nn.Parameter of ones, shape (emb_dim,)
        self.shift: nn.Parameter of zeros, shape (emb_dim,)

    Hint: use the biased variance (unbiased=False), add eps inside the sqrt,
    and return scale * norm_x + shift.
    """

    def __init__(self, emb_dim):
        super().__init__()
        raise NotImplementedError("TODO: Task 1")

    def forward(self, x):
        raise NotImplementedError("TODO: Task 1")


class GELU(nn.Module):
    """The tanh approximation of GELU used by GPT-2.

    GELU(x) = 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))

    Hint: torch.tanh, torch.pow, and torch.pi are all you need.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x):
        raise NotImplementedError("TODO: Task 1")


# ---------------------------------------------------------------------------
# Task 2: feed forward network and transformer block
# ---------------------------------------------------------------------------
class FeedForward(nn.Module):
    """Linear(emb_dim, 4*emb_dim) -> GELU -> Linear(4*emb_dim, emb_dim).

    Required attribute names:
        self.layers: nn.Sequential with exactly those three modules, in order
            (so the state dict keys are layers.0.* and layers.2.*).
    """

    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError("TODO: Task 2")

    def forward(self, x):
        raise NotImplementedError("TODO: Task 2")


class TransformerBlock(nn.Module):
    """A pre-norm transformer block with two shortcut connections.

    Required attribute names:
        self.att: MultiHeadAttention(d_in=emb_dim, d_out=emb_dim,
            context_length=..., num_heads=n_heads, dropout=drop_rate,
            qkv_bias=qkv_bias) (already imported above)
        self.ff: FeedForward(cfg)
        self.norm1, self.norm2: LayerNorm(emb_dim)
        self.drop_shortcut: nn.Dropout(drop_rate)

    forward(x):
        x = x + drop_shortcut(att(norm1(x)))
        x = x + drop_shortcut(ff(norm2(x)))

    Hint: the norm comes before each sub-layer ("pre-norm"); the shortcut adds
    the input that went into the norm.
    """

    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError("TODO: Task 2")

    def forward(self, x):
        raise NotImplementedError("TODO: Task 2")


# ---------------------------------------------------------------------------
# Task 3: the GPT model
# ---------------------------------------------------------------------------
class GPTModel(nn.Module):
    """Embeddings, n_layers transformer blocks, final norm, and output head.

    Required attribute names:
        self.tok_emb: nn.Embedding(vocab_size, emb_dim)
        self.pos_emb: nn.Embedding(context_length, emb_dim)
        self.drop_emb: nn.Dropout(drop_rate)
        self.trf_blocks: nn.Sequential of n_layers TransformerBlock(cfg)
        self.final_norm: LayerNorm(emb_dim)
        self.out_head: nn.Linear(emb_dim, vocab_size, bias=False)

    forward(in_idx) takes token ids (batch, seq_len) and returns logits of
    shape (batch, seq_len, vocab_size).

    Hint: tok_emb(in_idx) + pos_emb(arange(seq_len)), then dropout, blocks,
    final_norm, out_head.
    """

    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError("TODO: Task 3")

    def forward(self, in_idx):
        raise NotImplementedError("TODO: Task 3")


# ---------------------------------------------------------------------------
# Task 4: count the parameters from the config alone
# ---------------------------------------------------------------------------
def count_parameters(cfg, weight_tying=False):
    """Return the number of trainable parameters of GPTModel(cfg), without building it.

    Args:
        cfg: config dict.
        weight_tying: if True, the output head reuses tok_emb.weight (as in
            the original GPT-2), so do not count out_head separately.

    Returns:
        int. For GPT_CONFIG_124M (vocab 50257, context 1024, emb 768, 12 heads,
        12 layers, qkv_bias False) this is 163,009,536, or 124,412,160 with
        weight tying.

    Hint: add up embeddings, per-block attention (q, k, v, out_proj with its
    bias), feed forward (two Linear layers with biases), two LayerNorms per
    block (scale and shift), the final norm, and the output head.
    """
    raise NotImplementedError("TODO: Task 4")


# ---------------------------------------------------------------------------
# Task 5: greedy text generation
# ---------------------------------------------------------------------------
def generate_text_simple(model, idx, max_new_tokens, context_size):
    """Append `max_new_tokens` greedily chosen tokens to `idx`.

    Args:
        model: a GPTModel (or any module mapping (b, t) ids to (b, t, vocab) logits).
        idx: LongTensor (batch, num_tokens), the prompt.
        max_new_tokens: how many tokens to generate.
        context_size: the most tokens the model may see at once.

    Returns:
        LongTensor (batch, num_tokens + max_new_tokens).

    Hint: in each step crop to idx[:, -context_size:], run the model under
    torch.no_grad(), take the logits of the last position, argmax with
    keepdim=True, and torch.cat onto idx.
    """
    raise NotImplementedError("TODO: Task 5")
