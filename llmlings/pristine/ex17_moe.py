"""Exercise 17: a mixture-of-experts (MoE) feed-forward layer.

Read first: LLMs-from-scratch/ch04/07_moe/README.md, then compare
ch04/07_moe/gpt_with_kv_ffn.py with ch04/07_moe/gpt_with_kv_moe.py (class
MoEFeedForward) and read ch04/07_moe/memory_estimator_moe.py.

Run the tests: uv run pytest tests/test_ex17_moe.py
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Task 1: total vs active parameters
# ---------------------------------------------------------------------------
def moe_param_counts(emb_dim, hidden_dim, num_experts, num_experts_per_tok):
    """Parameter counts of one SwiGLU MoE layer (no biases).

    Args:
        emb_dim, hidden_dim: sizes of each expert (fc1, fc2: emb->hidden,
            fc3: hidden->emb).
        num_experts: experts in the layer.
        num_experts_per_tok: experts each token is routed to (top-k).

    Returns:
        (total, active): total parameters stored, and parameters used for one
        token. Both include the router (gate) weights, emb_dim * num_experts.

    Hint: one SwiGLU expert has 3 * emb_dim * hidden_dim parameters.
    """
    raise NotImplementedError("TODO: Task 1")


# ---------------------------------------------------------------------------
# Task 2: top-k routing
# ---------------------------------------------------------------------------
def route(scores, k):
    """Pick the top-k experts per token and weight them.

    Args:
        scores: router logits of shape (..., num_experts).
        k: experts per token.

    Returns:
        (topk_probs, topk_indices), each of shape (..., k). topk_probs is a
        softmax over the k selected logits only, so it sums to 1 per token.

    Hint: torch.topk, then torch.softmax on its values.
    """
    raise NotImplementedError("TODO: Task 2")


# ---------------------------------------------------------------------------
# Task 3: the MoE feed-forward layer
# ---------------------------------------------------------------------------
class MoEFeedForward(nn.Module):
    """A sparse layer of SwiGLU experts with a linear router.

    Args (in cfg): "emb_dim", "hidden_dim", "num_experts",
    "num_experts_per_tok".

    Required attribute names (the tests copy weights from the reference in
    ch04/07_moe/gpt_with_kv_moe.py):
        self.num_experts, self.num_experts_per_tok, self.emb_dim
        self.gate: nn.Linear(emb_dim, num_experts, bias=False)
        self.fc1, self.fc2: nn.ModuleList of num_experts
            nn.Linear(emb_dim, hidden_dim, bias=False)
        self.fc3: nn.ModuleList of num_experts
            nn.Linear(hidden_dim, emb_dim, bias=False)

    forward(x) takes (batch, seq_len, emb_dim) and returns the same shape.
    For each token, out = sum over its top-k experts e of
    prob_e * fc3[e](silu(fc1[e](x)) * fc2[e](x)).

    Hint: flatten to (batch * seq_len, emb_dim). Loop over the experts. For
    expert e, find the tokens that selected it (topk_indices == e), run only
    those tokens through it, and add the weighted result back with
    index_add_. Skipping unselected tokens is what makes MoE cheap, and it
    means unselected experts get no gradient.
    """

    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError("TODO: Task 3")

    def forward(self, x):
        raise NotImplementedError("TODO: Task 3")
