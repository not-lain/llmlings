"""Exercise 09: loading OpenAI GPT-2 weights into the book's GPTModel.

Read first: LLMs-from-scratch/ch05/01_main-chapter-code/ch05.ipynb (section 5.5).

Run the tests: uv run pytest tests/test_ex09_load_weights.py

The `params` dict has the layout returned by
llms_from_scratch.ch05.download_and_load_gpt2 (all values are numpy arrays):

    params["wte"]   (vocab_size, emb_dim)       token embeddings
    params["wpe"]   (context_length, emb_dim)   position embeddings
    params["g"], params["b"]   (emb_dim,)       final LayerNorm scale and shift
    params["blocks"][i]["attn"]["c_attn"]["w"]  (emb_dim, 3*emb_dim)  fused q, k, v
    params["blocks"][i]["attn"]["c_attn"]["b"]  (3*emb_dim,)
    params["blocks"][i]["attn"]["c_proj"]["w"]  (emb_dim, emb_dim)
    params["blocks"][i]["attn"]["c_proj"]["b"]  (emb_dim,)
    params["blocks"][i]["mlp"]["c_fc"]["w"]     (emb_dim, 4*emb_dim)
    params["blocks"][i]["mlp"]["c_fc"]["b"]     (4*emb_dim,)
    params["blocks"][i]["mlp"]["c_proj"]["w"]   (4*emb_dim, emb_dim)
    params["blocks"][i]["mlp"]["c_proj"]["b"]   (emb_dim,)
    params["blocks"][i]["ln_1"]["g"/"b"], params["blocks"][i]["ln_2"]["g"/"b"]  (emb_dim,)

OpenAI stores weight matrices as (in_features, out_features), while
nn.Linear.weight is (out_features, in_features).
"""

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Task 1: a shape-checked assignment
# ---------------------------------------------------------------------------
def assign(left, right):
    """Return `right` as a new torch.nn.Parameter, after checking its shape.

    Args:
        left: the existing parameter (only its shape is used).
        right: numpy array (or tensor) with the new values.

    Returns:
        torch.nn.Parameter holding a float copy of `right`.

    Raises:
        ValueError if left.shape != right.shape.
    """
    raise NotImplementedError("TODO: Task 1")


# ---------------------------------------------------------------------------
# Task 2: split the fused attention projection
# ---------------------------------------------------------------------------
def split_qkv(c_attn):
    """Split a fused c_attn weight or bias into (q, k, v) along the last axis.

    Args:
        c_attn: numpy array of shape (emb_dim, 3*emb_dim) or (3*emb_dim,).

    Returns:
        A tuple of three numpy arrays, each with last dimension emb_dim.

    Hint: np.split(c_attn, 3, axis=-1).
    """
    raise NotImplementedError("TODO: Task 2")


# ---------------------------------------------------------------------------
# Task 3: load the full params dict
# ---------------------------------------------------------------------------
def load_weights_into_gpt(gpt, params):
    """Copy every array in `params` into `gpt` (a llms_from_scratch.ch04.GPTModel).

    The model uses the book's attribute names: tok_emb, pos_emb, trf_blocks[b]
    with att.W_query / W_key / W_value / out_proj, ff.layers[0] / ff.layers[2],
    norm1 / norm2 (scale, shift), final_norm, and out_head. The model is built
    with qkv_bias=True, as GPT-2 has q, k, v biases.

    Use assign() for every parameter, e.g.
        gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe"])

    Hint: transpose every 2D Linear weight (.T). GPT-2 ties the output head to
    the token embeddings, so out_head.weight gets params["wte"] too.
    """
    raise NotImplementedError("TODO: Task 3")
