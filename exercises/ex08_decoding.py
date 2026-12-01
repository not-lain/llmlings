"""Exercise 08: decoding strategies (temperature, top-k, early stopping).

Read first: LLMs-from-scratch/ch05/01_main-chapter-code/ch05.ipynb (section 5.3).

Run the tests: uv run pytest tests/test_ex08_decoding.py
"""

import torch


# ---------------------------------------------------------------------------
# Task 1: temperature scaling
# ---------------------------------------------------------------------------
def softmax_with_temperature(logits, temperature):
    """Return softmax(logits / temperature) over the last dimension.

    Args:
        logits: FloatTensor of shape (..., vocab_size).
        temperature: float > 0. Values below 1 sharpen the distribution,
            values above 1 flatten it.

    Returns:
        FloatTensor of the same shape whose last dimension sums to 1.
    """
    raise NotImplementedError("TODO: Task 1")


# ---------------------------------------------------------------------------
# Task 2: top-k filtering
# ---------------------------------------------------------------------------
def top_k_filter(logits, top_k):
    """Keep the `top_k` largest logits per row and set the rest to -inf.

    Args:
        logits: FloatTensor of shape (batch, vocab_size).
        top_k: int, 1 <= top_k <= vocab_size.

    Returns:
        A new tensor of the same shape. Do not modify `logits` in place.

    Hint: torch.topk gives the k largest values; the last one (top_logits[:, -1])
    is the threshold. torch.where(logits < threshold[:, None], -inf, logits).
    Logits tied with the threshold are kept.
    """
    raise NotImplementedError("TODO: Task 2")


# ---------------------------------------------------------------------------
# Task 3: generation with temperature, top-k, and an end-of-sequence id
# ---------------------------------------------------------------------------
def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):
    """Generate up to `max_new_tokens` tokens, like the book's generate().

    Each step:
        1. crop to idx[:, -context_size:] and get the last position's logits
           under torch.no_grad()
        2. if top_k is not None: apply top_k_filter
        3. if temperature > 0: softmax_with_temperature, then
           torch.multinomial(probs, num_samples=1)
           else: greedy argmax (keepdim=True)
        4. if the new token equals eos_id: stop without appending it
        5. append the token to idx

    Args:
        model: maps (batch, t) ids to (batch, t, vocab) logits.
        idx: LongTensor (batch, num_tokens). eos_id only needs to work for batch 1.
        max_new_tokens, context_size: as in generate_text_simple.
        temperature: 0.0 means greedy decoding.
        top_k: None or int.
        eos_id: None or int.

    Returns:
        LongTensor (batch, num_tokens + number of generated tokens).

    Hint: keep the order above (top-k before temperature) so that seeded
    sampling matches the reference exactly.
    """
    raise NotImplementedError("TODO: Task 3")
