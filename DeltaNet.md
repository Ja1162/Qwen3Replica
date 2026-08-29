# Gated DeltaNet Hybrid (Toy Implementation)

A small learning project reproducing the attention architecture from Qwen3-Next: a hybrid transformer combining **Gated DeltaNet** (linear attention with delta rule + gated forgetting) and standard **Gated Attention** layers in a 3:1 ratio.

Built on top of a nano-GPT-style scaffolding. This is a reference implementation for understanding the mechanics, not a trained model or a benchmark.

## What This Is

An educational reproduction of the *attention pattern* from Qwen3-Next (Yang et al., 2024 for Gated DeltaNet; Qwen team's Qwen3-Next release for the hybrid architecture). Every attention component was implemented from scratch to build intuition. The training loop, tokenizer, and general transformer scaffolding are adapted from prior work on a nano-Qwen implementation.

I built this to work through the mechanics of linear attention, the delta rule, and hybrid attention architectures. It is not a full reproduction of Qwen3-Next.


Where `alpha = sigmoid(W_alpha x)` is a scalar per token controlling how much of the state to retain (memory decay).

v_pred = alpha * S^T @ k
v_error = v - v_pred
S = alpha * S + k @ v_error^T
out = q^T @ S

Components:

- **Q, K, V projections**: standard linear projections.
- **Causal depthwise Conv1D** (kernel size 4) on Q, K, V before the recurrence, providing local positional information and short-range mixing.
- **L2 normalization** on Q and K before the state read/write, keeping state entries bounded and preventing overflow in the recurrent accumulation.
- **Delta rule update**: the write is `k @ v_error^T` rather than `k @ v^T`, giving clean overwrite semantics instead of naive accumulation.
- **Gate** on the state (`alpha * S`) for exponential decay of stale information.
- **Output gate** (`sigmoid(W_g x) * out`) applied before the output projection.

### Gated Attention Layer

Standard multi-head attention with:
- Grouped-Query Attention (GQA)
- Rotary Position Embeddings (RoPE)
- QK-norm (RMSNorm on Q and K per head)
- Output gate matching the DeltaNet layer

### Block

Both attention types are wrapped in the same block structure:

x = x + Attn(RMSNorm(x))
x = x + SWIGLU(RMSNorm(x))


## What's Implemented

- Gated DeltaNet layer (single-head, sequential recurrence)
- Causal depthwise Conv1D
- L2 norm on Q, K
- State gate (`alpha`) for memory decay
- Output gate on both attention layer types

## Known Limitations (Important)

I want to be upfront about what this is and isn't:

- **Sequential recurrence.** The DeltaNet recurrence is a Python for-loop over T timesteps. This works for small sequences but does not scale. The model OOMs at T=1024 during training on a 48GB GPU because of backward-pass memory growth through the loop. The standard fix is a **chunked parallel form** (matmul-based recurrence). I have not implemented this yet; it is the natural next step.
- **Single-head DeltaNet.** Qwen3-Next uses multi-head DeltaNet. My implementation is single-head to keep the mechanics readable. Adding multi-head is straightforward shape work but not done here.
- **Dense MLP.** I use dense SwiGLU. Qwen3-Next uses a high-sparsity Mixture-of-Experts MLP, which is the main source of its efficiency claims at 80B parameters. My implementation is dense at roughly 150M parameters.
- **Not trained at scale.** Verified only via overfit test (see below). I have not run a real training loop on real data.
- **No Multi-Token Prediction, no Zero-Centered RMSNorm.** Small refinements from the Qwen3-Next release that I did not implement.

Because of these gaps, this is an implementation of the *attention pattern* from Qwen3-Next, not a reproduction of the full model.

