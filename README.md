# nano-Qwen implementation

A from-scratch implementation of the modern Qwen3-family dense transformer architecture at 124M scale, trained on FineWeb-Edu and benchmarked against a GPT-2 baseline.

## Results

| Model | Architecture | Params | Tokens | Val Loss |
|-------|-------------|--------|--------|----------|
| GPT-2 baseline | LayerNorm, GELU MLP, Learned PosEmb, MHA | 124M (tied) | 2.5B | 3.49 |
| **nano-Qwen v1** | RMSNorm, SwiGLU, RoPE, GQA, QK-Norm | 152M (untied) | 2.5B | **3.43** |

The modern architecture stack beats vanilla GPT-2 by 0.06 on validation loss under a matched token budget.

One thing worth being upfront about: nano-Qwen has roughly 23% more parameters than the baseline because the input and output embeddings are untied. So the comparison isn't strictly parameter-matched, and some of the improvement could come from the extra capacity rather than the architecture itself.

## Architecture

Every component was implemented from scratch in PyTorch, following the Qwen3-0.6B dense architecture pattern.

| Component | GPT-2 (baseline) | nano-Qwen v1 |
|-----------|------------------|--------------|
| Normalization | LayerNorm | RMSNorm |
| FFN | GELU, hidden = 4d | SwiGLU, hidden = 8d/3 (param-matched) |
| Position encoding | Learned absolute embeddings | RoPE (Rotary Position Embeddings) |
| Attention | Multi-Head (12 Q, 12 KV) | Grouped-Query (12 Q, 4 KV) |
| QK normalization | None | RMSNorm on Q and K before attention |
| Biases | Yes | None, in any linear layer |
| Embedding tying | Tied (wte = lm_head) | Untied |

### Model Config

```python
block_size   = 1024     # training sequence length
vocab_size   = 50304    # GPT-2 tokenizer, padded to a nice multiple
n_layer      = 12
n_head       = 12       # Q heads
n_kv_head    = 4        # KV heads (GQA group size = 3)
n_embd       = 768
max_seq_len  = 8192     # RoPE cache size, gives headroom at inference
```

## Implementation Notes

### RoPE (Rotary Position Embeddings)

Replaces learned positional embeddings entirely. Each Q and K vector gets split into d_head/2 pairs, and each pair is rotated by an angle that depends on the token's position. The rotation is set up so the attention dot product ends up depending only on relative position (i minus j), not on where the tokens sit absolutely.

The frequency spectrum is geometrically spaced, running from fast rotation (which picks up local structure) to slow rotation (which picks up global structure):

```
theta_k = 10000 ^ (-2k / d_head)
```

I unit-tested this for relative-position invariance. The attention score between tokens at positions (5, 8) comes out identical to positions (15, 18) for the same Q and K vectors, since both pairs are 3 apart. That test catches a whole class of bugs that would otherwise train fine and just give worse results.

### SwiGLU FFN

A three-matrix gated FFN replacing the two-matrix GELU one. The hidden dimension is set to `int(2/3 * 4 * d_model)` so the parameter count matches the GELU version. Without that adjustment you'd be adding 50% more parameters and the ablation would be meaningless. Uses SiLU (Swish) on the gate path.

### Grouped-Query Attention

12 query heads share 4 key-value heads, so group size is 3. The KV heads get expanded with `repeat_interleave` before the attention computation. Using plain `repeat` instead would scramble which Q head talks to which KV head, and it would fail silently. Shrinks the KV cache by 3x at inference with almost no quality cost.

### QK-Norm

RMSNorm applied separately to Q and K after the RoPE rotation and before the attention dot product. Keeps pre-softmax scores at a controlled scale even when Q and K norms drift during long training runs.

## Training

```
Dataset:          FineWeb-Edu (sample-10BT)
Tokens:           ~2.5B (Chinchilla-optimal for 124M)
Batch size:       524,288 tokens (B=16, T=1024, grad_accum=32)
Optimizer:        AdamW (fused), betas=(0.9, 0.95), eps=1e-8
Weight decay:     0.1, on 2D params only
Learning rate:    3e-4 peak, cosine decay to 3e-5
Warmup:           100 steps
Total steps:      4,800
Precision:        bfloat16 (autocast)
Hardware:         Single RTX 4090 (24GB)
Wall time:        ~5 hours
Compute cost:     ~$4 on RunPod
```

### Validation Loss

```
Step    0: 10.99  (random init, matches ln(50304))
Step 1000:  3.97
Step 2000:  3.64
Step 3000:  3.50
Step 4000:  3.43
```

## Project Structure

```
model.py      RMSNorm, SwiGLU, RoPE, GQA, QK-Norm, GPT class
config.py     GPTConfig dataclass
data.py       DataLoaderLite for FineWeb-Edu .npy shards
train.py      Training loop with DDP support and checkpointing
```

## What I Learned

**RoPE mechanics.** My first attempt was `sin(x + theta * pos)`, which is not a rotation at all. Working through it properly, starting from 2D rotation matrices and the proof that rotating Q and K makes the dot product depend only on relative position, got me to a correct implementation I could actually test. The thing that finally made it click: rotation is inherently a 2D operation, which is exactly why RoPE splits vectors into pairs. And 2D rotations commute, unlike 3D and higher, which is what makes the relative-position cancellation work out algebraically.

**SwiGLU parameter matching.** Swapping GELU for SwiGLU naively adds 50% more FFN parameters, since you go from 2 matrices to 3. The 2/3 hidden-dim adjustment keeps things matched, which matters if you want the ablation to mean anything.

**GQA is mostly about the reshape.** The idea is easy enough (share KV heads across groups of Q heads), but the implementation lives in getting `repeat_interleave` right instead of `repeat`.

**Silent bugs are the hard part.** Several bugs I hit would have produced a model that trains fine, drops loss, and looks completely normal, while quietly being worse than it should be. Applying RoPE to K twice instead of Q and K separately. Broadcasting the wrong way because of a missing comma in a tensor slice. Buffers that never moved to GPU because they weren't registered. None of these throw errors. Unit tests and actually running things catch them; reading the code and thinking it looks fine does not.
Knowing how to run this on an online terminal in GPUs placed in another country is also something that I learnt. Keeping a log file, uploading documents and running it on tmux (not knowing this costed me 8 hours of training) are something I picked up by trial and errors.

## References

- [Qwen2 Technical Report](https://arxiv.org/abs/2407.10671) for the core architecture
- [RoFormer (Su et al., 2021)](https://arxiv.org/abs/2104.09864) for RoPE
- [PaLM (Chowdhery et al., 2022)](https://arxiv.org/abs/2204.02311) for bias removal and SwiGLU
- [GQA (Ainslie et al., 2023)](https://arxiv.org/abs/2305.13245)
- [Karpathy's nanoGPT](https://github.com/karpathy/nanoGPT) for the GPT-2 baseline, data loading and training infrastructure. Could not have done this without his playlist, so a special thanks to him.
- [LitGPT](https://github.com/Lightning-AI/litgpt) for reference Qwen and Llama implementations

## License

MIT
