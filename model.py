import torch

from torch.nn import functional as F
import torch.nn as nn
import inspect
class SWIGLU(nn.Module):
  def __init__(self,n_embd, dropout=0.0):
    super().__init__()
    inner = int(2/3 * 4 * n_embd)
    self.w_gate=nn.Linear(n_embd,inner,bias=False)
    self.w_up=nn.Linear(n_embd,inner,bias=False)
    self.w_down=nn.Linear(inner,n_embd,bias=False)
    self.dropout = nn.Dropout(dropout)
    self.act = nn.SiLU()
  def forward(self, x):
    gate = self.act(self.w_gate(x))  # SiLU on the gate
    up = self.w_up(x)                # linear
    return self.dropout(self.w_down(gate * up))
# SiLU is smooth, non-monotonic (small negative dip),
# and doesn't saturate as hard as sigmoid at large inputs. 
# Empirically that helps gradients. But GeGLU (GeLU-gated) 
# works nearly as well as SwiGLU — the gating seems to matter
# more than the specific activation.

# The RMSNorm paper (Zhang & Sennrich, 2019)
# claimed the re-centering step in LayerNorm
# was doing very little work, and that most 
# of LayerNorm's benefit came from the re-scaling.
# If true, you can drop the mean subtraction
# — saving compute — with essentially no loss in quality.
# Empirically that claim held up. RMSNorm matches 
# LayerNorm's downstream performance and is faster.
# Llama, Mistral, Qwen, DeepSeek all use it now.
class RMSNorm(nn.Module):
  def __init__(self,n_embd,eps=1e-6):
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(n_embd))

  def forward(self,x):
    rms = (x.pow(2).mean(dim=-1,keepdim=True)+self.eps).sqrt()
    return (x/(rms)) * self.weight

# class RoPE(nn.Module):
#   def __init__(self,n_embd):
#     super().__init__()
#     self.theta
#   def forward(self,x):
#     return x

# def build_rope_cache(seq_len, d_head, base=10000, device="cpu"):

#     k = torch.arange(0, d_head, 2, device=device).float()

#     theta = base ** (-k / d_head)                        # [d_head // 2]

#     positions = torch.arange(seq_len, device=device).float()

#     angles = positions[:, None] * theta[None, :]         # [seq_len, d_head // 2]

#     return torch.cos(angles), torch.sin(angles)

# def apply_rope(q, cos_table, sin_table):

#     # q: [batch, n_heads, seq_len, d_head]

#     q_a = q[..., 0::2]

#     q_b = q[..., 1::2]

#     q_a_rot = q_a * cos_table - q_b * sin_table

#     q_b_rot = q_a * sin_table + q_b * cos_table

#     q_rot = torch.stack([q_a_rot, q_b_rot], dim=-1)

#     return q_rot.flatten(-2)
def build_rope_cache(T,d_head,base = 10000,device="cpu"):
    k = torch.arange(0,d_head,2,device=device).float()
    theta = base ** (-k / d_head) # [d_head//2]
    positions = torch.arange(T,device=device).float()
    angles=positions[:,None] * theta[None,:]   # [T,d_head//2]
    #  the comma. [:, None] is "keep all elements along axis 0, add a new axis"
    #  " at position 1." [None, :] is "add a new axis at position 0,"
    #  " keep all elements along the original axis."
    return torch.cos(angles), torch.sin(angles)

def apply_rope(q, cos_table, sin_table):
    _,_,T,_ = q.shape
    cos_table = cos_table[:T]
    sin_table = sin_table[:T]
   # q: [batch, n_heads, seq_len, d_head]

    q_a = q[...,0::2]
    q_b = q[...,1::2]

    q_a_rot = q_a * cos_table - q_b * sin_table
    q_b_rot = q_a * sin_table + q_b * cos_table

# torch.stack([q_a_rot, q_b_rot], dim=-1) creates a new axis at the end, 
# so the shape becomes [B, H, T, d_head//2, 2]. Now look at what's inside for that single token:
    q_rot = torch.stack([q_a_rot,q_b_rot],dim=-1)
# stacked[b, h, m, :, :] = [[a0_rot, b0_rot],
#                           [a1_rot, b1_rot]]
# flatten(-2) does exactly that. It merges the last two axes into one. Shape goes from [B, H, T, d_head//2, 2] 
# to [B, H, T, d_head//2 * 2] = [B, H, T, d_head]. The contents get read out in memory order:
# flattened[b, h, m, :] = [a0_rot, b0_rot, a1_rot, b1_rot]
    return q_rot.flatten(-2)



#   stack puts even and odd back into pairs along a new last dimension.
#  flatten merges them into the interleaved order. q_rot[..., 0]
#  is now q_a_rot[..., 0], q_rot[..., 1] is q_b_rot[..., 0], q_rot[..., 2]
#  is q_a_rot[..., 1], and so on.






# def apply_rope(x,m,d_head):
#     #  (B,nh, T, hs)
#     B, nh, T, d_head = x.shape
#     # x is a 1D vector of length d_head (say 64)
#     # m is a scalar integer (the token's position)
#     # returns a rotated 1D vector of the same length
#     # ook back at the rotation formula (x_new = x cos - y sin, 
#     # y_new = x sin + y cos) and at the frequency formula 
#     # (θ_k = base^(-2k/d_head), with base = 10000).

#     hmm = torch.arange(0,T)
#     for k in range(d_head//2):
#       a = x[2*k]
#       b = x[2*k+1]
#       ok = 10000**((-1)*2*k/d_head)
#       angle = ok*m

#        # apply the 2D rotation formula
       

#       a_new = a * torch.cos(angle) - b*torch.sin(angle)
#       b_new = a * torch.sin(angle) + b*torch.cos(angle)

#       x[2*k] = a_new
#       x[2*k+1]=b_new

#     return x


class CausalSelfAttention(nn.Module):
  def __init__(self,config):
    super().__init__()
    assert config.n_embd % config.n_head == 0
    assert config.n_head % config.n_kv_head == 0 

    cos, sin= build_rope_cache(config.max_seq_len, config.n_embd//config.n_head)

    self.register_buffer("cos_table",cos,persistent=False)
    self.register_buffer("sin_table",sin,persistent=False)
    # Key, Query and value projections for all heads, but in a batch, thats why 3*
    # self.c_attn = nn.Linear(config.n_embd, 3*config.n_embd, bias = False)

    # Output projection
    self.c_proj = nn.Linear(config.n_embd,config.n_embd, bias = False)
    self.c_proj.NANOGPT_SCALE_INIT = 1

    self.q_dim = config.n_head * (config.n_embd // config.n_head)       # = n_embd
    self.kv_dim = config.n_kv_head * (config.n_embd // config.n_head)
    
    self.knorm = RMSNorm(config.n_embd//config.n_head)
    self.qnorm = RMSNorm(config.n_embd//config.n_head)


    self.q_proj = nn.Linear(config.n_embd, self.q_dim, bias=False)
    self.k_proj = nn.Linear(config.n_embd, self.kv_dim, bias=False)
    self.v_proj = nn.Linear(config.n_embd, self.kv_dim, bias=False)


    self.n_head = config.n_head
    self.n_embd = config.n_embd
    self.n_kv_head = config.n_kv_head
    # Not really a bias, but more of a mask
    self.register_buffer("bias",torch.tril(torch.ones(config.block_size,config.block_size))
                      .view(1,1,config.block_size,config.block_size))


  def forward(self,x):
    B,T,C=x.shape # Batch size, sequence length, embedding dimensionality (n_embd)
    # Calculate query, key, values for all heads in a batch and move head forward to be the batch
    #nh is the number of heads, hs is the head size and C is the number of channels which is nh * hs
    # eg in GPT2(124M), n_heads = 12, hs = 64, so nh*ns = 768 channels in the transformer


    # qkv = self.c_attn(x)

    # q,k,v = qkv.split(self.n_embd,dim=2)


    q = self.q_proj(x)
    k = self.k_proj(x)
    v = self.v_proj(x)

    # By making the number of heads into a batch dimension, we can compute the attention of multiple blocks together without using 2 classes
    #slicing the existing 768-dim projection into 12 chunks of 64. Each chunk is treated as a separate head.
    d_head = self.n_embd // self.n_head
    k = k.view(B,T,self.n_kv_head, d_head).transpose(1,2) # (B,nh, T, hs) Where C//n_head is just head dimension
    q = q.view(B,T,self.n_head, d_head).transpose(1,2) # (B,nh, T, hs)
    v = v.view(B,T,self.n_kv_head, d_head ).transpose(1,2) # (B,nh, T, hs)



    # Recall why we scale attention scores by 1/√d_head: 
    # dot products grow with dimension, softmax saturates, 
    # gradients die. That scaling assumes Q and K have variance ~1. 
    # But during training, especially long training, Q and K norms 
    # drift — some heads' Q vectors get very large, some get very small.
    # When they grow, the pre-softmax scores blow up even with the 1/√d_head
    #  scaling, and softmax saturates anyway. Attention becomes brittle.
    # QK-Norm fixes this by explicitly renormalizing Q and K to unit 
    # RMS before the dot product. No matter what the projections do, 
    # Q and K are always at controlled scale. The 1/√d_head scaling
    # then does exactly what it was designed for.

    k = self.knorm(apply_rope(k,self.cos_table,self.sin_table))
    q = self.qnorm(apply_rope(q,self.cos_table,self.sin_table))

    
#  it's 64 freshly computed features, each built from the entire 768-dim input, that 
# the training process decided to group together as one head's query space.
# What the 64 dims actually do, concretely. Within one head, those 64 dims are the space 
# in which that head computes attention. Head 0 has its own 64-dim query, 64-dim key, 64-dim value per token.

    # # Attention (Materialises the large (T,T) matrix for all the queries and the keys)

    # scores before softmax. If q and k each have components with variance ~1, then their dot product 
    # over dₖ dimensions has variance ~dₖ (you're summing dₖ products, variances add). So the raw scores grow with head size. 
    # Big scores push softmax into saturation — one weight near 1, the rest near 0, gradient flatlines. Dividing by √dₖ rescales 
    # the dot product back to variance ~1, keeping softmax in its sensitive, trainable range. So: we want the pre-softmax scores
    #  to have variance ~1, so softmax doesn't saturate.

    # att = (q @ k.transpose(-2,-1)) * (1.0/math.sqrt(k.size(-1)))
    # att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))

    # att = F.softmax(att,dim=-1)

    # y = att @ v # (B, nh, T, T) * (B, nh, T, hs) = (B, nh, T, hs)
    # Also, when the attention scores are calculated, then the table for GPT2 124M 
    # is of shape B, nh, T, T . Then, mask is applied to the T,T part, 
    # which is then used to calculate the final output using attn @ v where v was of 4,12,1024,64, 
    # so the final output for attn is still 4,12,1024,64

    # repeat_interleave(3, dim=1) on [B, 4, T, d] gives [B, 12, T, d]
    # where head 0 is repeated 3 times, then head 1 is repeated 3 times,
    # and so on. Q head 0 pairs with expanded K head 0 (which came from original K head 0), 
    # Q head 1 pairs with expanded K head 1 (also from original K head 0), etc. 
    # Exactly the sharing pattern.

    #     repeat would give [h0, h1, h2, h0, h1, h2, h0, h1, h2, h0, h1, h2] — wrong pattern.
    #     Q head 0 would end up paired with KV head 0 (fine), but Q head 3 would pair 
    #     with KV head 0 again, then Q head 4 with head 1, etc. The pairing would be broken.
    # repeat_interleave gives [h0, h0, h0, h0, h1, h1, h1, h1, h2, h2, h2, h2] — 
    # each KV head is repeated group_size times consecutively, so Q heads 0-3 all 
    # pair with KV head 0, exactly matching the sharing pattern. This is the entire 
    # reason GQA implementations use repeat_interleave and not repeat. If you'd used 
    # repeat, attention would silently produce garbage.

    n_rep = self.n_head // self.n_kv_head  
    k = k.repeat_interleave(n_rep, dim=1)  # [B, n_head, T, hs or dim head]
    v = v.repeat_interleave(n_rep, dim=1)  # [B, n_head, T, hs or dim head]
    #FLASH ATTENTION - MEMORY - AWARE ATTENTION ALGORITHM THAT REDUCES THE TIME FOR THIS ALL THE 4 commented lines (since torch.compile doesnt affect these 4)


    # USE EITHER THE INTERLEAVE ONE OR THIS ONE (enable_gqa=True)
    # y = torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True)
    y = torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True)

    # This performs the concatenation operation like the torch.cat in MultiHeadAttention class.
    y=y.transpose(1,2).contiguous().view(B,T,C) # Re-assemble all head outputs side by side

    # OUtput projection
    y=self.c_proj(y)
    return y




class MLP(nn.Module):

  def __init__(self,config):
    super().__init__()
    self.c_fc = nn.Linear(config.n_embd, 4*config.n_embd, bias = False)
    self.gelu = nn.GELU(approximate='tanh') # Gelu non-linearity (this MLP's activation func) (like a RELU, except there is no flat tail at 0)
    # Since any value that is negative is cut to 0 in RELU, whereas its not completely cut off in GELU, it is used. (Always going to be a gradient, no 0 like in RELU)
    self.c_proj = nn.Linear(4*config.n_embd,config.n_embd, bias = False)
    self.c_proj.NANOGPT_SCALE_INIT = 1
  def forward(self,x):
    x=self.c_fc(x)
    x=self.gelu(x)
    x=self.c_proj(x)
    return x

# class SwiGLUMLP(nn.Module):
#     def __init__(self, config):
#         super().__init__()
#         hidden = int(config.n_embd * 8/3)  # ~2.67x, matches param count of 4x GELU
#         # round to multiple of 64 for tensor core alignment
#         hidden = 64 * ((hidden + 63) // 64)
#         self.w_gate = nn.Linear(config.n_embd, hidden, bias=False)
#         self.w_up   = nn.Linear(config.n_embd, hidden, bias=False)
#         self.w_down = nn.Linear(hidden, config.n_embd, bias=False)
#         self.w_down.NANOGPT_SCALE_INIT = 1
#     def forward(self, x):
#         return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

class Block(nn.Module):

  def __init__(self,config):
    super().__init__()
    self.ln_1 = RMSNorm(config.n_embd)
    self.attn = CausalSelfAttention(config)
    self.ln_2 = RMSNorm(config.n_embd)
    self.mlp = SWIGLU(config.n_embd)


  def forward(self,x):
    x=x+self.attn(self.ln_1(x)) # Attnetion is a weighted sum function whereas every single token goes through MLP individually
    x=x+self.mlp(self.ln_2(x))
    return x    
class GPT(nn.Module):
  def __init__(self,config):
    super().__init__()
    self.config = config
    # self.cos, self.sin = build_rope_cache(config.max_seq_len,config.n_embd // config.n_head,device=device)
    self.transformer=nn.ModuleDict(dict( # This is a module which allows us to index into submodules like a dictionary
        wte=nn.Embedding(config.vocab_size,config.n_embd),
        # relative position methods, especially RoPE (rotary position embeddings, the swap 
        # RoPE is, like sinusoidal, a fixed function (no learned position parameters) — but it encodes relative position 
        #  (how far apart two tokens are) rather than absolute slots, by rotating Q and K vectors by an angle proportional to position.
        # wpe=nn.Embedding(config.block_size,config.n_embd),
        h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
        ln_f=RMSNorm(config.n_embd),

    ))


    self.lm_head = nn.Linear(config.n_embd,config.vocab_size,bias=False) # Final lm head which projects from 768 to vocab size (no bias for this projection)


    # Weight Sharing Scheme (Since similar tokens would have similar vectors and similar probabilities at the start and at the end of the architecture)
    # self.transformer.wte.weight = self.lm_head.weight

    # Initialising parameters (mean and std) just like they did in the GP2 paper and code. The only thing that is left is LayerNorm. By default, Scale in LayerNorm is 1 and offset is 0 in pytorch, which is what we need, so we keep it untouched
    self.apply(self._init_weights) # Calling the apply function of nn.Module
    # Iterates all the submodules of the module and pplies this functio (init wala) on them

  def _init_weights(self,module):
    if isinstance(module,nn.Linear):
      # 1/sqrt(d) where d is the input dimension. This is Xavier/Kaiming initialization theory. 0.02 ~ of this value
      std=0.02
      if hasattr(module,"NANOGPT_SCALE_INIT"):
        # The math — why sqrt(2 × n_layer)
        # The residual stream is a sum:
        # x_final = x_0 + attn_contribution_1 + mlp_contribution_1 + attn_contribution_2 + mlp_contribution_2 + ...
        # For n_layer transformer blocks, that's 2 × n_layer separate contributions getting added together (attn + mlp per block).
        #  At initialization, you can model each contribution as approximately independent with some variance σ².
        # When you sum N independent random variables each with variance σ², the variance of the sum grows as N·σ².
        #  The standard deviation grows as sqrt(N) · σ.
        # So if each of the 2·n_layer contributions has the "normal" 0.02 init scale, the residual stream's std grows by a 
        # factor of sqrt(2·n_layer) by the time it reaches the output. The activations would be ~sqrt(24) ≈ 4.9× larger at the 
        # final layer than at the input. That blows up the signal magnitude as the network gets deeper.
        # The fix: scale down each contribution's std by 1/sqrt(2·n_layer) so that when you sum 2·n_layer of them, 
        # the variance of the sum stays roughly the same as a single contribution. The residual stream stays at a 
        # controlled scale regardless of depth.
        # That's what std *= (2 * self.config.n_layer) ** -0.5 is doing.
        # Why 2? because every single layers in the transformers have 2 blocks that add to the residual pathway (Attention and MLP in the block)
        std *= (2*self.config.n_layer) ** -0.5
        # Every Transformer layer contributes two residual additions (Attention + MLP). Since there are 2*n_layer paths adding into the residual stream,
        #  reduce initialization variance by 1/sqrt(2*n_layer) so the signal does not explode."
      torch.nn.init.normal_(module.weight,mean=0.0,std=std)
      if module.bias is not None:
        torch.nn.init.zeros_(module.bias)
    elif isinstance(module,nn.Embedding):
      torch.nn.init.normal_(module.weight,mean=0.0,std=0.02)

  def forward(self, idx, targets=None): # idx are token indices.
        # idx is of shape (B, T)
        B, T = idx.size()
        assert T <= self.config.block_size, f"Cannot forward sequence of length {T}, block size is only {self.config.block_size}" # T>=block size
        # B sequences, T amt of tokens


        # forward the token and posisition embeddings

        # At the very start of training, every number in that table is random. Row 0 is random garbage, row 1 is different random garbage.
        #  The model has no idea what "position 0" should mean. The position embeddings are meaningless noise.

        # pos = torch.arange(0, T, dtype=torch.long, device=idx.device) # shape (T): JITNE words hain, utne words ki positions ke liye we have a tensor
        # pos_emb = self.transformer.wpe(pos) # position embeddings of shape (T, n_embd)
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (B, T, n_embd)

        # We couldve either added or concatenated. We decided to add: less dim of vectors, hence less compute and parameters.
        # The high dimensionality of this is the reason that adding it doesnt scramble it, and model still "learns"

        #  there's enormous room — the token information and position information can occupy different directions in that space, 
        #  so adding them barely interferes
        x=tok_emb
        # x = tok_emb + pos_emb # Broadcasting is hidden here # Converted into B,T,n_embd
        # forward the blocks of the transformer
        for block in self.transformer.h:
            x = block(x)
        # forward the final layernorm and the classifier
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x) # (B, T, vocab_size)
#  So lm_head's job is a change of representation: it takes "next token, expressed as a 768-dim direction"
#  and re-expresses it as "next token, expressed as 50257 word scores." Same information, two formats. 
#  The stack does all the thinking and packs the answer into h's
#  direction; lm_head just decodes that direction into the vocabulary so you can read it and sample from it.
# logit[i] = (embedding of token i) · h
# = "how aligned is h with token i's embedding vector?"

# Where h is the token thats supposed to be guessed.


        loss = None
        if targets is not None:
            # Flattening the 3D tensor into 2D cuz cross entropy only takes 2D
# logits.view(-1, logits.size(-1)) flattens (1, 3, 10) (3, 10). The -1 collapses 
# B×T = 1×3 = 3 into one axis. Now we have 3 independent classification problems, each over 10 classes.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1),ignore_index=-100)
        return logits,loss





#   @classmethod
#   def from_pretrained(cls, model_type):
#         """Loads pretrained GPT-2 model weights from huggingface"""
#         assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}

#         print("loading weights from pretrained gpt: %s" % model_type)

#         # n_layer, n_head and n_embd are determined from model_type
#         config_args = {
#             'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
#             'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
#             'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
#             'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
#         }[model_type]
#         config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
#         config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
#         # create a from-scratch initialized minGPT model
#         config = GPTConfig(**config_args)
#         model = GPT(config)
#         sd = model.state_dict()
#         sd_keys = sd.keys()
#         sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

#         # init a huggingface/transformers model
#         model_hf = GPT2LMHeadModel.from_pretrained(model_type)
#         sd_hf = model_hf.state_dict()


#         # copy while ensuring all of the parameters are aligned and match in names and shapes
#         sd_keys_hf = sd_hf.keys()
#         sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
#         sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)


#         # # Find the extra key
#         # print(set(sd_keys) - set(sd_keys_hf))
#         transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
#         # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
#         # this means that we have to transpose these weights when we import them
#         assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
#         for k in sd_keys_hf:
#             if any(k.endswith(w) for w in transposed):
#                 # special treatment for the Conv1D weights we need to transpose
#                 assert sd_hf[k].shape[::-1] == sd[k].shape
#                 with torch.no_grad():
#                     sd[k].copy_(sd_hf[k].t())
#             else:
#                 # vanilla copy over the other parameters
#                 assert sd_hf[k].shape == sd[k].shape
#                 with torch.no_grad():
#                     sd[k].copy_(sd_hf[k])

#         return model
  def configure_optimizers(self,weight_decay,learning_rate, device):
    # Start with all of the candidate parameters that rquire grad
    param_dict = {pn:p for pn, p in self.named_parameters()}
    param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}

    # Create optim groups. Any parameters that is 2D will be weight Decayed, else not.
    # i.ie, all weight tensors in matmuls + embedding will decay, all biases and layernorms don't
    # doesn't scale the input, it shifts it. Decaying it toward zero doesn't reduce model complexity 
    # in the way decaying a weight matrix does; it just biases the offset toward 0 for no principled reason. 
    # Layernorm however has a different reason, which is that Layernorm tries to scale / normalise
    # The values as per az+b. Now A starts with 1, and if we try to decay that towards 0, we fight against
    # the mechanism we created.
    # : the optimizer's decay term would drag γ toward 0, shrinking the very activations LayerNorm just carefully 
    # normalized, while the gradient signal tries to pull it back toward its useful value.
    #  You'd be applying a constant downward pressure on a parameter whose correct value is ~1,
    #  not ~0. That's not regularization, it's sabotage of the normalization layer. So we exclude it.



    #Forcing weights to be not soo large if they do get large (distribute the work to more channels)

    decay_params = [p for n,p in param_dict.items() if p.dim()>=2]

    nodecay_params = [p for n,p in param_dict.items() if p.dim()<2]

    optim_groups = [
        {"params":decay_params,'weight_decay':weight_decay},
        {"params":nodecay_params,'weight_decay':0.0}
    ]

    num_decay_params = sum(p.numel() for p in decay_params)
    num_nodecay_params = sum(p.numel() for p in nodecay_params)

    print(f"num decayed parameter tensors:{len(decay_params)}, with {num_decay_params:,} params")
    print(f"num NON decayed parameter tensors:{len(nodecay_params)}, with {num_nodecay_params:,} params")

    # If this fused KWARG is available in this version of pytorch, then use it
    # Relatively new, but its a lot faster (especially on cuda).
    # Instead of iterating in a for loop over all the parameter tensors and updating them (launches a lot of kernels)
    #Whereas in fused all those kernels are fused into one kernels (reduce overhead) (KERNEL FUSION IN ADAMW)

    fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
    use_fused = fused_available and 'cuda' in device

    print(f"using fused AdamW: {use_fused}")
    # It keeps a moving average of past gradients
    # This remembers the direction the model has been moving.

    # Benefit:

    # Reduces noisy updates
    # Moves faster in consistent directions

    # So:

    # Adam handles learning
    # Weight decay handles regularization

    # They don't interfere.

    # Most Transformer models use AdamW:

    # GPT-4-style language models
    # BERT
    # LLaMA
    # Vision Transformers

    # because it gives:

    # stable training at huge scale
    # good generalization
    # predictable hyperparameters
    # SGD with momentum can sometimes beat AdamW in final accuracy, especially in:

    # image classification
    # smaller models
    # cases where training time is less important




    optimizer = torch.optim.AdamW(optim_groups,lr=learning_rate,betas=(0.9,0.95),eps=1e-8, fused=use_fused)
    # Fused AdamW is an optimized version of the AdamW optimizer designed for efficient training on NVIDIA GPUs. It fuses parameter updates 
    # into the backward pass, reducing memory traffic and eliminating sequential bottlenecks, which enhances GPU performance.
    return optimizer

