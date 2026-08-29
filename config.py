from dataclasses import dataclass
@dataclass
class GPTConfig:
  block_size: int = 1024 # Max sequence length
  #vocab_size: int = 50257 # Number of tokens: 50,000 BPE merges + 256 byte tokens + 1 <|endoftext|> token
  vocab_size: int = 50304 # Making it a nice power of 2 (adding tokens that signify nothing, but fit well as per the GPU architecture, hence reducing the overall time of training)
  n_layer: int = 12
  n_head: int = 12
  n_embd: int = 768
  max_seq_len: int = 8192
  n_kv_head: int = 4  