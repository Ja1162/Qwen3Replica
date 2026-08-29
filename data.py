
import tiktoken
import numpy as np
import torch
import os
def load_tokens(filename):
  npt = np.load(filename)
  ptt = torch.tensor(npt,dtype=torch.long)
  return ptt



class DataLoaderLite:
  def __init__(self,B,T,master_process,process_rank=0,num_processes=1,split="train"):
    self.B = B
    self.T = T

    self.process_rank = process_rank
    self.num_processes = num_processes

    assert split in {"train","val"}


    data_root = "edu_fineweb10"

    shards = os.listdir(data_root)
    if ".ipynb_checkpoints" in shards:
      os.remove(f"{data_root}/.ipynb_checkpoints")


    shards = [s for s in shards if split in s]

    shards = sorted(shards)

    shards = [os.path.join(data_root,s) for s in shards]

    self.shards = shards

    assert len(shards)>0, f"no shards in the split: {split}"

    if master_process:
      print(f"found {len(shards)} shards for split {split}")


    # # with open("input.txt",'r') as f:
    # #   text = f.read()
    # # enc = tiktoken.get_encoding("gpt2")

    # tokens = enc.encode(text)
    # self.tokens = torch.tensor(tokens)


    self.reset()
    print(f"Total tokens: {len(self.tokens)}")

    print(f"1 epoch = {len(self.tokens) // (B*T)} batches")
  def resume(self,shard,position):
     self.current_position = position + self.B * self.T * self.process_rank
     self.current_shard = shard
     self.tokens = load_tokens(self.shards[self.current_shard])
  def reset(self):
    self.current_shard = 0
    self.tokens = load_tokens(self.shards[self.current_shard])

    self.current_position = self.B * self.T * self.process_rank

  def next_batch(self):
    B,T = self.B, self.T

    buf = self.tokens[self.current_position:self.current_position+B*T+1]
    # buf = buf.to(device)
    x=(buf[:-1]).view(B,T) #inputs
    y=(buf[1:]).view(B,T)
    self.current_position += B*T * self.num_processes # Advance the position counter by the number of tokens used

    if self.current_position + (B*T*self.num_processes+1)>len(self.tokens):

      self.current_shard = (self.current_shard + 1) % len(self.shards)
      self.tokens = load_tokens(self.shards[self.current_shard])

      self.current_position = self.B * self.T * self.process_rank



    return x,y