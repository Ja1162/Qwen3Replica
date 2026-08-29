import torch

from torch.nn import functional as F
import torch.nn as nn
import math
import glob
import os
import time
from model import GPT
from config import GPTConfig
from data import DataLoaderLite
# WHY ARE WE REMOVING BIASES FROM THIS MODEL

# RMSNorm rescales its input based on its RMS.
# It doesn't re-center for RMSNorm specifically '
# '(that's LayerNorm), but here's the key: even without re-centering,'
# ' the scale-normalization washes out much of what the bias was doing. '
# 'The bias adds a constant offset, and normalization then rescales the '
# 'whole thing based on the magnitude of the outputs. The bias's contribution gets diluted.
# With LayerNorm (which does re-center by subtracting the mean), 
# it's even more extreme — a constant bias added to every component'
# ' is exactly what LayerNorm's mean subtraction removes. The bias literally gets subtracted away.
# So in a transformer where every sublayer's output goes through 
# a norm before being added to the residual stream, biases are 
# fighting a losing battle. Their effect gets normalized away.
# 2. The residual stream provides its own "offset" mechanism.
# In x = x + attn(ln(x)), the residual x carries whatever offset 
# the model needs from previous layers. If some output neuron "wants"
# a certain baseline activation, that baseline can just live in the residual stream, 
# propagated forward from earlier layers. You don't need a bias in the current layer to establish it.

from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
import torch.distributed as dist

# Torchrun command sets the env variables RANK, LOCAL_RANK, and WORLD_SIZE
# Imagine n number of python interpreters running (1 for every GPU we have available).
# COMMAND for torchrun: torchrun --standalone --nproc_per_nodes=8 new.py
# 8 is the number AK used, we replace it with the number we have, and replace the file name with our file name

ddp = int(os.environ.get("RANK",-1)) != -1 # Is this a ddp run?

if ddp:
  # use of DDP reqs cuda as of when AK was making the video, we set the device appropriately acc to its rank.
  assert torch.cuda.is_available(), "for now we assume that we need cuda for ddp"
  init_process_group(backend="nccl")
  ddp_rank =  int(os.environ['RANK'])
  ddp_local_rank = int(os.environ['LOCAL_RANK'])
  ddp_world_size = int(os.environ['WORLD_SIZE'])

  device = f"cuda:{ddp_local_rank}"
  torch.cuda.set_device(device)
  master_process = ddp_rank == 0# This process will do logging, checkpointing, etc.


else:
  #Vanilla non-ddp run

  ddp_rank = 0
  ddp_local_rank = 0
  ddp_world_size = 1
  master_process = True
  device = "cuda" if torch.cuda.is_available() else "cpu"
  if torch.cuda.is_available():
    torch.cuda.set_device(device+":0")

EPOCHS = 1
REUSE = False
REUSE_PATH = "model_save/model.pt" if REUSE else None
num_tokens_in_training = 2_500_000_000
max_lr = 3e-4 # As per GPT 5e-6 for SFT, 3e-4*0.1 for DAFT
min_lr = max_lr*0.1

total_batch_size = 5_24_288

B = 16
T = 1024

assert total_batch_size % (B*T*ddp_world_size) == 0

grad_accum_steps = total_batch_size // (B*T * ddp_world_size)
if master_process:
  print(f"Grad Accum Steps {grad_accum_steps}")



# warmup_steps = 715 // (10000000000 // num_tokens_in_training) # Warmup was done wrt to 375M tokens. 375e6/2**19 ~ 715. Ours would be multiplied by 8

# max_steps = 19073 // (10000000000 // num_tokens_in_training)
warmup_steps=100 * EPOCHS
max_steps = EPOCHS * (int(num_tokens_in_training / (B*T*grad_accum_steps)))#19073
 # Karpathy is doing 2**19 tokens per step. To get to 10B tokens, that would be 19073 steps. We are doing 8 times less
# than that. so 8*
 # Check which one we would use for the final thing

# When we create and compile the model, torch.run would make 8 models, compile it 8 times BUT the all the 8 models would be the same model
#Since the seed would be the same. These models would train on different data and 8 different instances of the model will be created.

def save_checkpoint(path, raw_model, optimizer, step, config, current_shard, current_position):

    model_to_save = raw_model._orig_mod if hasattr(raw_model, '_orig_mod') else raw_model
    checkpoint = {
        'model': model_to_save.state_dict(),
        'optimizer': optimizer.state_dict(),
        'config': config.__dict__,
        'step': step,
        'current_shard':current_shard,
        'current_position':current_position
    }
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    torch.save(checkpoint, path)
def load_checkpoint(path, model, optimizer, train_loader, device):

    ckpt = torch.load(path, map_location=device)

 
    model_to_load = model.module if hasattr(model, 'module') else model
    model_to_load = model_to_load._orig_mod if hasattr(model_to_load, '_orig_mod') else model_to_load

    model_to_load.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])

    
    train_loader.resume(ckpt['current_shard'],ckpt['current_position'])
    return ckpt['step']

train_loader = DataLoaderLite(B=B,T=T,master_process=master_process,process_rank=ddp_rank,num_processes=ddp_world_size, split = "train")

val_loader = DataLoaderLite(B=B,T=T,master_process=master_process,process_rank=ddp_rank,num_processes=ddp_world_size, split = "val")


# Get logits:

model = GPT(GPTConfig())
model.to(device)
model = torch.compile(model)
if ddp: model = DDP(model, device_ids=[ddp_local_rank])
raw_model = model.module if ddp else model
raw_model = raw_model._orig_mod if hasattr(raw_model, '_orig_mod') else raw_model
optimizer = raw_model.configure_optimizers(weight_decay=0.1, learning_rate=max_lr, device=device)

start_step = 0
if REUSE:
    start_step = load_checkpoint(REUSE_PATH, model, optimizer, train_loader, device) + 1
# if ddp:
  # This wraps the model into the DDP class.
  # In a forward pass, it should behave identically (each of the 8 {AK has 8} model)
  # But when backward pass is over in each independent GPU. Now each independent GPU has the gradients for that backward pass
  # Once its over, this class would call 'all_reduce'. it does an average of te gradients across all ranks.
  # But its a little more complicated than that actually. As we're doing backward pass through the layers of the transformers
  # it actually dispatches communications for the gradient while the backward pass is still happening. So there is overlap of the
#   # communication of the gradients and the communication of them in ther backwards pass.
#   model = DDP(model,device_ids=[ddp_local_rank])

# raw_model = model.module if ddp else model
# import tiktoken

# enc = tiktoken.get_encoding("gpt2")

# with open("input.txt",'r') as f:
#   text = f.read()

# text=text[:1000]

# tokens = enc.encode(text)
# B,T = 4,32

# buf = torch.tensor(tokens[:B*T+1])
# buf = buf.to(device)
# x=buf[:-1].view(B,T)
# y=buf[1:].view(B,T)
# print(x)
# print(y)

#TF32
torch.set_float32_matmul_precision('high') # Helps for Ampere and Blackwell only, not Tesla Architecture


#BF16

# logits,loss = model(x,y)

# print(logits.shape)
# loss


#loss # Should be around -ln(1/vocab_size) #Initially, since untrained weights (random)
# torch.cuda.manual_seed(1337)
# torch.manual_seed(1337)



def get_lr(it):
  # 1) Linear Warmup Steps for warmup_iterations steps
  if it<warmup_steps:
    return max_lr*(it+1)/warmup_steps

  # 2) if it > lr_decay_iters, return the minimum
  if it > max_steps:
    return min_lr

  # 3) In between, use cosine decay to lower to min learning rate
  decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)

  assert 0<= decay_ratio <=1

  coeff = 0.5 * (1.0 + math.cos(math.pi*decay_ratio)) # Coeff starts at 1 and goes to 0

  return min_lr + coeff * (max_lr - min_lr)

# optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4, betas=(0.9,0.95),eps=1e-8)


for i in range(start_step,max_steps):





  t0=time.time()
  # Only in Ampere
#   with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
#     logits, loss = model(x, y)
  if i%1000==0:
    
    model.eval()
    val_loader.reset()
    with torch.no_grad():
      val_loss_accum = 0.0
      val_loss_steps = 20

      for _ in range(val_loss_steps):
        x,y = val_loader.next_batch()
        x,y = x.to(device), y.to(device)
        logits,loss = model(x,y)
        loss = loss/val_loss_steps
        val_loss_accum += loss.detach()

      if ddp:
        dist.all_reduce(val_loss_accum,op=dist.ReduceOp.AVG)
      if master_process:
        print(f"Validation Loss: {val_loss_accum.item():.4f}")


    # SECOND SAMPLE JUST TO SEE HOW THE OUTPUT IS LOOKING

    # model.eval()



    model.train()



  loss_accum = 0.0

  optimizer.zero_grad()
  for micro_step in range(grad_accum_steps):

    x,y = train_loader.next_batch()
    x,y = x.to(device), y.to(device)

    with torch.autocast(device_type="cuda" if device.startswith("cuda") else device,dtype=torch.bfloat16):
        logits, loss = model(x, y)
    # logits,loss=model(x,y)

    # Scaling the loss down, because of grad_accum. Since the cross entropy loss is a function that uses mean,
    # And we have broken our training into chunks, we have to scale the loss down for that chunk to account for it.
    # Now this gradient accumulation is possible because in loss.backwards(), the gradients just += (accumulate)
    loss = loss / grad_accum_steps
    loss_accum += loss.detach()
    if ddp:
      # This would only work if they dont change the way DDP has been written 2 yrs ago. If they rewrite it, this variable goes away
      # We do this because we dont want syncing for every step of the micro step. We want it only when for that step,
      # all the gradients have been accumalated in that model for that gpu. This happens 8 times.
      model.require_backward_grad_sync = (micro_step == grad_accum_steps-1) # Only at the last step.
    loss.backward()




  if ddp:
    # this loss_accum tensor is there in all of the ranks we are using.
    # this creates the average of those  numbers and deposits that number in all of the ranks.
    # All the ranks after this call would contain loss_accum averaged out.
    dist.all_reduce(loss_accum,op=dist.ReduceOp.AVG)

  # Calculating the global norm of the parameters (Every gradient of
  # all parameters are squared and added take the square root of that is the norm).
  # Making sure that the length of this is not more than 1.0. The reason: batch data could be bad, which could result in
  # a high loss -> high gradients -> big change to the parameters -> bad since it could be only there because we had a bad batch instance
  norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0) # Gradient norm Clipping (hacky solution as per Karpathy)


  lr = get_lr(i)

  for param_group in optimizer.param_groups:
    param_group['lr'] = lr
  optimizer.step()
  torch.cuda.synchronize() # This waits for the GPU to finish the scheduled task. We need this cuz sometimes CPU might move on when it schedules a task on GPU, even if the task is not completed.
  t1 = time.time()
  dt = (t1-t0)*1000 # Time diff in ms
  if master_process:
    print(f"Step {i}, loss: {loss_accum}, lr = {lr:.4e}; dt = {dt:.2f}ms and norm: {norm:.4f} and token/s = {train_loader.B * train_loader.T * grad_accum_steps * ddp_world_size /(t1-t0):2f}")

  if master_process and (i%1000==0 and i>0 or i==max_steps-1):
    checkpoint_path = f"model_save/model_{i}.pt"
    save_checkpoint(checkpoint_path,raw_model,optimizer,i, raw_model.config,train_loader.current_shard,train_loader.current_position)
    print(f"Saved the model at step {i}")
 
    ckpts = sorted(glob.glob("model_save/model_*.pt"),
                key=lambda p: int(p.split("_")[-1].split(".")[0]))
    for old in ckpts[:-2]:  # keep last 2
        os.remove(old)



if ddp:
  destroy_process_group()
