import tiktoken
import os
import glob
from datasets import load_from_disk
import torch
import math
from model import GPT
from config import GPTConfig



#The format I was following for this SFT's formatted dataset
# Only single turn, and best if every thing is under 1024 tokens, extendable to 8196 tokens with worse performance
# ### User
# What is the capital of France?

# ### Assistant
# The capital of France is Paris.

device = "cuda"
path = "YOUR PRETRAINED MODEL WEIGHTS"
SAVING_PATH = "PATH TO SAVE YOUR CHECKPOINTS"
os.makedirs(SAVING_PATH, exist_ok=True)
ckpt = torch.load(path, map_location=device, weights_only=False)

# Rebuild the model from the saved config
config = GPTConfig(**ckpt['config'])
model = GPT(config)
model.load_state_dict(ckpt['model'])
model.to(device)
model.train()

# Fresh optimizer for SFT: different LR, different task, pretraining
# momentum is actively unhelpful here
max_lr = 1e-5
min_lr = max_lr*0.1
max_steps = 520    
warmup_steps = int(max_steps*0.1 )     
accum_steps = 16
step = 0

# Using the method in train.py, one can use the previous optimizer and step to continue SFT training from a point.
optimizer = model.configure_optimizers(
    weight_decay=0.1,
    learning_rate=max_lr,      # SFT LR, ~30x lower than pretraining
    device=device
)

print(f"This model was pretrained till step: {ckpt['step']}")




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
enc = tiktoken.get_encoding("gpt2")

EOT = enc.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]
ASSISTANT_MARK = "### Assistant\n"


# This is a formatted dataset I created using an hugging face dataset
ds = load_from_disk("SFTDataset").shuffle(seed=42) 

data_iter = iter(ds)

print(f"Resuming from step: {step}")

while step < max_steps:
    optimizer.zero_grad()
    loss_accum = 0.0

    for micro in range(accum_steps):
        try:
            value = next(data_iter)
        except StopIteration:
            data_iter = iter(ds)
            value = next(data_iter)

  
        idx = value["text"].rfind(ASSISTANT_MARK)
        assert idx != -1, f"No marker: {value['text'][:80]}"
        masked_text = value["text"][:idx + len(ASSISTANT_MARK)]
        answer_text = value["text"][idx + len(ASSISTANT_MARK):]

        prompt_ids = enc.encode(masked_text, allowed_special={"<|endoftext|>"})
        answer_ids = enc.encode(answer_text, allowed_special={"<|endoftext|>"})

        # Ensure stop token
        if answer_ids[-1] != EOT:
            answer_ids = answer_ids + [EOT]

        input_ids = torch.tensor(prompt_ids + answer_ids, dtype=torch.long)
        labels = input_ids.clone()
        labels[:len(prompt_ids)] = -100      # mask prompt from loss

        x = input_ids[:-1].unsqueeze(0).to(device)
        y = labels[1:].unsqueeze(0).to(device)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, loss = model(x, y)

        loss = loss / accum_steps
        loss_accum += loss.detach()
        loss.backward()

    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    lr = get_lr(step)
    for pg in optimizer.param_groups:
        pg['lr'] = lr
    optimizer.step()

    if step % 25 == 0:
        print(f"step {step} | loss {loss_accum:.4f} | norm {norm:.2f} | lr {lr:.2e}")

    if (step % 250 == 0 and step > 0) or step == max_steps - 1:
        # Save before delete
        torch.save({'model': model.state_dict(), 'step': step,
                    'config': ckpt['config'], 'optimizer': optimizer.state_dict()},
                   f"{SAVING_PATH}/sft_{step}.pt")
        ckpts = sorted(glob.glob(f"{SAVING_PATH}/sft_*.pt"),
                       key=lambda p: int(p.split("_")[-1].split(".")[0]))
        for old in ckpts[:-1]:
            os.remove(old)

    step += 1