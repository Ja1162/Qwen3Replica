# SFT

Supervised fine-tuning on top of the pretrained base model.

## Data Format

Training examples are plain text with two blocks separated by a blank line:

```
### User
What is the capital of France?

### Assistant
The capital of France is Paris.
```

The training loop splits on `### Assistant\n`. Everything up to and including the marker is masked out of the loss (`labels = -100`), so the model only learns to predict the answer, not the question.

Single-turn only. The loop uses `rfind` to split on the last assistant marker, so multi-turn conversations would need a different masking approach.

## Preparing a Dataset

Format your data into the shape above and save it to disk:

```python
from datasets import load_dataset

def format_example(example):
    return {
        "text": f"### User\n{example['instruction']}\n\n### Assistant\n{example['output']}"
    }

ds = load_dataset("your/dataset")["train"]
ds = ds.map(format_example)
ds.save_to_disk("SFTDataset")
```

The SFT script loads this with `load_from_disk("SFTDataset")`.

## How Loss Masking Works

For each example, the loop tokenizes the prompt and answer separately, then masks the prompt positions:

```python
input_ids = torch.tensor(prompt_ids + answer_ids, dtype=torch.long)
labels = input_ids.clone()
labels[:len(prompt_ids)] = -100
```

`F.cross_entropy` ignores positions labelled `-100` by default, so gradients only flow from the answer tokens. Without this the model spends capacity learning to reproduce prompts, which is not the goal.

An end-of-text token is appended to every answer so the model learns where to stop generating.

## Hyperparameters

```
max_lr        1e-5      # roughly 30x lower than pretraining
min_lr        1e-6
warmup_steps  10% of max_steps
accum_steps   16        # effective batch size, one example per micro-step
epochs        3         # standard for small SFT datasets
```

Batch size is 1 per micro-step with gradients accumulated over 16 steps, so no padding is needed. Each example is processed at its natural length.

Steps per epoch is `num_examples / accum_steps`. Pick `max_steps` to land on about 3 epochs. Going much higher overfits fast on small datasets.

## A Note on Scale

A 124M model pretrained on 2.5B tokens will pick up the *format* of instruction following but has limited capacity for actual task performance. Expect outputs that look structurally correct while being unreliable in content. This is a capacity ceiling, not a bug in the training setup.

## Domain-Adaptive Pretraining (DAFT)

Continued pretraining on a domain-specific corpus, starting from the general
pretrained checkpoint. Uses the same `train.py` loop, with three changes:

**1. Load the pretrained weights, fresh optimizer.**

```python
ckpt = torch.load("model_save/model_4799.pt", map_location=device, weights_only=False)
config = GPTConfig(**ckpt['config'])
model = GPT(config)
model.load_state_dict(ckpt['model'])
model.to(device)

# Fresh optimizer: pretraining momentum is tuned for a different LR and corpus
optimizer = model.configure_optimizers(weight_decay=0.1, learning_rate=max_lr, device=device)
```

**2. Lower the learning rate.**

```python
max_lr = 3e-5      # ~10x lower than pretraining
min_lr = 3e-6
warmup_steps = 100
```

Too high and you wipe out what the model learned during pretraining
(catastrophic forgetting). Too low and it never adapts.

**3. Point the dataloader at interleaved data.**

```python
data_root = "daft_interleaved"
```

The corpus mixes domain text with general text (roughly 50/50). Training on
pure domain data causes the model to forget general language patterns.
Interleaving keeps both.

### What to expect

At small scale, domain adaptation teaches the model the *register* of the
domain (vocabulary, sentence structure, common phrasings) but not the
underlying facts. A 124M model doesn't have the capacity to store domain
knowledge, so generated text reads like the domain while being factually
unreliable. Validation loss on the domain corpus stays roughly flat while
general-corpus loss keeps improving.
