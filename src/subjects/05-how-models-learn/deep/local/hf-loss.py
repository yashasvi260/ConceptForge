# GPT-2's training loss on a sentence three ways: Hugging Face's own (labels=input_ids), by hand with the
# shift made explicit, and for an untrained GPT-2 of the same shape, next to the uniform guess ln V.
import math
import torch
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()
text = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."
ids = tok(text, return_tensors="pt")["input_ids"]

with torch.no_grad():
    out = model(ids, labels=ids)                  # Hugging Face shifts the labels inside the model
    logits = out.logits[0, :-1]                   # predictions at positions 1 … T-1
    targets = ids[0, 1:]                          # the next token at each of those positions
    by_hand = F.cross_entropy(logits, targets)

print(f"tokens: {ids.shape[1]}, predictions: {len(targets)}")
print(f"Hugging Face loss: {out.loss.item():.4f}")
print(f"by hand (shifted): {by_hand.item():.4f}")
print(f"perplexity:        {math.exp(by_hand.item()):.1f}")

torch.manual_seed(0)
fresh = GPT2LMHeadModel(GPT2Config.from_pretrained("openai-community/gpt2")).eval()
with torch.no_grad():
    print(f"untrained GPT-2:   {fresh(ids, labels=ids).loss.item():.4f}")
print(f"uniform, ln V:     {math.log(model.config.vocab_size):.4f}")
