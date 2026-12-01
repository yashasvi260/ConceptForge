# A task-specific model: BERT already fine-tuned on BANKING77 by its author. Text in, label out, no training.
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

name = "philschmid/BERT-Banking77"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name).eval()
print("head:", model.classifier)

for text in ["How do I locate my card?", "There is a payment I don't recognise", "What is your favourite colour?"]:
    with torch.no_grad():
        p = torch.softmax(model(**tok(text, return_tensors="pt")).logits[0], dim=0)
    top = p.topk(3)
    print(text)
    for prob, i in zip(top.values, top.indices):
        print(f"   {model.config.id2label[int(i)]:34s} {prob:.3f}")
