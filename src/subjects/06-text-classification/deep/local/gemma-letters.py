# Classification by prompting a local model through Ollama, reading the probability of each answer letter.
# Needs Ollama with gemma4:12b; set OLLAMA_URL if it isn't on this machine.
import json, math, os, urllib.request

LABELS = ["arrival: a card the customer ordered has not arrived yet", "delivery_time: how long card delivery takes",
          "lost_card: the card was lost or stolen", "compromised: someone else may be using the card or its details"]

def classify(message):
    lines = "\n".join(f"{'ABCD'[i]}. {l}" for i, l in enumerate(LABELS))
    prompt = f"Choose exactly one category for the message.\n\n{lines}\n\nAnswer with the letter only.\n\nMessage: {message}\nLetter:"
    body = {"model": "gemma4:12b", "prompt": prompt, "stream": False, "think": False, "logprobs": True, "top_logprobs": 20,
            "options": {"temperature": 0, "num_ctx": 32768, "num_predict": 4}}
    req = urllib.request.Request(os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req))
    top = {t["token"].strip(): t["logprob"] for t in reversed(r["logprobs"][0]["top_logprobs"])}
    p = [math.exp(top[c]) if c in top else 0.0 for c in "ABCD"]
    return r["response"].strip(), [x / sum(p) for x in p]

for m in ["My wallet was stolen with my card in it", "I am waiting for my card to arrive.", "How do I locate my card?"]:
    answer, p = classify(m)
    print(m, "->", answer, " ".join(f"{c} {x:.4f}" for c, x in zip("ABCD", p)))
