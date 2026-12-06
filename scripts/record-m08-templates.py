# Records Module 08 lesson 1's data with the models' own Hugging Face tokenizers (no model weights, no generation):
#  1. a few conversations rendered by each model's official chat template, with their tokens;
#  2. Module 06's four classification prompts (the exact text sent to Ollama for the 400 test queries), tokenized as
#     Ollama saw them and split into their parts by character offsets.
# Run through scripts/record-m08-templates.mjs (Docker, pinned versions). Prints one JSON object.
import json, sys
import transformers
from transformers import AutoTokenizer

MODELS = {"gemma4:12b": "google/gemma-4-12B-it", "qwen2.5-coder:1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct"}
SYS = {"role": "system", "content": "You route bank messages."}
U1 = {"role": "user", "content": "My card has not arrived."}
A1 = {"role": "assistant", "content": "arrival"}
U2 = {"role": "user", "content": "I was charged twice."}
PADDED = {"role": "user", "content": "  My card has not arrived.\n"}
CASES = [
    ("system-user", "a system and a user message", [SYS, U1], {}),
    ("user", "a user message only", [U1], {}),
    ("two-turns", "two turns, the first answered", [SYS, U1, A1, U2], {}),
    ("no-generation-prompt", "system and user, without the generation prompt", [SYS, U1], {"add_generation_prompt": False}),
    ("padded", "a user message with spaces and a newline around it", [PADDED], {}),
    ("thinking", "system and user, thinking switched on", [SYS, U1], {"enable_thinking": True}),
    ("thinking-user", "a user message only, thinking switched on", [U1], {"enable_thinking": True}),
]

L = json.load(open("/m06/llm.json"))
B = json.load(open("/m06/banking.json"))
test = [q for q in B["queries"] if q["split"] == "test"]

def parts_of(content, kind):
    """Character spans of each part of a Module 06 prompt (the separators belong to the part they introduce)."""
    cat = content.index("\n\nCategories:")
    ans = content.index("\n\nAnswer with")
    ex = content.find("\n\nExamples:")
    msg = content.rindex("\n\nMessage: ")
    ind = content.rindex("\n")
    spans = [("instruction", 0, cat), ("categories", cat, ans)]
    if ex >= 0:
        spans += [("format", ans, ex), ("examples", ex, msg)]
    else:
        spans += [("format", ans, msg)]
    return spans + [("message", msg, ind), ("output indicator", ind, len(content))]

out = {"versions": {"transformers": transformers.__version__, "python": sys.version.split()[0]}, "models": {}, "anatomy": {}}
for name, repo in MODELS.items():
    tok = AutoTokenizer.from_pretrained(repo)
    cases = []
    for cid, label, msgs, opts in CASES:
        if cid.startswith("thinking") and "enable_thinking" not in tok.chat_template:
            continue  # Qwen2.5's template has no thinking switch
        kw = {"add_generation_prompt": True, **opts}
        text = tok.apply_chat_template(msgs, tokenize=False, **kw)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        cases.append({"id": cid, "label": label, "messages": msgs, "options": kw, "text": text,
                      "tokens": [tok.decode([i]) for i in ids],
                      "content_tokens": [len(tok(m["content"], add_special_tokens=False)["input_ids"]) for m in msgs]})
    out["models"][name] = {"repo": repo, "vocab": len(tok), "template_chars": len(tok.chat_template), "cases": cases}

    an = {}
    for kind, tmpl in L["prompts"].items():
        rows = []
        for qi, q in enumerate(test):
            content = tmpl.replace("{message}", q["text"])
            text = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
            start = text.index(content)
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            spans = [(p, start + a, start + b) for p, a, b in parts_of(content, kind)]
            counts = {p: 0 for p, _, _ in spans}
            counts["template"] = 0
            for s, _ in enc["offset_mapping"]:
                hit = next((p for p, a, b in spans if a <= s < b), "template")
                counts[hit] += 1
            rows.append(counts)
            if qi == 0:
                an.setdefault("_sample", {})[kind] = {"query": 0, "text": text, "content_start": start,
                                                     "offsets": [list(o) for o in enc["offset_mapping"]],
                                                     "tokens": [tok.decode([i]) for i in enc["input_ids"]]}
        fixed = {p: rows[0][p] for p in rows[0] if p != "message"}
        varying = sorted(p for p in fixed if any(r[p] != fixed[p] for r in rows))
        an[kind] = {"fixed": fixed, "varies": varying, "message": [r["message"] for r in rows],
                    "total": [sum(r.values()) for r in rows], "rows_if_varying": rows if varying else None}
    out["anatomy"][name] = an
print(json.dumps(out))
