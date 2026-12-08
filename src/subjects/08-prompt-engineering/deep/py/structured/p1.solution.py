import json
import re

def parse(text):
    try:
        return json.loads(text)
    except ValueError:
        return None

def read_json(output):
    """(the JSON value, how it was found): "as written", "fence removed", "last block" or (None, None)."""
    x = parse(output)
    if x is not None:
        return x, "as written"
    x = parse(re.sub(r"\s*```$", "", re.sub(r"^```(?:json)?\s*", "", output.strip(), flags=re.I)))
    if x is not None:
        return x, "fence removed"
    end, depth = output.rfind("}"), 0
    for i in range(end, -1, -1):
        depth += {"}": 1, "{": -1}.get(output[i], 0)
        if output[i] == "{" and depth == 0:
            x = parse(output[i:end + 1])
            return (x, "last block") if x is not None else (None, None)
    return None, None

out = DATA["extraction"]["runs"]["qwen2.5-coder:1.5b"]["r0f0c1s0"]["out"][0]
print(out[-200:])
print(read_json(out))
