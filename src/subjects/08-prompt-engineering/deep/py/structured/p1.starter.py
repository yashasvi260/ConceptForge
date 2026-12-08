import json
import re

def parse(text):
    try:
        return json.loads(text)
    except ValueError:
        return None

def read_json(output):
    """(the JSON value, how it was found): "as written", "fence removed", "last block" or (None, None)."""
    # TODO: try, in order: the output as it is; the output with a leading ```json (or ```) and a trailing ``` removed;
    # the last balanced {...} block (walk back from the last "}" counting braces until they balance)
    return None, None

out = DATA["extraction"]["runs"]["qwen2.5-coder:1.5b"]["r0f0c1s0"]["out"][0]
print(out[-200:])
print(read_json(out))
