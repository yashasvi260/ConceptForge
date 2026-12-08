import json

TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}

def has_type(x, t):
    if t == "number":
        return type(x) in (int, float)  # not isinstance: True and False are ints in Python
    if t == "integer":
        return type(x) is int
    return isinstance(x, TYPES[t])

def problems(x, schema, path="$"):
    """Every way x breaks the schema (type, enum, required, properties), as "path: what is wrong"."""
    types = schema.get("type")
    if types is not None:
        types = types if isinstance(types, list) else [types]
        if not any(has_type(x, t) for t in types):
            return [f"{path}: {json.dumps(x)} is not {' or '.join(types)}"]
    if "enum" in schema and x not in schema["enum"]:
        return [f"{path}: {json.dumps(x)} is not one of {schema['enum']}"]
    found = []
    if isinstance(x, dict):
        found += [f"{path}: {k} is missing" for k in schema.get("required", []) if k not in x]
        for k, sub in schema.get("properties", {}).items():
            if k in x:
                found += problems(x[k], sub, f"{path}.{k}")
    return found

SCHEMA = DATA["extraction"]["task"]["schema"]
for o in DATA["extraction"]["runs"]["qwen2.5-coder:1.5b"]["r0f0c1s0"]["out"][:8]:
    print(problems(read_json(o)[0], SCHEMA))
