import json

TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}

def has_type(x, t):
    # TODO: "number" is an int or a float, "integer" an int; but careful: in Python True is an int too
    return isinstance(x, TYPES.get(t, object))

def problems(x, schema, path="$"):
    """Every way x breaks the schema (type, enum, required, properties), as "path: what is wrong"."""
    # TODO: "type" may be one type or a list; stop at a wrong type or a value outside "enum";
    # for an object, report each "required" key that is missing and check each property present, with path + "." + key
    return []

SCHEMA = DATA["extraction"]["task"]["schema"]
for o in DATA["extraction"]["runs"]["qwen2.5-coder:1.5b"]["r0f0c1s0"]["out"][:8]:
    print(problems(read_json(o)[0], SCHEMA))
