E = DATA["extraction"]
SCHEMA = E["task"]["schema"]
WITH_REASONING = {**SCHEMA, "properties": {"reasoning": {"type": "string"}, **SCHEMA["properties"]}}

def check_toy(ns):
    c = ns["can_continue"]
    yes = ["", "{", ' {\n  "cat', '{"category": "lo', '{"category":"loan","amount":-', '{"category":"loan","amount":12.',
           '{"category":"loan","amount":null,"currency":"G', '{"category":"loan","amount":1,"currency":null,"urgent":tr',
           '{"category":"loan","amount":1,"currency":null,"urgent":true}\n']
    no = ["```json", '{"amount"', '{"category": "payment"', '{"category":"loan","amount":"12"', '{"category":"loan" "amount"',
          '{"category":"loan","amount":1,"currency":null,"urgent":true}}', '{"category":"loan","amount":1,"currency":null,"urgent":"true"']
    for t in yes:
        assert c(t, SCHEMA), f"{t!r} can still become a valid answer"
    for t in no:
        assert not c(t, SCHEMA), f"{t!r} can't become a valid answer"
    r = '{"reasoning": "She said \\"now\\", so'
    assert c(r, WITH_REASONING) and not c(r + '" ok', WITH_REASONING), "an escaped quote stays inside the string; a bare one ends it"

def check_recorded(ns):
    for m, runs in E["steps"].items():
        for key, steps in runs.items():
            schema = WITH_REASONING if key.startswith("r0f0c1") else SCHEMA
            text = ""
            for i, (token, _, _) in enumerate(steps, 1):
                text += token
                assert ns["can_continue"](text, schema), f"{m} {key}: Ollama let token {i} ({token!r}) through, after {text[-40:]!r}"
