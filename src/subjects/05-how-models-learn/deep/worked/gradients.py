# Worked example for "Gradients and backpropagation": the chain rule by hand on a three-step graph (toy values),
# and GPT-2 small's real gradient at its logits (scripts/record-m05-training.mjs).
import json, math

x, b, t, w = 1.5, -0.2, 0.5, 0.8
z = w * x + b
a = math.tanh(z)
L = (a - t) ** 2
dL_da = 2 * (a - t)
da_dz = 1 - a * a
dz_dw = x
r4 = lambda v: round(v, 4)
chain = [
    ["z = w·x + b", r4(z), "∂z/∂w = x", r4(dz_dw), "∂L/∂w", r4(dL_da * da_dz * dz_dw)],
    ["a = tanh(z)", r4(a), "∂a/∂z = 1 − a²", r4(da_dz), "∂L/∂z", r4(dL_da * da_dz)],
    ["L = (a − t)²", r4(L), "∂L/∂a = 2(a − t)", r4(dL_da), "∂L/∂a", r4(dL_da)],
]

g = DATA["m05"]["train"]["grad_at_logits"]
grad = [[repr(r["token"]), r["p"], r["y"], r["p_minus_y"], r["autograd"]] for r in g["rows"][:5]]

print(json.dumps({
    "The chain rule by hand (w = 0.8, x = 1.5, b = −0.2, t = 0.5)": chain,
    "GPT-2's gradient at five of its 50,257 logits": grad,
}))
