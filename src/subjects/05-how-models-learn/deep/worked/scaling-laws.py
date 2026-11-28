# Worked example for "Scaling laws and compute-optimal training": published runs priced by 6·N·D, our real IsoFLOP
# sweep (scripts/record-m05-scaling.mjs), and the compute-optimal split under two published fits of Chinchilla's law.
import json, math

SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
def sci(v):
    e = math.floor(math.log10(v))
    return f"{v / 10 ** e:.2f} × 10{str(e).translate(SUP)}"

# Quoted from the papers (verified 2026-11-27, docs/research/part1-sources.md): Chinchilla Table 1 (GPT-3, Gopher,
# Chinchilla); Llama 3 model card ("over 15T tokens" for 8B); Llama 3 paper §1 (405B on 15.6T tokens, 3.8 × 10²⁵ FLOPs).
published = [("GPT-3 175B", 175e9, 300e9), ("Gopher 280B", 280e9, 300e9), ("Chinchilla 70B", 70e9, 1.4e12),
             ("Llama 3 8B", 8.03e9, 15e12), ("Llama 3 405B", 405e9, 15.6e12)]
priced = [[name, sci(N), sci(D), sci(6 * N * D), round(D / N)] for name, N, D in published]

runs = DATA["m05"]["scaling"]["runs"]
sweep = []
for C in sorted({r["budget"] for r in runs}):
    rs = [r for r in runs if r["budget"] == C]
    best = min(rs, key=lambda r: r["val"])
    # Parabola through (log10 N, loss), least squares, as in Chinchilla's Approach 2.
    xs = [math.log10(r["params"]) for r in rs]
    ys = [r["val"] for r in rs]
    n = len(xs)
    S = [sum(x ** k for x in xs) for k in range(5)]
    T = [sum(x ** k * y for x, y in zip(xs, ys)) for k in range(3)]
    A = [[S[0], S[1], S[2], T[0]], [S[1], S[2], S[3], T[1]], [S[2], S[3], S[4], T[2]]]
    for c in range(3):
        for r_ in range(c + 1, 3):
            f = A[r_][c] / A[c][c]
            A[r_] = [a - f * b for a, b in zip(A[r_], A[c])]
    c2 = A[2][3] / A[2][2]
    c1 = (A[1][3] - A[1][2] * c2) / A[1][1]
    N_opt = 10 ** (-c1 / (2 * c2))
    sweep.append([sci(C), len(rs), best["params"], best["val"], best["epochs"], round(N_opt), round(C / (6 * N_opt) / N_opt)])

# Chinchilla's law L = E + A/N^α + B/D^β: Hoffmann et al. 2022 Eq. 10, and Besiroglu et al. 2024's re-fit (Eq. 3).
fits = [("Hoffmann et al. 2022 (Eq. 10)", 1.69, 406.4, 410.7, 0.34, 0.28), ("Besiroglu et al. 2024 re-fit", 1.8172, 482.01, 2085.43, 0.3478, 0.3658)]
C = 5.76e23                                    # Gopher's budget, as the Chinchilla paper quotes it
split = []
for name, E, A_, B, al, be in fits:
    G = ((al * A_) / (be * B)) ** (1 / (al + be))
    N = G * (C / 6) ** (be / (al + be))
    D = C / (6 * N)
    split.append([name, sci(N), sci(D), round(D / N)])

print(json.dumps({
    "Five published runs priced by 6 · N · D": priced,
    "Our IsoFLOP sweep: the best model size at each budget": sweep,
    "The compute-optimal split at Gopher's budget (5.76 × 10²³ FLOPs) under two fits": split,
}))
