acts = DATA["memory"]["activations"]
row = {r["tokens"]: r["eager_mb"] for r in acts}
MB = 1024 ** 2

def check_fit(ns):
    a, b = ns["fit_linear_quadratic"](128, row[128], 256, row[256])
    assert abs(a * 128 + b * 128 ** 2 - row[128]) < 1e-6 and abs(a * 256 + b * 256 ** 2 - row[256]) < 1e-6, "the fit must pass through both measurements"

def check_predicts_long(ns):
    a, b = ns["fit_linear_quadratic"](128, row[128], 256, row[256])
    for T in (512, 1024):
        got = ns["predict"](a, b, T)
        assert abs(got - row[T]) < 2.0, f"from 128 and 256 tokens alone, the fit should predict the measured {row[T]} MB at {T} tokens; got {got:.1f}"

def check_quadratic_is_attention(ns):
    a, b = ns["fit_linear_quadratic"](128, row[128], 256, row[256])
    per_score = b * MB / (12 * 12)          # 12 layers × 12 heads, one T × T attention matrix each
    assert abs(per_score - 4) < 0.05, f"the T² term is the attention matrices: 4 bytes (float32) per score per head per layer; got {per_score:.2f}"
