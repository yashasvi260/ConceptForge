import numpy as np

def check_bf16_precision(ns):
    got = ns["to_bf16"]([1.0 + 2 ** -8, 1.0 + 2 ** -7, 3.14159265])
    assert np.array_equal(got, np.array([1.0, 1.0 + 2 ** -7, 3.140625], dtype=np.float32)), f"bf16 keeps 8 significant bits: 1 + 2⁻⁸ ties to even (1.0), 1 + 2⁻⁷ survives, π → 3.140625; got {got}"

def check_bf16_range(ns):
    got = ns["to_bf16"]([70000.0, 1e38, 1e-30])
    assert np.isfinite(got).all() and got[0] == 70144.0, f"bf16 has float32's range: 70,000 → 70,144, 1e38 and 1e-30 survive; got {got}"

def check_fp16(ns):
    got = ns["to_fp16"]([1.0 + 2 ** -8, 70000.0, 1e-8])
    assert got[0] == np.float32(1.0 + 2 ** -8), "fp16 has 11 significant bits: 1 + 2⁻⁸ survives"
    assert np.isinf(got[1]), "but its largest value is 65,504: 70,000 overflows to infinity"
    assert got[2] == 0.0, "and 1e-8 underflows to 0 (the smallest fp16 is about 6e-8)"
