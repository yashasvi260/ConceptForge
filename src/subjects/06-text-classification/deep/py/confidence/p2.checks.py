import numpy as np

def check_nll(ns):
    z = np.array([[2.0, 0.0]])
    for T in (1.0, 2.0):
        want = -np.log(np.exp(2 / T) / (np.exp(2 / T) + 1))
        got = ns["nll"](z, np.array([0]), T)
        assert abs(got - want) < 1e-9, f"at T = {T}: {want:.4f}, got {got}"

def check_gemma(ns):
    z = ns["fill"](DATA["llm"]["gemma4:12b"]["letters/val"]["lp"])
    T = ns["fit_temperature"](z, np.array(DATA["y"]["val"]))
    assert abs(T - 3.666) < 0.05, f"gemma4 is overconfident and needs T of about 3.67, got {T:.3f}"

def check_head_barely_moves(ns):
    z = np.log(np.clip(DATA["minilm"]["val_probs"], 1e-6, 1))
    T = ns["fit_temperature"](z, np.array(DATA["y"]["val"]))
    assert abs(T - 0.972) < 0.03, f"the MiniLM head is already close to calibrated: T of about 0.97, got {T:.3f}"
