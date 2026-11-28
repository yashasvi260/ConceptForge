def check_six_nd(ns):
    got = ns["train_flops"](405e9, 15.6e12)
    assert abs(got / 3.8e25 - 1) < 0.01, f"Llama 3 405B on 15.6T tokens: the paper reports 3.8e25 FLOPs; 6·N·D gives {got:.3g}"

def check_chinchilla_same_budget(ns):
    chin = ns["train_flops"](70e9, 1.4e12)
    gopher = ns["train_flops"](280e9, 300e9)
    assert abs(chin / gopher - 1.1667) < 0.001, f"by 6·N·D, Chinchilla (70B, 1.4T tokens) used 7/6 = 1.167× Gopher's (280B, 300B tokens) compute; got {chin / gopher:.3f}"
    assert abs(ns["tokens_per_param"](70e9, 1.4e12) - 20) < 1e-9, "Chinchilla saw 20 tokens per parameter"

def check_llama_8b_ratio(ns):
    r = ns["tokens_per_param"](8.03e9, 15e12)
    assert 1850 < r < 1880, f"Llama 3 8B saw over 15T tokens: about 1,868 per parameter; got {r:.0f}"

def check_days(ns):
    d = ns["gpu_days"](3.8e25, 16384, 400e12)
    assert abs(d - 67.1) < 0.1, f"3.8e25 FLOPs on 16,384 H100s at 400 TFLOPs each (Llama 3 Table 4) is about 67 days of compute; got {d:.1f}"
