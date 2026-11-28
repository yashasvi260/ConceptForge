import numpy as np

def check_learns(ns):
    val = ns["hist"]["val"]
    assert abs(val[0][1] - np.log(82)) < 0.05, f"before training the validation loss should be about ln 82 = 4.407; got {val[0][1]:.3f}"
    assert val[-1][0] == 2000, "train for the full 2,000 steps"
    assert val[-1][1] < 2.25, f"after 2,000 steps this model reaches about 2.1 on the held-out chapters; got {val[-1][1]:.3f}"

def check_beats_unigram(ns):
    counts = np.bincount(ns["tr"], minlength=len(ns["chars"])) + 1
    p = counts / counts.sum()
    unigram = float(-np.log(p[ns["va"]]).mean())
    final = ns["hist"]["val"][-1][1]
    assert final < unigram - 0.8, f"reading 8 characters of context should beat the character-frequency baseline ({unigram:.3f}) by far; got {final:.3f}"

def check_schedule(ns):
    lr = ns["lr_at"]
    assert abs(lr(50, 2000, 3e-3, 100) - 1.5e-3) < 1e-12 and abs(lr(2000, 2000, 3e-3, 100) - 3e-4) < 1e-12, "warm-up to the peak, then cosine to 10% of it"

def check_weight_decay(ns):
    norms = []
    for wd in (0.0, 1.0):
        P = ns["init_params"](len(ns["chars"]), ns["K"], 16, 128, np.random.default_rng(0))
        ns["train"](P, ns["tr"], ns["va"], steps=250, wd=wd)
        norms.append(float(np.linalg.norm(P["W1"])))
    assert norms[1] < 0.9 * norms[0], f"weight decay must shrink W1: its norm after 250 steps was {norms[0]:.2f} with wd 0 and {norms[1]:.2f} with wd 1"
