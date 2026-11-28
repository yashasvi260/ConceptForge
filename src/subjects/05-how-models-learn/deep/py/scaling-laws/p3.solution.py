import numpy as np
# Two published fits of L(N, D) = E + A / N**alpha + B / D**beta (nats per token, on DeepMind's MassiveText):
FITS = {
    "hoffmann": dict(E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28),             # Hoffmann et al. 2022, Eq. 10
    "replication": dict(E=1.8172, A=482.01, B=2085.43, alpha=0.3478, beta=0.3658),  # Besiroglu et al. 2024, Eq. 3
}

def chinchilla_loss(N, D, fit):
    """Predicted loss for N parameters trained on D tokens, under one of the FITS."""
    N = np.asarray(N, dtype=float)
    D = np.asarray(D, dtype=float)
    return fit["E"] + fit["A"] / N ** fit["alpha"] + fit["B"] / D ** fit["beta"]

def optimal_split(C, fit, grid=4001):
    """Search model sizes on a log grid from 1e6 to 1e13 with D = C / (6N); return (N, D) with the lowest loss."""
    Ns = np.logspace(6, 13, grid)
    Ds = C / (6 * Ns)
    i = int(np.argmin(chinchilla_loss(Ns, Ds, fit)))
    return float(Ns[i]), float(Ds[i])

for name, fit in FITS.items():
    N, D = optimal_split(5.76e23, fit)                          # Gopher's (and Chinchilla's) budget
    print(f"{name}: N = {N:.3g}, D = {D:.3g}, {D / N:.0f} tokens per parameter")
