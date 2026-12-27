"""Public-state KL weights for the existing PP45 expected policy gradient."""
import numpy as np

from research.pp45.anchored import log_policy, objective

MODES = ("fixed", "dynamic", "shuffled", "reverse")
CENTER = 2.
SPAN = 1.5


def protection(reference, phi, old_output):
    """Return protection score, rule sensitivity and current top-two probability gap.

    reference and phi are the packed frozen logits and public action features.
    Only the hypernetwork's last 32 weights change between bonuses. Padded
    actions must stay impossible when reconstructing the old distribution.
    """
    valid = reference > -1e8
    if not np.all(valid.sum(axis=1) >= 2):
        raise ValueError("Need at least two real candidates")
    current = np.exp(reference)
    old_logits = np.where(valid, 10 * (phi[:, :, :32] @ old_output), -1e9)
    old = np.exp(log_policy(old_logits))
    tv = np.abs(current - old).sum(axis=1) / 2
    top = np.partition(current, -2, axis=1)[:, -2:]
    gap = top[:, 1] - top[:, 0]
    return (1 - tv) * gap, tv, gap


def penalties(score, mode, seed):
    """Rank within a rollout batch. Tied states share their midpoint rank."""
    if mode not in MODES or score.ndim != 1 or not len(score) or not np.isfinite(score).all():
        raise ValueError("Invalid score or schedule")
    if mode == "fixed" or len(score) == 1:
        return np.full(len(score), CENTER)
    _, inverse, count = np.unique(score, return_inverse=True, return_counts=True)
    rank = (count.cumsum() - (count + 1) / 2)[inverse]
    offset = SPAN * (2 * rank / (len(score) - 1) - 1)
    if mode == "reverse":
        offset = -offset
    elif mode == "shuffled":
        offset = np.random.default_rng(seed).permutation(offset)
    return CENTER + offset


def update(w, batch, beta, *, rate, steps):
    """Identical Adam schedule to the fixed run, with one frozen beta per decision."""
    if beta.shape != (len(batch[0]),) or not np.isfinite(beta).all() or beta.min() < 0:
        raise ValueError("Bad per-state coefficient")
    if steps < 1 or rate <= 0:
        raise ValueError("Bad optimizer")
    current = w.copy()
    first = np.zeros_like(w)
    second = np.zeros_like(w)
    for i in range(1, steps + 1):
        _, grad, _ = objective(current, batch, beta[:, None])
        first = .9 * first + .1 * grad
        second = .999 * second + .001 * grad ** 2
        current += rate * (first / (1 - .9 ** i)) / (np.sqrt(second / (1 - .999 ** i)) + 1e-8)
    if not np.isfinite(current).all():
        raise ValueError("Nonfinite policy")
    return current
