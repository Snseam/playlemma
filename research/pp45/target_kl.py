"""Adjust the KL penalty on a frozen self-play batch before the next rollout."""
from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np

from research.pp45.anchored import objective
from research.pp45.dynamic import CENTER, update

MIN_BETA, MAX_BETA = 1 / 32, 64.
TOLERANCE = .03
ATTEMPTS = 10


@dataclass(frozen=True)
class Step:
    weights: np.ndarray
    beta: float
    kl: float
    trials: tuple[tuple[float, float], ...]


def adjust(w, batch, *, target, rate, steps, relative=None):
    """Fit one update, varying only beta. None requests the fixed control.

    Every trial starts with the same weights, optimizer state and sampled
    action returns. Measure *unweighted* mean KL even for statewise penalties.
    Adam need not give a monotone response, so retain the closest observed fit.
    """
    if target is not None and (not isfinite(target) or target <= 0):
        raise ValueError("Expected a finite positive KL target")
    if relative is None:
        relative = np.ones(len(batch[0]))
    if (relative.shape != (len(batch[0]),) or not np.isfinite(relative).all()
            or np.any(relative <= 0) or not np.isclose(relative.mean(), 1.)):
        raise ValueError("Expected positive relative penalties of unit mean")
    # At the untouched reference, equal returns across valid actions give an
    # exact optimum for every beta. Renormalizing ref_log can otherwise create
    # a roundoff-sized gradient which gets amplified by subsequent Adam steps.
    ref, _, returns = batch
    if not np.any(w) and np.all((returns == returns[:, :1]) | (ref < -1e8)):
        return Step(w.copy(), CENTER, 0., ((CENTER, 0.),))
    beta = CENTER
    below = above = None
    best = None
    trials = []
    for _ in range(ATTEMPTS):
        per_state = beta * relative
        candidate = update(w, batch, per_state, rate=rate, steps=steps)
        _, _, kl = objective(candidate, batch, per_state[:, None])
        if not isfinite(kl):
            raise ValueError("Nonfinite KL")
        trials.append((beta, kl))
        if target is None:
            return Step(candidate, beta, kl, tuple(trials))
        error = abs(kl / target - 1)
        if best is None or error < best[0]:
            best = error, candidate, beta, kl
        if error <= TOLERANCE:
            break
        # Excess drift calls for a larger penalty. Bracket in log space.
        if kl > target:
            below = beta
            proposal = min(MAX_BETA, 2 * beta) if above is None else sqrt(beta * above)
        else:
            above = beta
            proposal = max(MIN_BETA, beta / 2) if below is None else sqrt(beta * below)
        if proposal == beta:
            break
        beta = proposal
    return Step(best[1], best[2], best[3], tuple(trials))
