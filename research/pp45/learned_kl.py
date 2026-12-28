"""Predict the net benefit of candidate KL targets from observable training features."""
import numpy as np

from research.pp45.anchored import log_policy

FEATURES = ("incoming_kl", "probe_kl", "estimated_gain", "downside_rms")


def context(batch, incoming, probe):
    """Summaries available before selecting a target. Probe is the beta=2 update."""
    ref, x, rewards = batch
    before = log_policy(ref + x @ incoming)
    after = log_policy(ref + x @ probe.weights)
    p = np.exp(before)
    change = ((np.exp(after) - p) * rewards).sum(axis=1)
    return np.array([(p * (before - ref)).sum(axis=1).mean(), probe.kl, change.mean(),
                     np.sqrt(np.mean(np.minimum(change, 0.) ** 2))])


def learn(features, scores):
    """Axes are rule, training trajectory, round, then feature or KL action."""
    x, y = np.asarray(features, dtype=float), np.asarray(scores, dtype=float)
    if (x.ndim != 4 or y.ndim != 4 or x.shape[:-1] != y.shape[:-1] or x.shape[-1] != len(FEATURES)
            or min(x.shape[:3]) < 1 or y.shape[-1] < 2
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Incomplete counterfactual training examples")
    # Responses are paired on the same deals. Removing the row mean preserves
    # every action contrast while cancelling returns common to all targets.
    y = y - y.mean(axis=-1, keepdims=True)
    cell = y.mean(axis=1)
    rule = cell.mean(axis=1)
    stage = (cell + rule[:, None, :]) / 2
    center = x.mean(axis=1)
    dx = x - center[:, None]
    scale = np.sqrt((dx ** 2).mean(axis=(0, 1, 2)))
    scale[scale < 1e-10] = 1.
    z = (dx / scale).reshape(-1, len(FEATURES))
    dy = (y - cell[:, None]).reshape(len(z), -1)
    coef = np.linalg.solve(z.T @ z + len(z) * np.eye(len(FEATURES)) / 4, z.T @ dy)
    return {k: v.tolist() for k, v in {
        "global": rule.mean(axis=0), "rule": rule, "stage": stage, "center": center,
        "scale": scale, "coefficients": coef}.items()}


def predict(model, mode, rule, stage, features=None):
    if mode == "global":
        return np.asarray(model["global"])
    if mode == "rule":
        return np.asarray(model["rule"][rule])
    value = np.asarray(model["stage"][rule][stage])
    if mode == "stage":
        return value
    x = np.asarray(features, dtype=float)
    if mode != "dynamic" or x.shape != (len(FEATURES),) or not np.isfinite(x).all():
        raise ValueError("Unknown learner or invalid batch context")
    z = (x - model["center"][rule][stage]) / model["scale"]
    return value + z @ model["coefficients"]
