"""Absolute rematch alerts for one ordered, consented matchup at a time."""
from collections.abc import Iterable
from math import sqrt


WINDOW = 40
NET_LIMIT = -0.5
Z95 = 1.96


def detect(rows: Iterable[tuple[int, int | bool, float]]) -> dict | None:
    """Stop at the first alert. Callers exclude duplicates and rows through the last ack."""
    first_seq = previous_mean = None
    losses = score = 0
    for scanned, (seq, win, net) in enumerate(rows, 1):
        if first_seq is None:
            first_seq = seq
        losses += 1 - win
        score += net
        if scanned % WINDOW:
            continue

        rate = losses / WINDOW
        # Lower endpoint of the two-sided 95% Wilson interval for this block only.
        margin = Z95 * sqrt(losses * (1 - rate) + Z95**2 / 4)
        lower = (losses + Z95**2 / 2 - margin) / (WINDOW + Z95**2)
        mean = score / WINDOW
        low_net = previous_mean is not None and previous_mean < NET_LIMIT and mean < NET_LIMIT
        if lower > .5 or low_net:
            evidence = dict(first_seq=first_seq, cutoff=seq, scanned=scanned, window=WINDOW,
                            losses=losses, loss_rate=rate, loss_lower95=lower, mean_net=mean)
            if lower > .5:
                return dict(evidence, reason="absolute_loss")
            return dict(evidence, reason="absolute_net", previous_mean_net=previous_mean,
                        net_limit=NET_LIMIT)
        previous_mean = mean
        losses = score = 0
    return None
