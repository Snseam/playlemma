"""V6 offline player: policy shortlist + residual reranking + public forced wins."""
from benchmarks.doudizhu import douzero, residual
from engines.doudizhu import proof, player
from projects.doudizhu.rules import TRUMPS, plays, remove


def choose(v, alpha=0.3, cap=10):
    if v.landlord is None:
        return player.choose(v, "v2")
    if len(v.actions) == 1:
        return 0
    for i, move in enumerate(v.actions):
        if move.kind in TRUMPS and len(move.cards) < len(v.hand) and player._locked(v, move):
            rest = remove(v.hand, move.cards)
            if any(len(a.cards) == len(rest) for a in plays(rest)):
                return i
    for i, m in enumerate(v.actions):
        if len(m.cards) == len(v.hand):
            return i
    cert = proof.try_solve(v)
    if cert and len(cert.winners) == 1:
        return cert.winners[0]
    allowed = cert.winners if cert and cert.winners else range(len(v.actions))
    wp = douzero.forward("WP", *douzero.observation(v))
    ordered = sorted(allowed, key=wp.__getitem__, reverse=True)
    # Preserve every trump in addition to the high-WP shortlist.
    indices = ordered[:cap] + [i for i in ordered[cap:] if v.actions[i].kind in TRUMPS]
    residual_values = residual.forward(*residual.observation(v, indices))
    score = alpha * wp[indices] + (1 - alpha) * 8 * residual_values
    return indices[int(score.argmax())]
