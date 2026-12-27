"""Offline V5 ensemble. The caller supplies public-observation scoring backends."""
from engines.doudizhu import player, proof
from projects.doudizhu.rules import TRUMPS, View, plays, remove


def choose(v: View, networks) -> int:
    """Mix WP with bomb-normalized ADP. Use tactical guarantees before learned rankings."""
    if v.landlord is None:
        return player.choose(v, "v2")
    if len(v.actions) == 1:
        return 0
    for i, m in enumerate(v.actions):
        if m.kind in TRUMPS and len(m.cards) < len(v.hand) and player._locked(v, m):
            rest = remove(v.hand, m.cards)
            if any(len(a.cards) == len(rest) for a in plays(rest)):
                return i
    for i, m in enumerate(v.actions):
        if len(m.cards) == len(v.hand):
            return i
    cert = proof.try_solve(v)
    if cert and len(cert.winners) == 1:
        return cert.winners[0]
    obs = networks.observation(v)
    wp = networks.forward("WP", *obs)
    already = sum(m.kind in TRUMPS for _, m in v.history)
    adp = networks.forward("ADP", *obs) / (2 ** already)
    score = 0.7 * wp + 0.3 * adp
    allowed = cert.winners if cert and cert.winners else range(len(score))
    return max(allowed, key=score.__getitem__)
