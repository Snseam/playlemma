"""Research-only hybrid. Apply public proofs to a fixed external proposal."""
from engines.guandan.endgame import guaranteed, security, solve


class Plus:
    def __init__(self, policy):
        self.policy = policy

    def __call__(self, obs):
        proposal = self.policy(obs)
        if len(obs.moves) == 1:
            return proposal
        cert = solve(obs) or security(obs)
        if cert:
            return proposal if proposal in cert.best else cert.best[0]
        if obs.order and obs.order[0] != obs.seat ^ 2:
            return proposal
        forced = guaranteed(obs)
        if forced and proposal not in forced:
            return forced[0]
        return proposal
