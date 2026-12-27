"""Retrospective one-side-at-a-time counterfactuals, not new matches.

Preserve the published trace up to the first corrected move by that side.
Prove the exact outcome against *any* continuation by the other side.
"""
from collections import Counter
from functools import cache
import json
from pathlib import Path

from benchmarks.guandan import run
from benchmarks.guandan.frontier import match as frontier
from benchmarks.guandan.tempo import match as tempo
from projects.guandan.game import deal
from research.guandan.guard import applicable, correct

HERE = Path(__file__).resolve().parent


def continuation(state, seat):
    """Check all replies AND all possible future proposals of the guarded base."""
    @cache
    def worst(s):
        if s.turn is None:
            return s.scores[seat]
        actions = range(len(s.actions()))
        if s.turn == seat:
            obs = s.observe()
            actions = {correct(obs, i) for i in actions}
        return min(worst(s.play(i)) for i in actions)
    value = worst(state)
    worst.cache_clear()
    return value


def audit():
    scores = {}
    changed = []
    digests = {}
    for runner in (frontier, tempo):
        frozen = json.loads((runner.HERE / "protocol.json").read_text())
        if frozen["definition"] != runner.protocol():
            raise ValueError("frozen match source changed")
        for pair, n in runner.PLAN["deals"].items():
            actors = pair.split("-")
            counts = [Counter(games=2*n, changes=0, gained=0, unchanged=0) for _ in actors]
            path = runner.HERE / f"{pair}.jsonl"
            trace = path.read_text().splitlines()
            digest = run.digest(path)
            if (len(trace) != n * 2 or digest != json.loads(path.with_suffix(".json").read_text())["digest"]):
                raise ValueError("modified match record")
            digests[pair] = digest
            for line in trace:
                row = json.loads(line)
                state = deal(row["seed"], row["level"])
                corrected = set()
                for step, proposal in enumerate(row["moves"], 1):
                    side = (state.turn % 2) ^ row["side"]
                    if side not in corrected and len(state.order) == 2:
                        obs = state.observe()
                        if applicable(obs):
                            selected = correct(obs, proposal)
                            if selected != proposal:
                                original = row["net"] * (-1 if side else 1)
                                secured = continuation(state.play(selected), obs.seat)
                                limit = 2 if obs.order[0] % 2 == obs.seat % 2 else -1
                                gain = secured - original
                                if secured != limit or gain not in (0, 1):
                                    raise ValueError("correction failed to secure third place")
                                corrected.add(side)
                                counts[side].update(changes=1, gained=gain, unchanged=1-gain)
                                changed.append(dict(pair=pair, seed=row["seed"], level=row["level"],
                                                    side=row["side"], player=actors[side], step=step,
                                                    proposal=proposal, selected=selected,
                                                    original=original, secured=secured))
                    state = state.play(proposal)
                if state.turn is not None or state.scores[row["side"]] != row["net"]:
                    raise ValueError("trace did not settle as recorded")
            scores[pair] = {a: dict(c) for a, c in zip(actors, counts, strict=True)}
    sources = [Path(__file__), run.ROOT / "research/guandan/guard.py"]
    return dict(inputs=digests, source={p.name: run.digest(p) for p in sources},
                summary=scores, first_changes=changed)


if __name__ == "__main__":
    data = audit()
    file = HERE / "guard.json"
    if file.exists():
        if json.loads(file.read_text()) != data:
            raise ValueError("stored audit differs")
    else:
        run.write_json(file, data)
    totals = {}
    for summary in data["summary"].values():
        for name, group in summary.items():
            totals.setdefault(name, Counter()).update(group)
    print(json.dumps(totals, indent=2))
