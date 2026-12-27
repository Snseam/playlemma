"""Deterministic samples from the public play prefixes of the complete V8.1 primary."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from projects.doudizhu.rules import TRUMPS, deal
from research.doudizhu.coalition import Public

SOURCE = Path(__file__).resolve().parents[2] / "benchmarks/doudizhu/v8/evidence"


def traces():
    report = json.loads((SOURCE / "primary.json").read_bytes())
    cursor = 84000001
    for batch in report["batches"]:
        path = SOURCE / f"primary-{batch['offset']:05}.games.jsonl.gz"
        raw = gzip.decompress(path.read_bytes())
        if sha256(raw).hexdigest() != batch["games_sha256"]:
            raise ValueError("primary archive drift")
        for row in map(json.loads, raw.splitlines()):
            if row["seed"] != cursor or row["rival"] != "ResNet" or len(row["pair"]) != 2:
                raise ValueError("incorrect series")
            for side, game in enumerate(row["pair"]):
                yield cursor, side, game["actions"]
            cursor += 1
    if cursor != 84004097:
        raise ValueError("incomplete primary")


def cases():
    """First five/six-card public prefix per leg. Keep all live trumps and a control sample."""
    controls = 0
    for seed, side, actions in traces():
        state = deal(seed)
        while state.landlord is None:
            state = state.step(int(state.turn == seed % 3))
        for step, action in enumerate(actions):
            n = sum(map(len, state.hands))
            if n <= 6:
                if n < 5:
                    break
                public = Public.observe(state.actor())
                pool, _ = public.pool()
                if set((13, 14)) <= set(pool) or 4 in Counter(pool).values():
                    group = "live_pool"
                elif controls < 24 and any(m.kind in TRUMPS for _,m in public.history):
                    group = "past_multiplier"
                    controls += 1
                else:
                    break
                yield seed, side, step, group, public
                break
            state = state.step(action)
