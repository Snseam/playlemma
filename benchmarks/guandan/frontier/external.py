"""Read-only research adapters for independently published policies.

No foreign artifacts are shipped, imported by the service, or used to train it.
Run the explicit fetch command before using these adapters on another machine.
"""
import argparse
import hashlib
import importlib.util
import json
import pickletools
import subprocess
import sys
from functools import cache
from pathlib import Path

from projects.guandan.cards import BIG, SMALL, legal

CACHE = Path(__file__).resolve().parents[3] / "research/guandan/cache"
DZ = "submit-paper/Danzero_plus/e2b900b01096e0743de945f9963df35cd544f36d/wintest/"
LM = "dashidhy/DanLM/88a9f0e2c6104bc5be54ca04f8b5d64959e7d2c6/"
FILES = {
    "competition/mysolve.py": (DZ + "ai7/mysolve.py", "eb48e088fb2ae9ea196301df0378f21b025ffb7d3d68358f17301b2ad7ab0ecb"),
    "dz/client0.py": (DZ + "danzero/client0.py", "0832e5fc1e886a4d70aaf4269674f7a1568ade11e807177d55fc538a384dd09b"),
    "dz/util.py": (DZ + "danzero/util.py", "689243c288d4622ee61d608b6ca363fed21c617020eca5df4fb27003de99c115"),
    "dz/q_network.ckpt": (DZ + "danzero/q_network.ckpt", "a6f132e50e205709c0efdb1b550d935c5bfc313b21726b0e70e300b6cd7ea1a3"),
    "lm/LICENSE": (LM + "LICENSE", "b13d119e611ea2f65e71d9fd67897c64e405214fd0a0f522a688ac7c604d83b3"),
    "lm/model.py": (LM + "linux/danlm/model.py", "17065b8df972332b83f74b721c9c386cf91e86548889e6aa58b8c7ae76c3000b"),
    "lm/encoder.py": (LM + "linux/danlm/encoder.py", "b047657ddbed7ef97d9ca9dfc295bee88d5857329cfbdb621b1280236fba22de"),
    "lm/reference.json": (LM + "linux/tests/reference.json", "a4430fad195fdd8d3f8004d97705747b1c9c4dc9c2ce4bda3a457b5a1e903a17"),
    "lm/dansformer_v1_best_eval.pt": (LM + "ckpts/DanLM_v1/dansformer_v1_best_eval.pt",
                                      "5341d7316bac1ead4098c796ea03f7e38fb47f001cc647a52be3ed0d15cd7244"),
}
RANKS = "--23456789TJQKABR"
FACES = {c: "SHCD"[c % 4] + RANKS[c // 4] for c in range(8, 60)}
FACES.update({SMALL: "SB", BIG: "HR"})
KINDS = ("pass", "single", "pair", "triple", "house", "pairs", "triples", "straight",
         "bomb", "flush", "kings")
NAMES = ("PASS", "Single", "Pair", "Trips", "ThreeWithTwo", "ThreePair", "TwoTrips",
         "Straight", "Bomb", "StraightFlush", "Bomb")
CODES = {c: 13 * "HSCD".index(s[0]) + c // 4 - 2 for c, s in FACES.items() if c < SMALL}
CODES.update({SMALL: 52, BIG: 53})
INDEX = {c: 4 * (c // 4 - 2) + "HSCD".index(s[0]) for c, s in FACES.items() if c < SMALL}
INDEX.update({SMALL: 52, BIG: 53})


def verified(name, fetch=False):
    path = CACHE / name
    url, sha = FILES[name]
    if fetch and not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".part")
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--connect-timeout", "15", "--max-time", "600", "--retry", "2",
                        "https://raw.githubusercontent.com/" + url, "-o", str(temp)], check=True)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != sha:
            raise ValueError(f"invalid download: {name}")
        temp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"upstream digest mismatch: {name}")
    return path


@cache
def module(name):
    """Only the reviewed, hash-pinned Python files above, never native plugins."""
    path = verified(name)
    spec = importlib.util.spec_from_file_location("gd_research_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _message(m):
    return [NAMES[KINDS.index(m.kind)], RANKS[m.rank] if m.rank else "PASS",
            [FACES[c] for c in m.cards]]


class AI7:
    def __init__(self):
        self.solve = module("competition/mysolve.py").solve

    def __call__(self, obs):
        if len(obs.moves) == 1:
            return 0
        msg = dict(handCards=[FACES[c] for c in obs.hand], curRank=RANKS[obs.level],
                   greaterPos=obs.leader if obs.leader is not None else -1,
                   greaterAction=_message(obs.target) if obs.target else None,
                   publicInfo=[dict(rest=n) for n in obs.counts],
                   actionList=[_message(m) for m in obs.moves])
        return self.solve(msg, obs.seat ^ 2)


def _wild_flags(hand, level):
    """Match the published client0.proc_universal, including its window endpoints."""
    flags = [0] * 12
    if not hand[(level-2)*4]:
        return flags
    flags[0] = 1
    natural = [int(x > 0 and i != (level-2)*4) for i, x in enumerate(hand[:52])]
    flags[1] = int(any(sum(natural[start:start+20:4]) >= 4 for start in range(32)))
    freq = [sum(natural[i:i+4]) for i in range(0, 52, 4)]
    maximum = max(1, min(6, max(freq)))
    flags[8-maximum:8] = [1] * maximum
    flags[8] = int(all(freq[-4:]))
    for x, y in zip(freq, freq[1:]):
        if min(x, y) == 2 and max(x, y) >= 3:
            flags[9] = 1
        if x == y == 2:
            flags[11] = 1
    flags[10] = int(any(min(freq[i:i+3]) == 1 and sorted(freq[i:i+3])[1] >= 2
                        for i in range(11)))
    return flags


class DanZero:
    """567 → 5 x 512 tanh → Q. This is the DMC, NOT the additional PPO."""
    def __init__(self):
        import numpy as np
        self.np = np
        data = verified("dz/q_network.ckpt").read_bytes()
        # Extract the twelve raw contiguous arrays, without unpickling a model.
        chunks = [raw for op, raw, _ in pickletools.genops(data)
                  if op.name in ("BINBYTES", "SHORT_BINBYTES") and len(raw) >= 4]
        shapes = [(567, 512), (512,)] + [(512, 512), (512,)] * 4 + [(512, 1), (1,)]
        arrays = [np.frombuffer(raw, dtype="<f4").reshape(shape)
                  for raw, shape in zip(chunks, shapes, strict=True)]
        self.layers = list(zip(arrays[::2], arrays[1::2]))
        self.eye = np.eye(28, dtype=np.float32)

    def features(self, obs):
        np = self.np
        played = np.zeros((4, 54), dtype=np.float32)
        hand = np.zeros(54, dtype=np.float32)
        for c in obs.hand:
            hand[INDEX[c]] += 1
        mate = obs.seat ^ 2
        previous = (obs.seat-1) % 4

        def last_card(player):
            if obs.history and (obs.counts[player] or (player == previous and obs.history[-1][0] == previous)):
                for seat, move in reversed(obs.history):
                    if seat == player:
                        v = np.zeros(54, dtype=np.float32)
                        for c in move.cards:
                            v[INDEX[c]] += 1
                        return v
            return -np.ones(54, dtype=np.float32)

        for seat, m in obs.history:
            for c in m.cards:
                played[seat, INDEX[c]] += 1
        unseen = 2 - hand - played.sum(axis=0)
        others = [(obs.seat+i) % 4 for i in (1, 2, 3)]
        last = last_card(previous)
        if obs.history and obs.history[-1][0] != previous and obs.counts[previous]:
            last = np.zeros(54, dtype=np.float32)  # skipped live seat on wind
        rank = self.eye[obs.level-2, :13]
        vec = np.concatenate([hand, _wild_flags(hand, obs.level), unseen, last, last_card(mate),
                              *(played[p] for p in others), *(self.eye[obs.counts[p]] for p in others),
                              rank, rank, rank])
        rows = np.zeros((len(obs.moves), 567), dtype=np.float32)
        rows[:, :513] = vec
        for i, move in enumerate(obs.moves):
            for c in move.cards:
                rows[i, 513 + INDEX[c]] += 1
        return rows

    def __call__(self, obs):
        if len(obs.moves) == 1:
            return 0
        x = self.features(obs)
        for w, b in self.layers[:-1]:
            x = self.np.tanh(x @ w + b)
        w, b = self.layers[-1]
        return int((x @ w + b).argmax())


def _play(m):
    return [CODES[c] for c in m.cards], KINDS.index(m.kind), max(0, m.rank - 2)


class DanLM:
    """Run the published community inference path on GD108-v1's whole legal set."""
    def __init__(self):
        import torch
        import numpy as np
        self.torch = torch
        self.np = np
        torch.set_num_threads(1)
        verified("lm/LICENSE")
        self.encoder = module("lm/encoder.py")
        self.net = module("lm/model.py").Dansformer()
        data = torch.load(verified("lm/dansformer_v1_best_eval.pt"),
                          map_location="cpu", weights_only=True)
        self.net.load_state_dict(data["model"], strict=True)
        self.net.eval()

    def forward(self, tokens, feats):
        t = self.torch
        with t.inference_mode():
            q = self.net(t.tensor([tokens]), t.tensor([len(tokens)]),
                         t.as_tensor(feats, dtype=t.float32).reshape(1, -1, 134))
            return q[0].numpy()

    def tokens(self, obs):
        if obs.tribute or obs.resisted:
            raise ValueError("Only independent deals are supported in this benchmark")
        tk = self.encoder.DanTokenizer(obs.level-2, obs.seat)
        counts = [27] * 4
        for p, m in obs.history:
            counts[p] -= len(m.cards)
            faces, kind, rank = _play(m)
            tk.observe_play(p, faces, kind, rank, rest=counts)
        if tuple(counts) != obs.counts:
            raise ValueError("incomplete public history")
        return tk.decision_tokens()

    def inputs(self, obs):
        cards = self.encoder.card2array([CODES[c] for c in obs.hand])
        values = self.encoder.decision_feats([_play(m) for m in obs.moves], cards, False)
        return self.tokens(obs), values

    def __call__(self, obs):
        if len(obs.moves) == 1:
            return 0
        return int(self.forward(*self.inputs(obs)).argmax())

    def check(self):
        data = json.loads(verified("lm/reference.json").read_text())
        worst = 0.0
        for item in data["triples"]:
            result = self.forward(item["tokens"], item["feats"])
            error = float(self.np.max(abs(result - self.np.asarray(item["q"], dtype="float32"))))
            if error >= 1e-4 or result.argmax() != self.np.argmax(item["q"]):
                raise ValueError(f"DanLM Q fixture mismatch {item['dec']}")
            worst = max(error, worst)
        rev = {v: k for k, v in CODES.items()}
        differences = []
        for case in data["candidates"]:
            hand = tuple(sorted(rev[c] for c in case["hand"]))
            got = {(tuple(sorted(cards)), kind, k) for cards, kind, k in
                   map(_play, legal(hand, case["level"]+2))}
            ref = {(tuple(sorted(row["cards"])), row["ptype"], row["key"] or 0)
                   for row in case["expected_rows"]}
            if got != ref:
                differences.append((case["name"], len(got-ref), len(ref-got)))
        return dict(decisions=len(data["triples"]), max_abs_error=worst,
                    hands=len(data["candidates"]), candidate_differences=differences)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["fetch", "check"])
    cmd = p.parse_args().command
    for name in FILES:
        verified(name, fetch=cmd == "fetch")
    if cmd == "check":
        print(DanLM().check())
