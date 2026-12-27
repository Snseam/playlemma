"""Optional parity check with the reviewed numeric feature functions at two pinned revisions."""
import ast
from collections import Counter
from hashlib import sha256
import json
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np

from benchmarks.doudizhu import douzero, residual
from benchmarks.doudizhu.weights import CACHE
from projects.doudizhu.rules import DECK, TRUMPS, deal, remove

SOURCES = (
    ("kwai_env.py", "kwai/DouZero/718a5c920bf3361e34178a38f3b80458e176b351/douzero/env/env.py",
     "43012a3b7672e054b81212dc5b2456b7648ad1d46ebb1217363d897f74233330"),
    ("alpha-env_res.py", f"RuBP17/AlphaDou/{residual.REVISION}/douzero/env/env_res.py",
     "12ab2e27bbf33defbee8a5cd043369aae0cd80dd55226d61bea98e1485dd4094"),
)
RANKS = (*range(3, 15), 17, 20, 30)


def _encoder(name, path, digest):
    file = CACHE / name
    if not file.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with urlopen("https://raw.githubusercontent.com/" + path, timeout=20) as stream:
            data = stream.read(50000)
        if sha256(data).hexdigest() != digest:
            raise ValueError("changed reference file")
        file.write_bytes(data)
    source = file.read_bytes()
    if sha256(source).hexdigest() != digest:
        raise ValueError("changed reference file")
    # No training classes, imports, environment constructors, pickle or native modules.
    functions = {"_get_one_hot_array", "_cards2array", "_action_seq_list2array",
                 "_process_action_seq", "_get_one_hot_bomb", "get_obs", "_get_obs_resnet",
                 "_get_obs_landlord", "_get_obs_landlord_up", "_get_obs_landlord_down"}
    module = ast.parse(source)
    module.body = [node for node in module.body if isinstance(node, ast.FunctionDef)
                   and node.name in functions]
    env = dict(Counter=Counter, np=np, Card2Column={r: i for i, r in enumerate(RANKS[:13])},
               NumOnes2Array={n: np.array([1] * n + [0] * (4 - n)) for n in range(5)},
               __builtins__={"len": len, "range": range, "enumerate": enumerate, "int": int})
    exec(compile(module, name, "exec"), env)
    return env


def _public_inputs(v):
    def card_list(hand):
        return [RANKS[i] for i in hand]

    def who(i):
        return douzero.ROLES[(i - v.landlord) % 3]

    seq = [(who(p), card_list(m.cards)) for p, m in v.history if m.kind != "bid"]
    left = remove(DECK, v.hand)
    bottom = card_list(v.bottom)
    for p, m in v.history:
        left = remove(left, m.cards)
        if p == v.landlord:
            for card in card_list(m.cards):
                if card in bottom:
                    bottom.remove(card)
    return SimpleNamespace(
        player_position=who(v.seat), player_hand_cards=card_list(v.hand), other_hand_cards=card_list(left),
        legal_actions=[card_list(m.cards) for m in v.actions], card_play_action_seq=seq,
        last_move=card_list(v.target.cards) if v.target else [],
        last_move_dict={r: next((m for seat, m in reversed(seq) if seat == r), []) for r in douzero.ROLES},
        num_cards_left_dict={who(i): v.counts[i] for i in range(3)},
        played_cards={r: [x for seat, cards in seq if seat == r for x in cards] for r in douzero.ROLES},
        bomb_num=sum(m.kind in TRUMPS for _, m in v.history),
        three_landlord_cards=bottom,
        # The upstream ResNet function computes an unused list. Never give it private cards.
        all_handcards={r: [] for r in douzero.ROLES})


def verify():
    base, res = [_encoder(*src) for src in SOURCES]
    counts = Counter()
    for seed in range(480001, 480009):
        state = deal(seed).step(3)
        while state.turn is not None:
            v = state.actor()
            info = _public_inputs(v)
            role, z, x = residual.observation(v, range(len(v.actions)))
            oracle = res["_get_obs_resnet"](info, role)
            np.testing.assert_array_equal(oracle["z_batch"], z)
            np.testing.assert_array_equal(oracle["x_batch"], np.repeat(x[None], len(z), axis=0))
            info.card_play_action_seq = [move for _, move in info.card_play_action_seq]
            oracle = base["get_obs"](info)
            role, z, x = douzero.observation(v)
            np.testing.assert_array_equal(oracle["x_batch"], x)
            np.testing.assert_array_equal(oracle["z_batch"], np.repeat(z[None], len(x), axis=0))
            state = state.step(douzero.choose(v, "ADP"))
            counts[role] += 1
            counts["actions"] += len(v.actions)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    verify()
