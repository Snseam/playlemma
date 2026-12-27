"""Original PerfectDou CPython 3.7 codec + official ONNX models. Linux x86_64 only."""
import base64
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import zlib

import numpy as np

from benchmarks.doudizhu.douzero import ROLES
from benchmarks.doudizhu.open_weights import bundle, CACHE
from projects.doudizhu.rules import DECK, TRUMPS, remove

SYMBOLS = "3456789TJQKA2BR"
VALUES = (*range(3, 15), 17, 20, 30)


@lru_cache(maxsize=1)
def vocabulary():
    return frozenset(json.loads(bundle("specific_map.json")))


@lru_cache(maxsize=32768)
def supported(cards):
    return ("".join(SYMBOLS[i] for i in cards) or "pass") in vocabulary()


def observation(v):
    def cards(hand):
        return [VALUES[i] for i in hand]

    def who(seat):
        return ROLES[(seat - v.landlord) % 3]

    played = {role: [] for role in ROLES}
    last = {role: [] for role in ROLES}
    history, bottom = [], list(v.bottom)
    left, bombs, leader = remove(DECK, v.hand), 0, "landlord"
    for seat, move in v.history:
        if move.kind == "bid":
            continue
        role = who(seat)
        if move.cards:
            leader = role
        last[role] = cards(move.cards)
        played[role].extend(last[role])
        history.append(last[role])
        bombs += move.kind in TRUMPS
        left = remove(left, move.cards)
        if seat == v.landlord:
            for rank in move.cards:
                if rank in bottom:
                    bottom.remove(rank)
    return dict(player_position=who(v.seat), player_hand_cards=cards(v.hand),
                other_hand_cards=cards(left), legal_actions=[cards(m.cards) for m in v.actions],
                num_cards_left_dict={who(i): v.counts[i] for i in range(3)}, last_pid=leader,
                bomb_num=bombs, last_move=cards(v.target.cards) if v.target else [],
                last_two_moves=(history[::-1] + [[], []])[:2], last_move_dict=last,
                three_landlord_cards=cards(bottom), played_cards=played,
                card_play_action_seq=history, all_handcards={role: [] for role in ROLES})


@lru_cache(maxsize=3)
def model(role):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(bundle(f"baselines/perfectdou/{role}.onnx"),
                                opts, providers=["CPUExecutionProvider"])


class Codec:
    def __init__(self):
        root = CACHE / "legacy"
        env = {"PYTHONHOME": str(root / "usr"), "PYTHONPATH": str(root / "work"),
               "LD_LIBRARY_PATH": str(root / "usr/lib/x86_64-linux-gnu"),
               "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
               "PYTHONHASHSEED": "0", "LANG": "C.UTF-8"}
        self.process = subprocess.Popen([root / "usr/bin/python3.7", "-B", "-u",
                                         Path(__file__).with_name("codec") / "worker.py"],
                                        env=env, cwd=root / "work", stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE)
        if self.process.stdout.readline().strip() != b"ready":
            raise RuntimeError("PerfectDou reference encoder not ready")

    def send(self, data):
        self.process.stdin.write(data + b"\n")
        self.process.stdin.flush()
        result = self.process.stdout.readline().strip()
        if not result:
            raise ValueError("PerfectDou codec returned no result")
        return result

    def choose(self, v):
        if len(v.actions) == 1:
            return 0
        info = observation(v)
        stream = self.send(json.dumps(info, separators=(',', ':')).encode())
        x = np.frombuffer(zlib.decompress(base64.b64decode(stream, validate=True)), '<f4')[None]
        session = model(info["player_position"])
        scores = session.run(["action_logit"], {session.get_inputs()[0].name: x})[0]
        move = self.send(str(int(scores.argmax())).encode()).decode()
        hand = () if move == "pass" else tuple(sorted(SYMBOLS.index(r) for r in move))
        return [m.cards for m in v.actions].index(hand)

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            self.process.wait(timeout=4)
