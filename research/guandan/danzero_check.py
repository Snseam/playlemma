"""Compare every feature column with the pinned upstream pure client routines."""
import ast
import json
from functools import reduce
from types import SimpleNamespace

import numpy as np

from benchmarks.guandan.frontier.external import DanZero, RANKS, FACES, verified, module, _message
from engines.guandan.policy import choose
from projects.guandan.game import deal


def reference():
    # Extract the two pure methods and the play-notification branch only.
    # The original client also has socket, filesystem and command-line code.
    util = module("dz/util.py")
    symbols = dict(np=np, reduce=reduce, card2array=util.card2array, card2num=util.card2num,
                   RANK={s: i+1 for i, s in enumerate(RANKS[2:15])})
    tree = ast.parse(verified("dz/client0.py").read_text())
    definitions = {f.name: f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)}
    play = definitions["received_message"]
    notify = play.body[1].body[0].orelse[0].orelse[0]
    if not isinstance(notify, ast.If) or "'play'" not in ast.unparse(notify.test):
        raise ValueError("published notification handler changed")
    play.body = notify.body
    for f in ("_get_one_hot_array", "proc_universal", "prepare", "received_message"):
        exec(compile(ast.Module(body=[definitions[f]], type_ignores=[]), "pinned-client", "exec"), symbols)
    return symbols


def check():
    model = DanZero()
    funcs = reference()
    n = rows = 0
    errors = []
    for seed in range(84400201, 84400214):
        state = deal(seed, 2 + seed - 84400201)
        clients = [SimpleNamespace(mypos=i, history_action={s: [] for s in range(4)},
                                   action_seq=[], action_order=[], remaining={s: 27 for s in range(4)},
                                   other_left_hands=[2] * 54, flag=0, over=[])
                   for i in range(4)]
        for c in clients:
            c.proc_universal = lambda h, r: funcs["proc_universal"](None, h, r)
        while state.turn is not None:
            obs = state.observe()
            client = clients[obs.seat]
            rank = RANKS[obs.level]
            msg = dict(handCards=[FACES[c] for c in obs.hand], curRank=rank, selfRank=rank,
                       oppoRank=rank, indexRange=len(obs.moves)-1, actionList=list(map(_message, obs.moves)))
            if client.flag == 0:
                for code in funcs["card2num"](msg["handCards"]):
                    client.other_left_hands[code] -= 1
                client.flag = 1
            if len(obs.order) < 2 or obs.order[0] % 2 != obs.order[1] % 2:
                expected = funcs["prepare"](client, msg)["x_batch"]
                got = model.features(obs)
                if not np.array_equal(expected, got):
                    errors.append((seed, len(obs.history), int(np.where(expected != got)[1][0]),
                                   obs.order, obs.seat, [p for p, _ in obs.history[-3:]]))
                n += 1
                rows += len(expected)
            idx = choose(obs)
            for c in clients:
                funcs["received_message"](c, dict(curPos=obs.seat, curAction=msg["actionList"][idx]))
            state = state.play(idx)
    return dict(decisions=n, rows=rows, mismatches=len(errors), examples=errors[:4])


if __name__ == "__main__":
    result = check()
    print(json.dumps(result))
    if result["mismatches"]:
        raise ValueError("mismatched DanZero inputs")
