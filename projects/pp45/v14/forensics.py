"""Reproduce the eleven adaptive changes using public-compatible hypotheses.

Actual hidden cards enter diagnostic targets only. Optional strong continuations
freeze both players after the inspected first move.
"""
from pathlib import Path
from dataclasses import replace
from hashlib import sha256
import argparse
import ctypes as C
import json
import time
import numpy as np

from pp45.engine import deal, show
from pp45.player import View, label
from league13.adaptive import Adaptive
from side_v13.league.matches import Extra
from side_v13.league.history import encode
from v13.evidence import read
from v13.ending import worlds
from gpu.sample_fast import sample_hands
from v11.policy import shortlist
from v12.deep import choose as deep

ROOT = Path(__file__).resolve().parents[1]
SIDE = ROOT / "side_v13/league"
TARGETS = (757052107, 757052191, 757052306)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def normalise(logits, physical=None):
    u = np.exp(logits - logits.max())
    weights = .02 + .98 * u / u.mean()
    if physical is not None:
        weights *= physical
    return weights / weights.sum()


def finish(state, seat, actor, opponent):
    while state.winner is None:
        view = View.from_state(state)
        choice = 0 if len(view.actions) == 1 else (actor(view) if state.turn == seat else opponent(view))
        state = state.play(view.actions[choice])
    return [state.scores[seat], int(state.winner == seat)]


def first_difference(a, b):
    state = deal(a["seed"])
    for ply, (old, new) in enumerate(zip(a["steps"], b["steps"])):
        if old != new:
            return state, ply, old, new
        state = state.play(state.actions()[old])
    raise AssertionError("Different journals without a differing action")


def outcomes(actor, view, ids, hands):
    if not actor.roller.lib.fast11_init(actor.light.ctypes.data_as(C.POINTER(C.c_float)), len(actor.light)):
        raise ValueError("Rollout initialization failed")
    return np.asarray(actor.roller.evaluate(view, ids, hands)).transpose(2, 0, 1)


def weighted_values(raw, weights, q):
    net = weights @ raw[:, :, 0]
    win = (1 + weights @ raw[:, :, 1]) / 2
    return net, win, net + 2 * q


def inspect_case(record, base, extra, strong=False):
    old_game, new_game = next((a, b) for a, b in zip(record["league-deep"], record["extra-deep"])
                              if a["steps"] != b["steps"])
    state, ply, old, new = first_difference(old_game, new_game)
    view = View.from_state(state)
    seat = old_game["seat"]
    assert state.turn == seat and len(view.hand) > 3 and view.opp_n in (2, 3)
    assert base(view) == old and extra(view) == new
    other_old = record["league-specialist"][seat]
    other_new = record["extra-specialist"][seat]
    second, second_ply, second_old, second_new = first_difference(other_old, other_new)
    assert second == state and (second_ply, second_old, second_new) == (ply, old, new)
    assert [old_game[k] for k in ("score", "winner")] == [other_old[k] for k in ("score", "winner")]
    assert [new_game[k] for k in ("score", "winner")] == [other_new[k] for k in ("score", "winner")]

    def revised(v):
        return extra(v) if len(v.hand) > 3 and v.opp_n in (2, 3) else base(v)

    old_logits = lambda x: .84 * x[:, :25] @ extra.beta["late"] + .12 * x[:, 25]
    new_logits = lambda x: x @ extra.coef
    truth = state.hands[1 - seat]
    ids = list(range(len(view.actions)))
    q = np.asarray(extra.root.infer(view, (), 0)[0])
    keep = shortlist(view, q, 6, .205, 0)
    result = dict(seed=old_game["seed"], seat=seat, ply=ply, own=show(view.hand),
                  hidden_diagnostic_only=show(truth), target=label(view.target) if view.target else None,
                  history=[[p, label(a)] for p, a in view.history], opponent_cards=view.opp_n,
                  old=label(view.actions[old]), new=label(view.actions[new]),
                  candidates=[label(view.actions[k]) for k in keep], root_scores=q[[old, new]].tolist(),
                  observed=[[old_game["score"], int(old_game["winner"] == seat)],
                            [new_game["score"], int(new_game["winner"] == seat)]],
                  same_origin_across_opponents=True)
    result["truth_fast"] = outcomes(extra, view, [old, new], [truth])[0].tolist()
    result["one_step_then_old"] = [finish(state.play(view.actions[k]), seat, base, deep) for k in (old, new)]
    result["one_step_then_new"] = [finish(state.play(view.actions[k]), seat, revised, deep) for k in (old, new)]
    # Prior bomb payments are a public constant omitted by the continuation kernel.
    result["public_bomb_score_offset"] = 10 * (view.bombs[0] - view.bombs[1])

    sampled = sample_hands(view.hand, view.opp_n, view.history, view.seat, 576)
    unique, inverse = np.unique(np.asarray(sampled), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    unique = list(map(tuple, unique.tolist()))
    x = encode(view, unique)
    raw = outcomes(extra, view, ids, unique)
    sample_report = dict(worlds=len(sampled), unique=len(unique))
    for name, logits in (("old", old_logits), ("new", new_logits)):
        z = logits(x)
        u = np.exp(z - z.max())
        weights = (.02 + .98 * u / u.mean())[inverse]
        weights /= weights.sum()
        net, win, utility = weighted_values(raw[inverse], weights, q)
        sample_report[name] = dict(net=net[[old, new]].tolist(), win=win[[old, new]].tolist(),
                                   utility=utility[[old, new]].tolist(),
                                   best_all=label(view.actions[int(utility.argmax())]),
                                   best_in_candidates=label(view.actions[max(keep, key=lambda k: utility[k])]))
    result["sampled"] = sample_report

    hands, counts = zip(*worlds(view))
    counts = np.asarray(counts, float)
    physical = counts / counts.sum()
    x = encode(view, hands)
    raw = outcomes(extra, view, ids, hands)
    truth_index = hands.index(truth)
    exact = dict(support=len(hands), physical_mass=int(counts.sum()), prior_truth=float(physical[truth_index]))
    weights_by_name = {}
    for name, logits in (("old", old_logits), ("new", new_logits)):
        weights = normalise(logits(x), physical)
        weights_by_name[name] = weights
        net, win, utility = weighted_values(raw, weights, q)
        tails = {}
        for k in (old, new):
            values = raw[:, k, 0]
            tails[label(view.actions[k])] = {str(int(value)): float(weights[values == value].sum())
                                             for value in np.unique(values)}
        exact[name] = dict(truth_probability=float(weights[truth_index]), net=net[[old, new]].tolist(),
                           win=win[[old, new]].tolist(), utility=utility[[old, new]].tolist(),
                           best_all=label(view.actions[int(utility.argmax())]), tails=tails)
    exact["posterior_tv"] = float(np.abs(weights_by_name["old"] - weights_by_name["new"]).sum() / 2)
    exact["top_hands"] = [dict(hand=show(hands[k]), old=float(weights_by_name["old"][k]),
                                new=float(weights_by_name["new"][k]), fast=raw[k, [old, new]].tolist())
                          for k in np.argsort(-weights_by_name["new"])[:12]]
    result["enumerated"] = exact

    if strong:
        begin = time.monotonic()
        continuation = []
        for hand in hands:
            hidden_hands = (view.hand, hand) if seat == 0 else (hand, view.hand)
            hypothetical = replace(state, hands=hidden_hands)
            continuation.append([finish(hypothetical.play(view.actions[k]), seat, base, deep) for k in (old, new)])
        continuation = np.asarray(continuation)
        report = dict(seconds=time.monotonic() - begin)
        for name, weights in weights_by_name.items():
            report[name] = dict(net=(weights @ continuation[:, :, 0]).tolist(),
                                win=(weights @ continuation[:, :, 1]).tolist(),
                                fast_net_error=(weights @ (continuation[:, :, 0] - raw[:, [old, new], 0])).tolist(),
                                fast_net_error_after_public_bombs=(weights @ (continuation[:, :, 0]
                                    - raw[:, [old, new], 0] - result["public_bomb_score_offset"])).tolist())
        result["frozen_strong_continuation"] = report
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strong", action="store_true")
    args = parser.parse_args()
    base = Adaptive("safe")
    extra = Extra()
    extra.coef = np.asarray(read(SIDE / "robust.json")["weights"])
    records = [json.loads(line) for line in (SIDE / "adaptive.jsonl").open()]
    assert len(records) == 1024
    changed = [r for r in records if r["league-deep"] != r["extra-deep"]]
    assert len(changed) == 11
    cases = [inspect_case(r, base, extra, strong=args.strong and r["league-deep"][0]["seed"] in TARGETS)
             for r in changed]
    score_delta = sum(sum(b["score"] - a["score"] for a, b in zip(r["league-deep"], r["extra-deep"])) for r in changed)
    win_delta = sum(sum(int(b["winner"] == b["seat"]) - int(a["winner"] == a["seat"])
                        for a, b in zip(r["league-deep"], r["extra-deep"])) for r in changed)
    assert (score_delta, win_delta) == (-6, 1)
    sources = {str((SIDE / name).relative_to(ROOT)): digest(SIDE / name) for name in
               ("adaptive.jsonl", "adaptive-plan.json", "robust.json", "fixed.json")}
    for name in ("v14/forensics.py", "side_v13/league/matches.py", "side_v13/league/history.py",
                 "league13/adaptive.py", "league13/player.py", "league13/encode.py",
                 "league13_data/safe.npz", "v13/compact.py", "v13_data/weights.json",
                 "v13_data/fast/best.npz", "v12_data/imit/e7.bin", "v12_data/roller/e11.bin"):
        path = ROOT / name
        if path.exists():
            sources[name] = digest(path)
    output = dict(sources=sources, cases=cases,
                  summary=dict(changed_deals=11, score_delta_per_opponent=score_delta,
                               win_delta_per_opponent=win_delta,
                               score_changed_deals=sum(c["observed"][0][0] != c["observed"][1][0] for c in cases),
                               both_opponents_share_all_first_differences=True,
                               shortlist_misses=sum(c["sampled"][name]["best_all"] != c["sampled"][name]["best_in_candidates"]
                                                    for c in cases for name in ("old", "new")),
                               new_choice_reverts_under_enumeration=[c["seed"] for c in cases if c["enumerated"]["new"]["best_all"] == c["old"]],
                               old_choice_changes_under_enumeration=[c["seed"] for c in cases if c["enumerated"]["old"]["best_all"] == c["new"]]),
                  limitations=["Selected changed deals are diagnostic, not an unbiased test.",
                               "Strong continuation freezes our old actor and the deep opponent.",
                               "Exact enumeration removes sampling error, not continuation or posterior bias.",
                               "The uniform floor is normalized over enumerated rank support before physical multiplicity.",
                               "Truth enters diagnostic labels only."])
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
