"""128 pure-rule features for hypothetical opponent hands and public history.

The caller supplies physical, public-history-compatible hypotheses. Features
summarize choices, not learned likelihoods. No opponent or player network is
loaded. Empty histories and histories without an opponent card play map to the
same all-zero vector for every hypothesis.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import ctypes as C
import os
import shutil
import subprocess

import numpy as np
from pp45.engine import PASS, RANKS
from pp45.player import View

ROOT = Path(__file__).resolve().parent
D = 128
SCHEMA_VERSION = "public-rule-128-v1"
KINDS = ("single", "pair", "bomb", "straight", "pairs", "triple", "plane", "four", "pass")
_INDEX = {r: i for i, r in enumerate(RANKS)}
_UNIT = {r: 1 << (3*i) for i, r in enumerate(RANKS)}
H = C.c_uint64
I = C.c_int


class _Move(C.Structure):
    _fields_ = [("cards", H), ("kind", I), ("rank", I), ("n", I), ("k", I)]


_STRUCTURE = ("single_ranks", "pair_ranks", "triple_ranks", "bomb_ranks",
    "highest_rank", "lowest_rank", "K_A_2_cards", "longest_single_run", "straight_covered_ranks",
    "longest_pair_run", "heuristic_turns", "distinct_ranks", "largest_multiplicity", "rank_sum")
_EVENT = ("chosen_rank", "chosen_cards", "hand_count_before", "opposing_count", "turns_before",
    "turns_after", "excess_turns", "rank_above_lowest_same_family", "smaller_same_family_ranks",
    "higher_same_family_ranks", "split_pair_ranks", "split_triple_ranks", "split_bomb_ranks",
    "stranded_straight_ranks", "retained_K_A_2", "retained_bombs", "missed_direct_finish",
    "retained_singletons_below_observed_free_single", "minimum_rank_retained", "smaller_singles_retained",
    "residual_can_beat_chosen_family", "played_K_A_2", "split_group_ranks",
    "smaller_reply_and_split_group", "remainder_can_finish_on_free_lead", "smaller_reply_against_short_hand")
FEATURE_NAMES = tuple(
    [f"current_rank_{r}" for r in RANKS]
    + [f"initial_rank_{r}" for r in RANKS]
    + ["current_"+n for n in _STRUCTURE] + ["initial_"+n for n in _STRUCTURE]
    + ["lead_average_"+n for n in _EVENT] + ["reply_average_"+n for n in _EVENT]
    + ["last_kind_"+n for n in KINDS[:8]]
    + ["last_split_pair", "last_split_triple", "last_split_bomb", "last_missed_direct_finish",
       "last_smaller_same_family_ranks", "last_retained_singletons_below_observed_free_single"]
    + ["public_leads", "public_replies", "public_passes", "public_active_plays", "public_highest_free_single",
       "opponent_current_count", "own_current_count", "hypothesis_report_single_violations"])
assert len(FEATURE_NAMES) == D


def build():
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        raise RuntimeError("A C++17 compiler is required")
    source = ROOT / "posterior.cpp"
    key = sha256(source.read_bytes()).hexdigest()[:16]
    folder = ROOT / "cache"
    folder.mkdir(exist_ok=True)
    target = folder / ("posterior-"+key+".so")
    if not target.exists():
        temp = folder / ("posterior-"+key+"-"+str(os.getpid())+".so")
        try:
            subprocess.run([compiler, "-std=c++17", "-O3", "-ffp-contract=off", "-fvisibility=hidden",
                            "-shared", "-fPIC", str(source), "-o", str(temp)], check=True)
            temp.replace(target)
        finally:
            if temp.exists(): temp.unlink()
    return target


@lru_cache(maxsize=1)
def _library():
    lib = C.CDLL(str(build()))
    lib.posterior_features.argtypes = [H, I, I, C.POINTER(I), C.POINTER(_Move), I,
                                      C.POINTER(H), I, C.POINTER(C.c_float)]
    lib.posterior_features.restype = I
    return lib


@lru_cache(maxsize=65536)
def _pack(hand):
    try:
        return sum(_UNIT[r] for r in hand)
    except KeyError as error:
        raise ValueError("Unknown PP45 rank") from error


@lru_cache(maxsize=32768)
def _convert(move):
    if move == PASS:
        return _Move(0, 8, 0, 0, 0)
    n = len(move.cards)
    k = n if move.kind == "straight" else n//2 if move.kind == "pairs" else max(2,n//5) if move.kind == "plane" else 1
    return _Move(_pack(move.cards), KINDS.index(move.kind), _INDEX[move.rank], n, k)


@lru_cache(maxsize=4096)
def _history(history):
    n = len(history)
    actors = (I*n)(*(p for p, _ in history))
    moves = (_Move*n)(*(_convert(m) for _,m in history))
    return actors, moves


def features(view, hands):
    """Return float32 [hypotheses,128] features in FEATURE_NAMES order.

    Rank counts use /4. Structure and evidence counts use their documented
    denominators in posterior.cpp. Event evidence is averaged separately over
    free leads and replies. Missing event types remain zero. The 14 latest-event
    entries are eight kind indicators followed by six choice diagnostics.
    The turn feature is a grouping heuristic, not an optimal search result.

    Only complete PP45 histories are supported once an opponent play exists.
    The hypotheses must have view.opp_n cards and fit the unobserved stock.
    """
    if not isinstance(view, View):
        raise ValueError("Expected a public pp45.player.View")
    hands = tuple(hands)
    result = np.zeros((len(hands), D), dtype=np.float32)
    if not hands:
        return result
    if len(view.history) > 64:
        raise ValueError("PP45 history exceeds 64 actions")
    if not any(p != view.seat and m != PASS for p,m in view.history):
        return result
    actors, moves = _history(view.history)
    packed = (H*len(hands))(*(_pack(tuple(h)) for h in hands))
    found = _library().posterior_features(_pack(view.hand), view.opp_n, view.seat,
                    actors, moves, len(view.history), packed, len(hands),
                    result.ctypes.data_as(C.POINTER(C.c_float)))
    if found != len(hands):
        raise ValueError(f"Invalid complete public history or physical hypothesis ({found})")
    return result


if __name__ == "__main__":
    print(build(), SCHEMA_VERSION, D)
