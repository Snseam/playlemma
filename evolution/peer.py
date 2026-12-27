"""Play an explicitly named arena-v1 peer. No remote URLs from users or research feeds."""
import argparse
import json
from pathlib import Path
import re
import secrets
from time import time

from pp45.belief import sample_hands
from pp45.engine import Move, State, parse
from pp45.player import View

from . import ROOT, RULES, arena, policies, runtime, store
from .bot import Client


def require(ok):
    if not ok:
        raise ValueError("对端协议、授权或公开牌局不一致")


def public_view(turn):
    """Prove there is at least one legal completion before calling the native actor."""
    seat, v = turn["seat"], turn["view"]
    require(type(seat) is int and seat in (0,1) and len(v["history"]) <= 58)
    hand = parse(v["hand"])
    n = v["counts"][1-seat]
    require(type(n) is int and 1 <= n <= 15 and 1 <= len(hand) <= 15)
    history = tuple((p, Move(k, parse(cards), rank)) for p,k,cards,rank in v["history"])
    initial = [[],[]]
    initial[seat].extend(hand)
    for p, move in history:
        require(type(p) is int and p in (0,1) and type(move.rank) is int and 0 <= move.rank <= 16)
        initial[p].extend(move.cards)
    require(len(initial[seat]) == 15 and len(initial[1-seat]) + n == 15)
    worlds = sample_hands(hand,n,history,seat,16)
    require(bool(worlds))
    initial[1-seat].extend(worlds[0])
    state = State(tuple(tuple(sorted(cards)) for cards in initial), history[0][0] if history else seat)
    for p, move in history:
        require(state.turn == p and state.winner is None)
        state = state.play(move)
    require(state.turn == seat and state.winner is None)
    local = arena.frame(state,seat)
    require(store.encoded(local) == store.encoded({k:turn[k] for k in local}))
    return View.from_state(state)


def one(client, version, choose):
    challenge = client.call("challenges", dict(idempotency_key=secrets.token_hex(16),
                                                rules=RULES, version=version))
    mid = challenge["id"]
    require(isinstance(mid,str) and re.fullmatch("[0-9a-f]{32}",mid))
    require(challenge["protocol"] == "arena-v1" and challenge["rules"] == RULES
            and not any(challenge[k] for k in ("public","training","research","experimental","practice")))
    accepted = client.call(f"challenges/{mid}/accept", dict(rules=RULES, version=version))
    prefix = ()
    for _ in range(31):
        turn = client.call(f"matches/{mid}")
        require(turn["match_id"] == mid and turn["rules"] == RULES and turn["protocol"] == "arena-v1"
                and turn["version"] == accepted["version"] and turn["seat"] == accepted["seat"])
        if turn["type"] == "result":
            require(turn["status"] == "complete" and type(turn["net"]) is int
                    and -60 <= turn["net"] <= 60 and type(turn["win"]) is bool)
            return dict(id=mid, opponent=turn["version"], win=turn["win"], net=turn["net"])
        view = public_view(turn)
        require(turn["type"]=="turn" and view.history[:len(prefix)] == prefix
                and len(view.history) == len(prefix) + int(bool(prefix) or view.seat != accepted["first"]))
        answer = choose(view)
        prefix = view.history + ((view.seat, view.actions[answer]),)
        client.call(f"matches/{mid}/actions", dict(index=answer, revision=len(view.history),
                                                  turn_id=f"t-{len(view.history)}"))
    raise ValueError("超出单局手数上限")


def play(home, url, games):
    if type(games) is not int or not 1 <= games <= 20:
        raise ValueError("每次主动挑战限 1 至 20 局")
    client = Client(url)
    if (home/"STOP").exists():
        raise InterruptedError("STOP")
    policies.prepare()
    policy = runtime.status(home)["champion"]
    choose = runtime.load_policy(home,policy)
    name = policy[:32]
    registration = client.call("register", dict(name="PlayLemma",version=name,speed="slow",
                                                daily_limit=games, public=False, training=False,
                                                research=False, invites=False, experimental=False))
    client.token = registration["token"]
    require(isinstance(client.token,str) and re.fullmatch("[a-zA-Z0-9_-]{43}",client.token))
    rows = []
    for _ in range(games):
        if (home/"STOP").exists():
            break
        row = one(client, name, choose)
        record = dict(row, policy=policy, rules=RULES, at=time(), origin=store.digest(client.url),
                      verified=False)
        store.seal(home/"peers"/(store.digest([client.url,row["id"]])+".json"), record)
        rows.append(record)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path, default=ROOT/"evolution/cache/field")
    p.add_argument("--url", required=True, help="明确获许可的 arena-v1 服务地址")
    p.add_argument("--games", type=int, default=1)
    a = p.parse_args()
    print(json.dumps(play(a.home.resolve(),a.url,a.games),ensure_ascii=False,indent=2))
