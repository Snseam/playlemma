"""Replay saved PP45 experiments offline. No model, network or subprocess calls.

The cache keys cover the model, effort and prompt. They are not signatures of
the model's reply. Replay establishes consistency, not remote provenance.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

from .arena import Player, batches, schedule
from .player import View, check_answer, position, prompt_for


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _unique(fields):
    result = {}
    for key, value in fields:
        _require(key not in result, f"duplicate JSON field {key}")
        result[key] = value
    return result


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)


def _same(actual, expected):
    # JSON distinguishes bool from int, but Python's True == 1.
    return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def _validate_call(event, key, player, views, fast):
    tag = f"call {key[:12]}"
    _require(isinstance(event, dict) and set(event) == {
        "player", "model", "prompt", "actions", "raw", "thread", "seconds", "errors", "usage"
    }, f"{tag}: invalid call fields")
    _require((event["player"], event["model"]) == (str(player), player.model),
             f"{tag}: wrong player or model")
    prompt = event["prompt"]
    _require(isinstance(prompt, str), f"{tag}: expected prompt text")
    digest = sha256(f"{player.model} {player.effort}\n{prompt}".encode()).hexdigest()
    _require(digest == key, f"{tag}: cache hash mismatch")
    if fast:
        # Even in fast mode, bind the ordered rows to their exact visible hands,
        # targets and public histories. Only feature computation is skipped.
        heads = [f"题{i} " + position(v, "v0").splitlines()[0] for i, v in enumerate(views)]
        _require([s for s in prompt.splitlines() if re.match(r"^题\d+ ", s)] == heads,
                 f"{tag}: view order mismatch")
    else:
        _require(prompt == prompt_for(views, player.version), f"{tag}: prompt/view mismatch")
    _require(isinstance(event["raw"], str), f"{tag}: raw reply missing")
    reply = json.loads(event["raw"], object_pairs_hook=_unique)
    ids = check_answer(reply, [len(v.actions) for v in views])
    _require(_same(event["actions"], ids), f"{tag}: raw/action mismatch")
    _require(isinstance(event["thread"], str) and event["thread"].strip(), f"{tag}: no thread")
    errors = event["errors"]
    _require(isinstance(errors, list) and len(errors) <= 2
             and all(isinstance(e, str) and len(e) <= 300 for e in errors),
             f"{tag}: invalid retry log")
    _require(isinstance(event["usage"], dict) and all(
        type(n) is int and n >= 0 for n in event["usage"].values()
    ), f"{tag}: invalid token counts")
    seconds = event["seconds"]
    _require(type(seconds) in (int, float) and isfinite(seconds) and seconds >= 0,
             f"{tag}: invalid duration")
    return ids


def audit(root: Path, fast: bool = False) -> dict[str, int]:
    """Rebuild the full schedule and each simultaneous wave from saved replies."""
    root = Path(root)
    config = _read(root / "config.json")
    records = _read(root / "games.json")
    _require(isinstance(config, dict) and set(config) == {
        "players", "seed", "deals", "batch", "models", "cli"
    }, "invalid config fields")
    _require(type(config["seed"]) is int and all(
        type(config[k]) is int and config[k] > 0 for k in ("deals", "batch")
    ), "invalid seed, deals or batch")
    _require(isinstance(config["players"], list) and all(
        isinstance(p, str) for p in config["players"]
    ), "invalid player list")
    players = [Player.parse(p) for p in config["players"]]
    n = len(players)
    _require(n >= 2 and n == len(set(players)) and list(map(str, players)) == config["players"],
             "invalid or duplicate players")
    _require(config["models"] == {p.name: p.model for p in players}, "model mapping mismatch")
    _require(isinstance(config["cli"], str) and config["cli"].strip(), "missing CLI version")
    _require(isinstance(records, list) and len(records) == n * (n - 1) * config["deals"],
             "missing or extra games in duplicate schedule")
    games = schedule(players, config["seed"], config["deals"])
    by_game = {}
    for i, (game, record) in enumerate(zip(games, records)):
        _require(isinstance(record, dict) and isinstance(record.get("moves"), list),
                 f"game {i}: malformed record")
        _require(game.seed == record.get("seed") and list(map(str, game.players)) == record.get("players"),
                 f"game {i}: wrong seed, pairing or seat swap")
        by_game[id(game)] = record

    used, threads = set(), set()
    decisions = retries = 0
    while (wave := list(batches(games, config["batch"]))):
        for player, batch in wave:
            _require(len({g.seed for g in batch}) == len(batch), "two views of one deal in batch")
            first = batch[0]
            recorded = by_game[id(first)]["moves"]
            _require(len(recorded) > len(first.steps), f"seed {first.seed}: missing decision")
            step = recorded[len(first.steps)]
            key = step.get("source") if isinstance(step, dict) else None
            _require(isinstance(key, str) and re.fullmatch(r"[0-9a-f]{64}", key),
                     f"seed {first.seed}: invalid source at ply {len(first.steps)}")
            event = _read(root / "calls" / f"{key}.json")
            ids = _validate_call(event, key, player, [View.from_state(g.state) for g in batch], fast)
            if key not in used:
                _require(event["thread"] not in threads, f"thread reused by {key[:12]}")
                threads.add(event["thread"])
                retries += len(event["errors"])
                used.add(key)
            for row, (game, choice) in enumerate(zip(batch, ids, strict=True)):
                game.advance(choice, key, row)
                decisions += 1

    forced = 0
    for game, actual in zip(games, records):
        expected = game.record()
        if not _same(actual, expected):
            fields = [k for k in set(actual) | set(expected)
                      if k not in actual or k not in expected or not _same(actual[k], expected[k])]
            raise ValueError(f"seed {game.seed}: replay mismatch in {sorted(fields)}")
        forced += sum(step["source"] == "forced" for step in game.steps)
    _require(used == {p.stem for p in (root / "calls").glob("*.json")}, "unreferenced call files")
    return dict(deals=len(games) // 2, games=len(games), calls=len(used), decisions=decisions,
                forced=forced, retries=retries)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directories", type=Path, nargs="+")
    ap.add_argument("--fast", action="store_true", help="skip full feature/prompt regeneration")
    args = ap.parse_args()
    for root in args.directories:
        try:
            counts = audit(root, fast=args.fast)
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
            ap.exit(1, f"{root}: FAIL {error}\n")
        print(f"{root}: OK {'fast' if args.fast else 'full'}", json.dumps(counts))


if __name__ == "__main__":
    main()
