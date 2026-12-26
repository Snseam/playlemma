"""Multi-model duplicate-deal evaluation. Run from the project root with -m."""
from __future__ import annotations
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess
import time

from .engine import State, deal, show
from .player import View, check_answer, invoke, label, prompt_for

MODELS = {"luna": "gpt-6-luna", "sol": "gpt-6.2-sol", "astra": "gpt-6.3-astra"}


@dataclass(frozen=True)
class Player:
    name: str
    version: str
    effort: str = "low"

    @property
    def model(self):
        return MODELS[self.name]

    def __str__(self):
        return f"{self.name}/{self.version}/{self.effort}"

    @classmethod
    def parse(cls, text):
        p = cls(*text.split("/"))
        if p.name not in MODELS or p.version not in {"v0", "v1", "v2"} or p.effort not in ("low", "medium", "high"):
            raise ValueError("Expected luna|sol|astra/v0|v1|v2[/low|medium|high]")
        return p


def save(file: Path, data):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(file)


@dataclass
class Game:
    seed: int
    players: tuple[Player, Player]
    state: State = field(init=False)
    steps: list = field(default_factory=list)
    start: State = field(init=False)

    def __post_init__(self):
        self.state = self.start = deal(self.seed)

    def advance(self, index, source, row=None):
        s = self.state
        moves = s.actions()
        if not 0 <= index < len(moves):
            raise ValueError("bad index")
        move = moves[index]
        self.steps.append({"seat": s.turn, "choice": index, "move": label(move),
                           "legal": len(moves), "source": source, "row": row})
        self.state = s.play(move)

    def forced(self):
        while self.state.winner is None and len(self.state.actions()) == 1:
            self.advance(0, "forced")

    def record(self):
        s = self.state
        return {"seed": self.seed, "players": list(map(str, self.players)),
                "first": self.start.turn, "hands": list(map(show, self.start.hands)),
                "moves": self.steps, "winner": s.winner, "bombs": s.bombs,
                "left": list(map(show, s.hands)), "scores": s.scores}


def batches(games, max_batch):
    # No two views of a deal can occur in one model context, even at different plies.
    groups = defaultdict(list)
    for g in games:
        g.forced()
        if g.state.winner is None:
            groups[g.players[g.state.turn]].append(g)
    for p, group in groups.items():
        packs = []
        for game in group:
            for batch in packs:
                if len(batch) < max_batch and all(g.seed != game.seed for g in batch):
                    batch.append(game)
                    break
            else:
                packs.append([game])
        for batch in packs:
            yield p, batch


def query(p, games, root, retry=2):
    views = [View.from_state(g.state) for g in games]
    prompt = prompt_for(views, p.version)
    sizes = [len(v.actions) for v in views]
    key = hashlib.sha256((p.model + " " + p.effort + "\n" + prompt).encode()).hexdigest()
    file = root / "calls" / (key + ".json")
    if file.exists():
        event = json.loads(file.read_text())
        ids = check_answer(json.loads(event["raw"]), sizes)
        if event["prompt"] != prompt or event["actions"] != ids:
            raise ValueError("Cached response does not match this prompt")
        return ids, key
    errors = []
    for attempt in range(retry + 1):
        try:
            result = invoke(p.model, p.effort, prompt, sizes)
            result.update(player=str(p), model=p.model, prompt=prompt, errors=errors)
            save(file, result)
            print(f"{p} n={len(games)} time={result['seconds']}s retries={attempt} {key[:8]}", flush=True)
            return result["actions"], key
        except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            errors.append(str(exc)[:300])
            print(f"{p} {key[:8]} error {errors[-1]}", flush=True)
            if attempt < retry:
                time.sleep(2 ** attempt)
    raise RuntimeError("No legal model result. Cached batches retained. " + errors[-1])


def schedule(players, seed, count):
    # Each model pairing gets a disjoint block of deals. Seat swap keeps cards
    # and first player fixed, so each policy plays both sides of every deal.
    games = []
    for i, (a,b) in enumerate(combinations(players, 2)):
        for n in range(seed + count*i, seed + count*(i+1)):
            games.extend([Game(n,(a,b)),Game(n,(b,a))])
    return games


def play(games, root, max_batch=12, workers=3):
    root.mkdir(exist_ok=True, parents=True)
    (root / "calls").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        wave = 0
        while True:
            queue = list(batches(games, max_batch))
            if not queue:
                break
            wave += 1
            print(f"wave {wave}: {len(queue)} batches, {sum(len(g) for _,g in queue)} decisions",flush=True)
            todo = {pool.submit(query, p, group, root): group for p,group in queue}
            for task in as_completed(todo):
                ids, key = task.result()
                for j, (g,i) in enumerate(zip(todo[task], ids, strict=True)):
                    g.advance(i, key, j)
            save(root / "progress.json",{"wave":wave, "games":len(games),
                 "finished":sum(g.state.winner is not None for g in games)})
    records = [g.record() for g in games]
    save(root / "games.json", records)
    (root / "progress.json").unlink(missing_ok=True)
    return records


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("directory",type=Path)
    arg.add_argument("players",nargs="+",type=Player.parse)
    arg.add_argument("--seed",type=int,required=True)
    arg.add_argument("--deals",type=int,required=True,help="unique deals per pairing")
    arg.add_argument("--batch",type=int,default=12)
    arg.add_argument("--workers",type=int,default=3)
    args=arg.parse_args()
    if min(args.deals,args.batch,args.workers)<1 or len(set(args.players))!=len(args.players) or len(args.players)<2:
        arg.error("Use >=2 different players, positive deals, workers, batch")
    games=schedule(args.players,args.seed,args.deals)
    args.directory.mkdir(parents=True,exist_ok=True)
    config={"players": [str(p) for p in args.players],"seed": args.seed,
            "deals": args.deals,"batch": args.batch, "models": {p.name:p.model for p in args.players},
            "cli":subprocess.check_output(["codex","--version"], text=True).strip()}
    path=args.directory/"config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Different experiment. Use another directory")
    save(path,config)
    records=play(games,args.directory,args.batch,args.workers)
    for p in args.players:
        scores=[r["scores"][r["players"].index(str(p))] for r in records if str(p) in r["players"]]
        print(p, "games",len(scores),"net",sum(scores),"mean",round(sum(scores)/len(scores),3))

if __name__ == "__main__":
    main()
