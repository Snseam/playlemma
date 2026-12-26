"""Learn a legal-action behavior model and reweight publicly consistent hidden hands.

All inference features use the acting player's own cards and public card counts.
Fitted parameters come from phase-one data, split by whole shuffled deal.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from math import exp, log, sqrt, isfinite
from pathlib import Path
from random import Random
from statistics import fmean
import argparse
import json
import time

from pp45.engine import DECK, PASS, Hand, Move, State, deal, legal, remove
from pp45.player import View
from pp45.belief import sample_hands
from pp45.arena import save

BASE = Path(__file__).resolve().parent.parent
MODEL_FILE = BASE / "phase2_data" / "opponent_model.json"
KINDS = ("single", "pair", "triple", "straight", "pairs", "plane", "four", "bomb")
NAMES = (
    "cards", "rank", "finish", "bomb", "broken_bomb", "broken_triple", "broken_pair",
    "spent_high", "singletons_left", "pairs_left", "triples_left", "bombs_left",
    "distinct_left", "max_left", "consecutive_links_left", "new_singleton",
    "cards_urgent", "rank_urgent", "bomb_urgent", "cards_lead", "rank_lead",
    "bomb_lead", "cards_above_opponent", "leads_to_one_group",
    *KINDS,
)


@lru_cache(maxsize=100000)
def _shape(hand: Hand):
    c = Counter(hand)
    ranks = sorted(c)
    links = sum(r + 1 in c for r in ranks if r < 14)
    # Count-based grouping is intentionally cheap enough for candidate histories.
    return (sum(v == 1 for v in c.values()) / 10,
            sum(v == 2 for v in c.values()) / 6,
            sum(v == 3 for v in c.values()) / 4,
            sum(v == 4 for v in c.values()) / 3,
            len(c) / 10,
            (max(hand) / 16 if hand else 0),
            links / 10)


@lru_cache(maxsize=150000)
def features(hand: Hand, opp_n: int, target: Move | None, move: Move):
    left = remove(hand, move.cards)
    c = Counter(hand)
    rem = Counter(left)
    used = Counter(move.cards)
    broken = [sum(c[r] == n and 0 < used[r] < n for r in used) for n in (4, 3, 2)]
    lost = sum(max(0, r-11) for r in move.cards) / 10
    spill = sum(rem[r] == 1 and c[r] >= 2 for r in used) / 4
    n = len(move.cards) / 10
    rank = move.rank / 16
    urgent = opp_n <= 3
    lead = target is None
    one_group = len(left) == 1 or (bool(left) and len(set(left)) == 1)
    return (n, rank, float(not left), float(move.kind == "bomb"), *broken, lost,
            *_shape(left), spill, n*urgent, rank*urgent,
            float(move.kind == "bomb")*urgent, n*lead, rank*lead,
            float(move.kind == "bomb")*lead,
            float(len(move.cards) > opp_n), float(one_group),
            *(float(move.kind == k) for k in KINDS))


def _softmax(rows, weights):
    logits = [sum(a*b for a,b in zip(row, weights)) for row in rows]
    high = max(logits)
    vals = [exp(x-high) for x in logits]
    total = sum(vals)
    return [v/total for v in vals]


def probabilities(hand, opp_n, target, weights=None):
    moves = legal(hand, opp_n, target)
    if not moves:
        return moves, ()
    if len(moves) == 1:
        return moves, (1.0,)
    fitted = load_model() if weights is None else weights
    rows = [features(hand, opp_n, target, m) for m in moves]
    raw = _softmax(rows, fitted)
    # A player can deviate from the fitted preference. Keep every legal action possible.
    smooth = 0.10
    return moves, tuple((1-smooth)*p + smooth/len(moves) for p in raw)


@lru_cache(maxsize=1)
def model_document():
    model = json.loads(MODEL_FILE.read_text())
    if model["feature_names"] != list(NAMES) or len(model["weights"]) != len(NAMES):
        raise ValueError("Behavior model has a different feature schema")
    if not all(isfinite(x) for x in model["weights"]):
        raise ValueError("Nonfinite behavior weight")
    return model


def load_model():
    return tuple(model_document()["weights"])


def _history_log_likelihood(view: View, candidate: Hand, weights):
    """Rebuild both initial hands from this view, then score opponent actions only."""
    if len(candidate) != view.opp_n or tuple(sorted(candidate)) != candidate:
        return float("-inf")
    me = view.seat
    hands = [None, None]
    hands[me] = tuple(sorted(view.hand + tuple(c for p,m in view.history if p == me for c in m.cards)))
    hands[1-me] = tuple(sorted(candidate + tuple(c for p,m in view.history if p != me for c in m.cards)))
    if not Counter(hands[0] + hands[1]) <= Counter(DECK):
        return float("-inf")
    if len(hands[0]) > 15 or len(hands[1]) > 15:
        return float("-inf")
    target = None
    logp = 0.0
    expected = view.history[0][0] if view.history else view.seat
    for p, action in view.history:
        if p not in (0, 1) or p != expected:
            return float("-inf")
        moves = legal(hands[p], len(hands[1-p]), target)
        if action not in moves:
            return float("-inf")
        if p != me and len(moves) > 1:
            _, probs = probabilities(hands[p], len(hands[1-p]), target, weights)
            logp += log(probs[moves.index(action)])
        hands[p] = remove(hands[p], action.cards)
        target = None if action == PASS else action
        expected = 1-p
    if (expected != view.seat or hands[me] != view.hand
            or hands[1-me] != candidate or target != view.target):
        return float("-inf")
    return logp


def posterior_weights(view: View, hands: tuple[Hand, ...]) -> tuple[float, ...]:
    """Smoothed importance weights in the input order, including repeated samples.

    Candidate samples already contain the physical combinatorial prior. Weight
    only the observed opponent's voluntary choices, with a fixed 0.35 power.
    An impossible candidate gets zero, even after smoothing. No valid candidate
    returns all zeros so callers can explicitly decline this estimate.
    """
    if not hands:
        return ()
    weights = load_model()
    logs = [_history_log_likelihood(view, h, weights) for h in hands]
    valid = [i for i,x in enumerate(logs) if isfinite(x)]
    if not valid:
        return (0.0,)*len(hands)
    top = max(logs[i] for i in valid)
    vals = [exp(.35*(x-top)) if isfinite(x) else 0.0 for x in logs]
    total = sum(vals)
    mixture = 0.25
    out = [(1-mixture)*x/total + (mixture/len(valid) if i in valid else 0)
           for i,x in enumerate(vals)]
    return tuple(out)


def _split(seed):
    digit = int(sha256(str(seed).encode()).hexdigest()[:8],16) % 5
    return "test" if digit == 0 else "validation" if digit == 1 else "train"


def dataset():
    """Read only the seven fixed phase-one experiments, never phase-two test games."""
    names = ("tiers", "improvement", "rollout", "holdout", "transfer", "league", "replication")
    rows = defaultdict(list)
    views = defaultdict(list)
    for name in names:
        games = json.loads((BASE/"experiments"/name/"games.json").read_text())
        for game in games:
            s = deal(game["seed"])
            split = _split(game["seed"])
            for step in game["moves"]:
                actions = s.actions()
                choice = step["choice"]
                if len(actions) > 1:
                    rows[split].append((tuple(features(s.hands[s.turn], len(s.hands[1-s.turn]), s.target, a)
                                              for a in actions), choice, game["players"][s.turn]))
                    # Last decision per side supplies a varied hidden-card assessment corpus.
                    views[split].append((game["seed"], View.from_state(s), s.hands[1-s.turn],
                                          actions[choice], game["players"][s.turn]))
                s = s.play(actions[choice])
            if list(s.scores) != game["scores"]:
                raise ValueError("Input match score failed replay")
    return rows, views


def loss(rows, weights):
    total = hit = uniform = 0
    groups = defaultdict(lambda: [0.,0,0])
    for x, y, player in rows:
        p = _softmax(x, weights)
        ll = -log(max(1e-300, .9*p[y] + .1/len(p)))
        correct = max(range(len(p)), key=p.__getitem__) == y
        total += ll
        hit += correct
        uniform += log(len(p))
        group = player.split("/")[1]
        groups[group][0] += ll
        groups[group][1] += correct
        groups[group][2] += 1
    return dict(n=len(rows), nll=total/len(rows), uniform_nll=uniform/len(rows),
                top1=hit/len(rows), uniform_random_top1=fmean(1/len(x) for x,_,_ in rows),
                by_version={k:dict(n=v[2],nll=v[0]/v[2],top1=v[1]/v[2]) for k,v in groups.items()})


def train(epochs=180):
    start=time.monotonic()
    rows, views=dataset()
    rng=Random(72024)
    w=[0.0]*len(NAMES)
    m=[0.0]*len(w)
    v=[0.0]*len(w)
    best, best_loss, curve = w[:],float("inf"),[]
    step=0
    for epoch in range(epochs):
        data=rows["train"][:]
        rng.shuffle(data)
        for offset in range(0,len(data),32):
            batch=data[offset:offset+32]
            grad=[0.0]*len(w)
            for x,y,_ in batch:
                p=_softmax(x,w)
                for j, f in enumerate(x):
                    d=p[j]-(j==y)
                    for k,a in enumerate(f):
                        grad[k]+=d*a/len(batch)
            step+=1
            for k in range(len(w)):
                g=grad[k]+.002*w[k]
                m[k]=.9*m[k]+.1*g
                v[k]=.999*v[k]+.001*g*g
                w[k]-=.025*(m[k]/(1-.9**step))/(sqrt(v[k]/(1-.999**step))+1e-8)
        if epoch%10==0 or epoch==epochs-1:
            val=loss(rows["validation"],w)
            curve.append(dict(epoch=epoch+1,validation_nll=val["nll"],
                              train_nll=loss(rows["train"],w)["nll"]))
            if val["nll"] < best_loss:
                best_loss=val["nll"];best=w[:]
    model=dict(feature_names=NAMES,weights=best,algorithm="linear legal-action softmax, Adam",
               action_smoothing=.10, posterior_temperature=.35, posterior_uniform_mixture=.25,
               split="SHA256(seed) first 32 bits mod5: 0 test, 1 validation, others train",
               selected_by="minimum validation NLL across saved ten-epoch checkpoints",
               epochs=epochs,training_seed=72024)
    save(MODEL_FILE,model)
    model_document.cache_clear()
    scores={part:loss(data,best) for part,data in rows.items()}
    belief=belief_evaluation(views["test"])
    seedsets={part:sorted({v[0] for v in vv}) for part,vv in views.items()}
    sources={name:sha256((BASE/'experiments'/name/'games.json').read_bytes()).hexdigest()
             for name in ('tiers','improvement','rollout','holdout','transfer','league','replication')}
    artifact=dict(metrics=scores,learning_curve=curve,belief=belief,
                  split_seeds=seedsets, source_game_sha256=sources,
                  seconds=round(time.monotonic()-start,3),
                  model_sha256=sha256(MODEL_FILE.read_bytes()).hexdigest(),
                  decisions_sha256=sha256(json.dumps({p:[(len(x),y,who) for x,y,who in rr]
                                                        for p,rr in rows.items()}).encode()).hexdigest())
    save(BASE/"phase2_data"/"opponent_metrics.json",artifact)
    return artifact


def belief_evaluation(items, limit=200):
    """Test observed-response probabilities with hidden hands used only as labels."""
    # One per shuffled deal, favor enough history to make a behavioral update meaningful.
    chosen={}
    for seed,view,truth,action,player in items:
        if len(view.history)>=4 and view.opp_n>=2 and len(action.cards)<len(view.hand):
            old=chosen.get(seed)
            if old is None or len(old[0].history)<len(view.history):
                chosen[seed]=(view,truth,action,player)
    pairs=[]
    for seed,(view,truth,action,player) in sorted(chosen.items())[:limit]:
        hands=sample_hands(view.hand,view.opp_n,view.history,view.seat,limit=96)
        if len(hands)<8:
            continue
        weights=posterior_weights(view,hands)
        if not sum(weights):
            continue
        rest=len(view.hand)-len(action.cards)
        if not rest:
            continue
        can=[legal(h,rest,action)!=(PASS,) for h in hands]
        event=legal(truth,rest,action)!=(PASS,)
        prior=fmean(can)
        post=sum(p*x for p,x in zip(weights,can))
        # Measure high-card counts too. These labels never enter model inference.
        true_high=sum(r>=13 for r in truth)
        high=[sum(r>=13 for r in h) for h in hands]
        before=fmean(high);after=sum(w*h for w,h in zip(weights,high))
        pairs.append(dict(seed=seed,opponent_n=view.opp_n,history=len(view.history),
                          player=player, samples=len(hands),
                          response_label=bool(event),prior_response=prior,posterior_response=post,
                          high_label=true_high,prior_high=before,posterior_high=after,
                          effective_samples=1/sum(w*w for w in weights)))
    def score(prefix):
        return dict(response_brier=fmean((r[prefix+"_response"]-r["response_label"])**2 for r in pairs),
                    high_count_mae=fmean(abs(r[prefix+"_high"]-r["high_label"]) for r in pairs))
    changes=[(r['posterior_response']-r['response_label'])**2
             -(r['prior_response']-r['response_label'])**2 for r in pairs]
    rng=Random(12773)
    draws=sorted(fmean(rng.choices(changes,k=len(changes))) for _ in range(5000)) if changes else []
    return dict(n=len(pairs),prior=score("prior") if pairs else None,
                posterior=score("posterior") if pairs else None,
                brier_change_95=[draws[125],draws[4875]] if draws else None,
                positions=pairs)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train",action="store_true")
    ap.add_argument("--epochs",type=int,default=180)
    args=ap.parse_args()
    if args.train:
        data=train(args.epochs)
    else:
        saved=json.loads((BASE/'phase2_data'/'opponent_metrics.json').read_text())
        if sha256(MODEL_FILE.read_bytes()).hexdigest()!=saved['model_sha256']:
            raise ValueError('Stored model hash differs')
        for name,digest in saved['source_game_sha256'].items():
            if sha256((BASE/'experiments'/name/'games.json').read_bytes()).hexdigest()!=digest:
                raise ValueError('Source match data changed: '+name)
        rows,views=dataset()
        data=dict(metrics={p:loss(rr,load_model()) for p,rr in rows.items()},
                  belief=belief_evaluation(views["test"]))
        if data['metrics']!=saved['metrics'] or data['belief']!=saved['belief']:
            raise ValueError('Recomputed held-out metrics differ')
        print('Saved model, sources, held-out actions and posterior diagnostics verified')
    print(json.dumps({k:v for k,v in data.items() if k in ("metrics","seconds","model_sha256")},indent=2))
    print("belief",json.dumps({k:v for k,v in data["belief"].items() if k!="positions"},indent=2))


if __name__=="__main__":
    main()
