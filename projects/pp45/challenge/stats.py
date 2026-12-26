"""Deal-paired statistics and referee replay for frozen two-seat challenges.

Python 3.12+ is required for Random.binomialvariate. Scores are from our policy's
perspective; left and bombs remain in physical seat order. A pair contains the
same seed twice, with our policy taking each seat once.
"""
from collections import Counter
from math import ceil, isfinite, sqrt
from random import Random
from statistics import fmean, stdev

from pp45.engine import deal, show

DRAWS = 20_000
BOOTSTRAP_SEED = 551311


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _int(value, name, low=None, high=None):
    _require(type(value) is int, name + " must be an integer")
    _require(low is None or value >= low, name + " below range")
    _require(high is None or value <= high, name + " above range")


def _check_pairs(pairs):
    _require(isinstance(pairs, list) and bool(pairs), "Expected a nonempty list of pairs")
    seeds = set()
    for i, pair in enumerate(pairs):
        _require(isinstance(pair, list) and len(pair) == 2, f"Pair {i} must have two games")
        for j, g in enumerate(pair):
            _require(isinstance(g, dict), f"Pair {i} game {j} must be an object")
            required = ("seed", "seat", "first", "winner", "score", "left", "bombs")
            _require(all(k in g for k in required), f"Pair {i} game {j} lacks fields")
            _int(g["seed"], "seed")
            for k in ("seat", "first", "winner"):
                _int(g[k], k, 0, 1)
            _int(g["score"], "score")
            for key in ("left", "bombs"):
                _require(isinstance(g[key], list) and len(g[key]) == 2, key + " needs two seats")
                for value in g[key]:
                    _int(value, key, 0, 15 if key == "left" else None)
            _require(g["left"][g["winner"]] == 0 and 1 <= g["left"][1-g["winner"]] <= 15,
                     f"Pair {i} has nonterminal or inconsistent winner")
        a,b = pair
        _require(a["seed"] == b["seed"] and a["first"] == b["first"],
                 f"Pair {i} changed cards or first seat")
        _require(sorted(g["seat"] for g in pair) == [0,1], f"Pair {i} lacks swapped seats")
        _require(a["seed"] not in seeds, f"Repeated seed {a['seed']}")
        seeds.add(a["seed"])


def sign_test(positive, negative):
    """Exact conditional two-sided binomial sign test, with ties discarded."""
    _int(positive, "positive", 0)
    _int(negative, "negative", 0)
    n = positive + negative
    if not n:
        return 1.0
    k = min(positive, negative)
    term = tail = 1
    for j in range(k):
        term = term * (n-j) // (j+1)
        tail += term
    return min(1.0, (2*tail)/(1 << n))


def bootstrap(values, *, draws=DRAWS, seed=BOOTSTRAP_SEED):
    """Ordinary paired bootstrap via sequential binomial histogram counts.

    This samples the multinomial counts of draws from the original empirical
    deal distribution. It has the same law as repeatedly drawing every deal
    index, while its cost depends on distinct observation values.
    """
    _require(bool(values), "No values for bootstrap")
    _int(draws, "draws", 40)
    _require(all(type(x) in (int,float) and isfinite(x) for x in values),
             "Bootstrap values must be finite real numbers")
    bins = sorted(Counter(values).items(), key=lambda item: (-item[1], item[0]))
    n = len(values)
    if len(bins) == 1:
        return [float(bins[0][0]), float(bins[0][0])]
    remaining = n
    plan = []
    for value,count in bins[:-1]:
        plan.append((value, count/remaining))
        remaining -= count
    rng = Random(seed)
    samples = []
    for _ in range(draws):
        left = n
        total = 0.0
        for value,prob in plan:
            k = rng.binomialvariate(left, prob)
            total += k*value
            left -= k
        samples.append((total + left*bins[-1][0])/n)
    samples.sort()
    # Match the original analysis.py percentile convention for 20,000 draws.
    low = max(0, ceil(.025*draws)-1)
    high = min(draws-1, int(.975*draws))
    return [samples[low], samples[high]]


def _metric(values, *, draws, seed):
    if not values:
        return dict(n=0, mean=None, ci95=None, se=None)
    return dict(n=len(values), mean=fmean(values),
                ci95=bootstrap(values,draws=draws,seed=seed),
                se=stdev(values)/sqrt(len(values)) if len(values)>1 else 0.0)


def _summary(pairs, *, draws, seed):
    if not pairs:
        return dict(deals=0,games=0,wins=0,losses=0,total_net=0,
                    win_rate=_metric([],draws=draws,seed=seed),
                    net=_metric([],draws=draws,seed=seed), passed=False)
    win = [sum(g["winner"] == g["seat"] for g in pair)/2 for pair in pairs]
    net = [sum(g["score"] for g in pair)/2 for pair in pairs]
    wr = _metric(win,draws=draws,seed=seed)
    score = _metric(net,draws=draws,seed=seed)
    wins = int(2*sum(win))
    return dict(deals=len(pairs),games=2*len(pairs),wins=wins,losses=2*len(pairs)-wins,
                total_net=int(2*sum(net)),win_rate=wr,net=score,
                passed=wr["ci95"][0]>.5 and score["ci95"][0]>0)


def stats(pairs, *, draws=DRAWS, seed=BOOTSTRAP_SEED):
    """Return JSON-serializable results. Confidence intervals resample whole deals."""
    _check_pairs(pairs)
    result = _summary(pairs,draws=draws,seed=seed)
    win = [sum(g["winner"] == g["seat"] for g in pair) for pair in pairs]
    net = [sum(g["score"] for g in pair)/2 for pair in pairs]
    sweeps, swept = win.count(2), win.count(0)
    pos,neg = sum(x>0 for x in net),sum(x<0 for x in net)
    result["sign"] = dict(win_sweeps=sweeps,split_pairs=win.count(1),loss_sweeps=swept,
                          p_two_sided=sign_test(sweeps,swept),
                          net_positive_pairs=pos,net_zero_pairs=net.count(0),
                          net_negative_pairs=neg,net_p_two_sided=sign_test(pos,neg))
    no_shut = [pair for pair in pairs if not any(15 in g["left"] for g in pair)]
    result["without_shutouts"] = _summary(no_shut,draws=draws,seed=seed)
    result["without_shutouts"]["removed_pairs"] = len(pairs)-len(no_shut)
    result["initiative"] = {}
    for first in (True,False):
        games = [next(g for g in pair if (g["seat"]==g["first"])==first) for pair in pairs]
        # Each shuffled deal contributes exactly one game to each initiative group.
        rates = [float(g["winner"]==g["seat"]) for g in games]
        scores = [g["score"] for g in games]
        result["initiative"]["first" if first else "second"] = dict(
            games=len(games),wins=int(sum(rates)),
            win_rate=_metric(rates,draws=draws,seed=seed),
            net=_metric(scores,draws=draws,seed=seed))
    result["shutouts"] = dict(
        ours=sum(g["left"][1-g["seat"]]==15 for pair in pairs for g in pair),
        opponent=sum(g["left"][g["seat"]]==15 for pair in pairs for g in pair))
    result["bombs"] = dict(
        ours=sum(g["bombs"][g["seat"]] for pair in pairs for g in pair),
        opponent=sum(g["bombs"][1-g["seat"]] for pair in pairs for g in pair))
    result["winner_with_negative_net_games"] = sum(
        (g["winner"]==g["seat"] and g["score"]<0)
        or (g["winner"]!=g["seat"] and g["score"]>0) for pair in pairs for g in pair)
    def extreme(index):
        remaining = [p for i,p in enumerate(pairs) if i!=index]
        return dict(seed=pairs[index][0]["seed"],net_contribution=2*net[index],
                    pair_mean_net=net[index],
                    mean_without=fmean(sum(g["score"] for g in p)/2 for p in remaining) if remaining else None,
                    win_rate_without=fmean(sum(g["winner"]==g["seat"] for g in p)/2
                                           for p in remaining) if remaining else None)
    result["largest_pair"] = extreme(max(range(len(net)),key=net.__getitem__))
    result["smallest_pair"] = extreme(min(range(len(net)),key=net.__getitem__))
    result["largest_absolute_pair"] = extreme(max(range(len(net)),key=lambda i:abs(net[i])))
    result["bootstrap"] = dict(unit="whole shuffled deal, both swapped-seat games",
                               draws=draws,seed=seed,interval="percentile 95%")
    result["pass_criteria"] = dict(win_rate_lower_strictly_above=.5,
                                   mean_net_lower_strictly_above=0)
    return result


def compare(pairs_a, pairs_b, *, draws=DRAWS, seed=BOOTSTRAP_SEED):
    """Paired method differences, A minus B, on the exact same deal/seat set."""
    _check_pairs(pairs_a)
    _check_pairs(pairs_b)
    a = {p[0]["seed"]:p for p in pairs_a}
    b = {p[0]["seed"]:p for p in pairs_b}
    _require(a.keys()==b.keys(),"Method comparison needs the same seed set")
    wins,scores = [],[]
    for key in sorted(a):
        aa = sorted(a[key],key=lambda g:g["seat"])
        bb = sorted(b[key],key=lambda g:g["seat"])
        _require(aa[0]["first"]==bb[0]["first"],"Method comparison changed initiative")
        wins.append(sum((x["winner"]==x["seat"])-(y["winner"]==y["seat"])
                        for x,y in zip(aa,bb))/2)
        scores.append(sum(x["score"]-y["score"] for x,y in zip(aa,bb))/2)
    return dict(deals=len(wins),direction="A minus B",
                win_rate=_metric(wins,draws=draws,seed=seed),
                net=_metric(scores,draws=draws,seed=seed))


def verify(pairs):
    """Replay every integer action from authoritative pp45.engine.deal(seed).

    Invalid records raise ValueError, including bool action indices, unfinished
    games, extra post-terminal actions and any mismatch in the final settlement.
    """
    _check_pairs(pairs)
    decisions = forced = 0
    for pair in pairs:
        for g in pair:
            s = deal(g["seed"])
            _require(s.turn==g["first"],f"Seed {g['seed']} first player differs")
            if "hands" in g:
                _require(g["hands"]==list(map(show,s.hands)),f"Seed {g['seed']} initial hands differ")
            _require(isinstance(g.get("steps"),list),"Missing integer steps list")
            for ply,index in enumerate(g["steps"]):
                _require(s.winner is None,f"Seed {g['seed']} has actions after terminal")
                actions = s.actions()
                _require(type(index) is int and 0<=index<len(actions),
                         f"Seed {g['seed']} invalid action at ply {ply+1}")
                if len(actions)==1:
                    forced += 1
                else:
                    decisions += 1
                s = s.play(actions[index])
            _require(s.winner is not None,f"Seed {g['seed']} unfinished replay")
            expected = dict(winner=s.winner,score=s.scores[g["seat"]],
                            left=list(map(len,s.hands)),bombs=list(s.bombs))
            for key,value in expected.items():
                _require(g[key]==value,f"Seed {g['seed']} replay mismatch in {key}")
    return dict(deals=len(pairs),games=2*len(pairs),model_or_policy_choices=decisions,
                forced=forced,actions=decisions+forced,verified=True)
