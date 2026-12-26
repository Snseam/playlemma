"""Public-view policies. v2max is a separate control from live Codex V2."""
from pp45.belief import sample_hands
from pp45.engine import remove, PASS
from pp45.forecast import _rollout, _continue, estimates
from pp45.oracle import one_card_values
from .value import predictions, pick
from .opponent import posterior_weights
from .late import solve


def _max(scores):
    return max(range(len(scores)), key=scores.__getitem__)


def baseline(view):
    _, values = estimates(view)
    if not values:
        m = _continue(view.hand,view.opp_n,view.target,1)
        return view.actions.index(m), "v2-no-samples"
    return _max([values[m] for m in view.actions]), "v2max"


def weighted(view, hands):
    if not any(p != view.seat and m != PASS for p,m in view.history):
        return [1/len(hands)]*len(hands)
    weights = posterior_weights(view,hands)
    if sum(weights)<=0:
        raise ValueError("No publicly consistent rollout samples")
    return weights


def rank_actions(view, *, limit=48, shrink=.13, posterior=True, endgame=True):
    if view.opp_n == 1 and len(view.hand) <= 8:
        hands = sample_hands(view.hand,1,view.history,view.seat,limit)
        if hands:
            vals=one_card_values(view.hand,hands,view.target)
            return [vals[m] for m in view.actions], "one"
    if endgame and view.opp_n in (2,3) and len(view.hand)<=5:
        vals=solve(view)
        if vals:
            return [vals[m] for m in view.actions], "late"+str(view.opp_n)
    hands=sample_hands(view.hand,view.opp_n,view.history,view.seat,limit)
    net = predictions(view.hand,view.opp_n,view.target)
    if not hands:
        return list(net), "network-fallback"
    weights=weighted(view,hands) if posterior else [1/len(hands)]*len(hands)
    scores=[]
    for m in view.actions:
        rest = remove(view.hand,m.cards)
        if not rest:
            raw=(30 if view.opp_n==15 else view.opp_n)+10*(m.kind=="bomb")
        else:
            raw=-sum(w*_rollout(h,rest,m,i%2) for i,(h,w) in enumerate(zip(hands,weights,strict=True)))
        scores.append(raw)
    if shrink and all(len(a.cards)<len(view.hand) for a in view.actions):
        avg=sum(scores)/len(scores)
        for i,z in enumerate(net):
            scores[i]=(1-shrink)*scores[i]+shrink*(avg+z)
    return scores, "weighted" if posterior else "uniform"


def choose(view, policy):
    if len(view.actions) == 1:
        return 0,"forced"
    h,n,t=view.hand,view.opp_n,view.target
    if policy=="v2max":
        return baseline(view)
    if policy in ("net1","net2"):
        return view.actions.index(pick(h,n,t,int(policy[-1]))),policy
    if policy in ("style0","style1"):
        return view.actions.index(_continue(h,n,t,int(policy[-1]))),policy
    if policy=="v3":
        scores,mode=rank_actions(view)
    elif policy=="posterior":
        scores,mode=rank_actions(view,shrink=0)
    elif policy=="v3fast":
        scores,mode=rank_actions(view,limit=16,shrink=.24)
    elif policy=="v3uniform":
        scores,mode=rank_actions(view,posterior=False)
    elif policy.startswith(("v4","v5")):
        from .stronger import evaluate
        scores,mode=evaluate(view,policy)
    else:
        raise ValueError(policy)
    return _max(scores),mode
