"""Information-set search on the forced pass branch after an action."""
from pp45.engine import legal, remove, PASS
from pp45.forecast import _rollout
from pp45.belief import sample_hands
from .strategy import weighted, rank_actions
from .value import predictions


def _finish(m,count):
    return (30 if count==15 else count)+10*(m.kind=="bomb")


def _scored(hand,m,samples):
    """Return passive value and the unique observed 'pass' branch."""
    rest=remove(hand,m.cards)
    pts=pass_pts=0.
    passed=[]
    for h,w,style in samples:
        value=-_rollout(h,rest,m,style)
        pts+=value*w
        if legal(h,len(rest),m)==(PASS,):
            pass_pts+=value*w
            passed.append((h,w,style))
    return pts,m,pass_pts,passed


def _follow(hand, samples, depth, width):
    # Follow one common plan for the whole public observation.
    mass=sum(w for _,w,_ in samples)
    n=len(samples[0][0])
    ranked=[]
    for m in legal(hand,n):
        if m.cards==hand:
            ranked.append((_finish(m,n)*mass,m,0,[]))
        else:
            ranked.append(_scored(hand,m,samples))
    ranked.sort(key=lambda x:-x[0])
    best=ranked[0][0]
    if depth<=1:
        return best
    for est,m,prior,passed in ranked[:width]:
        if len(passed)<3:
            continue
        rest=remove(hand,m.cards)
        if len(rest)>7:
            continue
        next_val=_follow(rest,passed,depth-1,width)
        bonus=10*sum(w for _,w,_ in passed) if m.kind=="bomb" else 0
        best=max(best,est-prior+next_val+bonus)
    return best


def evaluate(view,policy):
    if policy not in ("v4","v4plain","v4wide","v4lite"):
        raise ValueError(policy)
    hand,n,t=view.hand,view.opp_n,view.target
    if (n==1 and len(hand)<=8) or (n in (2,3) and len(hand)<=5):
        return rank_actions(view,shrink=0)
    limit=80 if policy=="v4wide" else (32 if policy=="v4lite" else 48)
    hands=sample_hands(hand,n,view.history,view.seat,limit)
    if not hands:
        return list(predictions(hand,n,t)),"network-fallback"
    weights=weighted(view,hands) if policy!="v4plain" else [1/len(hands)]*len(hands)
    samples=tuple((h,w,i%2) for i,(h,w) in enumerate(zip(hands,weights,strict=True)) if w)
    details={}
    scores=[]
    for i,m in enumerate(view.actions):
        if m.cards==hand:
            scores.append(_finish(m,n))
        else:
            score,_,prior,passed=_scored(hand,m,samples)
            scores.append(score)
            if len(passed)>=3:
                details[i]=(prior,passed)
    order=sorted(details,key=lambda i:-scores[i])
    width=6 if policy!="v4lite" else 4
    best=max(scores)
    others=[i for i in order[width:] if scores[i]+(30 if n==15 else 12)*sum(w for _,w,_ in details[i][1])-details[i][0] > best]
    candidates=order[:width]+others[:3]
    for i in candidates:
        prior,passed=details[i]
        m=view.actions[i]
        rest=remove(hand,m.cards)
        mass=sum(w for _,w,_ in passed)
        if mass < .04:
            continue
        improved=_follow(rest,passed,2 if len(rest)<=10 else 1,2)
        if m.kind=="bomb":
            improved+=10*mass
        scores[i]+=min(.85,len(passed)/20)*max(0.,improved-prior)
    return scores,"pass-search"
