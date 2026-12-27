"""Sufficient certificate of a strict maximin finish. No empirical hand probabilities."""
from dataclasses import dataclass

from engines.doudizhu.worlds import worlds
from projects.doudizhu.rules import Move, PASS, ROCKET, TRUMPS, beats, plays, remove, settle


@dataclass(frozen=True)
class Witness:
    owner: int
    trump: Move
    finish: int


def threat(state, finish):
    """One enemy owns the highest trump in this allocation and can close in <=2 moves."""
    v = state.actor()
    trumps = [(s,m) for s,hand in enumerate(state.hands) for m in plays(hand,"bomb")
              if m.kind in TRUMPS]
    if not trumps:
        return None
    enemy, high = max(trumps,key=lambda pair:(pair[1]==ROCKET,pair[1].rank))
    if v.allies(enemy,v.seat):
        return None
    rest = remove(state.hands[enemy],high.cards)
    if rest and not any(m.cards == rest for m in plays(rest)):
        return None
    between = (v.seat+1)%3
    if enemy != between and v.allies(v.seat,between):
        # Even the best cooperative teammate must not be able to go out first.
        hand = state.hands[between]
        if any(m.cards==hand for m in plays(hand)):
            return None
    if any(not beats(high,m) for i,m in enumerate(v.actions) if i!=finish):
        return None
    return Witness(enemy,high,finish)


def evidence(v):
    """Only the acting player's observation enters. Lack of proof means unknown."""
    if v.landlord is None or v.target is not None or sum(v.counts)-len(v.hand)>12:
        return
    finishes = [i for i,m in enumerate(v.actions) if m.cards==v.hand]
    if len(finishes)!=1 or len(v.actions)<2:
        return
    states,weights = worlds(v)
    for state,weight in zip(states.values(),weights,strict=True):
        witness = threat(state,finishes[0])
        if witness:
            yield witness,state,weight


def forced_finish(v):
    """A model may use the proved action, never a proposed unseen allocation."""
    return next((proof.finish for proof,_,_ in evidence(v)),None)


def verify(state, proof):
    """Independent referee enumeration, including every intervening teammate action."""
    actor = state.turn
    sign = 1 if actor==state.landlord else -1
    def value(g):
        return sign*settle(g)["scores"][g.landlord]

    outcomes = {}
    for i in range(len(state.actions())):
        g = state.step(i)
        if i == proof.finish:
            outcomes[i] = [value(g)]
            continue
        if g.turn == proof.owner:
            after = [g]
        elif (actor==state.landlord) == (g.turn==state.landlord):
            after = [g.step(j) for j in range(len(g.actions()))]
        else:
            after = [g.step(g.actions().index(PASS))]
        scores = []
        for turn in after:
            if turn.turn != proof.owner or proof.trump.kind not in TRUMPS:
                raise ArithmeticError("counterplay cannot reach the claimed trump")
            turn = turn.step(turn.actions().index(proof.trump))
            if turn.turn is not None:
                for _ in range(2):
                    if turn.actions() != (PASS,):
                        raise ArithmeticError("a higher trump is possible")
                    turn = turn.step(0)
                if turn.turn != proof.owner:
                    raise ArithmeticError("invalid leader")
                last = next(j for j,m in enumerate(turn.actions()) if m.cards==turn.hands[turn.turn])
                turn = turn.step(last)
            scores.append(value(turn))
        outcomes[i] = scores
    if min(outcomes[proof.finish]) <= 0 or any(
            max(scores)>=0 for i,scores in outcomes.items() if i!=proof.finish):
        raise ArithmeticError("no strict win-loss separation")
    return outcomes
