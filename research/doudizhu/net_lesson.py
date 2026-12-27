"""An explicit 54-card deal where an immediate win is suboptimal for points."""
from projects.doudizhu.rules import DECK, PASS, ROCKET, State, parse, remove, settle
from research.doudizhu.coalition import Public
from research.doudizhu.net_equilibrium import NetGame


def position():
    # Deliberately constructed, not chosen from the match archive. All three
    # players have already made plays, so neither type of spring is possible.
    bottom = parse("378")
    landlord = parse("777788889999TTTTJ")
    remaining = remove(DECK, landlord + parse("34KA5Q6QXY"))
    first, second = remaining[:14], remaining[14:]
    hands = (remove(tuple(sorted(landlord+parse("34K"))),bottom),
             tuple(sorted(first+parse("Q5A"))), tuple(sorted(second+parse("Q6XY"))))
    if tuple(map(len,hands)) != (17,17,17) or tuple(sorted(sum(hands,bottom))) != DECK:
        raise ValueError("invalid deck")
    state = State(hands,bottom,0).step(1).step(0).step(0)

    def singles(state, ranks):
        for i, rank in enumerate(ranks):
            j = next(k for k,m in enumerate(state.actions()) if m.cards == (rank,))
            state = state.step(j)
            if i+1 < len(ranks):
                state = state.step(0).step(0)
        return state

    state = singles(state, landlord + parse("4"))
    state = singles(state, parse("Q") + first + parse("5"))
    state = singles(state, parse("Q") + second + parse("6"))
    return singles(state, parse("K"))


def lesson():
    state = position()
    public = Public.observe(state.actor())
    game = NetGame(public)
    value, mix, _ = game.solve()
    if game.bounds(*mix) != (value,value) or game.replay(public,mix) != value:
        raise ArithmeticError("equilibrium verification failed")
    turn = state.actor()
    j = game.decisions[1][turn]
    pass_probability = sum(p for plan,p in mix[1].items() if turn.actions[plan[j]] == PASS)
    immediate = state.step(next(i for i,m in enumerate(turn.actions) if m.cards == parse("A")))
    wait = state.step(turn.actions.index(PASS))
    doubled = wait.step(wait.actions().index(ROCKET))
    return dict(worlds=game.worlds, landlord_net=value, pass_probability=pass_probability,
                finish=-settle(immediate)["scores"][0], pass_to_rocket=-settle(doubled)["scores"][0])


if __name__ == "__main__":
    print(lesson())
