"""A six-card cooperative continuation with a checkable, observation-only witness."""
from functools import lru_cache

from projects.doudizhu.rules import cards, PASS
from research.doudizhu.equilibria import corpus


def follow(view):
    # In these three deals a teammate with one card always takes a legal win.
    # The other farmer leads low and otherwise plays the smallest legal reply.
    return next((i for i, action in enumerate(view.actions) if action != PASS), 0)


@lru_cache(maxsize=None)
def farmer_wins(state, oracle):
    if state.turn is None:
        return state.winner != state.landlord
    children = (state.step(i) for i in range(len(state.actions())))
    if state.turn == state.landlord:
        return all(farmer_wins(s, oracle) for s in children)
    if oracle:
        return any(farmer_wins(s, True) for s in children)
    return farmer_wins(state.step(follow(state.actor())), False)


def solve():
    public = next(p for seed, _, p, _ in corpus() if seed == 93000257)
    rows = []
    for state, weight in public.deals():
        if cards(state.hands[1]) != ["7", "9", "大王"]:
            continue
        if weight != 1 or state.actions() != (PASS,):
            raise ValueError("different deal or teammate choices")
        state = state.step(0)
        results = []
        for i in range(len(state.actions())):
            child = state.step(i)
            lower, upper = (farmer_wins(child, oracle) for oracle in (False, True))
            if lower != upper:
                raise ValueError("public policy did not attain upper bound")
            results.append(lower)
        rows.append((cards(state.hands[0])[0], cards(state.hands[2]), *results))
    return rows


def main():
    print("你是农民，手持 7、9、大王。地主出 2 后剩两张，队友仅一张，刚过牌。")
    print("另外三张是 5、K、A，三种分配等权，队友能出完就会出。怎样最大化胜率？")
    print("队友余牌   地主余牌   过牌   大王")
    rows = solve()
    for mate, landlord, *wins in rows:
        print(f"{mate:10} {' '.join(landlord):10} " + "     ".join("胜" if w else "负" for w in wins))
    print(f"过牌可保住 {sum(r[2] for r in rows)}/3，出大王可保住 {sum(r[3] for r in rows)}/3。")
    print("分歧在队友拿 K。过牌后地主若出 5，队友能用 K 走完。若出 A，就用大王接，再送 7。")
    print("先打大王再送 7 或 9，地主可以用 A 截住，再领 5 走完。")


if __name__ == "__main__":
    main()
