"""Stop a frozen V3 match before a decision and review only public information."""
import argparse
import json

from adapters.guandan import view
from engines.guandan.policy import choose
from engines.guandan.rerank import candidates, contrasts
from projects.guandan.cards import show
from projects.guandan.game import deal
from .learn import TRACE, load


def review(row, step):
    rows = TRACE.read_text().splitlines()
    if not 1 <= row <= len(rows):
        raise ValueError("牌谱编号超出范围")
    game = json.loads(rows[row-1])
    if not 1 <= step <= len(game["moves"]):
        raise ValueError("决策序号超出范围")
    state = deal(game["seed"], game["level"])
    for move in game["moves"][:step-1]:
        state = state.play(move)
    obs = state.observe()
    visible = view(state, obs.seat)
    model = load()
    baseline = choose(obs)
    experiment = model(obs)
    options = candidates(obs)
    gain = None
    if options and experiment != baseline:
        vectors = contrasts(obs, options)
        gain = model.predict(vectors[options.index(experiment)-1])

    def describe(index):
        move = obs.moves[index]
        return " ".join([move.label(), *show(move.cards)])

    return dict(seat=obs.seat+1, hand=visible["hand"], counts=visible["counts"],
                order=[s+1 for s in obs.order], prompt=visible["prompt"],
                v2=describe(baseline), v3=describe(experiment), predicted_delta=gain,
                recorded=describe(game["moves"][step-1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", type=int, default=5)
    parser.add_argument("--step", type=int, default=90)
    args = parser.parse_args()
    data = review(args.row, args.step)
    print(f"{data['seat']}号手牌", " ".join(data["hand"]))
    print("各座余牌", data["counts"], "已出完顺序", data["order"])
    print(data["prompt"])
    print("V2", data["v2"], "· V3", data["v3"], "· 实际出牌", data["recorded"])
    if data["predicted_delta"] is not None:
        print(f"模型预测相对 V2 的级分变化 {data['predicted_delta']:+.3f}，不代表实际收益。")
