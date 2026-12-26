"""PP45 public-view training, exact one-card endings, standard library only."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from random import Random
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "projects" / "pp45"))
from pp45.engine import DECK, PASS, Move, State, deal, legal, parse, remove, show
from pp45.belief import sample_hands
from pp45.oracle import one_card_values
from pp45.player import View, label

OBJECTIVES = ("net", "win", "balanced")
TITLES = {"net": "期望新增净分", "win": "先出完率", "balanced": "净分＋3×胜负符号"}


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def move_data(move):
    return {"kind": move.kind, "cards": show(move.cards), "rank": move.rank}


def read_move(obj):
    return Move(obj["kind"], parse(obj["cards"]), obj["rank"])


def public_question(view):
    question = {"schema_version": 1, "rules": "qsai2_pp45_v1", "hand": show(view.hand),
                "opponent_count": view.opp_n,
                "target": move_data(view.target) if view.target else None,
                "history": [{"actor": "me" if p == view.seat else "opponent", "move": move_data(m)}
                            for p, m in view.history],
                "secured_bombs": {"me": view.bombs[0], "opponent": view.bombs[1]},
                "actions": [{"id": i, **move_data(m), "label": label(m)}
                            for i, m in enumerate(view.actions)]}
    question["id"] = "pp45-" + hashlib.sha256(dumps(question).encode()).hexdigest()[:14]
    return question


def view_from_question(question):
    """Restore only public View, normalized to the mover's seat 0."""
    history = tuple((0 if row["actor"] == "me" else 1, read_move(row["move"]))
                    for row in question["history"])
    hand = parse(question["hand"])
    target = read_move(question["target"]) if question["target"] else None
    bombs = question["secured_bombs"]
    return View(hand, question["opponent_count"], 0, target,
                (bombs["me"], bombs["opponent"]), history,
                legal(hand, question["opponent_count"], target))


def utility(net, wins, count, objective):
    return net if objective == "net" else wins if objective == "win" else net + 3 * (2*wins-count)


def tie_key(net, wins, count, objective):
    return utility(net, wins, count, objective), wins if objective == "net" else net


def exact_values(hand, possible, target, objective):
    """Sum across indistinguishable worlds before choosing any continuation."""
    ranks = tuple(sorted(h[0] for h in possible))

    @lru_cache(None)
    def best(cards, remaining):
        count = len(remaining)
        if not count:
            return 0, 0
        rows = [evaluate(cards, remaining, action) for action in legal(cards, 1)]
        # max is stable, so complete ties use the first legal action.
        return max(rows, key=lambda pair: tie_key(*pair, count, objective))

    def evaluate(cards, remaining, action):
        count = len(remaining)
        if action == PASS:
            pending = 10 if target and target.kind == "bomb" else 0
            return -(len(cards)+pending)*count, 0
        rest = remove(cards, action.cards)
        bonus = 10 if action.kind == "bomb" else 0
        if not rest:
            return (1+bonus)*count, count
        survivors = tuple(r for r in remaining if r <= action.rank) if action.kind == "single" else remaining
        future_net, wins = best(rest, survivors)
        return bonus*count - len(rest)*(count-len(survivors)) + future_net, wins

    return [evaluate(hand, ranks, action) for action in legal(hand, 1, target)]


def solve(question):
    view = view_from_question(question)
    possible = sample_hands(view.hand, 1, view.history, 0)
    if not possible:
        raise ValueError("No compatible public worlds")
    count = len(possible)
    results = {}
    for objective in OBJECTIVES:
        pairs = exact_values(view.hand, possible, view.target, objective)
        values = [Fraction(utility(net, wins, count, objective), count) for net, wins in pairs]
        best = max(values)
        indices = [i for i, value in enumerate(values) if value == best]
        choice = max(indices, key=lambda i: tie_key(*pairs[i], count, objective))
        rows = [{"id": i, "value": float(value), "fraction": str(value),
                 "expected_net": float(Fraction(net, count)), "expected_net_fraction": str(Fraction(net, count)),
                 "win_probability": float(Fraction(wins, count)), "win_probability_fraction": str(Fraction(wins, count)),
                 "regret": float(best-value), "regret_fraction": str(best-value)}
                for i, (value, (net, wins)) in enumerate(zip(values, pairs))]
        results[objective] = {"optimal_action_ids": indices, "choice": choice,
                              "best_fraction": str(best), "action_values": rows}
    net_opt = results["net"]["optimal_action_ids"]
    tags = sorted({view.actions[i].kind for i in net_opt}) + ["应牌" if view.target else "自由领出"]
    if set(net_opt) != set(results["win"]["optimal_action_ids"]):
        tags.append("目标改变答案")
    if len(net_opt) > 1:
        tags.append("并列最优")
    if any(len(m.cards) == len(view.hand) for m in view.actions):
        tags.append("可直接走完")
    difficulty = "入门" if len(view.actions) <= 3 else "进阶" if len(view.actions) <= 6 else "挑战"
    answer = {"id": question["id"], "compatible_cards": show(tuple(h[0] for h in possible)),
              "world_count": count, "assumption": "相容未见实体牌等权，不按对手行为偏好加权",
              "difficulty": difficulty, "tags": tags, "objectives": results}
    answer["explanation"] = explain(question, answer)
    return answer


def explain(question, answer):
    counts = Counter(answer["compatible_cards"])
    lines = [f"公开历史与己方手牌允许 {answer['world_count']} 张相容实体牌。点数重复保留实体张数，"
             "假设每张等权，不使用本局真实暗牌。",
             "报单时出单张须出当前最大牌。对方有牌能压就必须压，一旦压住就先出完。"
             "对方过牌后只保留与过牌相容的候选，再作下一步选择。",
             "相容点数与实体张数为 " + "、".join(f"{r}×{n}" for r, n in counts.items()) + "。"]
    for objective in OBJECTIVES:
        data = answer["objectives"][objective]
        names = "、".join(question["actions"][i]["label"] for i in data["optimal_action_ids"])
        lines.append(f"按{TITLES[objective]}继续最优，首选 {names}，目标值 {data['best_fraction']}。"
                     "所有主目标并列动作均算正确。")
    view = view_from_question(question)
    possible = tuple((parse(rank)[0],) for rank in answer["compatible_cards"])
    for row in sorted(answer["objectives"]["net"]["action_values"], key=lambda r: (-r["value"], r["id"])):
        action = question["actions"][row["id"]]
        move = view.actions[row["id"]]
        rest = remove(view.hand, move.cards)
        if not rest:
            mechanics = "立即走完，本手普通牌收 1 分，炸弹另收 10 分。"
        elif move == PASS:
            mechanics = "只能过牌，对方接着领出最后一张，你按剩牌结算。"
        else:
            survivors = tuple(h for h in possible if move.kind != "single" or h[0] <= move.rank)
            beaten = len(possible)-len(survivors)
            mechanics = f"相容的 {beaten}/{len(possible)} 张实体牌会立即压住并走完，届时你余 {len(rest)} 张。"
            if move.kind == "bomb":
                mechanics += "对方单牌不能盖炸，这 10 分会生效。"
            if survivors:
                next_moves = legal(rest, 1)
                next_values = exact_values(rest, survivors, None, "net")
                index = max(range(len(next_moves)), key=lambda i: tie_key(*next_values[i], len(survivors), "net"))
                mechanics += f"若对方过牌，按新的相容范围下一手选 {label(next_moves[index])}。"
        lines.append(f"{action['label']} 的期望新增净分 {row['expected_net_fraction']}，"
                     f"净分最优续打下先出完率 {row['win_probability_fraction']}，"
                     f"相对净分最优损失 {row['regret_fraction']} 分。"+mechanics)
    lines.append("先出完率取决于所选目标下的后续打法。综合目标严格为新增净分＋3×胜负符号，"
                 "先出完为＋1，否则为−1。已生效炸弹分是共同常数，不计入新增净分。")
    return lines


def reconstruct(question, opponent):
    """Rebuild a compatible initial deal and legally replay every public action."""
    view = view_from_question(question)
    played = [(), ()]
    for actor, move in view.history:
        played[actor] += move.cards
    hands = tuple(tuple(sorted(now+past)) for now, past in zip((view.hand, opponent), played))
    if tuple(map(len, hands)) != (15, 15) or not Counter(hands[0]+hands[1]) <= Counter(DECK):
        raise ValueError("Not a compatible 15+15 initial deal")
    state = State(hands, turn=view.history[0][0])
    for actor, move in view.history:
        if state.turn != actor or state.winner is not None:
            raise ValueError("Wrong turn in public history")
        state = state.play(move)
    if View.from_state(state) != view:
        raise ValueError("Reconstructed View differs")
    return state


def candidate(seed):
    rng = Random(seed ^ 0x48A1)
    state, found = deal(seed), []
    while state.winner is None:
        view = View.from_state(state)
        if view.opp_n == 1 and 2 <= len(view.hand) <= 8 and len(view.actions) >= 2 and show(view.hand) != "3457777":
            question = public_question(view)
            answer = solve(question)
            if answer["world_count"] >= 2 and max(r["regret"] for r in answer["objectives"]["net"]["action_values"]) >= .5:
                found.append((question, answer))
        actions = state.actions()
        style = seed % 6
        if style == 0:
            action = rng.choice(actions)
        elif style == 1:
            action = max(actions, key=lambda m: (len(m.cards), -m.rank))
        elif style == 2:
            action = min(actions, key=lambda m: (len(m.cards) if m.kind != "pass" else 100, m.rank))
        elif style == 3:
            action = rng.choice(sorted(actions, key=lambda m: (-len(m.cards), m.rank))[:max(1, len(actions)//3)])
        else:
            quads = {rank for rank in state.hands[state.turn] if state.hands[state.turn].count(rank) == 4}
            untouched = [m for m in actions if not set(m.cards) & quads]
            candidates = untouched or list(actions)
            if style == 4:
                action = max(candidates, key=lambda m: (len(m.cards), -m.rank))
            else:
                action = rng.choice(candidates)
        state = state.play(action)
    return found[rng.randrange(len(found))] if found else None


def fingerprint(question, answer):
    return dumps([question["hand"], question["target"], answer["compatible_cards"]])


def bomb_candidate(seed):
    """Construct a reachable teaching example, using full state ONLY for search.

    This is a cooperative scenario constructor, never an evaluated fair agent.
    Every emitted question and solver receives public information only.
    """
    initial = deal(seed)
    quads = [{r for r in set(hand) if hand.count(r) == 4} for hand in initial.hands]
    owners = [(p, rank) for p in (0, 1) for rank in sorted(quads[p])
              if any(other > rank for other in quads[1-p]) and len(quads[p])+len(quads[1-p]) >= 3]
    for owner, rank in owners:
        beam = [initial]
        visited = set()
        for _ in range(32):
            pending = []
            for state in beam:
                view = View.from_state(state)
                if state.turn == owner and view.opp_n == 1 and 4 <= len(view.hand) <= 8 and len(view.actions) >= 2:
                    question = public_question(view)
                    answer = solve(question)
                    if (answer["world_count"] >= 2 and "bomb" in answer["tags"]
                            and max(x["regret"] for x in answer["objectives"]["net"]["action_values"]) >= .5):
                        return question, answer
                for action in state.actions():
                    if state.turn == owner and rank in action.cards:
                        continue
                    after = state.play(action)
                    if after.winner is not None:
                        continue
                    if after.turn == owner and not any(rank not in m.cards for m in after.actions()):
                        continue
                    key = after.hands, after.turn, after.target, after.bombs
                    if key in visited:
                        continue
                    visited.add(key)
                    pending.append(after)
            if not pending:
                break
            beam = sorted(pending, key=lambda s: (len(s.hands[1-owner])*8+abs(len(s.hands[owner])-7),
                                                  len(s.hands[owner]), s.turn != owner))[:32]
    return None


def targeted_cases():
    """Construct four four-with-three, four plane and four follow-up decisions.

    In the first eight cases a plane and three bombs remove 14 opposing and eight
    friendly cards. The remaining opposing card cannot cover the last bomb.
    Its identity is discarded before solving the public question.
    """
    for tail, wings in (("3333456", "456K"), ("4444578", "356K"),
                        ("555567K", "346A"), ("66668KA", "347K"),
                        ("3334445", "456K"), ("4445556", "356K"),
                        ("555666A", "346K"), ("666777K", "345K")):
        plane = parse("888999" + wings)
        ours = parse(tail + "TTTTQQQQ")
        their_moves = plane + parse("JJJJ")
        possible = remove(DECK, ours + their_moves)
        state = State((ours, tuple(sorted(their_moves + possible[:1]))), turn=1)
        for cards in (plane, parse("TTTT"), parse("JJJJ"), parse("QQQQ"), ()):
            (action,) = [m for m in state.actions() if m.cards == cards]
            state = state.play(action)
        question = public_question(View.from_state(state))
        yield question, solve(question)

    # Two four-with-three moves, a higher bomb and a forced pass, then
    # five escalating singles. Now we must choose the top single or a bomb.
    for tail in ("TTTTJK", "JJJJ67", "JJJJ5T", "TTTT6A"):
        history = ["3333567", "4444678", "QQQQ", "", "5", "6", "7", "8", "9"]
        ours = parse(tail + "".join(history[1::2]))
        their_moves = parse("".join(history[::2]))
        possible = remove(DECK, ours + their_moves)
        state = State((ours, tuple(sorted(their_moves + possible[:1]))), turn=1)
        for text in history:
            (action,) = [m for m in state.actions() if m.cards == parse(text)]
            state = state.play(action)
        question = public_question(View.from_state(state))
        yield question, solve(question)


def write_jsonl(path, rows):
    path.write_text("".join(dumps(row)+"\n" for row in rows))


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def generate(args):
    pool = list(targeted_cases())
    special_ids = [q["id"] for q, _ in pool]
    seen = {fingerprint(q, a) for q, a in pool}
    bomb_constructed = 0
    special_last = args.start+20000
    for special_last in range(args.start+20000, args.start+220000):
        result = bomb_candidate(special_last)
        if result and fingerprint(*result) not in seen:
            seen.add(fingerprint(*result))
            pool.append(result)
            bomb_constructed += 1
        if bomb_constructed >= 12:
            break
    for seed in range(args.start, args.start+args.scan):
        result = candidate(seed)
        if result and fingerprint(*result) not in seen:
            seen.add(fingerprint(*result))
            pool.append(result)
        if len(pool) >= 1200:
            break
    if len(pool) < 100:
        raise ValueError(f"Only {len(pool)} eligible decisions")
    selected, used = [], set()

    def take(predicate, limit):
        if len(selected) >= 100:
            return
        for i, pair in enumerate(pool):
            if i not in used and predicate(*pair):
                used.add(i)
                selected.append(pair)
                limit -= 1
                if not limit or len(selected) >= 100:
                    return

    take(lambda q, a: q["id"] in special_ids, len(special_ids))
    for kind in ("four", "straight", "pairs", "triple", "bomb", "pair", "single"):
        take(lambda q, a, kind=kind: kind in a["tags"], 8)
    take(lambda q, a: any(m["kind"] == "four" for m in q["actions"]), 5)
    for tag in ("目标改变答案", "并列最优", "应牌"):
        take(lambda q, a, tag=tag: tag in a["tags"], 8)
    while len(selected) < 100:
        before = len(selected)
        for difficulty in ("入门", "进阶", "挑战"):
            if len(selected) < 100:
                take(lambda q, a, d=difficulty: a["difficulty"] == d, 1)
        if before == len(selected):
            raise ValueError("Insufficient remaining candidates")
    Random(5719).shuffle(selected)
    questions, answers = zip(*selected)
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output/"questions.jsonl", questions)
    write_jsonl(args.output/"answers.jsonl", answers)
    manifest = {"schema_version": 1, "purpose": "仅开发训练，不作真人未见测验",
                "generation": {"start_seed": args.start, "scan_limit": args.scan, "last_scanned_seed": seed,
                               "candidate_count": len(pool), "question_count": len(questions), "one_question_per_deal": True,
                               "targeted_ids": special_ids,
                               "bomb_constructor_start": args.start+20000, "bomb_constructor_last": special_last,
                               "bomb_constructor_count": bomb_constructed,
                               "construction_note": "十二题由指定动作前缀构造，保炸例用完整状态搜索合法轨迹。题面与求解只用公开视角。"},
                "difficulty": dict(Counter(a["difficulty"] for a in answers)),
                "tags": dict(Counter(t for a in answers for t in a["tags"])),
                "available_actions": dict(Counter(m["kind"] for q in questions for m in q["actions"])),
                "hashes": {name: digest(args.output/name) for name in ("questions.jsonl", "answers.jsonl")}}
    (args.output/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def verify(args):
    questions, answers = [load_jsonl(args.data/name) for name in ("questions.jsonl", "answers.jsonl")]
    manifest = json.loads((args.data/"manifest.json").read_text())
    require(len(questions) == len(answers) == 100, "Expected exactly 100 questions and answers")
    require(all(digest(args.data/name) == sha for name, sha in manifest["hashes"].items()), "Manifest hash mismatch")
    seen, actions_checked, worlds_checked = set(), 0, 0
    for question, answer in zip(questions, answers):
        view = view_from_question(question)
        require(public_question(view) == question, "Public schema, action list or id mismatch")
        require(view.opp_n == 1 and 2 <= len(view.hand) <= 8 and len(view.actions) >= 2, "Question outside training scope")
        require(solve(question) == answer, "Stored answer differs from deterministic recomputation")
        key = fingerprint(question, answer)
        require(key not in seen, "Duplicate public decision")
        seen.add(key)
        possible = sample_hands(view.hand, 1, view.history, 0)
        for other in set(possible):
            reconstruct(question, other)
        original = one_card_values(view.hand, possible, view.target)
        require(all(abs(original[action]-row["value"]) < 1e-12
                    for action, row in zip(view.actions, answer["objectives"]["net"]["action_values"])), "Original net oracle disagreement")
        actions_checked += len(view.actions)
        worlds_checked += len(possible)
    print(json.dumps({"verified": len(questions), "root_actions": actions_checked,
                      "physical_worlds": worlds_checked, "public_history_replayed": True,
                      "original_net_oracle_agreement": True}, ensure_ascii=False, indent=2))


def render(question):
    print(f"\n题号 {question['id']}　手牌 {question['hand']}　对手余 1 张")
    print("当前须压 "+label(read_move(question["target"])) if question["target"] else "当前自由领出")
    print("公开经过 "+" → ".join(("我" if r["actor"] == "me" else "敌")+label(read_move(r["move"])) for r in question["history"]))
    print("已生效炸数 "+dumps(question["secured_bombs"])+"，不计入新增净分")
    for action in question["actions"]:
        print(f"  {action['id']:2d}  {action['label']}")


def grade_submission(submission, answers, default="net"):
    answer = answers[submission["id"]]
    objective = submission.get("objective", default)
    if objective not in OBJECTIVES:
        raise ValueError("Unknown objective")
    choice = submission["action_id"]
    rows = answer["objectives"][objective]["action_values"]
    if type(choice) is not int or not 0 <= choice < len(rows):
        raise ValueError("Invalid action id")
    row = rows[choice]
    return {"id": submission["id"], "objective": objective,
            "optimal": choice in answer["objectives"][objective]["optimal_action_ids"],
            "value_fraction": row["fraction"], "regret_fraction": row["regret_fraction"]}


def practice(args):
    questions = load_jsonl(args.data/"questions.jsonl")
    Random(args.shuffle).shuffle(questions)
    questions = [q for q in questions if q["id"] == args.id] if args.id else questions[:args.count]
    if not questions:
        raise ValueError("No requested question")
    answers, results = None, []
    print("PP45 开发训练，目标为"+TITLES[args.objective]+"。T=10，2 最大，q 退出。")
    print("先选动作、写理由，提交后才显示答案。此题库不能用作未见测验。")
    for question in questions:
        render(question)
        start = time.monotonic()
        while True:
            text = input("动作编号 > ").strip()
            if text.lower() == "q":
                return
            if text.isdigit() and 0 <= int(text) < len(question["actions"]):
                break
            print("请输入合法动作编号，或 q 退出。")
        reason = input("你的理由 > ").strip()
        if answers is None:
            answers = {r["id"]: r for r in load_jsonl(args.data/"answers.jsonl")}
        submission = {"id": question["id"], "objective": args.objective, "action_id": int(text)}
        result = {**grade_submission(submission, answers), **submission, "reason": reason,
                  "seconds": round(time.monotonic()-start, 3)}
        results.append(result)
        if args.record:
            args.record.parent.mkdir(parents=True, exist_ok=True)
            with args.record.open("a") as stream:
                stream.write(dumps(result)+"\n")
        print(("最优（含并列）" if result["optimal"] else "可改进")+"，目标遗憾值 "+result["regret_fraction"])
        answer = answers[question["id"]]
        rows = answer["objectives"][args.objective]
        for i in dict.fromkeys([int(text), rows["choice"]]):
            value = rows["action_values"][i]
            print(f"按{TITLES[args.objective]}续打，出{question['actions'][i]['label']}的"
                  f"先出完率为 {value['win_probability_fraction']}，新增净分为 {value['expected_net_fraction']}。")
        print("\n".join(answer["explanation"]))
    mean = sum(Fraction(r["regret_fraction"]) for r in results)/len(results)
    print(f"\n完成 {len(results)} 题，最优 {sum(r['optimal'] for r in results)} 题，平均目标遗憾值 {float(mean):.4f}。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--output", type=Path, default=HERE/"data")
    gen.add_argument("--start", type=int, default=880000001)
    gen.add_argument("--scan", type=int, default=20000, help="At most 20000 to keep the two seed ranges disjoint")
    for command in ("verify", "practice", "grade"):
        cmd = sub.add_parser(command)
        cmd.add_argument("--data", type=Path, default=HERE/"data")
        if command != "verify":
            cmd.add_argument("--objective", choices=OBJECTIVES, default="net")
        if command == "grade":
            cmd.add_argument("submissions", type=Path)
        if command == "practice":
            cmd.add_argument("--count", type=int, default=5)
            cmd.add_argument("--shuffle", type=int, default=1, help="Question order, never a deal seed")
            cmd.add_argument("--id")
            cmd.add_argument("--record", type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        if not 1 <= args.scan <= 20000:
            parser.error("--scan must be between 1 and 20000")
        generate(args)
    elif args.command == "verify":
        verify(args)
    elif args.command == "practice":
        if args.count < 1:
            parser.error("--count must be positive")
        practice(args)
    else:
        answers = {r["id"]: r for r in load_jsonl(args.data/"answers.jsonl")}
        print(json.dumps([grade_submission(r, answers, args.objective) for r in load_jsonl(args.submissions)], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
