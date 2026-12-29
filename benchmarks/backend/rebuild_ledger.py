"""Join frozen evidence, independent file checks and new measurements by policy ID."""

import argparse
import ast
import json
from collections import Counter
from hashlib import sha256

from benchmarks.backend import coverage, external_audit, gd_policy
from benchmarks.backend.doudizhu import require
from benchmarks.backend.inventory import GD, PP, ROOT, inventory
from benchmarks.backend.rebuild_audit import HERE, REBUILD, archived, read

# The 950929f ledger records the service routes used in the original trial.
# PR #15 replaced just these three sources in the 123-file comparison.
PAIRED_ADAPTERS = {
    "adapters/doudizhu.py": "e3e1bc9bf741179bf6e32bb0ddcc341da90e60188e79cdbbd8cf7e0cdb844427",
    "adapters/guandan.py": "65b43df4ec9987c9813ecc4483840ac67db10efe49d4b03c215cf906ba958145",
    "adapters/pp45.py": "0cf17e3bf8e9b154a5334249b3d662b0736005ba910589202091b5b267849b96",
}


def frozen_ledger():
    raw = (HERE / "rebuild-ledger.json").read_bytes()
    require(
        sha256(raw).hexdigest() == "13687c0cbe6d643526626fc2cc5d37ef55a5f6c0e8a2893317eda91bf44b932f",
        "frozen ledger drift",
    )
    return json.loads(raw)


def check_release(result):
    expected = frozen_ledger()
    expected["source_sha256"].update(PAIRED_ADAPTERS)
    require(result == expected, "ledger drift")


ROLES = {
    "pp45": "两座，仅见己方手牌、对手余牌数和公开历史，按规则决定先手",
    "guandan": "四座，0/2 与 1/3 两队，单副级牌",
    "doudizhu": "地主与两农民，按合约决定角色",
}
UNLOCK = {
    "Kuapao": "需双清单一致的 model.js，按原版构建和核对模拟器。K8fast 另核对 FMA 构建。",
    "RunFast": "仅有导出说明。需受信 best.pt、重新导出 weights.bin、从源码构建 infer.so 并独立锁定两者。",
    "AI7 code": "需核对锁定版本的独立源码，单独审查后仅在离线进程启用。",
    "DanLM": "需原版模型、编码器、网络定义和许可。仅限非商用研究，需核验原始样例。",
    "DanZero DMC": "需与源码和协议双重锁定的 q_network.ckpt，按原数值适配器复跑。",
    "PerfectDou": "需三角色 ONNX 和双方共同支持的动作集。",
    "PerfectDou codec": "需 Linux x86_64、CPython 3.7、锁定字典、编码扩展和可通过握手的独立工作进程。",
}


def budget(p, routes):
    game, v, c = p["game"], p["version"], p["config"]
    if game == "doudizhu":
        if v in ("v4", "v4.1"):
            return "原 V2 叫分，65×32 全动作评分，保留证明与" + (
                "残局" if v == "v4.1" else "终局加分"
            )
        if v == "PerfectDou":
            return "仅双方共同支持的动作，按角色单次推理"
        if v == "v6" and c == "equilibrium":
            return "原叫分，六张牌合作计划，不适用时回 V6"
        if v in ("HyperDou", "v7") or v.startswith("v8"):
            contract = "原 1/2/3 竞叫" if c == "bid123" else "种子模 3 指定地主，固定 1 分"
            proof = "，未裁剪时余牌 9 至 13 张上限 550 节点，至多 8 张不设节点上限"
            adviser = "，只在网络分支且合法动作 2 至 32 时允许顾问，具体限制按版本执行"
            return (
                contract
                + "，每座独立时序状态"
                + (proof if v != "HyperDou" else "")
                + (adviser if v.startswith("v8") else "")
            )
        if v in ("DouZero", "FPDou"):
            return "原角色网络，按有序合法候选计算一次，保留所选目标"
        if v in ("v5", "v6"):
            return "按原角色网络组合与战术证明分支计分，保留胜负与净分权重"
        return "原规则全合法动作，按原入口处理叫分与出牌"
    if game == "guandan":
        if c in gd_policy.SEARCH:
            return gd_policy.SEARCH[c]
        if v == "v8":
            return "原 Actor，非强制动作至多 512 个返回分数"
        if v == "v9":
            return ("双头均值" if c == "mean-7" else "单头") + "，原短名单至多 8 项"
        if v == "v4":
            return "进入采样分支时共用 10 个世界"
        if v == "v6":
            return "DanLM 提案，己方至多 12 张、其余至多 22 张且符合原条件时搜牌"
        if c == "safe":
            return "原提案，分队确定且仅余两人、总牌数至多 8 时保留完整求解"
        if v == "v7":
            return "按原分支触发树评分，保留策略自身的干预条件"
        return "按原策略对公开视图决策，不增加世界或推理轮数"
    if v == "phase2":
        return {
            "style0": 0,
            "style1": 0,
            "net1": 0,
            "net2": 0,
            "v3fast": 16,
            "v4wide": 80,
            "v4lite": 32,
        }.get(c, 48)
    if v == "Kuapao":
        return {"K0": 0, "K8": 8, "K48": 48, "pure": 0, "K8fast": 8}[c]
    if v in ("v5", "v6", "v7"):
        return {"worlds": 128, "top": 8} if v == "v7" else {"worlds": 64, "top": 7}
    if v == "v8":
        return int(c.removeprefix("worlds-"))
    if v == "v9":
        return {"pure": 0, "strict": 8, "time": 34}[c]
    if v == "v10":
        return routes["v10/spec"][c]
    if v == "v11":
        return {
            "selected": routes["v11/selected"],
            "strict-8": 8,
            "v12-pure": 0,
            "v12-strict": 48,
            "v12-time": "34/110",
        }[c]
    if v == "v12":
        if c == "deep":
            return routes["v12/deep"]["worlds_by_phase"]
        if c.endswith("strict"):
            return 48
        if c.endswith("pure"):
            return 0
        return "开局 34，后续 32，晚期 92" if c == "time" else "默认 34，晚期 110"
    if v == "v14":
        if c.startswith("dev6"):
            return routes["v14/dev6"]
        return (
            "net0，默认 n=192，"
            + {
                "agent-default": "默认对手余牌阈值 9",
                "blend-default": "至多复核 40 个高权重假设",
                "select-default": "对手余牌至多 3 张时按选择器和 Specialist 路由",
            }[c]
        )
    if v == "opening":
        return {
            "race": "开局 576，扩展时先 144 再留 4 项",
            "paired": "288 加 288 补集",
            "conditional": "续局分层预算 544",
        }[c]
    if v == "RunFast":
        return "原单步推理，完整映射至合法动作"
    if v == "league13":
        return "双方至多三张时按标签决策，其余路由至 Specialist"
    if v == "v13":
        return {
            "response": "对手余牌至多 14 张时按 deep 各阶段预算。两张时可精确求解",
            "hybrid": "对手余牌至多 6 张时按后验修正，保留 deep 分段预算",
            "specialist": "对手余牌至多 3 张时切入。短名单至多 6 项，576 个世界或求解残局",
        }[c]
    require(v == "objectives", p["id"])
    return "原目标口径，544 或 576 个世界，保留精确残局"


def attribution(path):
    known = {
        GD + "pressure/model.json": (
            "压力实验评分器，未映射线上档",
            GD + "pressure/study.py",
        ),
        GD + "v3/model.json": (
            "与 engines/guandan/v3.json 同摘要的副本",
            GD + "frontier/protocol.json",
        ),
        GD + "v8/a2/belief.bin": (
            "a2 信念拟合，注册搜索使用 a1，a2 Actor 不读取",
            "research/guandan/v8/fit.py",
        ),
        GD + "v9/model.json": ("V9 双头归档说明，两份实际权重另列", GD + "v9/match.py"),
        "benchmarks/pp45_adapt/calibration.json": (
            "规则迁移校准",
            "benchmarks/pp45_adapt/calibrate.py",
        ),
        "benchmarks/pp45_adapt/heads.npz": (
            "规则迁移多头",
            "benchmarks/pp45_adapt/train.py",
        ),
        "benchmarks/pp45_dynamic/policies.json": (
            "动态 KL 训练对照",
            "benchmarks/pp45_dynamic/train.py",
        ),
        "benchmarks/pp45_kl/duel_policies.json": (
            "KL 对决配置",
            "benchmarks/pp45_kl/duel.py",
        ),
        "benchmarks/pp45_kl/policies.json": (
            "KL 系数训练对照",
            "benchmarks/pp45_kl/train.py",
        ),
        "benchmarks/pp45_transfer/models.json": (
            "规则迁移模型组",
            "benchmarks/pp45_transfer/train.py",
        ),
    }
    if path in known:
        return known[path]
    prefixes = {
        "challenge_data/student-": (
            "早期学生训练轮次，V5 选第 8 轮",
            "challenge/fit.py",
        ),
        "challenge_data/v6-": ("精炼轮次，V6/V7 选第 4 轮", "challenge/refine.py"),
        "compact_data/light-": ("轻量训练与后续蒸馏输入", "compact/light.py"),
        "compact_data/small-": ("续打模型轮次，注册版本用第 5 轮", "compact/small.py"),
        "compact_data/v8-": ("紧凑策略轮次，注册版本用第 6 轮", "compact/train.py"),
        "league13_data/m": ("联盟批量与配比消融", "league13/ablation.py"),
        "v12_data/fit": ("开发拟合轮次，不在具名工厂清单", "v12/screen.py"),
        "v12_data/imit/": ("模仿轮次，已冻结根模型为 e7", "v12/imitation.py"),
        "v12_data/league/": ("联盟训练轮次，具名工厂使用 r0/e5", "v12/train.py"),
        "v12_data/roller/": ("续打训练轮次，已冻结版本为 e11", "v12/rolltrain.py"),
        "v14_data/learn/": ("V14 候选网络，实测工厂用 net0", "v14/train.py"),
    }
    (item,) = [value for prefix, value in prefixes.items() if path.startswith(PP + prefix)]
    return item[0], PP + item[1]


def ledger():
    decisions = archived()
    census, prior = inventory(), coverage.summary()
    observed = read(REBUILD / "inputs.json")
    routes = observed["routes"]
    assets = census["assets"]
    require(set(assets) == set(observed["internal"]), "internal file set")
    groups, pins = external_audit.declarations()
    require(set(pins) == set(observed["external"]), "external file set")
    resources = {}
    for path, item in assets.items():
        (digest,) = set(item["pins"].values())
        row = {
            "sha256": digest,
            "sources": sorted(item["pins"]),
            "observed": observed["internal"][path],
        }
        if not item["required"]:
            reason, pointer = attribution(path)
            require((ROOT / pointer).is_file(), pointer)
            row.update(disposition=reason, source=pointer, policy_credit=False)
        resources[path] = row
    registries = census["registries"]
    services = {k: v for k, v in registries.items() if k.startswith("adapters/")}
    ids = {v for entries in services.values() for v in entries.values()}
    players = set(registries["arena/pp45_match.py:PLAYERS"].values())
    require((len(ids), len(players), len(ids & players)) == (9, 13, 5), "registry overlap")
    additions = {t["id"] for t in read(REBUILD / "ai7.json")["trials"]}
    rows = {}
    for p in census["policies"]:
        key = p["id"]
        old = prior["policies"][key]
        local = (
            old["status"] == "compact_replay"
            or old.get("timing_gate") == "pass"
            or "local_trial" in old.get("action_trials", {}).values()
        )
        status = "not_replayed"
        proof = []
        if key in decisions:
            status = decisions[key]
            if p["game"] == "doudizhu":
                proof = old["evidence"] + ["fault-fixed.json"]
            elif p["game"] == "pp45":
                proof = [
                    "value.json",
                    "value-fixed.json",
                    "fault-fixed.json",
                    "pp-pairs.json",
                    "value-confirm.json",
                    "pp-confirm.json",
                ]
            else:
                proof = ["gd-lookup-1.json", "gd-lookup-2.json"]
                if key == read(REBUILD / "gd-pairs.json")["id"]:
                    proof.append("gd-pairs.json")
        elif key in additions:
            status, proof = "order_only", ["ai7.json"]
        elif local or old["status"] == "untested":
            status = "blocked"
        external = sorted({name for dep in p["external"] for name in groups[dep]["required"]})
        missing = [name for name in external if observed["external"][name] != "verified"]
        row = {k: p[k] for k in ("aliases", "registries", "entrypoint", "assets", "external")}
        path, symbol = p["entrypoint"].split(":")
        require(
            any(
                getattr(node, "name", None) == symbol
                for node in ast.parse((ROOT / path).read_bytes()).body
            ),
            key,
        )
        required = set(p["assets"])
        if proof:
            require(
                not missing and all(observed["internal"][name] == "verified" for name in required),
                "cannot credit unavailable data " + key,
            )
        row.update(
            rules=census["rules"][p["game"]],
            roles=ROLES[p["game"]],
            budget=budget(p, routes),
            external_files=external,
            historical=old,
            previous_local_trial=local,
            rebuild=status,
            rebuild_evidence=proof,
        )
        if missing:
            row["missing"] = missing
        if status == "blocked":
            require(missing, f"retest available input: {key}")
            row["unlock"] = [UNLOCK[dep] for dep in p["external"]]
        if p["review"]:
            row["review"] = p["review"]
        if proof:
            require(all((REBUILD / name).is_file() for name in proof), key)
        rows[key] = row
    require(
        len(rows) == len(census["policies"]) == 135
        and sum(r["previous_local_trial"] for r in rows.values()) == 12,
        "reconcile new registrations",
    )
    require(
        set(decisions) <= {k for k, r in rows.items() if r["previous_local_trial"]},
        "unexpected trial",
    )
    require(
        all(rows[k]["historical"]["status"] == "untested" for k in additions),
        "not an addition",
    )
    sources = {s.split(":")[0] for s in registries} | {
        r["entrypoint"].split(":")[0] for r in rows.values()
    }
    sources |= {r["source"] for r in resources.values() if "source" in r}
    dynamic = {
        "engines/guandan/policy.py": "服务透传 fast 和 standard。两者默认都用 net，只有 standard 启用余牌搜索。",
        "engines/doudizhu/proof.py": "try_solve 有多动作、余牌和节点预算限制。不把裁剪后的动作集作为完整证明。",
        "adapters/doudizhu.py": "服务 standard 转至 V4.1，内部 PROFILES 的同名项是 V2。fast 均为 V1。",
        "adapters/pp45.py": "standard 到 V12 deep，fast 到 V11 selected。另三档以净分、胜率或综合目标调用 solve。",
        "arena/pp45_match.py": "v11、deep 和三个目标与服务重合。pure、strict、time 绑定各自参数，其余五个走 Specialist 或联盟工厂。",
        "evolution/policies.py": "四个内置入口已去重。按摘要读取的数值策略需提交确切快照和引擎 ID。对手余 2/3 张可走 late，样本不足或防护触发则回 deep。未将生成空间计入实测。",
        PP
        + "v10/player.py": "只接受 V9、M-deep、L-deep。devspec2 中 M-wide、L-wide、T-wide 各保留路径和摘要，未确认对应权重与调度，不列为已测。",
        PP + "v12/search.py": "按协议载入 root 和 roller。严格及时间档均需 e11，配置见 routes。",
        PP
        + "league13/player.py": "自适应继承 League，choice.json 选 safe.npz。常规分支保留 Specialist。",
        PP + "league13/adaptive.py": "分歧时比较后验与合法分布，TV 至少 0.25 沿用原提案。",
        PP
        + "v14/report.py": "dev1 至 dev5 为不同开发参数，dev3 和 dev4 还含不同设置。缺逐设置的冻结入口与重放，不能并入默认工厂或 dev6。",
        PP
        + "v14/packed.py": "核对 clock6、heldtime、packedtime、packed-check 与 net0 后保留独立采样身份。",
        "benchmarks/doudizhu/play.py": "合作计划与 V6 回退按局隔离。触发例在 endings.json，固定合约和 bid123 分开。",
        "benchmarks/doudizhu/v8/v86/policy.py": "对手出牌时限 2 至 32 个动作且有双王或四张同点，走 V8.5，否则 V8.3。",
        "research/guandan/guard.py": "原提案与最后两人纠正分列。达到触发条件不等于发生改选。",
        "research/pp45/dynamic.py": "规则迁移、KL 档与训练种子分组保留，运行条数不等于已冻结策略数。",
    }
    return {
        "unit": "具名游戏、版本、决策配置。整数搜索预算以世界数计。候选只限离线局部操作。",
        "total": len(rows),
        "inputs": {
            name: observed[name]
            for name in ("host", "checkout", "internal_counts", "external_counts")
        },
        "rebuild_pins": read(HERE / "rebuild.sha256.json"),
        "restricted_to_order": sorted(additions),
        "unassigned_manifest_files": census["unassigned_manifest_files"],
        "production_replacements": 0,
        "by_game": census["denominator"]["by_game"],
        "historical_counts": prior["counts"],
        "historical_pins": prior["evidence_sha256"],
        "rebuild_counts": dict(Counter(r["rebuild"] for r in rows.values())),
        "remaining_untested": [
            k
            for k, r in rows.items()
            if r["historical"]["status"] == "untested" and k not in additions
        ],
        "registries": registries,
        "service_arena_overlap": sorted(ids & players),
        "routes": routes,
        "dynamic": dynamic,
        "source_sha256": {
            p: sha256((ROOT / p).read_bytes()).hexdigest() for p in sorted(sources | dynamic.keys())
        },
        "external": {k: {"pins": v, "observed": observed["external"][k]} for k, v in pins.items()},
        "resources": resources,
        "policies": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = ledger()
    if args.check:
        check_release(result)
        print(
            len(result["policies"]),
            result["rebuild_counts"],
            len(result["remaining_untested"]),
        )
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
