"""PlayLemma DDZ54 V9 production engine (pure Python stdlib ctypes + native C++17).

Zero external Python runtime dependencies (no NumPy/PyTorch needed at inference time).
Supports both 'standard' (PlayNetV9 + BidNetV9 + Bayesian CRN Search + Exact DD Endgame)
and 'fast' (PlayNetV9 + BidNetV9 + tactical/public-proof) strictly from public View.
"""
from collections import Counter
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
from threading import Lock
from functools import cache

from engines.doudizhu import coaching, endplay, player, worlds
from projects.doudizhu.rules import NAMES, PASS, TRUMPS, View, remove

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
WEIGHTS = HERE / "v9_weights.bin"
CONFIG = HERE / "v9_config.json"
SOURCES = (
    "ddz_core.hpp",
    "ddz_features.hpp",
    "ddz_net.hpp",
    "ddz_endgame.hpp",
    "ddz_search.hpp",
    "ddz_v9.cpp",
)
KIND_TO_ID = {k: i for i, k in enumerate(NAMES)}
KIND_TO_ID["bid"] = 15
WIDTHS = {"straight": 1, "pairs": 2, "plane": 3, "plane_one": 4, "plane_pair": 5}

_LOCK = Lock()
_LIB = None
_LOADED_WEIGHTS = None


class SearchConfig(ct.Structure):
    _fields_ = [
        ("prior_win_w", ct.c_float),
        ("prior_net_w", ct.c_float),
        ("skip_prob", ct.c_float),
        ("cand_gap", ct.c_float),
        ("max_cands", ct.c_int),
        ("endgame_cards", ct.c_int),
        ("endgame_worlds", ct.c_int),
        ("dd_node_budget", ct.c_int),
        ("midgame_worlds", ct.c_int),
        ("early_worlds", ct.c_int),
        ("max_rollout_plies", ct.c_int),
        ("crn_prior_w", ct.c_float),
        ("crn_win_w", ct.c_float),
        ("crn_net_w", ct.c_float),
        ("se_penalty", ct.c_float),
        ("switch_bias", ct.c_float),
        ("end_prior_w", ct.c_float),
        ("end_win_w", ct.c_float),
        ("end_net_w", ct.c_float),
        ("end_se_penalty", ct.c_float),
        ("proof_budget", ct.c_int),
        ("bid_qnet_w", ct.c_float),
        ("bid_qwin_w", ct.c_float),
        ("mid_ply1_worlds", ct.c_int),
        ("mid_ply1_w", ct.c_float),
    ]


def _source_tag() -> str:
    h = hashlib.sha256()
    for name in SOURCES:
        h.update(name.encode())
        h.update((HERE / name).read_bytes())
    h.update(platform.machine().encode())
    h.update(platform.system().encode())
    return h.hexdigest()[:12]


def library_path() -> Path:
    return CACHE / f"ddz_v9_{_source_tag()}.so"


@cache
def _private_build_dir():
    # A read-only release can compile in a directory private to this process.
    return tempfile.TemporaryDirectory(prefix="playlemma-ddz-")


def build() -> Path:
    """Compile the C++17 DDZ54 V9 shared library if not already present."""
    target = library_path()
    if target.is_file():
        return target
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        raise RuntimeError("未找到 C++17 编译器 (clang++/g++)")
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        dest_dir, dest = CACHE, target
        fd, tmp_name = tempfile.mkstemp(prefix=".ddz_v9_", suffix=".so", dir=str(dest_dir))
    except OSError:
        dest_dir = Path(_private_build_dir().name)
        dest = dest_dir / target.name
        if dest.is_file():
            return dest
        fd, tmp_name = tempfile.mkstemp(prefix=".ddz_v9_", suffix=".so", dir=str(dest_dir))
    os.close(fd)
    tmp_path = Path(tmp_name)
    src = HERE / "ddz_v9.cpp"
    try:
        arch_flag = "-mcpu=native" if platform.machine().lower() in ("arm64", "aarch64") else "-march=native"
        cmd = [compiler, "-O3", "-ffast-math", arch_flag, "-std=c++17", "-shared", "-fPIC",
               str(src), "-o", str(tmp_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            # Portable fallback without -mcpu/-march=native
            cmd = [compiler, "-O3", "-ffast-math", "-std=c++17", "-shared", "-fPIC",
                   str(src), "-o", str(tmp_path)]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        os.chmod(tmp_path, 0o755)
        os.replace(tmp_path, dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest


def _apply_config(lib) -> None:
    if not CONFIG.is_file():
        return
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    cfg = SearchConfig()
    lib.ddz_v9_get_config(ct.byref(cfg))
    for field_name, _ in SearchConfig._fields_:
        if field_name in data:
            setattr(cfg, field_name, data[field_name])
    lib.ddz_v9_set_config(ct.byref(cfg))


def _load(weight_path: Path | None = None):
    global _LIB, _LOADED_WEIGHTS
    wpath = Path(weight_path) if weight_path is not None else WEIGHTS
    with _LOCK:
        if _LIB is None:
            so = build()
            lib = ct.CDLL(str(so))
            lib.ddz_v9_load.argtypes = [ct.c_char_p]
            lib.ddz_v9_load.restype = ct.c_int
            lib.ddz_v9_is_loaded.restype = ct.c_int
            lib.ddz_v9_set_config.argtypes = [ct.POINTER(SearchConfig)]
            lib.ddz_v9_get_config.argtypes = [ct.POINTER(SearchConfig)]
            lib.ddz_v9_choose_bid.argtypes = [
                ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p,
            ]
            lib.ddz_v9_choose_bid.restype = ct.c_int
            lib.ddz_v9_choose_play.argtypes = [
                ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int,
                ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
                ct.c_void_p, ct.c_int, ct.c_int, ct.c_int,
                ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ]
            lib.ddz_v9_choose_play.restype = ct.c_int
            _LIB = lib
        if _LOADED_WEIGHTS != wpath:
            if not wpath.is_file():
                raise FileNotFoundError(f"缺少 V9 权重文件: {wpath}")
            if _LIB.ddz_v9_load(str(wpath).encode()) != 1:
                raise ValueError(f"无法加载 V9 权重文件: {wpath}")
            _apply_config(_LIB)
            _LOADED_WEIGHTS = wpath
        return _LIB


_build_failed = False


def configured() -> bool:
    """Report the configured profile without compiling on academy-only requests."""
    if _build_failed or not WEIGHTS.is_file() or not CONFIG.is_file():
        return False
    return bool(_LIB or shutil.which("clang++") or shutil.which("g++") or library_path().is_file())


def available() -> bool:
    global _build_failed
    if not WEIGHTS.is_file() or not CONFIG.is_file():
        return False
    try:
        _load()
        _build_failed = False
        return True
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError):
        _build_failed = True
        return False


def _hand_buf(cards) -> bytes:
    arr = bytearray(15)
    for r in cards:
        arr[r] += 1
    return bytes(arr)


def _eval_view(v: View, use_search: bool, objective: str = "win"):
    lib = _load()
    if v.landlord is None:
        prior = (ct.c_int8 * 2)(-1, -1)
        bp = 0
        for _, m in v.history:
            if m.kind == "bid" and bp < 2:
                prior[bp] = m.rank
                bp += 1
        hand_b = _hand_buf(v.hand)
        scores = (ct.c_float * 4)()
        idx = int(lib.ddz_v9_choose_bid(
            ct.c_char_p(hand_b), bp, prior, v.bid, scores,
        ))
        if not 0 <= idx < len(v.actions):
            raise RuntimeError("V9 叫分返回无效索引")
        return idx, [float(scores[i]) for i in range(len(v.actions))], None, None, None, None

    K = len(v.actions)
    if K == 1:
        return 0, [0.0], [0.5], [0.0], [-1], [0, 0, 0, 0]

    hand_b = _hand_buf(v.hand)
    bot_b = _hand_buf(v.bottom)
    cnts = (ct.c_int * 3)(v.counts[0], v.counts[1], v.counts[2])
    hl = len(v.history)
    hs = (ct.c_int * max(1, hl))()
    hk = (ct.c_uint8 * max(1, hl))()
    hr = (ct.c_int8 * max(1, hl))()
    hlen = (ct.c_uint8 * max(1, hl))()
    hrun = (ct.c_uint8 * max(1, hl))()
    hcrd = bytearray(15 * max(1, hl))

    for i, (s0, m) in enumerate(v.history):
        hs[i] = s0
        hk[i] = KIND_TO_ID[m.kind]
        hr[i] = m.rank
        ml = len(m.cards)
        hlen[i] = ml
        hrun[i] = ml // WIDTHS[m.kind] if m.kind in WIDTHS else (1 if ml > 0 else 0)
        off = 15 * i
        for r in m.cards:
            hcrd[off + r] += 1

    hcrd_b = bytes(hcrd)
    out_scores = (ct.c_float * K)()
    out_wins = (ct.c_float * K)()
    out_nets = (ct.c_float * K)()
    out_proof = (ct.c_int8 * K)()
    out_meta = (ct.c_int * 4)()

    idx = int(lib.ddz_v9_choose_play(
        v.seat, ct.c_char_p(hand_b), cnts, v.landlord, ct.c_char_p(bot_b), v.bid,
        hl, hs, hk, hr, hlen, hrun, ct.c_char_p(hcrd_b),
        1 if use_search else 0, 1 if objective == "net" else 0, K,
        out_scores, out_wins, out_nets, out_proof, out_meta,
    ))
    if not 0 <= idx < K:
        raise RuntimeError(f"V9 出牌返回无效索引 {idx}/{K}")
    return (
        idx,
        [float(out_scores[i]) for i in range(K)],
        [float(out_wins[i]) for i in range(K)],
        [float(out_nets[i]) for i in range(K)],
        [int(out_proof[i]) for i in range(K)],
        [int(out_meta[i]) for i in range(4)],
    )


def choose(v: View, profile: str = "standard") -> int:
    if not available():
        return endplay.choose(v) if profile == "standard" else player.choose(v, "v1")
    if profile == "standard":
        bounds = endplay.bounded(v) if v.seat == v.landlord else None
        if bounds and bounds["closed"]:
            if len(bounds["optimal_indices"]) == 1:
                return bounds["optimal_indices"][0]
            _, scores, *_ = _eval_view(v, use_search=False, objective="win")
            return max(bounds["optimal_indices"], key=scores.__getitem__)
        idx, *_ = _eval_view(v, use_search=True, objective="win")
        return idx
    if profile == "fast":
        idx, *_ = _eval_view(v, use_search=False, objective="win")
        return idx
    raise ValueError("未知策略")


def analyze(v: View, objective: str = "win") -> dict:
    if objective not in player.OBJECTIVES:
        raise ValueError("不支持的分析目标")
    if not available():
        bounds = endplay.bounded(v) if objective == "win" else None
        if bounds and bounds["closed"]:
            return endplay.explain(v, bounds)
        return coaching.analyze(v, objective)

    if objective == "win" and v.seat == v.landlord:
        bounds = endplay.bounded(v)
        if bounds and bounds["closed"]:
            rep = endplay.explain(v, bounds)
            if len(bounds["optimal_indices"]) > 1:
                _, scores, *_ = _eval_view(v, use_search=False, objective="win")
                rep["choice"] = max(bounds["optimal_indices"], key=scores.__getitem__)
            return rep

    choice, scores, wins, nets, pvals, meta = _eval_view(v, use_search=True, objective=objective)
    best_val = scores[choice]
    best_indices = [i for i, s in enumerate(scores) if s == best_val]
    if choice not in best_indices:
        best_indices = [choice]

    if v.landlord is None:
        rows = []
        for i, m in enumerate(v.actions):
            rows.append({
                "index": i,
                "value": round(scores[i], 4),
                "reason": (f"V9 叫分网络评分 {scores[i]:+.2f}。"
                           f"{'推荐叫 ' + str(m.rank) + ' 分' if m.rank else '建议不叫'}。"),
            })
        return {
            "choice": choice,
            "best_indices": best_indices,
            "method": "V9 叫分神经网络（牌型结构与竞叫位置评估）",
            "exact": False,
            "actions": rows,
            "note": "分值综合 17 张起手牌控制力、牌型连贯性与前序叫分信息，仅用于当前局面动作排序。",
        }

    used_search, proof_complete, proof_nodes, worlds_used = meta
    rows = []
    for i, m in enumerate(v.actions):
        parts = []
        rest = remove(v.hand, m.cards)
        if not rest:
            parts.append("本手出完，己方立即获胜")
        elif m == PASS:
            if v.allies(v.seat, v.leader):
                parts.append("队友当前最大，过牌让队友保留领出权")
            else:
                parts.append("过牌保留手牌")
        else:
            parts.append(f"出完剩 {len(rest)} 张")
            if len(rest) <= 8:
                parts.append(f"自由领出最少再打 {player.min_leads(rest)} 手")
            if any(r in rest for r in m.cards):
                parts.append("会拆开同点组合")
        if m.kind in TRUMPS:
            parts.append("结算倍数翻倍")
        parts.append(f"估计胜率 {wins[i]*100:.1f}%、净分系数 {nets[i]:+.2f}")
        if pvals and pvals[i] == 1:
            parts.append("公开保胜验证通过")
        elif pvals and pvals[i] == 0:
            parts.append("未找到公开必胜路线，仍可能取胜")
        rows.append({"index": i, "value": round(scores[i], 4), "reason": "，".join(parts) + "。"})

    method = {
        0: "V9 神经网络（牌点注意力与历史编码）",
        1: f"V9 神经网络 + 贝叶斯信念前瞻搜索（{worlds_used} 个相容世界）",
        2: f"V9 残局双明牌精确极小极大搜索（{worlds_used} 个相容世界）",
        3: "V9 终局直接走完 / 锁倍精算",
        4: "V9 公开信息必胜证明",
    }.get(used_search, "V9 神经网络与搜索")

    report = {
        "choice": choice,
        "best_indices": best_indices,
        "method": method,
        "exact": False,
        "actions": rows,
        "note": ("排序分融合策略先验、胜率/净分估值"
                 + (f"及 {worlds_used} 个公开相容世界的配对模拟。" if worlds_used else "。")
                 + ("净分目标更侧重炸弹与春天倍数收益。" if objective == "net" else "标准目标兼顾稳胜与净分。")),
    }
    if proof_nodes > 0:
        report["proof"] = {
            "complete": bool(proof_complete),
            "nodes": proof_nodes,
            "guaranteed_indices": [i for i, pv in enumerate(pvals) if pv == 1],
        }
    return report
