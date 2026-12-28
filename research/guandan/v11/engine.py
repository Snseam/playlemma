"""V11 Production Player: CoreNet (560-dim Residual Belief-Bottleneck Ensemble) +
Exact C++ 2-Player Endgame Solver + Surgical Belief-CRN Search."""
import ctypes as ct
import hashlib
import json
import math
from pathlib import Path

from research.guandan.v9.policy import decode, encode
from .build import BENCH, CACHE, INT, PTR, V10 as V10_BENCH, build, v9_prior, v10_weights


class FinalConfig(ct.Structure):
    _fields_ = [
        ("anchor", ct.c_float),
        ("bonus", ct.c_float),
        ("disagreement", ct.c_float),
        ("minimum", ct.c_float),
        ("baseSamples", ct.c_int),
        ("earlySamples", ct.c_int),
        ("lateSamples", ct.c_int),
        ("beta", ct.c_float),
        ("searchPriorW", ct.c_float),
        ("searchValW", ct.c_float),
        ("sePenalty", ct.c_float),
        ("switchBias", ct.c_float),
        ("searchWinBonus", ct.c_float),
        ("skipGap", ct.c_float),
        ("candCut", ct.c_float),
        ("maxSearchK", ct.c_int),
        ("chainLen", ct.c_int),
        ("useEndgame", ct.c_int),
    ]


CONFIG_FILE = BENCH / "settings.json"


class Player:
    def __init__(
        self,
        *,
        core_dir: Path | None = None,
        fast_path: Path | None = None,
        belief_path: Path | None = None,
        settings: dict | None = None,
        **overrides,
    ):
        self.prior = v9_prior()
        self.v10_weights = v10_weights()
        v10_cfg = json.loads((V10_BENCH / "settings.json").read_text())["parameters"]
        self.v10_settings = (ct.c_float * 4)(*v10_cfg)

        base_dir = Path(core_dir) if core_dir is not None else (BENCH if (BENCH / "core1.bin").is_file() else CACHE / "r1")
        self.core_weights = (base_dir / "core1.bin").read_bytes() + (base_dir / "core2.bin").read_bytes()
        f_path = Path(fast_path) if fast_path is not None else (base_dir / "fast.bin" if (base_dir / "fast.bin").is_file() else CACHE / "fast-v1.bin")
        b_path = Path(belief_path) if belief_path is not None else (base_dir / "belief.bin" if (base_dir / "belief.bin").is_file() else CACHE / "belief-v1.bin")
        self.fast = f_path.read_bytes()
        self.belief = b_path.read_bytes()

        for name, blob in (("core", self.core_weights), ("fast", self.fast), ("belief", self.belief)):
            if not all(map(math.isfinite, memoryview(blob).cast("f"))):
                raise ValueError(f"invalid V11 {name} weights")

        defaults = dict(
            anchor=0.35, bonus=2.0, disagreement=0.14, minimum=0.01,
            baseSamples=32, earlySamples=0, lateSamples=64, beta=0.55,
            searchPriorW=0.45, searchValW=0.15, sePenalty=0.30, switchBias=0.03,
            searchWinBonus=1.2, skipGap=1.25, candCut=1.40, maxSearchK=5,
            chainLen=3, useEndgame=1,
        )
        if settings is None and core_dir is None and CONFIG_FILE.is_file():
            defaults.update(json.loads(CONFIG_FILE.read_text())["parameters"])
        elif settings is not None:
            defaults.update(settings)
        defaults.update(overrides)
        self.cfg = FinalConfig(**defaults)

        self.lib = build("final_engine")
        self.lib.choose_v11.argtypes = [
            PTR, PTR, PTR, PTR, PTR, PTR, PTR,
            INT, INT, PTR, INT, PTR, INT, INT, ct.c_uint64,
            PTR, PTR, PTR, PTR, PTR,
        ]
        if len(self.core_weights) != 2 * 4 * self.lib.final_core_params():
            raise ValueError("invalid V11 CoreNet byte size")
        self.changed = 0
        self.rollouts = 0
        self.endgames = 0

    def rank(self, obs):
        if obs.resisted or obs.tribute:
            raise ValueError("V11 supports independent single deals only")
        if len(obs.moves) == 1:
            return 0, [0], [0.0]
        raw = b"".join(encode(m) for _, m in obs.history)
        start = obs.history[0][0] if obs.history else obs.seat
        cards = bytes(obs.hand)
        key_bytes = hashlib.blake2b(
            bytes([start, obs.level, obs.seat]) + cards + raw, digest_size=8
        ).digest()
        key = int.from_bytes(key_bytes, "little") or 1
        out_move = ct.create_string_buffer(14)
        cands_buf = ct.create_string_buffer(16 * 14)
        scores_buf = (ct.c_float * 16)()
        num_out = INT()
        info_out = (INT * 3)()
        rc = self.lib.choose_v11(
            self.prior, self.v10_weights, self.v10_settings,
            self.fast, self.belief, self.core_weights, ct.byref(self.cfg),
            obs.level, start, raw, len(obs.history), cards, len(cards), obs.seat, key,
            out_move, cands_buf, scores_buf, ct.byref(num_out), info_out,
        )
        if rc != 0:
            raise ValueError(f"V11 observation error: {rc}")
        self.changed += info_out[0]
        self.rollouts += info_out[1]
        self.endgames += info_out[2]

        chosen_mv = decode(out_move.raw)
        chosen_idx = obs.moves.index(chosen_mv)
        n = num_out.value
        ids, scores = [], []
        best_pos = 0
        for i in range(n):
            mv = decode(cands_buf.raw[14 * i : 14 * i + 14])
            idx = obs.moves.index(mv)
            ids.append(idx)
            scores.append(float(scores_buf[i]))
            if idx == chosen_idx:
                best_pos = i
        return best_pos, ids, scores

    def __call__(self, obs):
        if obs.resisted or obs.tribute:
            raise ValueError("V11 supports independent single deals only")
        if len(obs.moves) == 1:
            return 0
        best_pos, ids, _ = self.rank(obs)
        return ids[best_pos]
