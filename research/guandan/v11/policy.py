"""Deterministic V11 Information-Set Search player for GD108-v1."""
import ctypes as ct
import hashlib
import json
import math
from pathlib import Path

from research.guandan.v9.policy import decode, encode
from .build import BENCH, CACHE, INT, PTR, V10 as V10_BENCH, build, v9_prior, v10_weights


class SearchConfig(ct.Structure):
    _fields_ = [
        ("baseSamples", ct.c_int),
        ("beta", ct.c_float),
        ("priorWeight", ct.c_float),
        ("valueWeight", ct.c_float),
        ("sePenalty", ct.c_float),
        ("switchBias", ct.c_float),
        ("winBonus", ct.c_float),
        ("skipGap", ct.c_float),
        ("leafBlend", ct.c_float),
        ("leafPly", ct.c_int),
        ("maxPlies", ct.c_int),
        ("useEndgame", ct.c_int),
        ("chainLen", ct.c_int),
        ("useV8Rollout", ct.c_int),
        ("flatSearch", ct.c_int),
    ]


class Player:
    def __init__(
        self,
        *,
        fast_path: Path | None = None,
        belief_path: Path | None = None,
        base_samples: int = 48,
        beta: float = 0.55,
        prior_weight: float = 0.35,
        value_weight: float = 0.20,
        se_penalty: float = 0.28,
        switch_bias: float = 0.025,
        win_bonus: float = 1.0,
        skip_gap: float = 2.0,
        leaf_blend: float = 0.0,
        leaf_ply: int = 16,
        max_plies: int = 0,
        use_endgame: int = 1,
        chain_len: int = 3,
        use_v8_rollout: int = 0,
        flat_search: int = 1,
    ):
        self.prior = v9_prior()
        self.v10_weights = v10_weights()
        v10_cfg = json.loads((V10_BENCH / "settings.json").read_text())["parameters"]
        self.v10_settings = (ct.c_float * 4)(*v10_cfg)

        fast_file = fast_path or (BENCH / "fast.bin" if (BENCH / "fast.bin").is_file() else CACHE / "fast-v1.bin")
        belief_file = belief_path or (BENCH / "belief.bin" if (BENCH / "belief.bin").is_file() else CACHE / "belief-v1.bin")
        self.fast = Path(fast_file).read_bytes()
        self.belief = Path(belief_file).read_bytes()
        if not all(map(math.isfinite, memoryview(self.fast).cast("f"))):
            raise ValueError("invalid V11 fast policy weights")
        if not all(map(math.isfinite, memoryview(self.belief).cast("f"))):
            raise ValueError("invalid V11 belief weights")

        self.cfg = SearchConfig(
            baseSamples=base_samples,
            beta=beta,
            priorWeight=prior_weight,
            valueWeight=value_weight,
            sePenalty=se_penalty,
            switchBias=switch_bias,
            winBonus=win_bonus,
            skipGap=skip_gap,
            leafBlend=leaf_blend,
            leafPly=leaf_ply,
            maxPlies=max_plies,
            useEndgame=use_endgame,
            chainLen=chain_len,
            useV8Rollout=use_v8_rollout,
            flatSearch=flat_search,
        )
        self.lib = build("search")
        self.lib.search11.argtypes = [
            PTR, PTR, PTR, PTR, PTR, PTR,
            INT, INT, PTR, INT, PTR, INT, INT, ct.c_uint64,
            PTR, PTR, PTR, PTR, PTR,
        ]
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
        rc = self.lib.search11(
            self.prior, self.v10_weights, self.v10_settings,
            self.fast, self.belief, ct.byref(self.cfg),
            obs.level, start, raw, len(obs.history), cards, len(cards), obs.seat, key,
            out_move, cands_buf, scores_buf, ct.byref(num_out), info_out,
        )
        if rc != 0:
            raise ValueError(f"V11 search observation error: {rc}")
        self.changed += info_out[0]
        self.rollouts += info_out[1]
        self.endgames += info_out[2]

        chosen_mv = decode(out_move.raw)
        chosen_idx = obs.moves.index(chosen_mv)
        n = num_out.value
        ids = []
        scores = []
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
