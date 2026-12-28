"""Full V11 player: V11-Net (2-seed 560-dim Residual MLP) + V11-Search + EndgameSolver."""
import ctypes as ct
import hashlib
import json
import math
from pathlib import Path

from research.guandan.v9.policy import decode, encode
from .build import BENCH, CACHE, INT, PTR, V10 as V10_BENCH, build, v9_prior, v10_weights


class V11Config(ct.Structure):
    _fields_ = [
        ("baseSamples", ct.c_int),
        ("beta", ct.c_float),
        ("priorWeight", ct.c_float),
        ("valueWeight", ct.c_float),
        ("sePenalty", ct.c_float),
        ("switchBias", ct.c_float),
        ("winBonus", ct.c_float),
        ("skipGap", ct.c_float),
        ("netUtilW", ct.c_float),
        ("netDistW", ct.c_float),
        ("netLogitW", ct.c_float),
        ("netDisagree", ct.c_float),
        ("v10Anchor", ct.c_float),
        ("chainLen", ct.c_int),
        ("useEndgame", ct.c_int),
        ("flatSearch", ct.c_int),
    ]


class Player:
    def __init__(
        self,
        *,
        fast_path: Path | None = None,
        belief_path: Path | None = None,
        net_path: Path | None = None,
        base_samples: int = 36,
        beta: float = 0.55,
        prior_weight: float = 0.45,
        value_weight: float = 0.25,
        se_penalty: float = 0.28,
        switch_bias: float = 0.025,
        win_bonus: float = 1.0,
        skip_gap: float = 1.6,
        net_util_w: float = 0.55,
        net_dist_w: float = 0.45,
        net_logit_w: float = 0.25,
        net_disagree: float = 0.12,
        v10_anchor: float = 0.15,
        chain_len: int = 3,
        use_endgame: int = 1,
        flat_search: int = 1,
    ):
        self.prior = v9_prior()
        self.v10_weights = v10_weights()
        v10_cfg = json.loads((V10_BENCH / "settings.json").read_text())["parameters"]
        self.v10_settings = (ct.c_float * 4)(*v10_cfg)

        fast_file = fast_path or (BENCH / "fast.bin" if (BENCH / "fast.bin").is_file() else CACHE / "fast-v2.bin")
        belief_file = belief_path or (BENCH / "belief.bin" if (BENCH / "belief.bin").is_file() else CACHE / "belief-v2.bin")
        if net_path is not None:
            self.v11_weights = Path(net_path).read_bytes()
        elif (BENCH / "net1.bin").is_file() and (BENCH / "net2.bin").is_file():
            self.v11_weights = (BENCH / "net1.bin").read_bytes() + (BENCH / "net2.bin").read_bytes()
        else:
            self.v11_weights = (CACHE / "net1.bin").read_bytes() + (CACHE / "net2.bin").read_bytes()

        self.fast = Path(fast_file).read_bytes()
        self.belief = Path(belief_file).read_bytes()
        for name, blob in (("fast", self.fast), ("belief", self.belief), ("v11_net", self.v11_weights)):
            if not all(map(math.isfinite, memoryview(blob).cast("f"))):
                raise ValueError(f"invalid V11 {name} weights")

        self.cfg = V11Config(
            baseSamples=base_samples,
            beta=beta,
            priorWeight=prior_weight,
            valueWeight=value_weight,
            sePenalty=se_penalty,
            switchBias=switch_bias,
            winBonus=win_bonus,
            skipGap=skip_gap,
            netUtilW=net_util_w,
            netDistW=net_dist_w,
            netLogitW=net_logit_w,
            netDisagree=net_disagree,
            v10Anchor=v10_anchor,
            chainLen=chain_len,
            useEndgame=use_endgame,
            flatSearch=flat_search,
        )
        self.lib = build("player_v2")
        self.lib.choose11.argtypes = [
            PTR, PTR, PTR, PTR, PTR, PTR, PTR,
            INT, INT, PTR, INT, PTR, INT, INT, ct.c_uint64,
            PTR, PTR, PTR, PTR, PTR,
        ]
        if len(self.v11_weights) != 2 * 4 * self.lib.v11_net_params():
            raise ValueError("invalid V11-Net ensemble byte size")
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
        rc = self.lib.choose11(
            self.prior, self.v10_weights, self.v10_settings,
            self.fast, self.belief, self.v11_weights, ct.byref(self.cfg),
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
