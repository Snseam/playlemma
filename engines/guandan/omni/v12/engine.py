"""GD108 V12 Production Player:
CardBeliefNet12 + 3-Member Set-Aware Cross-Candidate Attention Residual Network +
Exact 2P/3P Solvers + Guided-Posterior Belief MCMC + Hybrid FastNet12/OmniValNet12 Search."""
import ctypes as ct
import hashlib
import json
import math

from ..moves import decode, encode
from .build import BENCH, digest, INT, PTR, V10 as V10_BENCH, build, v9_prior, v10_weights


class V12Config(ct.Structure):
    _fields_ = [
        ("anchor", ct.c_float),
        ("bonus", ct.c_float),
        ("qWeight", ct.c_float),
        ("policyWeight", ct.c_float),
        ("disagreement", ct.c_float),
        ("minimum", ct.c_float),
        ("earlySamples", ct.c_int),
        ("earlyMidSamples", ct.c_int),
        ("midSamples", ct.c_int),
        ("lateSamples", ct.c_int),
        ("earlyPlies", ct.c_int),
        ("earlyLeafBlend", ct.c_float),
        ("midPlies", ct.c_int),
        ("midLeafBlend", ct.c_float),
        ("latePlies", ct.c_int),
        ("lateLeafBlend", ct.c_float),
        ("guidedAlpha", ct.c_float),
        ("beta", ct.c_float),
        ("burnSwaps", ct.c_int),
        ("gapSwaps", ct.c_int),
        ("chainLen", ct.c_int),
        ("searchPriorW", ct.c_float),
        ("searchValW", ct.c_float),
        ("sePenalty", ct.c_float),
        ("switchBias", ct.c_float),
        ("searchWinBonus", ct.c_float),
        ("skipGap", ct.c_float),
        ("candCut", ct.c_float),
        ("maxSearchK", ct.c_int),
        ("flatSearch", ct.c_int),
        ("useEndgame", ct.c_int),
        ("bayesEarlyK", ct.c_int),
        ("bayesEarlyMidK", ct.c_int),
        ("bayesMidK", ct.c_int),
        ("bayesEarlyMult", ct.c_int),
        ("bayesEarlyMidMult", ct.c_int),
        ("bayesMidMult", ct.c_int),
        ("bayesInvTemp", ct.c_float),
        ("bayesScale", ct.c_float),
        ("bayesClip", ct.c_float),
        ("bayesPruneHouse", ct.c_int),
        ("raceMinW", ct.c_int),
        ("raceStep", ct.c_int),
        ("raceZ", ct.c_float),
        ("raceMargin", ct.c_float),
        ("rollUseBayesFast", ct.c_int),
    ]


CONFIG_FILE = BENCH / "settings.json"


class Player:
    def __init__(self):
        manifest = json.loads((BENCH.parent.parent / "weights.json").read_bytes())
        for name, sha in manifest.items():
            if digest(BENCH.parent / name) != sha:
                raise ValueError(f"GD108 model digest mismatch for {name}")
        self.prior = v9_prior()
        self.v10_weights = v10_weights()
        v10_cfg = json.loads((V10_BENCH / "settings.json").read_text())["parameters"]
        self.v10_settings = (ct.c_float * 4)(*v10_cfg)

        self.lib = build("engine")
        self.lib.choose_v12.argtypes = [
            PTR, PTR, PTR, PTR, PTR, PTR, PTR, PTR, PTR, INT, PTR,
            INT, INT, PTR, INT, PTR, INT, INT, ct.c_uint64,
            PTR, PTR, PTR, PTR, PTR,
        ]

        self.fast = (BENCH / "fast.bin").read_bytes()
        self.bayes_fast = None
        self.card_belief = (BENCH / "card_belief.bin").read_bytes()
        self.belief_energy = (BENCH / "belief_energy.bin").read_bytes()
        self.omni_val = (BENCH / "omni_val.bin").read_bytes()
        self.num_core = 3
        self.core_weights = b"".join((BENCH / f"core{i}.bin").read_bytes() for i in (1, 2, 3))

        expected = {
            "fast": (self.fast, 4 * self.lib.v12_fast_params()),
            "bayes_fast": (self.bayes_fast, 4 * self.lib.v12_bayes_fast_params()),
            "card_belief": (self.card_belief, 4 * self.lib.v12_cb_params()),
            "belief_energy": (self.belief_energy, 4 * self.lib.v12_be_params()),
            "omni_val": (self.omni_val, 4 * self.lib.v12_omni_params()),
            "core": (self.core_weights, self.num_core * 4 * self.lib.v12_setcore_params()),
        }
        for name, (blob, size) in expected.items():
            if blob is None:
                continue
            if len(blob) != size:
                raise ValueError(f"invalid V12 {name} byte size: {len(blob)} != {size}")
            if not all(map(math.isfinite, memoryview(blob).cast("f"))):
                raise ValueError(f"invalid V12 {name} weights (non-finite)")

        settings = json.loads(CONFIG_FILE.read_bytes())["parameters"]
        if settings.keys() != {name for name, _ in V12Config._fields_}:
            raise ValueError("unexpected V12 settings")
        self.cfg = V12Config(**settings)

        self.changed = 0
        self.rollouts = 0
        self.endgames = 0

    def rank(self, obs):
        if obs.resisted or obs.tribute:
            raise ValueError("V12 supports independent single deals only")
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
        rc = self.lib.choose_v12(
            self.prior, self.v10_weights, self.v10_settings,
            self.fast, self.bayes_fast, self.card_belief, self.belief_energy, self.omni_val,
            self.core_weights, self.num_core, ct.byref(self.cfg),
            obs.level, start, raw, len(obs.history), cards, len(cards), obs.seat, key,
            out_move, cands_buf, scores_buf, ct.byref(num_out), info_out,
        )
        if rc != 0:
            raise ValueError(f"V12 observation error: {rc}")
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
            raise ValueError("V12 supports independent single deals only")
        if len(obs.moves) == 1:
            return 0
        best_pos, ids, _ = self.rank(obs)
        return ids[best_pos]
