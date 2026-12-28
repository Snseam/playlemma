"""Fast batched PyTorch MPS (FP16) runner for offline research teacher HyperDou-Net v1.0.

Strictly for offline research, dataset generation, and benchmarking inside research/doudizhu/v9/.
Never imported by engines/ or services/ or packaged into deployment artifacts.
"""
from functools import lru_cache
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.doudizhu import hyper, v7_bid
from benchmarks.doudizhu.open_weights import checked

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _load_hd_tensors(device=DEVICE, dtype=torch.float16):
    with ZipFile(BytesIO(checked("hd-net.pt"))) as z:
        def w(i):
            raw = z.read(f"slim_it18600_ema_bf16/data/{i}")
            arr = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32).copy()
            return torch.from_numpy(arr).to(device=device, dtype=dtype)

        field = w(0).reshape(16, 384)
        table = w(1).reshape(64, 384)
        meta = w(2).reshape(960, 384)
        blocks = []
        for i in range(3, 69, 11):
            b = [w(i + j) for j in range(11)]
            qkv = torch.cat(b[1:4], dim=0).reshape(-1, 384)  # (640, 384)
            blocks.append((
                b[0], qkv, b[4].reshape(384, 384),
                b[5], b[6].reshape(-1, 384), b[7].reshape(384, 384),
                b[8], b[9].reshape(-1, 384), b[10].reshape(384, -1),
            ))
        scale = w(69)
        la = w(70).reshape(10, 384)
        lb = w(71)
        ga = w(72).reshape(11, 384)
        gb = w(73)
        cos = torch.from_numpy(hyper.COS).to(device=device, dtype=dtype)
        sin = torch.from_numpy(hyper.SIN).to(device=device, dtype=dtype)
        return field, table, meta, blocks, scale, la, lb, ga, gb, cos, sin


@lru_cache(maxsize=4)
def get_hd_model(device_str="mps", use_fp16=True):
    dev = torch.device(device_str if (device_str == "cpu" or torch.backends.mps.is_available()) else "cpu")
    dt = torch.float16 if (use_fp16 and dev.type == "mps") else torch.float32
    return _load_hd_tensors(dev, dt)


def _rms_norm(x, scale):
    # Compute variance in float32 for numerical stability with fp16 activations
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(x.dtype)
    return x * r * scale


class BatchedHyperDou:
    """Runs B independent seat actors in lockstep on MPS (FP16) with fast contiguous KV cache."""

    def __init__(self, batch_size: int, device_str: str = "mps", use_fp16: bool = True):
        self.B = batch_size
        self.model = get_hd_model(device_str, use_fp16)
        self.device = self.model[0].device
        self.dtype = self.model[0].dtype
        # Per-layer K and V stored as (B, 64, 16, 2, 64) -> flattened (B*64, 16, 2, 64) for O(1) scatter!
        self.k_cache = [
            torch.zeros((batch_size, 64, 16, 2, 64), dtype=self.dtype, device=self.device)
            for _ in range(6)
        ]
        self.v_cache = [
            torch.zeros((batch_size, 64, 16, 2, 64), dtype=self.dtype, device=self.device)
            for _ in range(6)
        ]
        self.times = [[] for _ in range(batch_size)]
        self.rank_slots = torch.tensor(hyper.RANK_SLOTS, dtype=torch.long, device=self.device)
        self.glob_slots = torch.tensor(hyper.GLOBAL_SLOTS, dtype=torch.long, device=self.device)

    def reset_slot(self, idx: int):
        self.times[idx].clear()

    @torch.inference_mode()
    def step_batch(self, slot_ids: list[int], locals_np: np.ndarray, globs_np: np.ndarray, poses: list[int]) -> np.ndarray:
        M = len(slot_ids)
        field, table, meta, blocks, scale, la, lb, ga, gb, cos_tbl, sin_tbl = self.model

        counts = np.empty(M, dtype=np.int32)
        for k, (sid, pos) in enumerate(zip(slot_ids, poses)):
            ts = self.times[sid]
            if ts and pos <= ts[-1]:
                raise ValueError(f"Non-monotone pos {pos} <= {ts[-1]} for slot {sid}")
            ts.append(pos)
            if ts[0] <= pos - 64:
                past = sum(t <= pos - 64 for t in ts)
                del ts[:past]
                rem = len(ts) - 1
                if rem > 0:
                    for j in range(6):
                        self.k_cache[j][sid, :rem] = self.k_cache[j][sid, past:past + rem].clone()
                        self.v_cache[j][sid, :rem] = self.v_cache[j][sid, past:past + rem].clone()
            counts[k] = len(ts)

        max_c = int(counts.max())
        slot_t = torch.tensor(slot_ids, dtype=torch.long, device=self.device)
        pos_t = torch.tensor(poses, dtype=torch.long, device=self.device)
        cnt_t = torch.tensor(counts, dtype=torch.long, device=self.device)
        write_pos = cnt_t - 1
        flat_write = slot_t * 64 + write_pos  # (M,)

        loc_t = torch.from_numpy(locals_np).to(device=self.device, dtype=torch.long)
        glb_t = torch.from_numpy(globs_np).to(device=self.device, dtype=torch.long)

        x = field.unsqueeze(0).expand(M, -1, -1).clone()
        x[:, :15, :] += table[loc_t + self.rank_slots].sum(dim=2)
        x[:, 15, :] += meta[glb_t + self.glob_slots].sum(dim=1)

        cos = cos_tbl[pos_t].view(M, 1, 1, 32)
        sin = sin_tbl[pos_t].view(M, 1, 1, 32)

        t_idx = torch.arange(max_c, device=self.device).view(1, 1, 1, 1, max_c)
        valid_mask = t_idx < cnt_t.view(M, 1, 1, 1, 1)
        neg_inf = -1e4 if self.dtype == torch.float16 else -1e9

        for j, (n1, t1, t2, n2, f1, f2, n3, gate, down) in enumerate(blocks):
            qkv = F.linear(_rms_norm(x, n1), t1).view(M, 16, 10, 64)
            rot = qkv[:, :, :8, :]
            a = rot[..., 0::2]
            b = rot[..., 1::2]
            na = a * cos - b * sin
            nb = a * sin + b * cos
            rot_new = torch.stack((na, nb), dim=-1).flatten(-2)

            q = rot_new[:, :, :6, :].view(M, 16, 2, 3, 64)
            k_cur = rot_new[:, :, 6:8, :]  # (M, 16, 2, 64)
            v_cur = qkv[:, :, 8:10, :]

            # Fast contiguous flat write into (B*64, 16, 2, 64)
            kc_flat = self.k_cache[j].view(-1, 16, 2, 64)
            vc_flat = self.v_cache[j].view(-1, 16, 2, 64)
            kc_flat[flat_write] = k_cur
            vc_flat[flat_write] = v_cur

            # Fast index_select on dim 0 then slice :max_c -> permute to (M, 16, 2, max_c, 64)
            k = self.k_cache[j][:, :max_c].index_select(0, slot_t).permute(0, 2, 3, 1, 4)
            v = self.v_cache[j][:, :max_c].index_select(0, slot_t).permute(0, 2, 3, 1, 4)

            attn = torch.matmul(q, k.transpose(-1, -2)) * 0.125
            attn = attn.masked_fill(~valid_mask, neg_inf)
            attn = torch.softmax(attn.float(), dim=-1).to(self.dtype)
            temporal = torch.matmul(attn, v).reshape(M, 16, 384)
            x = x + F.linear(temporal, t2)

            qkv2 = F.linear(_rms_norm(x, n2), f1).view(M, 16, 3, 6, 64).permute(2, 0, 3, 1, 4)
            q2, k2, v2 = qkv2[0], qkv2[1], qkv2[2]
            cross = torch.softmax((torch.matmul(q2, k2.transpose(-1, -2)) * 0.125).float(), dim=-1).to(self.dtype)
            cross = torch.matmul(cross, v2).permute(0, 2, 1, 3).reshape(M, 16, 384)
            x = x + F.linear(cross, f2)

            h = F.linear(_rms_norm(x, n3), gate)
            z, u = h[..., :768], h[..., 768:]
            x = x + F.linear(F.silu(z) * u, down)

        x = _rms_norm(x, scale)
        logits_r = F.linear(x[:, :15, :], la, lb)
        parts = [logits_r[:, :n, i] for i, n in enumerate(hyper.LIMITS)]
        parts.append(F.linear(x[:, 15, :], ga, gb))
        return torch.cat(parts, dim=-1).float().cpu().numpy()


def verify_parity(n_deals: int = 16):
    from projects.doudizhu.rules import deal
    batch = BatchedHyperDou(n_deals * 3, "mps", use_fp16=True)
    n_steps = 0
    mismatches = 0
    for d in range(n_deals):
        seed = 79200001 + d
        state = deal(seed)
        ref_actors = [v7_bid.BidActor() for _ in range(3)]
        while state.turn is not None:
            v = state.actor()
            seat = v.seat
            sid = d * 3 + seat
            ref_a = ref_actors[seat]
            fields = v7_bid.public_bids(v)
            if v.landlord is None:
                local, glob = v7_bid.opening(v)
                landlord, seat_rel, calls, high = fields
                glob[0] = 1
                glob[3:5] = landlord, seat_rel
                glob[6:9] = calls + [0] * (3 - len(calls))
                glob[9] = high
                glob[13] = min(glob[20], 5) + int(high >= 2)
                logits_b = batch.step_batch([sid], local[None], glob[None], [len(calls)])[0]
                ref_choice = ref_a.choose(v)
                b_choice = int(np.argmax([logits_b[125 + m.rank] for m in v.actions]))
                if ref_choice != b_choice:
                    mismatches += 1
                n_steps += 1
                state = state.step(ref_choice)
            else:
                local, glob, pos = hyper.observation(v)
                landlord, seat_rel, calls, high = fields
                glob[0] = 1
                glob[3:5] = landlord, seat_rel
                glob[6:9] = calls + [0] * (3 - len(calls))
                glob[9] = high
                glob[13] = min(glob[20], 5) + int(high >= 2)
                legal = [(i, hyper.tokens(m)) for i, m in enumerate(v.actions)]
                prefix = []
                while True:
                    logits_b = batch.step_batch([sid], local[None], glob[None], [pos + len(calls) + len(prefix)])[0]
                    choices = sorted({seq[len(prefix)] for _, seq in legal})
                    c = max(choices, key=logits_b.__getitem__)
                    legal = [(i, seq) for i, seq in legal if seq[len(prefix)] == c]
                    prefix.append(c)
                    if len(legal[0][1]) == len(prefix):
                        b_choice = legal[0][0]
                        break
                    hyper.assemble(local, glob, prefix)
                ref_choice = ref_a.choose(v)
                if ref_choice != b_choice:
                    mismatches += 1
                n_steps += 1
                state = state.step(ref_choice)
    print(f"FP16 MPS parity: {n_deals} deals, {n_steps} decisions, mismatches={mismatches}")


if __name__ == "__main__":
    verify_parity(16)
