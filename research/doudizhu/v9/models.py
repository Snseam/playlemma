"""First-party PyTorch models for PlayLemma DDZ54 V9 (PlayNetV9, BidNetV9, RollNetV9).

Every layer uses clean, standard primitives (Linear, RMSNorm, depthwise Conv1d k=3,
multi-head self-attention, SiLU/ReLU) so that the C++17 inference engine
(engines/doudizhu/ddz_net.hpp) reproduces forward passes bit-for-bit.
"""
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

NUM_RANKS = 15
RANK_FEAT_DIM = 40
GLOB_FEAT_DIM = 64
HIST_LEN = 16
HIST_FEAT_DIM = 40
ACT_FEAT_DIM = 56

BID_RANK_DIM = 24
BID_GLOB_DIM = 48

ROLL_STATE_DIM = 124  # my_hand(15) + unseen(15) + rem_bottom(15) + target(15) + glob(64)
ROLL_ACT_DIM = 71     # act_feat(56) + act_cards(15)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class RankTransformerBlock(nn.Module):
    """Pre-RMSNorm block with local rank-adjacency Conv1d(k=3 on ranks 0..11),
    global Multi-Head Self-Attention across all tokens, and SwiGLU FFN."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # Depthwise local conv over sequential ranks 3..A (indices 0..11)
        self.conv_norm = RMSNorm(dim)
        self.rank_conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)

        self.attn_norm = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)

        self.ffn_norm = RMSNorm(dim)
        self.w_gate_up = nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D), where 0..11 are sequential ranks 3..A
        seq_part = self.conv_norm(x[:, :12, :]).transpose(1, 2)  # (B, D, 12)
        seq_conv = F.silu(self.rank_conv(seq_part)).transpose(1, 2)
        x = torch.cat([x[:, :12, :] + seq_conv, x[:, 12:, :]], dim=1)

        # Multi-head self-attention (contiguous 3D bmm — 3x faster on Apple MPS!)
        B, T, D = x.shape
        h = self.attn_norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2).reshape(B * self.num_heads, T, self.head_dim)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2).reshape(B * self.num_heads, T, self.head_dim)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2).reshape(B * self.num_heads, T, self.head_dim)
        scale = self.head_dim ** -0.5
        attn = torch.softmax(torch.bmm(q, k.transpose(1, 2)) * scale, dim=-1)
        out = torch.bmm(attn, v).view(B, self.num_heads, T, self.head_dim).transpose(1, 2).reshape(B, T, D)
        x = x + self.attn_out(out)

        # SwiGLU FFN
        gu = self.w_gate_up(self.ffn_norm(x))
        g, u = gu.chunk(2, dim=-1)
        x = x + self.w_down(F.silu(g) * u)
        return x


class PlayNetV9(nn.Module):
    """First-party PlayLemma DDZ54 V9 Play Policy + Value + Distribution Network.

    State encoder runs ONCE per decision (18 tokens x D=128, 4 blocks).
    Action scorer uses the exact linear-factorization rank-pooling trick so scoring
    K legal actions needs only lightweight vector adds + a compact 192->128->11 MLP.
    """

    def __init__(self, dim: int = 128, num_heads: int = 4, ffn_dim: int = 256,
                 num_blocks: int = 4, hist_dim: int = 96, act_hid1: int = 192, act_hid2: int = 128):
        super().__init__()
        self.dim = dim
        self.hist_dim = hist_dim
        self.act_hid1 = act_hid1
        self.act_hid2 = act_hid2

        # History encoder: (B, 16, 40) -> 2 summary tokens (short=last4, long=attn-pooled16)
        self.hist_in = nn.Linear(HIST_FEAT_DIM, hist_dim)
        self.hist_conv1 = nn.Conv1d(hist_dim, hist_dim, kernel_size=3, padding=1, groups=hist_dim)
        self.hist_pw1 = nn.Linear(hist_dim, hist_dim)
        self.hist_conv2 = nn.Conv1d(hist_dim, hist_dim, kernel_size=3, padding=2, dilation=2, groups=hist_dim)
        self.hist_pw2 = nn.Linear(hist_dim, hist_dim)
        self.hist_attn = nn.Linear(hist_dim, 1)
        self.hist_short_proj = nn.Linear(hist_dim, dim)
        self.hist_long_proj = nn.Linear(hist_dim, dim)

        # Token embeddings
        self.rank_in = nn.Linear(RANK_FEAT_DIM, dim)
        self.rank_pos = nn.Parameter(torch.randn(NUM_RANKS, dim) * 0.02)
        self.glob_in = nn.Linear(GLOB_FEAT_DIM, dim)

        # 4 Rank-Transformer blocks over 18 tokens
        self.blocks = nn.ModuleList([
            RankTransformerBlock(dim, num_heads, ffn_dim) for _ in range(num_blocks)
        ])
        self.final_norm = RMSNorm(dim)

        # Factorized state->action projections (computed ONCE per state)
        self.state_proj = nn.Linear(4 * dim, act_hid1, bias=False)
        self.play_rank_proj = nn.Linear(dim, act_hid1, bias=False)
        self.rest_rank_proj = nn.Linear(dim, act_hid1, bias=False)
        self.core_rank_proj = nn.Linear(dim, act_hid1, bias=False)

        # Action MLP head
        self.act_feat_proj = nn.Linear(ACT_FEAT_DIM, act_hid1, bias=True)
        self.act_fc2 = nn.Linear(act_hid1, act_hid2)
        # 11 outputs: [0]=policy_logit, [1]=win_logit, [2]=net_val, [3..10]=8-bucket dist logits
        self.act_out = nn.Linear(act_hid2, 11)

    def encode_state(self, rank_x: torch.Tensor, glob_x: torch.Tensor, hist_x: torch.Tensor):
        """
        rank_x: (B, 15, 40)
        glob_x: (B, 64)
        hist_x: (B, 16, 40)
        Returns: s_proj (B, H1), P_play (B, 15, H1), P_rest (B, 15, H1), P_core (B, 15, H1), base_rest (B, H1)
        """
        # History branch
        h = F.silu(self.hist_in(hist_x))  # (B, 16, Dh)
        h1 = F.silu(self.hist_pw1(F.silu(self.hist_conv1(h.transpose(1, 2)).transpose(1, 2))))
        h = h + h1
        h2 = F.silu(self.hist_pw2(F.silu(self.hist_conv2(h.transpose(1, 2)).transpose(1, 2))))
        h = h + h2
        short_tok = self.hist_short_proj(h[:, -4:, :].mean(dim=1))  # (B, D)
        w = torch.softmax(self.hist_attn(h).squeeze(-1), dim=-1)    # (B, 16)
        long_tok = self.hist_long_proj((h * w.unsqueeze(-1)).sum(dim=1))  # (B, D)

        # Assemble 18 tokens
        r_tok = self.rank_in(rank_x) + self.rank_pos.unsqueeze(0)   # (B, 15, D)
        g_tok = self.glob_in(glob_x).unsqueeze(1)                   # (B, 1, D)
        tokens = torch.cat([r_tok, g_tok, short_tok.unsqueeze(1), long_tok.unsqueeze(1)], dim=1)  # (B, 18, D)

        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.final_norm(tokens)

        R = tokens[:, :15, :]  # (B, 15, D)
        S = torch.cat([tokens[:, 15, :], tokens[:, 16, :], tokens[:, 17, :], R.mean(dim=1)], dim=-1)  # (B, 4*D)

        s_proj = self.state_proj(S)              # (B, H1)
        P_play = self.play_rank_proj(R)          # (B, 15, H1)
        P_rest = self.rest_rank_proj(R)          # (B, 15, H1)
        P_core = self.core_rank_proj(R)          # (B, 15, H1)

        # Recover exact hand card counts from rank_x[:, :, 0..3] (one-hot 1..4) -> (B, 15)
        hand_cnt = (rank_x[:, :, 0] + 2.0 * rank_x[:, :, 1] +
                    3.0 * rank_x[:, :, 2] + 4.0 * rank_x[:, :, 3])
        base_rest = torch.bmm((hand_cnt * 0.25).unsqueeze(1), P_rest).squeeze(1)  # (B, H1)
        P_diff = 0.5 * P_play - 0.25 * P_rest                                     # (B, 15, H1)
        return s_proj + base_rest, P_diff, P_core

    def score_actions_flat(
        self,
        rank_x: torch.Tensor,
        glob_x: torch.Tensor,
        hist_x: torch.Tensor,
        act_state_idx: torch.Tensor,  # (A,) int64 mapping each action -> state index in 0..B-1
        act_feat: torch.Tensor,       # (A, 56) float32
        act_cards: torch.Tensor,      # (A, 15) float32 (card counts 0..4)
        act_core: torch.Tensor,       # (A,) int64 (-1 for pass, else 0..14)
    ) -> torch.Tensor:
        """Returns (A, 11) outputs for flattened batch of variable-K legal actions."""
        base_proj, P_diff, P_core = self.encode_state(rank_x, glob_x, hist_x)
        # Gather per-action state base projection: (A, H1)
        h = base_proj[act_state_idx]
        # Add card-weighted P_diff: sum_r act_cards[a, r] * P_diff[s(a), r, :]
        # Efficiently computed via gather on P_diff: (A, 15, H1) -> einsum
        h = h + torch.einsum("ar,arh->ah", act_cards, P_diff[act_state_idx])
        # Add core rank projection when core >= 0
        valid_core = act_core >= 0
        safe_core = act_core.clamp(min=0)
        core_vec = P_core[act_state_idx, safe_core] * valid_core.unsqueeze(-1).float()
        h = h + core_vec
        # Add explicit action features
        h = F.silu(h + self.act_feat_proj(act_feat))
        h = F.silu(self.act_fc2(h))
        return self.act_out(h)

    def score_actions_padded(
        self,
        rank_x: torch.Tensor,     # (B, 15, 40)
        glob_x: torch.Tensor,     # (B, 64)
        hist_x: torch.Tensor,     # (B, 16, 40)
        act_feat: torch.Tensor,   # (B, K, 56)
        act_cards: torch.Tensor,  # (B, K, 15)
        core_oh: torch.Tensor,    # (B, K, 15) one-hot (all zeros for PASS)
    ) -> torch.Tensor:
        """Pure dense bmm forward pass (B, K, 11) — 30x+ faster on Apple MPS."""
        base_proj, P_diff, P_core = self.encode_state(rank_x, glob_x, hist_x)
        h = (
            base_proj.unsqueeze(1)
            + torch.bmm(act_cards, P_diff)
            + torch.bmm(core_oh, P_core)
            + self.act_feat_proj(act_feat)
        )
        return self.act_out(F.silu(self.act_fc2(F.silu(h))))


class BidNetV9(nn.Module):
    """First-party PlayLemma DDZ54 V9 Bidding Policy + Counterfactual Value Network."""

    def __init__(self, dim: int = 96, num_heads: int = 4, ffn_dim: int = 192, num_blocks: int = 2):
        super().__init__()
        self.dim = dim
        self.rank_in = nn.Linear(BID_RANK_DIM, dim)
        self.rank_pos = nn.Parameter(torch.randn(NUM_RANKS, dim) * 0.02)
        self.glob_in = nn.Linear(BID_GLOB_DIM, dim)
        self.blocks = nn.ModuleList([
            RankTransformerBlock(dim, num_heads, ffn_dim) for _ in range(num_blocks)
        ])
        self.final_norm = RMSNorm(dim)
        self.fc1 = nn.Linear(3 * dim, 128)
        # 12 outputs: [0..3]=bid policy logits, [4..7]=Q_net(0..3), [8..11]=Q_win_logit(0..3)
        self.fc2 = nn.Linear(128, 12)

    def forward(self, rank_x: torch.Tensor, glob_x: torch.Tensor) -> torch.Tensor:
        r_tok = self.rank_in(rank_x) + self.rank_pos.unsqueeze(0)  # (B, 15, D)
        g_tok = self.glob_in(glob_x).unsqueeze(1)                  # (B, 1, D)
        x = torch.cat([r_tok, g_tok], dim=1)                       # (B, 16, D)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        R = x[:, :15, :]
        pooled = torch.cat([x[:, 15, :], R.mean(dim=1), R.max(dim=1).values], dim=-1)
        h = F.silu(self.fc1(pooled))
        return self.fc2(h)


class RollNetV9(nn.Module):
    """Ultra-fast ~25K-param rollout policy (~12 us/step in C++) for V9-Standard belief search."""

    def __init__(self, hidden: int = 96):
        super().__init__()
        self.hidden = hidden
        self.state_fc = nn.Linear(ROLL_STATE_DIM, hidden)
        self.act_fc = nn.Linear(ROLL_ACT_DIM, hidden, bias=False)
        self.out_fc = nn.Linear(hidden, 2)  # [0]=policy logit, [1]=state-action win_logit

    def forward_flat(
        self,
        state_x: torch.Tensor,       # (B, 124)
        act_state_idx: torch.Tensor, # (A,)
        act_x: torch.Tensor,         # (A, 71)
    ) -> torch.Tensor:
        s_h = self.state_fc(state_x)                      # (B, H)
        h = F.relu(s_h[act_state_idx] + self.act_fc(act_x))
        return self.out_fc(h)

    def forward_padded(self, state_x: torch.Tensor, act_x: torch.Tensor) -> torch.Tensor:
        # state_x: (B, 124), act_x: (B, K, 71) -> (B, K, 2)
        h = F.relu(self.state_fc(state_x).unsqueeze(1) + self.act_fc(act_x))
        return self.out_fc(h)


def _ordered_block_params(blk: RankTransformerBlock):
    return [
        blk.conv_norm.weight,
        blk.rank_conv.weight,
        blk.rank_conv.bias,
        blk.attn_norm.weight,
        blk.qkv.weight,
        blk.attn_out.weight,
        blk.ffn_norm.weight,
        blk.w_gate_up.weight,
        blk.w_down.weight,
    ]


def export_fp16_weights(path: Path, play_net: PlayNetV9, bid_net: BidNetV9, roll_net: RollNetV9,
                        magic: bytes = b"PLDZV901"):
    """Export all three V9 models into a single compact binary file (FP16 weights, explicit order matching ddz_net.hpp)."""
    p_list = [
        play_net.rank_pos,
        play_net.hist_in.weight, play_net.hist_in.bias,
        play_net.hist_conv1.weight, play_net.hist_conv1.bias,
        play_net.hist_pw1.weight, play_net.hist_pw1.bias,
        play_net.hist_conv2.weight, play_net.hist_conv2.bias,
        play_net.hist_pw2.weight, play_net.hist_pw2.bias,
        play_net.hist_attn.weight, play_net.hist_attn.bias,
        play_net.hist_short_proj.weight, play_net.hist_short_proj.bias,
        play_net.hist_long_proj.weight, play_net.hist_long_proj.bias,
        play_net.rank_in.weight, play_net.rank_in.bias,
        play_net.glob_in.weight, play_net.glob_in.bias,
    ]
    for blk in play_net.blocks:
        p_list.extend(_ordered_block_params(blk))
    p_list.extend([
        play_net.final_norm.weight,
        play_net.state_proj.weight,
        play_net.play_rank_proj.weight,
        play_net.rest_rank_proj.weight,
        play_net.core_rank_proj.weight,
        play_net.act_feat_proj.weight, play_net.act_feat_proj.bias,
        play_net.act_fc2.weight, play_net.act_fc2.bias,
        play_net.act_out.weight, play_net.act_out.bias,
    ])

    b_list = [
        bid_net.rank_pos,
        bid_net.rank_in.weight, bid_net.rank_in.bias,
        bid_net.glob_in.weight, bid_net.glob_in.bias,
    ]
    for blk in bid_net.blocks:
        b_list.extend(_ordered_block_params(blk))
    b_list.extend([
        bid_net.final_norm.weight,
        bid_net.fc1.weight, bid_net.fc1.bias,
        bid_net.fc2.weight, bid_net.fc2.bias,
    ])

    r_list = [
        roll_net.state_fc.weight, roll_net.state_fc.bias,
        roll_net.act_fc.weight,
        roll_net.out_fc.weight, roll_net.out_fc.bias,
    ]

    assert sum(p.numel() for p in p_list) == sum(p.numel() for p in play_net.parameters())
    assert sum(p.numel() for p in b_list) == sum(p.numel() for p in bid_net.parameters())
    assert sum(p.numel() for p in r_list) == sum(p.numel() for p in roll_net.parameters())

    counts = [sum(p.numel() for p in lst) for lst in (p_list, b_list, r_list)]
    flat = np.concatenate([
        p.detach().cpu().float().numpy().ravel() for lst in (p_list, b_list, r_list) for p in lst
    ]).astype(np.float16)
    header = magic + struct.pack("<IIII", len(flat), counts[0], counts[1], counts[2])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + flat.tobytes())
    return counts, len(header) + flat.nbytes


if __name__ == "__main__":
    pn = PlayNetV9()
    bn = BidNetV9()
    rn = RollNetV9()
    print("PlayNetV9 params:", sum(p.numel() for p in pn.parameters()))
    print("BidNetV9  params:", sum(p.numel() for p in bn.parameters()))
    print("RollNetV9 params:", sum(p.numel() for p in rn.parameters()))
