"""V10 raw action scores. M/L/T parameter counts 467555/1402723/2029955.

Inputs ranks [B,13,16], public history [B,T,64] oldest first/right-padded,
lengths [B] int64 on the same device, global_x [B,32], actions [B,A,128].
Outputs [B,A,3] have no activation. T accepts at most 32 history events.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F


class ResidualMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)

    def forward(self, x):
        return F.relu(x + self.fc2(F.relu(self.fc1(x))))


class ActionPolicy(nn.Module):
    """Common state/action tower with unprefixed keys for native implementations."""
    def __init__(self, state_features, width, blocks):
        super().__init__()
        self.state_in = nn.Linear(state_features, width)
        self.state_blocks = nn.ModuleList(ResidualMLP(width) for _ in range(blocks))
        self.state_out = nn.Linear(width, 64)
        self.action_in = nn.Linear(128, 64)
        self.action_out = nn.Linear(64, 64)
        self.joint_in = nn.Linear(192, 32)
        self.joint_out = nn.Linear(32, 3)

    def action_scores(self, state, actions):
        state = F.relu(self.state_in(state))
        for block in self.state_blocks:
            state = block(state)
        u = F.relu(self.state_out(state))
        v = F.relu(self.action_out(F.relu(self.action_in(actions))))
        u = u.unsqueeze(1).expand(-1, actions.shape[1], -1)
        return self.joint_out(F.relu(self.joint_in(torch.cat((u, v, u*v), dim=-1))))


class ConvGRUPolicy(ActionPolicy):
    def __init__(self, width):
        super().__init__(512, width, 2)
        self.rank_in = nn.Conv1d(16, 32, 1)
        self.rank_blocks = nn.ModuleList(nn.Conv1d(32, 32, 3, padding=d, dilation=d)
                                         for d in (1, 1, 2, 2))
        self.history_gru = nn.GRU(64, 64, batch_first=True)
        self.width = width

    def encode_state(self, ranks, history, lengths, global_x):
        r = F.relu(self.rank_in(ranks.transpose(1, 2)))
        for conv in self.rank_blocks:
            r = F.relu(r + conv(r))
        r = r.flatten(1)  # channel-major [32,13] flattening
        if history.shape[1] == 0:
            h = history.new_zeros((history.shape[0], 64))
        else:
            sequence, _ = self.history_gru(history)
            index = (lengths - 1).clamp_min(0)
            h = sequence.gather(1, index[:, None, None].expand(-1, 1, 64)).squeeze(1)
            h = h * (lengths > 0).to(h.dtype).unsqueeze(1)
        return torch.cat((r, h, global_x), dim=1)

    def forward(self, ranks, history, lengths, global_x, actions):
        return self.action_scores(self.encode_state(ranks, history, lengths, global_x), actions)


class Attention(nn.Module):
    def __init__(self, width=192, inner=128, heads=4):
        super().__init__()
        self.query = nn.Linear(width, inner)
        self.key = nn.Linear(width, inner)
        self.value = nn.Linear(width, inner)
        self.out = nn.Linear(inner, width)
        self.heads = heads
        self.head_dim = inner // heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self, query, context, valid):
        b, n, _ = query.shape
        klen = context.shape[1]
        q = self.query(query).reshape(b, n, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(context).reshape(b, klen, self.heads, self.head_dim).transpose(1, 2)
        v = self.value(context).reshape(b, klen, self.heads, self.head_dim).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        logits = logits.masked_fill(~valid[:, None, None, :], float('-inf'))
        weights = torch.softmax(logits.float(), dim=-1).to(q.dtype)
        merged = torch.matmul(weights, v).transpose(1, 2).reshape(b, n, -1)
        return self.out(merged)


class SwiGLU(nn.Module):
    def __init__(self, width=192, hidden=384):
        super().__init__()
        self.gate = nn.Linear(width, hidden)
        self.up = nn.Linear(width, hidden)
        self.down = nn.Linear(hidden, width)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class AxisBlock(nn.Module):
    """Rank update, time update, shared FF. Queries attend to both streams.

    No causal mask. All events are already public. Only padding keys are
    excluded. The history summary token is always valid, including length 0.
    """
    def __init__(self):
        super().__init__()
        self.rank_norm = nn.LayerNorm(192, eps=1e-5)
        self.rank_attn = Attention()
        self.time_norm = nn.LayerNorm(192, eps=1e-5)
        self.time_attn = Attention()
        self.ff_norm = nn.LayerNorm(192, eps=1e-5)
        self.ff = SwiGLU()

    def forward(self, rank, time, time_valid):
        rlen = rank.shape[1]
        valid = torch.cat((torch.ones_like(rank[:, :, 0], dtype=torch.bool), time_valid), dim=1)
        context = self.rank_norm(torch.cat((rank, time), dim=1))
        rank = rank + self.rank_attn(context[:, :rlen], context, valid)
        context = self.time_norm(torch.cat((rank, time), dim=1))
        time = time + self.time_attn(context[:, rlen:], context, valid)
        time = time * time_valid.unsqueeze(-1).to(time.dtype)
        whole = torch.cat((rank, time), dim=1)
        whole = whole + self.ff(self.ff_norm(whole))
        rank, time = whole[:, :rlen], whole[:, rlen:]
        time = time * time_valid.unsqueeze(-1).to(time.dtype)
        return rank, time


class TransformerPolicy(ActionPolicy):
    def __init__(self, history_capacity=32):
        super().__init__(576, 256, 1)
        self.rank_in = nn.Linear(16, 192)
        self.global_in = nn.Linear(32, 192)
        self.history_in = nn.Linear(64, 192)
        self.rank_pos = nn.Parameter(torch.empty(14, 192))
        self.time_pos = nn.Parameter(torch.empty(history_capacity + 1, 192))
        self.history_summary = nn.Parameter(torch.zeros(192))
        self.blocks = nn.ModuleList(AxisBlock() for _ in range(4))
        self.history_capacity = history_capacity
        nn.init.normal_(self.rank_pos, mean=0., std=.02)
        nn.init.normal_(self.time_pos, mean=0., std=.02)

    def encode_state(self, ranks, history, lengths, global_x):
        b, t, _ = history.shape
        if t > self.history_capacity:
            raise ValueError('History tensor exceeds configured capacity')
        rank = torch.cat((self.rank_in(ranks), self.global_in(global_x).unsqueeze(1)), dim=1)
        rank = rank + self.rank_pos.unsqueeze(0)
        summary = self.history_summary.reshape(1, 1, 192).expand(b, 1, -1)
        time = torch.cat((summary, self.history_in(history)), dim=1)
        time = time + self.time_pos[:t+1].unsqueeze(0)
        time_valid = torch.arange(t+1, device=lengths.device)[None, :] <= lengths[:, None]
        time = time * time_valid.unsqueeze(-1).to(time.dtype)
        for block in self.blocks:
            rank, time = block(rank, time, time_valid)
        return torch.cat((rank[:, 13], time[:, 0], rank[:, :13].mean(dim=1)), dim=1)

    def forward(self, ranks, history, lengths, global_x, actions):
        return self.action_scores(self.encode_state(ranks, history, lengths, global_x), actions)


def make(name):
    if name == 'M':
        return ConvGRUPolicy(256)
    if name == 'L':
        return ConvGRUPolicy(512)
    if name == 'T':
        return TransformerPolicy()
    raise ValueError("Model name must be 'M', 'L', or 'T'")


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())
