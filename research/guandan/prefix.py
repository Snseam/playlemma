"""Batch DanLM queries against one public token history, without opening live hands.

Only used in offline research with the pinned, noncommercial checkpoint.
"""
from functools import lru_cache
from benchmarks.guandan.frontier.external import CODES, KINDS, _play


@lru_cache(maxsize=4096)
def _bits(m):
    flags = [54 + KINDS.index(m.kind)]
    if m.kind not in ("pass", "kings"):
        flags.append(65 + m.rank - 2)
    return [CODES[c] for c in m.cards] + flags


def feature_rows(np, requests):
    """Exactly match the upstream 54 + 80 hand/action layout."""
    inputs = np.zeros((sum(len(moves) for hand, moves in requests), 134), dtype=np.float32)
    start = 0
    for hand, moves in requests:
        block = inputs[start:start + len(moves)]
        for card in hand:
            block[:, CODES[card]] += 1
        for row, m in zip(block, moves, strict=True):
            for j in _bits(m):
                row[j + 54] += 1
        start += len(moves)
    return inputs


def timeline(base, obs):
    """Tokenize once. Relative seats change player markers, never the cards."""
    tokenizer = base.encoder.DanTokenizer(obs.level - 2, 0)
    counts = [27] * 4
    positions = []
    for actor, move in obs.history:
        positions.append(len(tokenizer.toks))
        counts[actor] -= len(move.cards)
        tokenizer.observe_play(actor, *_play(move), rest=counts)
    if tuple(counts) != obs.counts or obs.tribute or obs.resisted:
        raise ValueError("requires complete first-deal public history")
    return tokenizer, positions


class Prefix:
    """Cache one shared history from four public table perspectives.

    In a causal network the context after a past P0 decision marker cannot
    depend on the move tokens that follow it. Get all past contexts at once.
    """
    def __init__(self, base, obs):
        self.base = base
        self.t = base.torch
        self.obs = obs
        self.tokenizer, self.pos = timeline(base, obs)
        self.length = len(self.tokenizer.toks)
        self.model = base.net
        self.layers = []
        t = self.t
        tokens = t.tensor(self.tokenizer.toks)
        seats = t.arange(4)[:, None]
        four = t.where((tokens >= 1) & (tokens <= 4), (tokens-1-seats) % 4 + 1, tokens)
        self.vectors = self.encode(four)

    def encode(self, tokens, actors=None):
        t, model = self.t, self.model
        start = self.length if actors is not None else 0
        n, length = tokens.shape
        x = model.token_emb(tokens)
        cos = model.rope_cos[None, None, start:start+length]
        sin = model.rope_sin[None, None, start:start+length]

        def rotate(v):
            a, b = v.chunk(2, dim=-1)
            return t.cat([a*cos - b*sin, b*cos + a*sin], dim=-1)

        mask = t.triu(t.ones(length, start + length, dtype=t.bool), diagonal=start + 1)
        for i, block in enumerate(model.blocks):
            a = block.attn
            z = block.attn_norm(x)
            q = rotate(a.q_norm(a.q_proj(z).view(n, length, a.h, a.qk).transpose(1, 2)))
            k = rotate(a.k_norm(a.k_proj(z).view(n, length, a.h, a.qk).transpose(1, 2)))
            v = a.v_proj(z).view(n, length, a.h, a.v).transpose(1, 2)
            if actors is None:
                self.layers.append((k, v))
            else:
                keys, vals = self.layers[i]
                k = t.cat((keys.index_select(0, actors), k), dim=2)
                v = t.cat((vals.index_select(0, actors), v), dim=2)
            weights = (q @ k.transpose(-2, -1)) / (a.qk ** 0.5)
            y = weights.masked_fill(mask, float("-inf")).softmax(-1) @ v
            x = x + a.out_proj(y.transpose(1, 2).reshape(n, length, a.h * a.v))
            x = x + block.ffn(block.ffn_norm(x))
        return model.final_norm(x)

    def suffix(self, history, actor):
        """Tokenize simulated public events only, retaining the trick state."""
        old = self.tokenizer
        tk = self.base.encoder.DanTokenizer(self.obs.level - 2, actor)
        tk.toks.clear()
        tk.max_player = old.max_player
        tk._pass_streak = old._pass_streak
        tk.finished = old.finished.copy()
        counts = list(self.obs.counts)
        for seat, move in history:
            counts[seat] -= len(move.cards)
            tk.observe_play(seat, *_play(move), rest=counts)
        return tk.decision_tokens()

    def contexts(self, events):
        t = self.t
        rows = [self.suffix(history, actor) for history, actor in events]
        width = max(map(len, rows))
        tokens = t.tensor([row + [0] * (width-len(row)) for row in rows])
        actors = t.tensor([seat for _, seat in events])
        vectors = self.encode(tokens, actors)
        return vectors[t.arange(len(rows)), [len(row)-1 for row in rows]]

    def scores(self, contexts, contexts_idx, requests):
        t, np = self.t, self.base.np
        lengths = [len(moves) for _, moves in requests]
        rows = feature_rows(np, requests)
        c = contexts.index_select(0, t.from_numpy(np.repeat(contexts_idx, lengths)))
        h = self.model.hand_mlp(t.from_numpy(rows))
        result = self.model.q_head(t.cat((c, h), dim=1)).reshape(-1).numpy()
        ends = np.cumsum(lengths)
        return [result[j-i:j] for i, j in zip(lengths, ends, strict=True)]

    def predict(self, observations):
        lookup = {}
        indices = []
        requests = []
        for obs in observations:
            indices.append(lookup.setdefault((obs.history, obs.seat), len(lookup)))
            requests.append((obs.hand, obs.moves))
        return self.scores(self.contexts(lookup), indices, requests)
