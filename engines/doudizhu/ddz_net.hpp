// First-party C++17 neural inference engine for PlayLemma DDZ54 V9
// (PlayNetV9 + BidNetV9 + RollNetV9). Zero external dependencies.
#pragma once

#include "ddz_features.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace ddz {

// IEEE 754 binary16 -> binary32 conversion (portable, bit-exact)
inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            // Subnormal
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

inline float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// Fast 4-way unrolled dot product for SIMD auto-vectorization (NEON / AVX2)
inline float dot_f32(const float* __restrict__ a, const float* __restrict__ b, int n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

// out[o] = (bias ? bias[o] : 0) + dot(x, W[o*in_dim ..])
inline void linear_vec(const float* __restrict__ x, const float* __restrict__ W,
                       const float* __restrict__ bias, float* __restrict__ out,
                       int in_dim, int out_dim) {
    int o = 0;
    for (; o + 3 < out_dim; o += 4) {
        const float* w0 = W + (o + 0) * in_dim;
        const float* w1 = W + (o + 1) * in_dim;
        const float* w2 = W + (o + 2) * in_dim;
        const float* w3 = W + (o + 3) * in_dim;
        float s0 = bias ? bias[o + 0] : 0.0f;
        float s1 = bias ? bias[o + 1] : 0.0f;
        float s2 = bias ? bias[o + 2] : 0.0f;
        float s3 = bias ? bias[o + 3] : 0.0f;
        for (int i = 0; i < in_dim; ++i) {
            float xv = x[i];
            s0 += xv * w0[i];
            s1 += xv * w1[i];
            s2 += xv * w2[i];
            s3 += xv * w3[i];
        }
        out[o + 0] = s0;
        out[o + 1] = s1;
        out[o + 2] = s2;
        out[o + 3] = s3;
    }
    for (; o < out_dim; ++o) {
        out[o] = (bias ? bias[o] : 0.0f) + dot_f32(x, W + o * in_dim, in_dim);
    }
}

// Batched linear over T tokens: X[T, in_dim] -> Y[T, out_dim].
// 4x2 token-output register blocking reduces weight loads by 4x on both ARM64 NEON and x86_64 AVX2.
inline void linear_seq(const float* __restrict__ X, const float* __restrict__ W,
                       const float* __restrict__ bias, float* __restrict__ Y,
                       int T, int in_dim, int out_dim) {
    int t = 0;
    for (; t + 3 < T; t += 4) {
        const float* x0 = X + (t + 0) * in_dim;
        const float* x1 = X + (t + 1) * in_dim;
        const float* x2 = X + (t + 2) * in_dim;
        const float* x3 = X + (t + 3) * in_dim;
        float* y0 = Y + (t + 0) * out_dim;
        float* y1 = Y + (t + 1) * out_dim;
        float* y2 = Y + (t + 2) * out_dim;
        float* y3 = Y + (t + 3) * out_dim;
        int o = 0;
        for (; o + 1 < out_dim; o += 2) {
            const float* w0 = W + (o + 0) * in_dim;
            const float* w1 = W + (o + 1) * in_dim;
            float b0 = bias ? bias[o + 0] : 0.0f;
            float b1 = bias ? bias[o + 1] : 0.0f;
            float c00 = b0, c10 = b0, c20 = b0, c30 = b0;
            float c01 = b1, c11 = b1, c21 = b1, c31 = b1;
            for (int i = 0; i < in_dim; ++i) {
                float a0 = w0[i], a1 = w1[i];
                float v0 = x0[i], v1 = x1[i], v2 = x2[i], v3 = x3[i];
                c00 += v0 * a0; c10 += v1 * a0; c20 += v2 * a0; c30 += v3 * a0;
                c01 += v0 * a1; c11 += v1 * a1; c21 += v2 * a1; c31 += v3 * a1;
            }
            y0[o] = c00; y1[o] = c10; y2[o] = c20; y3[o] = c30;
            y0[o + 1] = c01; y1[o + 1] = c11; y2[o + 1] = c21; y3[o + 1] = c31;
        }
        for (; o < out_dim; ++o) {
            const float* w0 = W + o * in_dim;
            float b0 = bias ? bias[o] : 0.0f;
            float c00 = b0, c10 = b0, c20 = b0, c30 = b0;
            for (int i = 0; i < in_dim; ++i) {
                float a0 = w0[i];
                c00 += x0[i] * a0; c10 += x1[i] * a0; c20 += x2[i] * a0; c30 += x3[i] * a0;
            }
            y0[o] = c00; y1[o] = c10; y2[o] = c20; y3[o] = c30;
        }
    }
    for (; t < T; ++t) {
        linear_vec(X + t * in_dim, W, bias, Y + t * out_dim, in_dim, out_dim);
    }
}

inline void rms_norm_seq(const float* __restrict__ X, const float* __restrict__ scale,
                         float* __restrict__ Y, int T, int D) {
    for (int t = 0; t < T; ++t) {
        const float* x = X + t * D;
        float* y = Y + t * D;
        float ss = dot_f32(x, x, D);
        float inv = 1.0f / std::sqrt(ss / static_cast<float>(D) + 1e-6f);
        for (int d = 0; d < D; ++d) y[d] = x[d] * inv * scale[d];
    }
}

inline void softmax_inplace(float* x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; ++i) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

// Depthwise Conv1d (k=3, groups=D) over [T, D]
inline void dw_conv1d_k3(const float* __restrict__ X, const float* __restrict__ W,
                         const float* __restrict__ B, float* __restrict__ Y,
                         int T, int D, int dilation, bool apply_silu) {
    // W shape from PyTorch Conv1d(D, D, 3, groups=D): [D, 1, 3] => W[d*3 + k]
    for (int t = 0; t < T; ++t) {
        int t0 = t - dilation;
        int t2 = t + dilation;
        const float* x0 = (t0 >= 0) ? (X + t0 * D) : nullptr;
        const float* x1 = X + t * D;
        const float* x2 = (t2 < T) ? (X + t2 * D) : nullptr;
        float* y = Y + t * D;
        for (int d = 0; d < D; ++d) {
            const float* wd = W + d * 3;
            float v = B[d] + x1[d] * wd[1];
            if (x0) v += x0[d] * wd[0];
            if (x2) v += x2[d] * wd[2];
            y[d] = apply_silu ? silu(v) : v;
        }
    }
}

struct BlockView {
    const float* conv_norm;
    const float* rank_conv_w; // [D, 3]
    const float* rank_conv_b; // [D]
    const float* attn_norm;
    const float* qkv_w;       // [3D, D]
    const float* attn_out_w;  // [D, D]
    const float* ffn_norm;
    const float* gate_up_w;   // [2*F, D]
    const float* down_w;      // [D, F]
};

template <int T, int D, int H, int FFN>
inline void run_transformer_block(const BlockView& b, float* X) {
    constexpr int HD = D / H;
    alignas(32) float norm_buf[T * D];
    alignas(32) float conv_buf[12 * D];

    // 1. Local sequential-rank depthwise conv on ranks 0..11
    rms_norm_seq(X, b.conv_norm, norm_buf, 12, D);
    dw_conv1d_k3(norm_buf, b.rank_conv_w, b.rank_conv_b, conv_buf, 12, D, 1, true);
    for (int i = 0; i < 12 * D; ++i) X[i] += conv_buf[i];

    // 2. Multi-head self-attention across all T tokens
    rms_norm_seq(X, b.attn_norm, norm_buf, T, D);
    alignas(32) float qkv[T * 3 * D];
    linear_seq(norm_buf, b.qkv_w, nullptr, qkv, T, D, 3 * D);

    alignas(32) float attn_out[T * D];
    std::memset(attn_out, 0, sizeof(attn_out));
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

    for (int h = 0; h < H; ++h) {
        int h_off = h * HD;
        for (int ti = 0; ti < T; ++ti) {
            const float* q = qkv + ti * (3 * D) + h_off;
            float scores[T];
            for (int tj = 0; tj < T; ++tj) {
                const float* k = qkv + tj * (3 * D) + D + h_off;
                scores[tj] = dot_f32(q, k, HD) * scale;
            }
            softmax_inplace(scores, T);
            float* dst = attn_out + ti * D + h_off;
            for (int tj = 0; tj < T; ++tj) {
                float a = scores[tj];
                const float* v = qkv + tj * (3 * D) + 2 * D + h_off;
                for (int d = 0; d < HD; ++d) dst[d] += a * v[d];
            }
        }
    }
    alignas(32) float proj[T * D];
    linear_seq(attn_out, b.attn_out_w, nullptr, proj, T, D, D);
    for (int i = 0; i < T * D; ++i) X[i] += proj[i];

    // 3. SwiGLU FFN (batched across all T tokens for 4x weight reuse!)
    rms_norm_seq(X, b.ffn_norm, norm_buf, T, D);
    alignas(32) float gu[T * 2 * FFN];
    alignas(32) float act[T * FFN];
    alignas(32) float down[T * D];
    linear_seq(norm_buf, b.gate_up_w, nullptr, gu, T, D, 2 * FFN);
    for (int t = 0; t < T; ++t) {
        const float* g = gu + t * (2 * FFN);
        const float* u = g + FFN;
        float* a = act + t * FFN;
        for (int i = 0; i < FFN; ++i) a[i] = silu(g[i]) * u[i];
    }
    linear_seq(act, b.down_w, nullptr, down, T, FFN, D);
    for (int i = 0; i < T * D; ++i) X[i] += down[i];
}

struct ActionOut {
    float policy_logit;
    float win_prob;
    float net_val;
    float dist_win_prob;
    float dist_net_val;
};

struct BidOut {
    float policy_logits[4];
    float q_net[4];
    float q_win[4];
};

class V9Weights {
public:
    static constexpr int PD = 128;
    static constexpr int PH = 4;
    static constexpr int PFFN = 256;
    static constexpr int PBLK = 4;
    static constexpr int HDIM = 96;
    static constexpr int AH1 = 192;
    static constexpr int AH2 = 128;

    static constexpr int BD = 96;
    static constexpr int BH = 4;
    static constexpr int BFFN = 192;
    static constexpr int BBLK = 2;

    static constexpr int RD = 96;
    static constexpr int ROLL_SDIM = 124;
    static constexpr int ROLL_ADIM = 71;

    std::vector<float> buf;
    bool loaded = false;

    // PlayNetV9 views
    const float* p_hist_in_w = nullptr;
    const float* p_hist_in_b = nullptr;
    const float* p_hist_c1_w = nullptr;
    const float* p_hist_c1_b = nullptr;
    const float* p_hist_pw1_w = nullptr;
    const float* p_hist_pw1_b = nullptr;
    const float* p_hist_c2_w = nullptr;
    const float* p_hist_c2_b = nullptr;
    const float* p_hist_pw2_w = nullptr;
    const float* p_hist_pw2_b = nullptr;
    const float* p_hist_attn_w = nullptr;
    const float* p_hist_attn_b = nullptr;
    const float* p_hist_short_w = nullptr;
    const float* p_hist_short_b = nullptr;
    const float* p_hist_long_w = nullptr;
    const float* p_hist_long_b = nullptr;
    const float* p_rank_in_w = nullptr;
    const float* p_rank_in_b = nullptr;
    const float* p_rank_pos = nullptr;
    const float* p_glob_in_w = nullptr;
    const float* p_glob_in_b = nullptr;
    BlockView p_blocks[PBLK];
    const float* p_final_norm = nullptr;
    const float* p_state_proj_w = nullptr;
    const float* p_play_rank_w = nullptr;
    const float* p_rest_rank_w = nullptr;
    const float* p_core_rank_w = nullptr;
    const float* p_act_feat_w = nullptr;
    const float* p_act_feat_b = nullptr;
    const float* p_act_fc2_w = nullptr;
    const float* p_act_fc2_b = nullptr;
    const float* p_act_out_w = nullptr;
    const float* p_act_out_b = nullptr;

    // BidNetV9 views
    const float* b_rank_in_w = nullptr;
    const float* b_rank_in_b = nullptr;
    const float* b_rank_pos = nullptr;
    const float* b_glob_in_w = nullptr;
    const float* b_glob_in_b = nullptr;
    BlockView b_blocks[BBLK];
    const float* b_final_norm = nullptr;
    const float* b_fc1_w = nullptr;
    const float* b_fc1_b = nullptr;
    const float* b_fc2_w = nullptr;
    const float* b_fc2_b = nullptr;

    // RollNetV9 views
    const float* r_state_w = nullptr;
    const float* r_state_b = nullptr;
    const float* r_act_w = nullptr;
    const float* r_out_w = nullptr;
    const float* r_out_b = nullptr;

    bool load_bytes(const uint8_t* data, size_t len) {
        if (len < 24 || std::memcmp(data, "PLDZV901", 8) != 0) return false;
        uint32_t hdr[4];
        std::memcpy(hdr, data + 8, 16);
        uint32_t total = hdr[0];
        if (len != 24 + static_cast<size_t>(total) * 2) return false;
        buf.resize(total);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(data + 24);
        for (uint32_t i = 0; i < total; ++i) buf[i] = fp16_to_fp32(src[i]);

        size_t off = 0;
        auto take = [&](size_t n) -> const float* {
            const float* p = buf.data() + off;
            off += n;
            return p;
        };
        auto take_block = [&](BlockView& b, int D, int F) {
            b.conv_norm = take(D);
            b.rank_conv_w = take(D * 3);
            b.rank_conv_b = take(D);
            b.attn_norm = take(D);
            b.qkv_w = take(3 * D * D);
            b.attn_out_w = take(D * D);
            b.ffn_norm = take(D);
            b.gate_up_w = take(2 * F * D);
            b.down_w = take(D * F);
        };

        // PlayNetV9 explicit layout (matches models.py export_explicit_weights!)
        p_rank_pos = take(NUM_RANKS * PD);
        p_hist_in_w = take(HDIM * HIST_FEAT_DIM);
        p_hist_in_b = take(HDIM);
        p_hist_c1_w = take(HDIM * 3);
        p_hist_c1_b = take(HDIM);
        p_hist_pw1_w = take(HDIM * HDIM);
        p_hist_pw1_b = take(HDIM);
        p_hist_c2_w = take(HDIM * 3);
        p_hist_c2_b = take(HDIM);
        p_hist_pw2_w = take(HDIM * HDIM);
        p_hist_pw2_b = take(HDIM);
        p_hist_attn_w = take(HDIM);
        p_hist_attn_b = take(1);
        p_hist_short_w = take(PD * HDIM);
        p_hist_short_b = take(PD);
        p_hist_long_w = take(PD * HDIM);
        p_hist_long_b = take(PD);
        p_rank_in_w = take(PD * RANK_FEAT_DIM);
        p_rank_in_b = take(PD);
        p_glob_in_w = take(PD * GLOB_FEAT_DIM);
        p_glob_in_b = take(PD);
        for (int i = 0; i < PBLK; ++i) take_block(p_blocks[i], PD, PFFN);
        p_final_norm = take(PD);
        p_state_proj_w = take(AH1 * 4 * PD);
        p_play_rank_w = take(AH1 * PD);
        p_rest_rank_w = take(AH1 * PD);
        p_core_rank_w = take(AH1 * PD);
        p_act_feat_w = take(AH1 * ACT_FEAT_DIM);
        p_act_feat_b = take(AH1);
        p_act_fc2_w = take(AH2 * AH1);
        p_act_fc2_b = take(AH2);
        p_act_out_w = take(11 * AH2);
        p_act_out_b = take(11);
        if (off != hdr[1]) return false;

        // BidNetV9 explicit layout
        b_rank_pos = take(NUM_RANKS * BD);
        b_rank_in_w = take(BD * BID_RANK_DIM);
        b_rank_in_b = take(BD);
        b_glob_in_w = take(BD * BID_GLOB_DIM);
        b_glob_in_b = take(BD);
        for (int i = 0; i < BBLK; ++i) take_block(b_blocks[i], BD, BFFN);
        b_final_norm = take(BD);
        b_fc1_w = take(128 * 3 * BD);
        b_fc1_b = take(128);
        b_fc2_w = take(12 * 128);
        b_fc2_b = take(12);
        if (off != hdr[1] + hdr[2]) return false;

        // RollNetV9 explicit layout
        r_state_w = take(RD * ROLL_SDIM);
        r_state_b = take(RD);
        r_act_w = take(RD * ROLL_ADIM);
        r_out_w = take(2 * RD);
        r_out_b = take(2);
        if (off != total) return false;

        loaded = true;
        return true;
    }

    bool load_file(const char* path) {
        FILE* f = std::fopen(path, "rb");
        if (!f) return false;
        std::fseek(f, 0, SEEK_END);
        long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        if (sz <= 0) { std::fclose(f); return false; }
        std::vector<uint8_t> raw(static_cast<size_t>(sz));
        size_t got = std::fread(raw.data(), 1, raw.size(), f);
        std::fclose(f);
        if (got != raw.size()) return false;
        return load_bytes(raw.data(), raw.size());
    }

    // Evaluate PlayNetV9 on all K legal moves in a single state!
    void eval_play(
        const PublicState& ps,
        int base_leads,
        const std::vector<Move>& legal,
        MinLeadsCache& ml_cache,
        std::vector<ActionOut>& out
    ) const {
        alignas(32) float rank_x[NUM_RANKS * RANK_FEAT_DIM];
        alignas(32) float glob_x[GLOB_FEAT_DIM];
        alignas(32) float hist_x[HIST_LEN * HIST_FEAT_DIM];
        extract_play_state(ps, base_leads, rank_x, glob_x, hist_x);

        // 1. History encoder
        alignas(32) float h[HIST_LEN * HDIM];
        alignas(32) float tmp_c[HIST_LEN * HDIM];
        alignas(32) float tmp_p[HIST_LEN * HDIM];
        linear_seq(hist_x, p_hist_in_w, p_hist_in_b, h, HIST_LEN, HIST_FEAT_DIM, HDIM);
        for (int i = 0; i < HIST_LEN * HDIM; ++i) h[i] = silu(h[i]);

        dw_conv1d_k3(h, p_hist_c1_w, p_hist_c1_b, tmp_c, HIST_LEN, HDIM, 1, true);
        linear_seq(tmp_c, p_hist_pw1_w, p_hist_pw1_b, tmp_p, HIST_LEN, HDIM, HDIM);
        for (int i = 0; i < HIST_LEN * HDIM; ++i) h[i] += silu(tmp_p[i]);

        dw_conv1d_k3(h, p_hist_c2_w, p_hist_c2_b, tmp_c, HIST_LEN, HDIM, 2, true);
        linear_seq(tmp_c, p_hist_pw2_w, p_hist_pw2_b, tmp_p, HIST_LEN, HDIM, HDIM);
        for (int i = 0; i < HIST_LEN * HDIM; ++i) h[i] += silu(tmp_p[i]);

        float short_pool[HDIM] = {};
        for (int t = HIST_LEN - 4; t < HIST_LEN; ++t) {
            const float* ht = h + t * HDIM;
            for (int d = 0; d < HDIM; ++d) short_pool[d] += ht[d] * 0.25f;
        }
        float attn_w[HIST_LEN];
        for (int t = 0; t < HIST_LEN; ++t) {
            attn_w[t] = p_hist_attn_b[0] + dot_f32(h + t * HDIM, p_hist_attn_w, HDIM);
        }
        softmax_inplace(attn_w, HIST_LEN);
        float long_pool[HDIM] = {};
        for (int t = 0; t < HIST_LEN; ++t) {
            float wt = attn_w[t];
            const float* ht = h + t * HDIM;
            for (int d = 0; d < HDIM; ++d) long_pool[d] += wt * ht[d];
        }

        // 2. Build 18 tokens x 128
        alignas(32) float tokens[18 * PD];
        linear_seq(rank_x, p_rank_in_w, p_rank_in_b, tokens, NUM_RANKS, RANK_FEAT_DIM, PD);
        for (int i = 0; i < NUM_RANKS * PD; ++i) tokens[i] += p_rank_pos[i];
        linear_vec(glob_x, p_glob_in_w, p_glob_in_b, tokens + 15 * PD, GLOB_FEAT_DIM, PD);
        linear_vec(short_pool, p_hist_short_w, p_hist_short_b, tokens + 16 * PD, HDIM, PD);
        linear_vec(long_pool, p_hist_long_w, p_hist_long_b, tokens + 17 * PD, HDIM, PD);

        // 3. 4 Rank-Transformer blocks + final RMSNorm
        for (int b = 0; b < PBLK; ++b) {
            run_transformer_block<18, PD, PH, PFFN>(p_blocks[b], tokens);
        }
        alignas(32) float norm_tok[18 * PD];
        rms_norm_seq(tokens, p_final_norm, norm_tok, 18, PD);

        // 4. Factorized state->action projections (ONCE per state!)
        alignas(32) float S[4 * PD];
        std::memcpy(S, norm_tok + 15 * PD, PD * sizeof(float));
        std::memcpy(S + PD, norm_tok + 16 * PD, PD * sizeof(float));
        std::memcpy(S + 2 * PD, norm_tok + 17 * PD, PD * sizeof(float));
        float* rmean = S + 3 * PD;
        std::memset(rmean, 0, PD * sizeof(float));
        for (int r = 0; r < NUM_RANKS; ++r) {
            const float* tr = norm_tok + r * PD;
            for (int d = 0; d < PD; ++d) rmean[d] += tr[d] * (1.0f / 15.0f);
        }

        alignas(32) float base_proj[AH1];
        linear_vec(S, p_state_proj_w, nullptr, base_proj, 4 * PD, AH1);

        alignas(32) float P_play[NUM_RANKS * AH1];
        alignas(32) float P_rest[NUM_RANKS * AH1];
        alignas(32) float P_core[NUM_RANKS * AH1];
        linear_seq(norm_tok, p_play_rank_w, nullptr, P_play, NUM_RANKS, PD, AH1);
        linear_seq(norm_tok, p_rest_rank_w, nullptr, P_rest, NUM_RANKS, PD, AH1);
        linear_seq(norm_tok, p_core_rank_w, nullptr, P_core, NUM_RANKS, PD, AH1);

        alignas(32) float P_diff[NUM_RANKS * AH1];
        for (int r = 0; r < NUM_RANKS; ++r) {
            float hc = ps.my_hand.c[r] * 0.25f;
            const float* pr = P_rest + r * AH1;
            const float* pp = P_play + r * AH1;
            float* pd = P_diff + r * AH1;
            for (int d = 0; d < AH1; ++d) {
                base_proj[d] += hc * pr[d];
                pd[d] = 0.5f * pp[d] - 0.25f * pr[d];
            }
        }

        // 5. Score every legal move!
        ActionStateCtx actx;
        actx.init(ps, base_leads);
        int K = static_cast<int>(legal.size());
        out.resize(K);
        int my_len = ps.counts[0];

        static constexpr float BUCKET_VALS[8] = {-8.f, -4.f, -2.f, -1.f, 1.f, 2.f, 4.f, 8.f};
        static constexpr int CH = 32;
        alignas(32) float af_buf[CH * ACT_FEAT_DIM];
        alignas(32) float h1_buf[CH * AH1];
        alignas(32) float h2_buf[CH * AH2];
        alignas(32) float y_buf[CH * 11];

        for (int k0 = 0; k0 < K; k0 += CH) {
            int cnt = std::min(CH, K - k0);
            for (int j = 0; j < cnt; ++j) {
                const Move& mv = legal[k0 + j];
                int rleads;
                if (mv.kind == MK_PASS) {
                    rleads = base_leads;
                } else {
                    int rlen = my_len - mv.len;
                    if (rlen == 0) rleads = 0;
                    else {
                        Hand rest = sub_hand(ps.my_hand, mv);
                        rleads = (rlen <= 9) ? ml_cache.eval(rest) : approx_leads(rest);
                    }
                }
                extract_play_action(ps, actx, mv, rleads, af_buf + j * ACT_FEAT_DIM);
            }
            linear_seq(af_buf, p_act_feat_w, p_act_feat_b, h1_buf, cnt, ACT_FEAT_DIM, AH1);
            for (int j = 0; j < cnt; ++j) {
                const Move& mv = legal[k0 + j];
                float* h1 = h1_buf + j * AH1;
                for (int d = 0; d < AH1; ++d) h1[d] += base_proj[d];
                if (mv.kind != MK_PASS) {
                    const float* pc = P_core + mv.rank * AH1;
                    for (int d = 0; d < AH1; ++d) h1[d] += pc[d];
                    for (int r = 0; r < NUM_RANKS; ++r) {
                        if (mv.c[r]) {
                            float w = static_cast<float>(mv.c[r]);
                            const float* pd = P_diff + r * AH1;
                            for (int d = 0; d < AH1; ++d) h1[d] += w * pd[d];
                        }
                    }
                }
                for (int d = 0; d < AH1; ++d) h1[d] = silu(h1[d]);
            }
            linear_seq(h1_buf, p_act_fc2_w, p_act_fc2_b, h2_buf, cnt, AH1, AH2);
            for (int i = 0; i < cnt * AH2; ++i) h2_buf[i] = silu(h2_buf[i]);
            linear_seq(h2_buf, p_act_out_w, p_act_out_b, y_buf, cnt, AH2, 11);

            for (int j = 0; j < cnt; ++j) {
                const float* y = y_buf + j * 11;
                float dp[8];
                std::memcpy(dp, y + 3, 8 * sizeof(float));
                softmax_inplace(dp, 8);
                float dw = dp[4] + dp[5] + dp[6] + dp[7];
                float dn = 0.0f;
                for (int i = 0; i < 8; ++i) dn += dp[i] * BUCKET_VALS[i];

                out[k0 + j].policy_logit = y[0];
                out[k0 + j].win_prob = sigmoid_f(y[1]);
                out[k0 + j].net_val = y[2];
                out[k0 + j].dist_win_prob = dw;
                out[k0 + j].dist_net_val = dn;
            }
        }
    }

    // Evaluate BidNetV9 for opening auction decision
    BidOut eval_bid(const Hand& hand, int bid_pos, const int8_t* prior_bids, int cur_high_bid) const {
        alignas(32) float rank_x[NUM_RANKS * BID_RANK_DIM];
        alignas(32) float glob_x[BID_GLOB_DIM];
        extract_bid_state(hand, bid_pos, prior_bids, cur_high_bid, rank_x, glob_x);

        alignas(32) float tokens[16 * BD];
        linear_seq(rank_x, b_rank_in_w, b_rank_in_b, tokens, NUM_RANKS, BID_RANK_DIM, BD);
        for (int i = 0; i < NUM_RANKS * BD; ++i) tokens[i] += b_rank_pos[i];
        linear_vec(glob_x, b_glob_in_w, b_glob_in_b, tokens + 15 * BD, BID_GLOB_DIM, BD);

        for (int b = 0; b < BBLK; ++b) {
            run_transformer_block<16, BD, BH, BFFN>(b_blocks[b], tokens);
        }
        alignas(32) float norm_tok[16 * BD];
        rms_norm_seq(tokens, b_final_norm, norm_tok, 16, BD);

        alignas(32) float pooled[3 * BD];
        std::memcpy(pooled, norm_tok + 15 * BD, BD * sizeof(float));
        float* rmean = pooled + BD;
        float* rmax = pooled + 2 * BD;
        std::memset(rmean, 0, BD * sizeof(float));
        std::memcpy(rmax, norm_tok, BD * sizeof(float));
        for (int r = 0; r < NUM_RANKS; ++r) {
            const float* tr = norm_tok + r * BD;
            for (int d = 0; d < BD; ++d) {
                rmean[d] += tr[d] * (1.0f / 15.0f);
                if (tr[d] > rmax[d]) rmax[d] = tr[d];
            }
        }
        alignas(32) float h1[128];
        alignas(32) float y[12];
        linear_vec(pooled, b_fc1_w, b_fc1_b, h1, 3 * BD, 128);
        for (int i = 0; i < 128; ++i) h1[i] = silu(h1[i]);
        linear_vec(h1, b_fc2_w, b_fc2_b, y, 128, 12);

        BidOut out;
        for (int i = 0; i < 4; ++i) {
            out.policy_logits[i] = y[i];
            out.q_net[i] = y[4 + i];
            out.q_win[i] = sigmoid_f(y[8 + i]);
        }
        return out;
    }

    // Ultra-fast RollNetV9 greedy action picker (~10-15 us/step!) for lookahead rollouts
    int pick_rollout(
        const PublicState& ps,
        int base_leads,
        const std::vector<Move>& legal,
        MinLeadsCache& ml_cache,
        float* out_win_prob = nullptr
    ) const {
        int K = static_cast<int>(legal.size());
        if (K == 1) return 0;
        int my_len = ps.counts[0];
        // Instant 1-move finish check
        for (int k = 0; k < K; ++k) {
            if (legal[k].len == my_len) {
                if (out_win_prob) *out_win_prob = 1.0f;
                return k;
            }
        }

        alignas(32) float rank_x[NUM_RANKS * RANK_FEAT_DIM];
        alignas(32) float glob_x[GLOB_FEAT_DIM];
        alignas(32) float hist_x[HIST_LEN * HIST_FEAT_DIM];
        // Fast subset extraction: extract full state (only ~2 us)
        extract_play_state(ps, base_leads, rank_x, glob_x, hist_x);

        alignas(32) float sx[ROLL_SDIM];
        for (int r = 0; r < NUM_RANKS; ++r) {
            const float* rf = rank_x + r * RANK_FEAT_DIM;
            sx[r] = rf[4];
            sx[15 + r] = rf[9];
            sx[30 + r] = rf[11];
            sx[45 + r] = rf[15];
        }
        std::memcpy(sx + 60, glob_x, GLOB_FEAT_DIM * sizeof(float));

        alignas(32) float s_h[RD];
        linear_vec(sx, r_state_w, r_state_b, s_h, ROLL_SDIM, RD);

        ActionStateCtx actx;
        actx.init(ps, base_leads);

        alignas(32) float ax[ROLL_ADIM];
        alignas(32) float h[RD];
        int best_k = 0;
        float best_logit = -1e30f;
        float best_win = 0.0f;

        for (int k = 0; k < K; ++k) {
            const Move& mv = legal[k];
            int rleads = (mv.kind == MK_PASS) ? base_leads
                : ((my_len - mv.len <= 8) ? ml_cache.eval(sub_hand(ps.my_hand, mv))
                                          : approx_leads(sub_hand(ps.my_hand, mv)));
            extract_play_action(ps, actx, mv, rleads, ax);
            for (int r = 0; r < NUM_RANKS; ++r) ax[ACT_FEAT_DIM + r] = mv.c[r] * 0.25f;

            linear_vec(ax, r_act_w, nullptr, h, ROLL_ADIM, RD);
            for (int d = 0; d < RD; ++d) {
                float v = s_h[d] + h[d];
                h[d] = (v > 0.0f) ? v : 0.0f;
            }
            float logit = r_out_b[0] + dot_f32(h, r_out_w, RD);
            if (logit > best_logit) {
                best_logit = logit;
                best_k = k;
                if (out_win_prob) {
                    best_win = sigmoid_f(r_out_b[1] + dot_f32(h, r_out_w + RD, RD));
                }
            }
        }
        if (out_win_prob) *out_win_prob = best_win;
        return best_k;
    }
};

}  // namespace ddz
