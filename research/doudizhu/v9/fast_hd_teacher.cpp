// Ultra-fast offline C++17 + Apple Accelerate AMX (cblas_sgemm) runner for HyperDou-Net v1.0.
// Strictly for offline dataset generation and evaluation inside research/doudizhu/v9/.
// Never bundled into engines/, services/, or deployment artifacts.
#include "../../../engines/doudizhu/ddz_core.hpp"
#include <Accelerate/Accelerate.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

using namespace ddz;

struct HdBlock {
    const float* n1;   // [384]
    const float* t1;   // [640, 384]
    const float* t2;   // [384, 384]
    const float* n2;   // [384]
    const float* f1;   // [1152, 384]
    const float* f2;   // [384, 384]
    const float* n3;   // [384]
    const float* gate; // [1536, 384]
    const float* down; // [384, 768]
};

struct HdWeights {
    std::vector<float> storage;
    const float* field = nullptr; // [16, 384]
    const float* table = nullptr; // [64, 384]
    const float* meta = nullptr;  // [960, 384]
    HdBlock blocks[6];
    const float* scale = nullptr; // [384]
    const float* la = nullptr;    // [10, 384]
    const float* lb = nullptr;    // [10]
    const float* ga = nullptr;    // [11, 384]
    const float* gb = nullptr;    // [11]
    float cos_tbl[512][32];
    float sin_tbl[512][32];
    bool loaded = false;

    void init_rope() {
        for (int p = 0; p < 512; ++p) {
            for (int k = 0; k < 32; ++k) {
                double ang = p / std::pow(10000.0, k / 32.0);
                cos_tbl[p][k] = static_cast<float>(std::cos(ang));
                sin_tbl[p][k] = static_cast<float>(std::sin(ang));
            }
        }
    }
};

static HdWeights g_hd;

inline void sgemm_nt(int M, int N, int K, const float* A, const float* B, float* C, float beta = 0.0f) {
    // C[M, N] = A[M, K] @ B[N, K]^T + beta * C
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K,
                1.0f, A, K, B, K, beta, C, N);
}

inline void rms_norm_rows(const float* X, const float* scale, float* Y, int rows, int D) {
    for (int r = 0; r < rows; ++r) {
        const float* x = X + r * D;
        float* y = Y + r * D;
        float ss = 0.0f;
        for (int d = 0; d < D; ++d) ss += x[d] * x[d];
        float inv = 1.0f / std::sqrt(ss / static_cast<float>(D) + 1e-6f);
        for (int d = 0; d < D; ++d) y[d] = x[d] * inv * scale[d];
    }
}

inline void softmax_vec(float* x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; ++i) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) { x[i] = std::exp(x[i] - mx); sum += x[i]; }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

struct HdSlot {
    int times[64];
    int count = 0;
    // kv[layer][0=k,1=v][tok 16][kv_head 2][t 64][d 64]
    alignas(32) float kv[6][2][16][2][64][64];
    void reset() { count = 0; }
};

struct HdBatchRunner {
    std::vector<HdSlot> slots;
    // Scratch buffers for max batch B
    int max_B;
    std::vector<float> x_buf;      // [B*16, 384]
    std::vector<float> nx_buf;     // [B*16, 384]
    std::vector<float> qkv_buf;    // [B*16, 640]
    std::vector<float> tmp_buf;    // [B*16, 384]
    std::vector<float> f1_buf;     // [B*16, 1152]
    std::vector<float> gate_buf;   // [B*16, 1536]
    std::vector<float> act_buf;    // [B*16, 768]
    std::vector<float> la_buf;     // [B*15, 10]
    std::vector<float> ga_buf;     // [B, 11]

    explicit HdBatchRunner(int n_slots, int max_batch)
        : slots(n_slots), max_B(max_batch),
          x_buf(max_batch * 16 * 384),
          nx_buf(max_batch * 16 * 384),
          qkv_buf(max_batch * 16 * 640),
          tmp_buf(max_batch * 16 * 384),
          f1_buf(max_batch * 16 * 1152),
          gate_buf(max_batch * 16 * 1536),
          act_buf(max_batch * 16 * 768),
          la_buf(max_batch * 15 * 10),
          ga_buf(max_batch * 11) {}

    void step_batch(int M, const int* slot_ids, const int32_t* locals, const int32_t* globs,
                    const int* poses, float* out_logits134) {
        static constexpr int LIMITS[10] = {15, 13, 13, 13, 13, 13, 13, 12, 10, 8};

        // 1. Update KV windows & build initial embeddings x[M, 16, 384]
        for (int m = 0; m < M; ++m) {
            HdSlot& sl = slots[slot_ids[m]];
            int pos = poses[m];
            if (sl.count > 0 && sl.times[0] <= pos - 64) {
                int past = 0;
                while (past < sl.count && sl.times[past] <= pos - 64) past++;
                int rem = sl.count - past;
                for (int t = 0; t < rem; ++t) sl.times[t] = sl.times[past + t];
                if (rem > 0) {
                    for (int j = 0; j < 6; ++j)
                        for (int kv = 0; kv < 2; ++kv)
                            for (int tok = 0; tok < 16; ++tok)
                                for (int h = 0; h < 2; ++h)
                                    std::memmove(sl.kv[j][kv][tok][h][0],
                                                 sl.kv[j][kv][tok][h][past],
                                                 rem * 64 * sizeof(float));
                }
                sl.count = rem;
            }
            sl.times[sl.count++] = pos;

            float* xm = x_buf.data() + m * 16 * 384;
            std::memcpy(xm, g_hd.field, 16 * 384 * sizeof(float));
            const int32_t* loc = locals + m * 120;
            for (int r = 0; r < 15; ++r) {
                float* xr = xm + r * 384;
                for (int col = 0; col < 8; ++col) {
                    int idx = loc[r * 8 + col] + col * 8;
                    const float* emb = g_hd.table + idx * 384;
                    for (int d = 0; d < 384; ++d) xr[d] += emb[d];
                }
            }
            float* xg = xm + 15 * 384;
            const int32_t* glb = globs + m * 30;
            for (int c = 0; c < 30; ++c) {
                int idx = glb[c] + c * 32;
                const float* emb = g_hd.meta + idx * 384;
                for (int d = 0; d < 384; ++d) xg[d] += emb[d];
            }
        }

        // 2. Six transformer blocks (batched GEMMs across all M*16 tokens!)
        const int rows = M * 16;
        for (int j = 0; j < 6; ++j) {
            const HdBlock& blk = g_hd.blocks[j];

            // Temporal attention
            rms_norm_rows(x_buf.data(), blk.n1, nx_buf.data(), rows, 384);
            sgemm_nt(rows, 640, 384, nx_buf.data(), blk.t1, qkv_buf.data(), 0.0f);

            for (int m = 0; m < M; ++m) {
                HdSlot& sl = slots[slot_ids[m]];
                int cnt = sl.count;
                int pos = poses[m];
                const float* cos_p = g_hd.cos_tbl[pos];
                const float* sin_p = g_hd.sin_tbl[pos];

                for (int tok = 0; tok < 16; ++tok) {
                    float* row = qkv_buf.data() + (m * 16 + tok) * 640;
                    // Apply RoPE to first 8 heads (6 Q + 2 K)
                    for (int h = 0; h < 8; ++h) {
                        float* v = row + h * 64;
                        for (int k = 0; k < 32; ++k) {
                            float a = v[2 * k];
                            float b = v[2 * k + 1];
                            v[2 * k]     = a * cos_p[k] - b * sin_p[k];
                            v[2 * k + 1] = a * sin_p[k] + b * cos_p[k];
                        }
                    }
                    // Store K (heads 6,7) and V (heads 8,9)
                    for (int kh = 0; kh < 2; ++kh) {
                        std::memcpy(sl.kv[j][0][tok][kh][cnt - 1], row + (6 + kh) * 64, 64 * sizeof(float));
                        std::memcpy(sl.kv[j][1][tok][kh][cnt - 1], row + (8 + kh) * 64, 64 * sizeof(float));
                    }
                    // GQA: 2 kv heads x 3 q heads each
                    float* out_t = tmp_buf.data() + (m * 16 + tok) * 384;
                    for (int kh = 0; kh < 2; ++kh) {
                        for (int gq = 0; gq < 3; ++gq) {
                            const float* q = row + (kh * 3 + gq) * 64;
                            float scores[64];
                            for (int t = 0; t < cnt; ++t) {
                                const float* kt = sl.kv[j][0][tok][kh][t];
                                float s = 0.0f;
                                for (int d = 0; d < 64; ++d) s += q[d] * kt[d];
                                scores[t] = s * 0.125f;
                            }
                            softmax_vec(scores, cnt);
                            float* dst = out_t + (kh * 3 + gq) * 64;
                            std::memset(dst, 0, 64 * sizeof(float));
                            for (int t = 0; t < cnt; ++t) {
                                float w = scores[t];
                                const float* vt = sl.kv[j][1][tok][kh][t];
                                for (int d = 0; d < 64; ++d) dst[d] += w * vt[d];
                            }
                        }
                    }
                }
            }
            sgemm_nt(rows, 384, 384, tmp_buf.data(), blk.t2, x_buf.data(), 1.0f);

            // Cross-rank attention (16 tokens per sample, 6 heads x 64)
            rms_norm_rows(x_buf.data(), blk.n2, nx_buf.data(), rows, 384);
            sgemm_nt(rows, 1152, 384, nx_buf.data(), blk.f1, f1_buf.data(), 0.0f);
            for (int m = 0; m < M; ++m) {
                const float* qkv_m = f1_buf.data() + m * 16 * 1152;
                float* out_m = tmp_buf.data() + m * 16 * 384;
                for (int h = 0; h < 6; ++h) {
                    int hoff = h * 64;
                    for (int ti = 0; ti < 16; ++ti) {
                        const float* q = qkv_m + ti * 1152 + hoff;
                        float scores[16];
                        for (int tj = 0; tj < 16; ++tj) {
                            const float* k = qkv_m + tj * 1152 + 384 + hoff;
                            float s = 0.0f;
                            for (int d = 0; d < 64; ++d) s += q[d] * k[d];
                            scores[tj] = s * 0.125f;
                        }
                        softmax_vec(scores, 16);
                        float* dst = out_m + ti * 384 + hoff;
                        std::memset(dst, 0, 64 * sizeof(float));
                        for (int tj = 0; tj < 16; ++tj) {
                            float w = scores[tj];
                            const float* v = qkv_m + tj * 1152 + 768 + hoff;
                            for (int d = 0; d < 64; ++d) dst[d] += w * v[d];
                        }
                    }
                }
            }
            sgemm_nt(rows, 384, 384, tmp_buf.data(), blk.f2, x_buf.data(), 1.0f);

            // SwiGLU FFN
            rms_norm_rows(x_buf.data(), blk.n3, nx_buf.data(), rows, 384);
            sgemm_nt(rows, 1536, 384, nx_buf.data(), blk.gate, gate_buf.data(), 0.0f);
            for (int r = 0; r < rows; ++r) {
                const float* g = gate_buf.data() + r * 1536;
                float* a = act_buf.data() + r * 768;
                for (int d = 0; d < 768; ++d) {
                    float z = g[d];
                    if (z < -80.0f) z = -80.0f;
                    else if (z > 80.0f) z = 80.0f;
                    a[d] = (z / (1.0f + std::exp(-z))) * g[768 + d];
                }
            }
            sgemm_nt(rows, 384, 768, act_buf.data(), blk.down, x_buf.data(), 1.0f);
        }

        // 3. Final RMSNorm & Output heads
        rms_norm_rows(x_buf.data(), g_hd.scale, nx_buf.data(), rows, 384);
        for (int m = 0; m < M; ++m) {
            const float* xm = nx_buf.data() + m * 16 * 384;
            float lout[15 * 10];
            sgemm_nt(15, 10, 384, xm, g_hd.la, lout, 0.0f);
            float gout[11];
            sgemm_nt(1, 11, 384, xm + 15 * 384, g_hd.ga, gout, 0.0f);

            float* dst = out_logits134 + m * 134;
            int off = 0;
            for (int col = 0; col < 10; ++col) {
                float b = g_hd.lb[col];
                int lim = LIMITS[col];
                for (int r = 0; r < lim; ++r) {
                    dst[off++] = lout[r * 10 + col] + b;
                }
            }
            for (int i = 0; i < 11; ++i) dst[off++] = gout[i] + g_hd.gb[i];
        }
    }
};

}  // namespace

extern "C" {

// Load flattened float32 weights array passed from Python (verified from research/doudizhu/cache/hd-net.pt).
int hd_init_weights(const float* flat, size_t count) {
    g_hd.storage.assign(flat, flat + count);
    size_t off = 0;
    auto take = [&](size_t n) -> const float* {
        const float* p = g_hd.storage.data() + off;
        off += n;
        return p;
    };
    g_hd.field = take(16 * 384);
    g_hd.table = take(64 * 384);
    g_hd.meta  = take(960 * 384);
    for (int j = 0; j < 6; ++j) {
        HdBlock& b = g_hd.blocks[j];
        b.n1 = take(384);
        b.t1 = take(640 * 384);
        b.t2 = take(384 * 384);
        b.n2 = take(384);
        b.f1 = take(1152 * 384);
        b.f2 = take(384 * 384);
        b.n3 = take(384);
        b.gate = take(1536 * 384);
        b.down = take(384 * 768);
    }
    g_hd.scale = take(384);
    g_hd.la = take(10 * 384);
    g_hd.lb = take(10);
    g_hd.ga = take(11 * 384);
    g_hd.gb = take(11);
    if (off != count) return 0;
    g_hd.init_rope();
    g_hd.loaded = true;
    return 1;
}

void* hd_runner_create(int n_slots, int max_batch) {
    return new HdBatchRunner(n_slots, max_batch);
}

void hd_runner_destroy(void* ptr) {
    delete static_cast<HdBatchRunner*>(ptr);
}

void hd_runner_reset(void* ptr, int slot) {
    static_cast<HdBatchRunner*>(ptr)->slots[slot].reset();
}

void hd_runner_step(void* ptr, int M, const int* slot_ids, const int32_t* locals,
                    const int32_t* globs, const int* poses, float* out_logits134) {
    static_cast<HdBatchRunner*>(ptr)->step_batch(M, slot_ids, locals, globs, poses, out_logits134);
}

}
