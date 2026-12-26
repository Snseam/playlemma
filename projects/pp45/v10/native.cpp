// Single-thread float32 inference for the frozen V10 M/L architectures.
// The calling actor supplies public observations only.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef V10_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

namespace {
struct Tensor {
    std::vector<int64_t> shape;
    std::vector<float> values;
};
thread_local std::string failure;

struct Model {
    std::unordered_map<std::string, Tensor> weights;
    int width;

    const Tensor& tensor(const std::string& name, std::initializer_list<int64_t> shape) const {
        auto pos = weights.find(name);
        if (pos == weights.end()) throw std::invalid_argument("Missing tensor " + name);
        if (pos->second.shape != std::vector<int64_t>(shape))
            throw std::invalid_argument("Wrong shape for " + name);
        return pos->second;
    }
    const float* weight(const std::string& name) const { return weights.at(name).values.data(); }

    void check_linear(const std::string& key, int in, int out) const {
        tensor(key + ".weight", {out, in});
        tensor(key + ".bias", {out});
    }
    void validate() const {
        if (weights.size() != 34) throw std::invalid_argument("Expected exactly 34 V10 tensors");
        tensor("rank_in.weight", {32, 16, 1});
        tensor("rank_in.bias", {32});
        for (int i = 0; i < 4; i++) {
            std::string key = "rank_blocks." + std::to_string(i);
            tensor(key + ".weight", {32, 32, 3});
            tensor(key + ".bias", {32});
        }
        tensor("history_gru.weight_ih_l0", {192, 64});
        tensor("history_gru.weight_hh_l0", {192, 64});
        tensor("history_gru.bias_ih_l0", {192});
        tensor("history_gru.bias_hh_l0", {192});
        check_linear("state_in", 512, width);
        for (int i = 0; i < 2; i++) for (int j = 1; j <= 2; j++)
            check_linear("state_blocks." + std::to_string(i) + ".fc" + std::to_string(j), width, width);
        check_linear("state_out", width, 64);
        check_linear("action_in", 128, 64);
        check_linear("action_out", 64, 64);
        check_linear("joint_in", 192, 32);
        check_linear("joint_out", 32, 3);
    }
};

void gemv(const float* w, const float* x, float* y, int in, int out) {
#ifdef V10_ACCELERATE
    cblas_sgemv(CblasRowMajor, CblasNoTrans, out, in, 1.f, w, in, x, 1, 0.f, y, 1);
#else
    for (int o = 0; o < out; o++) {
        float sum = 0;
        const float* row = w + o * in;
        for (int i = 0; i < in; i++) sum += row[i] * x[i];
        y[o] = sum;
    }
#endif
}

void affine(const Model& model, const std::string& key, const float* x,
            float* y, int in, int out, bool relu) {
    gemv(model.weight(key + ".weight"), x, y, in, out);
    const float* bias = model.weight(key + ".bias");
    for (int o = 0; o < out; o++) {
        y[o] += bias[o];
        if (relu) y[o] = std::max(y[o], 0.f);
    }
}

void batch_affine(const Model& model, const std::string& key, const float* x,
                  float* y, int count, int in, int out, bool relu) {
    const float* w = model.weight(key + ".weight");
#ifdef V10_ACCELERATE
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, count, out, in,
                1.f, x, in, w, in, 0.f, y, out);
#else
    for (int a = 0; a < count; a++) gemv(w, x + a * in, y + a * out, in, out);
#endif
    const float* bias = model.weight(key + ".bias");
    for (int a = 0; a < count; a++) for (int o = 0; o < out; o++) {
        float& v = y[a * out + o];
        v += bias[o];
        if (relu) v = std::max(v, 0.f);
    }
}

inline float sigmoid(float x) {
    if (x >= 0) return 1.f / (1.f + std::exp(-x));
    float e = std::exp(x);
    return e / (1.f + e);
}

void ranks_forward(const Model& m, const float* x, float* output) {
    float a[416], b[416];
    const float* w = m.weight("rank_in.weight");
    const float* bias = m.weight("rank_in.bias");
    // Output stays channel-first, matching torch.flatten(Conv1d output).
    for (int o = 0; o < 32; o++) for (int r = 0; r < 13; r++) {
        float v = bias[o];
        for (int i = 0; i < 16; i++) v += w[o * 16 + i] * x[r * 16 + i];
        a[o * 13 + r] = std::max(v, 0.f);
    }
    const int dilation[] = {1, 1, 2, 2};
    for (int block = 0; block < 4; block++) {
        std::string key = "rank_blocks." + std::to_string(block);
        w = m.weight(key + ".weight");
        bias = m.weight(key + ".bias");
        for (int o = 0; o < 32; o++) {
            for (int r = 0; r < 13; r++) b[o * 13 + r] = bias[o];
            for (int i = 0; i < 32; i++) for (int k = 0; k < 3; k++) {
                const float scale = w[(o * 32 + i) * 3 + k];
                int shift = (k - 1) * dilation[block];
                int first = std::max(0, -shift), last = std::min(13, 13 - shift);
                for (int r = first; r < last; r++)
                    b[o * 13 + r] += scale * a[i * 13 + r + shift];
            }
        }
        for (int i = 0; i < 416; i++) a[i] = std::max(a[i] + b[i], 0.f);
    }
    std::copy(a, a + 416, output);
}

void history_forward(const Model& m, const float* x, int length, float* hidden) {
    std::fill(hidden, hidden + 64, 0.f);
    const float* wi = m.weight("history_gru.weight_ih_l0");
    const float* wh = m.weight("history_gru.weight_hh_l0");
    const float* bi = m.weight("history_gru.bias_ih_l0");
    const float* bh = m.weight("history_gru.bias_hh_l0");
    float gi[192], gh[192];
    for (int t = 0; t < length; t++) {
        gemv(wi, x + 64 * t, gi, 64, 192);
        gemv(wh, hidden, gh, 64, 192);
        for (int j = 0; j < 192; j++) { gi[j] += bi[j]; gh[j] += bh[j]; }
        for (int j = 0; j < 64; j++) {
            float r = sigmoid(gi[j] + gh[j]);
            float z = sigmoid(gi[64 + j] + gh[64 + j]);
            float n = std::tanh(gi[128 + j] + r * gh[128 + j]);
            hidden[j] = n + z * (hidden[j] - n);
        }
    }
}

void predict(const Model& m, const float* ranks, const float* history, int length,
             const float* global, const float* actions, int count, float* out) {
    float context[512], state[512], temp[512], residual[512], u[64];
    ranks_forward(m, ranks, context);
    history_forward(m, history, length, context + 416);
    std::copy(global, global + 32, context + 480);
    affine(m, "state_in", context, state, 512, m.width, true);
    for (int i = 0; i < 2; i++) {
        std::string key = "state_blocks." + std::to_string(i);
        affine(m, key + ".fc1", state, temp, m.width, m.width, true);
        affine(m, key + ".fc2", temp, residual, m.width, m.width, false);
        for (int j = 0; j < m.width; j++) state[j] = std::max(state[j] + residual[j], 0.f);
    }
    affine(m, "state_out", state, u, m.width, 64, true);
    if (!count) return;
    std::vector<float> action1(count * 64), action2(count * 64), joint(count * 192), final(count * 32);
    batch_affine(m, "action_in", actions, action1.data(), count, 128, 64, true);
    batch_affine(m, "action_out", action1.data(), action2.data(), count, 64, 64, true);
    for (int i = 0; i < count; i++) for (int j = 0; j < 64; j++) {
        const float v = action2[i * 64 + j];
        joint[i * 192 + j] = u[j];
        joint[i * 192 + 64 + j] = v;
        joint[i * 192 + 128 + j] = u[j] * v;
    }
    batch_affine(m, "joint_in", joint.data(), final.data(), count, 192, 32, true);
    batch_affine(m, "joint_out", final.data(), out, count, 32, 3, false);
}
}  // namespace

extern "C" {
const char* v10_error() { return failure.c_str(); }
const char* v10_backend() {
#ifdef V10_ACCELERATE
    return "Accelerate float32 gemv/gemm, rank convolutions scalar-vectorized";
#else
    return "portable float32 scalar-vectorized";
#endif
}

void* v10_create(const char* name, int count, const char** keys,
                 const float** values, const int* ndims, const int64_t* shapes) {
    try {
        failure.clear();
        auto model = std::make_unique<Model>();
        std::string kind(name ? name : "");
        model->width = kind == "M" ? 256 : kind == "L" ? 512 : 0;
        if (!model->width) throw std::invalid_argument("Model name must be M or L");
        if (count != 34) throw std::invalid_argument("Expected 34 tensors");
        for (int i = 0; i < count; i++) {
            if (ndims[i] < 1 || ndims[i] > 3) throw std::invalid_argument("Invalid tensor rank");
            Tensor tensor;
            int64_t total = 1;
            for (int j = 0; j < ndims[i]; j++) {
                int64_t size = shapes[3 * i + j];
                if (size < 1 || size > 4096) throw std::invalid_argument("Invalid tensor dimension");
                total *= size;
                tensor.shape.push_back(size);
            }
            if (total > 2000000) throw std::invalid_argument("Oversized tensor");
            tensor.values.assign(values[i], values[i] + total);
            if (!model->weights.emplace(std::string(keys[i]), std::move(tensor)).second)
                throw std::invalid_argument("Repeated tensor name");
        }
        model->validate();
        return model.release();
    } catch (const std::exception& e) { failure = e.what(); return nullptr; }
}

void v10_destroy(void* model) { delete static_cast<Model*>(model); }

int v10_forward(void* model, const float* ranks, const float* history, int length,
                 const float* global, const float* actions, int count, float* output) {
    try {
        failure.clear();
        if (!model || length < 0 || count < 0) throw std::invalid_argument("Invalid forward arguments");
        predict(*static_cast<Model*>(model), ranks, history, length, global, actions, count, output);
        return 1;
    } catch (const std::exception& e) { failure = e.what(); return 0; }
}
}
