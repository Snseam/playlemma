// Independent translation unit. The observed fusion boundary is build-specific.
#include <chalkstub/positive_mlp.hpp>

using MLP = chalkstub::PositiveMLP<384, 128, 64, 32>;
static_assert(MLP::parameter_count == 59649);

extern "C" float pp45_v7_root(const float* input, const float* weights) {
    return MLP::score_fused<20>(input, weights);
}
