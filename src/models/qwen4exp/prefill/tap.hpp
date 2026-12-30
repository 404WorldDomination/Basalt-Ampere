#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::prefill::detail {

/// The block drafter's tap of the model's last layer: the index in `df_layers` of the layer whose output is the mix
/// entering the final norm, or -1. The test is against the model's layer count, never a prompt split's stage end: a
/// stage that stops at layer 20 is not the end of the model, and the final norm's hc matrices (output_hc_*) are not
/// its business.
inline int last_layer_tap_slot(int64_t l, int64_t n_layers, const std::vector<int>& df_layers) {
    if (l + 1 != n_layers) return -1;
    for (size_t k = 0; k < df_layers.size(); ++k)
        if (df_layers[k] + 1 == n_layers) return (int) k;
    return -1;
}

/// The BF16 output_hc tap reads the chunk's bf16 scratch (xn16, lo16, gated), which exist only when the pack's hc
/// matrices are BF16 (g.hc_bf16). A pack whose layers' hc is int8 or FP8 but whose output_hc stays BF16 has none.
inline bool output_hc_bf16_scratch(const void* xn16, const void* lo16, const void* gated) {
    return xn16 != nullptr && lo16 != nullptr && gated != nullptr;
}

/// BF16 lo16 (and non-BF16 lo when slice * lr > rows * n_expert) can overlap routed expert slots.
/// Consume all deferred rows before the first write that can reach Dm.
inline int64_t hc_read_step(int64_t rows, int64_t slice, bool bf16, bool deferred, int64_t lr = 1,
                            int64_t n_expert = 1) {
    if (!deferred) return slice;
    if (bf16 || (n_expert > 0 && slice * lr > rows * n_expert)) return rows;
    return slice;
}

/// Token slice for hc_read -> hc_down -> gr_up_mix so intermediates and hc weights stay resident in L2.
/// If the remaining L2 budget cannot hold even the minimum 256-token slice, slicing still spills to DRAM while
/// adding launch overhead, so run the whole chunk at once.
inline int64_t hc_slice_for_l2(int64_t l2, int64_t rows, int64_t D, int64_t LR, bool bf) {
    const int64_t bytes_per_tok = D * (bf ? 4 : 3) + LR * (bf ? 6 : 5);
    const int64_t weight_bytes = 2 * D * LR * (bf ? 2 : 1);
    int64_t target = 640;
    if (l2 > 0) {
        const int64_t avail = l2 * 17 / 20 - weight_bytes;
        if (avail < 256 * bytes_per_tok) return rows;
        target = avail / bytes_per_tok;
    }
    target = (target / 128) * 128;   // align to gr_up_mix's 128-token tile
    if (target < 256) target = 256;
    if (target > 3072) target = 3072;
    return target;
}

}  // namespace basalt::prefill::detail
