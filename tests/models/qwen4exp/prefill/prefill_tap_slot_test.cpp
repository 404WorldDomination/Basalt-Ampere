// prefill_tap_slot_test - which layer taps the drafter at the model's end (#2082), host only.
//
// The tap runs the final norm's hc matrices (output_hc_*) over the chunk's last rows. It belongs to the model's last layer:
// a prompt split's first stage ends at layer LE < n_layers, and with the drafter's target layers {19, 23, 27, 31, 35} the
// stage-end test `df_layer + 1 == LE` fired at layer 19 of a split at 20, on packs whose output_hc has no bf16 scratch
// (null operands into the thin product). The tap is chosen against the layer count only.
#include "models/qwen4exp/prefill/tap.hpp"

#include <cstdio>
#include <vector>

using basalt::prefill::detail::last_layer_tap_slot;
using basalt::prefill::detail::output_hc_bf16_scratch;

static int bad = 0;
#define CHECK(c)                                                  \
    do {                                                          \
        if (!(c)) {                                               \
            std::printf("FAIL line %d: %s\n", __LINE__, #c);      \
            ++bad;                                                \
        }                                                         \
    } while (0)

int main() {
    const std::vector<int> df = {19, 23, 27, 31, 35};   // the shipped drafter: none is the last layer (39)
    for (int64_t l = 0; l < 40; ++l) CHECK(last_layer_tap_slot(l, 40, df) == -1);
    // the first stage of a split at 20: layer 19 is its last, and df_layers[0] + 1 == 20 == LE, but it is not the model's end
    CHECK(last_layer_tap_slot(19, 40, df) == -1);
    CHECK(last_layer_tap_slot(34, 40, df) == -1);
    // a drafter that does tap the last layer: only that layer, and its slot
    const std::vector<int> last = {19, 39};
    for (int64_t l = 0; l < 40; ++l) CHECK(last_layer_tap_slot(l, 40, last) == (l == 39 ? 1 : -1));
    CHECK(last_layer_tap_slot(39, 40, {}) == -1);
    // the bf16 scratch: all three or none
    int a = 0;
    CHECK(!output_hc_bf16_scratch(nullptr, nullptr, nullptr));
    CHECK(!output_hc_bf16_scratch(&a, &a, nullptr));
    CHECK(!output_hc_bf16_scratch(nullptr, &a, &a));
    CHECK(output_hc_bf16_scratch(&a, &a, &a));
    // A3B, 4096 rows and eight routes. The first 256 lo16 rows overlap Dm slot 24456,
    // which can belong to the last token because the slots are grouped by expert.
    using basalt::prefill::detail::hc_read_step;
    constexpr int64_t rows = 4096, slice = 256;
    CHECK(hc_read_step(rows, slice, true, true) == rows);
    CHECK(hc_read_step(rows, slice, true, false) == slice);
    CHECK(hc_read_step(rows, slice, false, true) == slice);
    CHECK(hc_read_step(rows, slice, false, true, 256, 256) == slice);
    CHECK(hc_read_step(640, 640, false, true, 320, 512) == 640);
    CHECK(hc_read_step(1024, 640, false, true, 256, 64) == 1024);
    CHECK(hc_read_step(rows, slice, false, false) == slice);
    using basalt::prefill::detail::hc_slice_for_l2;
    // Small L2 cannot fit weights plus a 256-token slice: avoid redundant slicing and run the full chunk.
    CHECK(hc_slice_for_l2(6LL << 20, 8192, 4096, 256, false) == 8192);
    CHECK(hc_slice_for_l2(8LL << 20, 8192, 4096, 256, true) == 8192);
    // Larger L2 keeps 128-token aligned slicing clamped to [256, 3072]; unknown L2 (0) keeps the 640 fallback.
    CHECK(hc_slice_for_l2(0, 8192, 4096, 256, false) == 640);
    CHECK(hc_slice_for_l2(24LL << 20, 8192, 4096, 256, false) == 1408);
    CHECK(hc_slice_for_l2(72LL << 20, 8192, 4096, 256, false) == 3072);
    if (bad) return 1;
    std::printf("prefill_tap_slot_test: ok\n");
    return 0;
}
