// src/models/deepseek41/kernels/attn_index_tc.cuh - the Ampere (sm_80) tensor-core indexer scorer: the
// idx_score_mma_kernel that replaces the LDS-bound scalar loop of idx_score_kernel for the Fp16 index-key cache, and
// its host-side dispatcher.  Structure and numerics follow build_attention41 of the llama.cpp DeepSeek-V4.1 support
// (src/models/deepseek41.cpp), the fragment mapping follows the Blackwell MXFP4 scorer of attn_index_score.cuh and the
// INT8 scorer of attn_index_score_i8.cuh.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include "attn_index_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace basalt::models::deepseek41 {
namespace {

#if BASALT_CUDA_CC >= 80 && BASALT_CUDA_CC < 100

// ---- geometry --------------------------------------------------------------------------------------------------
//
// score[t][j] = sum_h relu(q[t][h] . k[j][h]) * w[t][h] * w_scale puts relu between the 128-dim dot of one head and
// the sum over the 32 heads, so the head dimension cannot join the mma's K reduction: one mma chain computes the
// dots of one head tile and the fragment finishes it with relu * w before the next tile adds on.  The mapping is
//
//   mma.m16n8k16.row.col.f32.<T>.<T>.f32   M = 16 keys, N = 8 heads, K = 16 dims
//
// so a warp owns 16 keys x all 32 heads (four N tiles, eight K steps, 32 mma per key tile without the query split)
// and needs no cross-warp exchange at all: the C fragment of an N tile keeps heads 2*tig and 2*tig+1 of key rows
// `group` and `group + 8` in the lane, relu * w folds the two heads of the tile together and a xor-shuffle over the
// four lanes of a column group (masks 1 and 2) finishes the 8-head sum.  The four lanes hold the same key rows, so
// every lane of the group ends with the tile's partial score of two keys and the four N tiles add up in registers.
//
// The A operand is the key tile, the B operand the query tile.  That direction is what makes the fragment work: the
// keys are already 2-byte rows in the cache and stream into smem unchanged, and the queries - the only operand that
// has to be converted - are constant for the whole block, so their fragments are built once in the prolog.  Reversed
// (heads on M, keys on N) the same 16x8 tile would need 1.25x the shared-memory traffic per key and a three-shuffle
// reduction over the head rows instead of a two-shuffle one over the four lanes of a column group.
constexpr int kMmaWarps = 4;
constexpr int kMmaThreads = kMmaWarps * 32;             // 128
constexpr int kMmaKeys = 16;                            // mma M: keys per warp
constexpr int kMmaTileKeys = kMmaWarps * kMmaKeys;      // 64 keys per block tile
constexpr int kMmaHeadTiles = kIdxHeads / 8;            // four mma N tiles of 8 heads
constexpr int kMmaKSteps = kIdxDim / 16;                // eight mma K steps of 16 dims
constexpr int kMmaStages = 2;                           // cp.async stages of key rows
constexpr int kMmaRowHalves = kIdxDim;                  // one staged row = 256 B
constexpr int kMmaChunks = kMmaRowHalves * 2 / 16;      // 16 x 16 B chunks per staged row
constexpr int kMmaBlocksPerSm = 3;                      // shared-memory limited: 3 x 48 KB <= 163 KB

// The staged rows are 256 B wide, so an unpadded row stride would put every row of an ldmatrix phase in the same
// bank group.  The 16 B chunk index is xored with the row's low three bits instead: the eight rows one phase reads
// then land in eight different 16 B bank groups, and cp.async keeps writing whole 16 B chunks.
__device__ __forceinline__ int mma_row_off(int row, int chunk) {
    return row * kMmaRowHalves + ((chunk ^ (row & 7)) << 3);   // halves
}

template <bool SplitQ>
constexpr size_t mma_qrows() { return SplitQ ? 2 * kIdxHeads : kIdxHeads; }

template <bool SplitQ>
constexpr size_t mma_smem_bytes() {
    return (mma_qrows<SplitQ>() + kMmaStages * kMmaTileKeys) * (size_t) (kMmaRowHalves * 2);
}

// ---- instruction wrappers --------------------------------------------------------------------------------------

__device__ __forceinline__ uint32_t mma_smem_u32(const void* p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void mma_cp16(uint32_t dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mma_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int N>
__device__ __forceinline__ void mma_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void mma_ldsm4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void mma_ldsm2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ __half cvt2half(float v) { return __float2half_rn(v); }
__device__ __forceinline__ __nv_bfloat16 cvt2bf16(float v) { return __float2bfloat16_rn(v); }

// The operand type's conversions and instruction: fp16 keeps the Fp16 cache's rows exact, bf16 keeps the Fp8 cache's
// E2M1 x UE8M0 products exact over the whole fp32 exponent range.
template <typename T>
struct mma_ops;

template <>
struct mma_ops<__half> {
    static __device__ __forceinline__ __half cvt(float v) { return cvt2half(v); }
    static __device__ __forceinline__ float to_f(const __half& h) { return __half2float(h); }
    static __device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
        mma_f16(c, a, b0, b1);
    }
};

template <>
struct mma_ops<__nv_bfloat16> {
    static __device__ __forceinline__ __nv_bfloat16 cvt(float v) { return cvt2bf16(v); }
    static __device__ __forceinline__ float to_f(const __nv_bfloat16& h) { return __bfloat162float(h); }
    static __device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
        mma_bf16(c, a, b0, b1);
    }
};

// ---- the kernel -------------------------------------------------------------------------------------------------
//
// Format picks the key row layout and the operand type:
//   Fp16 - the row is kIdxDim fp16 values, already the operand's bit patterns, so the keys are copied to smem
//          unchanged (cp.async, 16 B chunks) and mma.m16n8k16.f16 keeps every key exact.  The query is unrounded
//          fp32 (idx_rope_round_kernel only rounds in the Fp8 format), so it goes in as a hi + lo fp16 pair.
//   Fp8  - the row is kIdxDim / 2 E2M1 codes plus kIdxDim / 32 UE8M0 scales; a code times its power-of-two scale has
//          a two-bit mantissa, exact in bf16 across the whole fp32 exponent range, so bf16 is the operand type and
//          no split is needed.  sm_80 already has the INT8 scorer for this format, so the dispatcher keeps it and
//          only takes this branch when BASALT_IDX_TC_F8 asks for it.
//
// The query split: fp16 keeps 11 mantissa bits and the query is fp32, so q = q_hi + q_lo with q_hi = rn16(q) and
// q_lo = rn16(q - q_hi) leaves a residual under 2^-22 |q| - and every fp16 x fp16 product is exact in the fp32
// accumulator, so the two mma passes over the hi and lo fragments differ from the scalar dot only in the order the
// 128 terms are added.  Both passes accumulate into the same C fragment, which is why relu still sees one dot per
// head.  To keep both halves inside the fp16 normal range whatever the query's magnitude, the tile is scaled by a
// block-wide power of two that puts the block's |q| maximum in [512, 1024]; the same power of two comes back out
// through w, exactly, because it is a power of two.
template <CacheFormat Format, typename T, bool SplitQ, int Stride = idx_row_bytes(Format)>
__global__ void __launch_bounds__(kMmaThreads, 3)
idx_score_mma_kernel(const float* __restrict__ iq, const float* __restrict__ iw,
                     const int32_t* __restrict__ pos, int n_tokens,
                     const uint8_t* __restrict__ ik, int n_comp, int ratio, int block_size,
                     const uint8_t* __restrict__ blk_ok, int blk_ld,
                     float w_scale, float* __restrict__ scores) {
    static_assert(kIdxDim == 128 && kIdxHeads == 32, "the Ampere indexer tile assumes 32 heads of 128 dims");
    static_assert(kMmaRowHalves * 2 == 256 && kMmaChunks == 16, "a staged row is 16 x 16 B chunks");
    static_assert(Format != CacheFormat::Fp16 || (Stride == kMmaRowHalves * 2 && SplitQ),
                  "Fp16 keys are staged as they are and need the query split");
    static_assert(Format != CacheFormat::Fp8 || (!SplitQ && Stride == kIdxRowBytes),
                  "Fp8 keys decode to bf16 and need no query split");
    using Ops = mma_ops<T>;
    constexpr size_t kQRows = SplitQ ? 2 * kIdxHeads : kIdxHeads;

    extern __shared__ __align__(128) unsigned char mma_smem[];
    T* const qx = reinterpret_cast<T*>(mma_smem);
    T* const ks = reinterpret_cast<T*>(mma_smem + kQRows * (size_t) (kMmaRowHalves * 2));

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;      // C fragment row: this warp's key of the 16
    const int tig = lane & 3;         // C fragment column pair: two heads of the N tile
    const int t = blockIdx.y;

    const int n_eff = eff_rows(pos, n_tokens, ratio, n_comp);
    if (blockIdx.x * kMmaTileKeys >= n_eff) return;
    const int nv_t = (pos[t] + 1) / ratio;

    // ---- the query tile ------------------------------------------------------------------------------------------
    const float* const qrow = iq + (size_t) t * kIdxHeads * kIdxDim;
    float qs = 1.f;
    if (SplitQ) {
        float amax = 0.f;
        for (int i = tid; i < kIdxHeads * kIdxDim / 4; i += kMmaThreads) {
            const float4 f = reinterpret_cast<const float4*>(qrow)[i];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        }
#pragma unroll
        for (int m = 16; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        float* const red = reinterpret_cast<float*>(ks);   // free until the first cp.async below
        if (lane == 0) red[warp] = amax;
        __syncthreads();
        float a = red[0];
#pragma unroll
        for (int w = 1; w < kMmaWarps; ++w) a = fmaxf(a, red[w]);
        // clamp, so that qs stays a normal power of two for any input, then 512 <= amax * qs <= 1024
        const float amax_c = fminf(fmaxf(a, __uint_as_float((127u - 100u) << 23)), __uint_as_float((127u + 100u) << 23));
        qs = 1024.0f / rows::pow2_ceil(amax_c);
    }

    const float inv_qs_w = w_scale / qs;
    float wh[kMmaHeadTiles][2];
#pragma unroll
    for (int n = 0; n < kMmaHeadTiles; ++n) {
        wh[n][0] = iw[(size_t) t * kIdxHeads + n * 8 + tig * 2] * inv_qs_w;
        wh[n][1] = iw[(size_t) t * kIdxHeads + n * 8 + tig * 2 + 1] * inv_qs_w;
    }

    for (int u = tid; u < kIdxHeads * kMmaChunks; u += kMmaThreads) {
        const int row = u / kMmaChunks, c = u - row * kMmaChunks;
        const float* const src = qrow + row * kIdxDim + c * 8;
        const float4 f0 = *reinterpret_cast<const float4*>(src);
        const float4 f1 = *reinterpret_cast<const float4*>(src + 4);
        const float v[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
        alignas(16) T hi[8], lo[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float s = v[i] * qs;                     // exact: qs is a power of two
            const T h = Ops::cvt(s);
            hi[i] = h;
            if (SplitQ) lo[i] = Ops::cvt(s - Ops::to_f(h));  // exact: the two differ by less than a factor of two
        }
        *reinterpret_cast<uint4*>(qx + mma_row_off(row, c)) = *reinterpret_cast<const uint4*>(hi);
        if (SplitQ) {
            *reinterpret_cast<uint4*>(qx + mma_row_off(kIdxHeads + row, c)) = *reinterpret_cast<const uint4*>(lo);
        }
    }
    __syncthreads();

    // ---- the key rows, two cp.async stages -----------------------------------------------------------------------
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);   // A fragment row of the 16
    const int a_chunk = (lane >> 4) & 1;                       // A fragment column half of the 16 dims
    const int b_row = lane & 7;                                // B fragment row: the head of the N tile
    const int b_chunk = (lane >> 3) & 1;                       // B fragment column half of the 16 dims
    const int b_lo_row = ((lane >> 4) & 1) * kIdxHeads;        // x4: the upper two matrices read the lo rows

    auto stage_keys = [&](int st, int tile_base) {
        constexpr int kIters = (kMmaTileKeys * kMmaChunks + kMmaThreads - 1) / kMmaThreads;
        T* const dst = ks + st * kMmaTileKeys * kMmaRowHalves;
#pragma unroll
        for (int u = 0; u < kIters; ++u) {
            const int i = tid + u * kMmaThreads;
            if (i >= kMmaTileKeys * kMmaChunks) break;
            const int r = i / kMmaChunks, c = i - r * kMmaChunks;
            const int j = tile_base + r;
            const bool ok = j < n_eff;
            const uint8_t* const rowp = ik + (size_t) (ok ? j : 0) * Stride;
            T* const at = dst + mma_row_off(r, c);
            if constexpr (Format == CacheFormat::Fp16) {
                mma_cp16(mma_smem_u32(at), rowp + c * 16, ok ? 16 : 0);   // zero-filled rows score 0, masked on write
            } else {
                alignas(16) T out[8];
                if (ok) {
                    float v[8];
                    // eight codes are four bytes of the row, and share the scale byte of their 32-dim group
                    rows::fp4p_values<8>(reinterpret_cast<const uint32_t*>(rowp + c * 4)[0],
                                         rowp[kIdxDim / 2 + c / 4], v);
#pragma unroll
                    for (int x = 0; x < 8; ++x) out[x] = Ops::cvt(v[x]);
                } else {
#pragma unroll
                    for (int x = 0; x < 8; ++x) out[x] = Ops::cvt(0.f);
                }
                *reinterpret_cast<uint4*>(at) = *reinterpret_cast<const uint4*>(out);
            }
        }
    };

    float* const out_row = scores + (size_t) t * n_comp;
    const uint8_t* const bok = blk_ok ? blk_ok + (size_t) t * blk_ld : nullptr;
    const int tile_stride = gridDim.x * kMmaTileKeys;

    stage_keys(0, blockIdx.x * kMmaTileKeys);
    mma_cp_commit();
    int stage = 0;

    for (int base = blockIdx.x * kMmaTileKeys; base < n_eff; base += tile_stride) {
        const int cur = stage, nxt = stage ^ 1;
        const int next_base = base + tile_stride;
        if (next_base < n_eff) stage_keys(nxt, next_base);
        mma_cp_commit();
        mma_cp_wait<1>();
        __syncthreads();

        const T* const kc = ks + cur * kMmaTileKeys * kMmaRowHalves;
        const int kb = warp * kMmaKeys;

        // the warp's 16 keys x 128 dims, all eight K steps, in registers for the whole key tile
        uint32_t af[kMmaKSteps][4];
#pragma unroll
        for (int s = 0; s < kMmaKSteps; ++s) {
            mma_ldsm4(af[s], mma_smem_u32(kc + mma_row_off(kb + a_row, 2 * s + a_chunk)));
        }

        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int n = 0; n < kMmaHeadTiles; ++n) {
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int s = 0; s < kMmaKSteps; ++s) {
                if constexpr (SplitQ) {
                    // one x4: matrices 0,1 are the hi fragment's two column halves, 2,3 the lo fragment's
                    uint32_t b[4];
                    mma_ldsm4(b, mma_smem_u32(qx + mma_row_off(n * 8 + b_row + b_lo_row, 2 * s + b_chunk)));
                    Ops::mma(c, af[s], b[0], b[1]);
                    Ops::mma(c, af[s], b[2], b[3]);
                } else {
                    uint32_t b0, b1;
                    mma_ldsm2(b0, b1, mma_smem_u32(qx + mma_row_off(n * 8 + b_row, 2 * s + b_chunk)));
                    Ops::mma(c, af[s], b0, b1);
                }
            }
            // relu over the heads of this N tile; the four lanes of a column group hold the same two keys
            float p0 = fmaxf(c[0], 0.f) * wh[n][0] + fmaxf(c[1], 0.f) * wh[n][1];
            float p1 = fmaxf(c[2], 0.f) * wh[n][0] + fmaxf(c[3], 0.f) * wh[n][1];
            p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
            p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
            p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
            p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
            s0 += p0;
            s1 += p1;
        }

        if (tig == 0) {
            const int j0 = base + kb + group;
            if (j0 < n_eff) {
                out_row[j0] = (j0 < nv_t && (!bok || bok[j0 / block_size])) ? s0 : -INFINITY;
            }
            const int j1 = j0 + 8;
            if (j1 < n_eff) {
                out_row[j1] = (j1 < nv_t && (!bok || bok[j1 / block_size])) ? s1 : -INFINITY;
            }
        }
        __syncthreads();
        stage = nxt;
    }
    mma_cp_wait<0>();
}

// ---- host --------------------------------------------------------------------------------------------------------

// BASALT_IDX_SCALAR=1 forces the scalar scorer (the A/B switch); BASALT_IDX_TC_F8=1 moves the Fp8 format from the
// INT8 scorer to this one.  The Fp16 format is the one the scalar loop is slow on, so it goes to the tensor cores
// unless something says otherwise.
bool idx_mma_wanted(const IndexerArgs& a) {
    static const bool scalar = [] {
        const char* e = std::getenv("BASALT_IDX_SCALAR");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    static const bool f8 = [] {
        const char* e = std::getenv("BASALT_IDX_TC_F8");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    if (scalar || a.n_comp < kMmaKeys) return false;      // the leftovers stay on the scalar path
    return a.format == CacheFormat::Fp16 || (a.format == CacheFormat::Fp8 && f8);
}

template <CacheFormat Format, typename T, bool SplitQ>
bool launch_idx_score_mma(dim3 g, cudaStream_t s, const float* iq, const float* iw, const int32_t* pos, int n_tokens,
                          const uint8_t* ik, int n_comp, int ratio, int block_size, const uint8_t* blk_ok, int blk_ld,
                          float w_scale, float* scores) {
    constexpr size_t kSmem = mma_smem_bytes<SplitQ>();
    static_assert(kSmem <= 49152, "the Ampere indexer tile must fit the default 48 KB of dynamic shared memory");
    auto kfn = idx_score_mma_kernel<Format, T, SplitQ>;
    static const bool carveout = cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout, 100)
                                 == cudaSuccess;
    if (!carveout) return false;   // a refused carveout goes to the scalar scorer rather than a silent mislaunch
    cudaGetLastError();   // clear anything an earlier op left behind: the peek below must see only this launch
    kfn<<<g, kMmaThreads, kSmem, s>>>(iq, iw, pos, n_tokens, ik, n_comp, ratio, block_size, blk_ok, blk_ld, w_scale,
                                      scores);
    return cudaPeekAtLastError() == cudaSuccess;   // a refused launch falls back to the scalar scorer
}

// score_rows' tensor-core branch: true when the scores are written, false when the caller must run the scalar loop.
bool run_score_mma(const IndexerArgs& a, const float* iq, const float* iw, const int32_t* pos, int n_tokens,
                   int n_blk, float w_scale, const uint8_t* blk_ok, float* scores, cudaStream_t s) {
    const int n_tiles = (a.n_comp + kMmaTileKeys - 1) / kMmaTileKeys;
    const int gx = std::max(1, std::min(n_tiles, (kMmaBlocksPerSm * device_sms() + n_tokens - 1) / n_tokens));
    const dim3 g(gx, n_tokens);
    if (a.format == CacheFormat::Fp16) {
        return launch_idx_score_mma<CacheFormat::Fp16, __half, true>(
            g, s, iq, iw, pos, n_tokens, a.comp_ik, a.n_comp, a.ratio, a.block_size, blk_ok, n_blk, w_scale, scores);
    }
    return launch_idx_score_mma<CacheFormat::Fp8, __nv_bfloat16, false>(
        g, s, iq, iw, pos, n_tokens, a.comp_ik, a.n_comp, a.ratio, a.block_size, blk_ok, n_blk, w_scale, scores);
}

#endif  // BASALT_CUDA_CC >= 80 && BASALT_CUDA_CC < 100

}  // namespace
}  // namespace basalt::models::deepseek41
