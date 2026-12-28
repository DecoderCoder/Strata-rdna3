// Isolated MXFP4 expert W2 benchmark: current row-major direct_t1 layout/kernel
// vs a striped column-major 128-row x 32-column cell layout with exact zero-skip.
// Same weights/activations for both; timing includes the atomic output update.
#include "cuda_runtime.h"
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "HIP error %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
__device__ __forceinline__ float e8m0_to_f32(uint8_t e) {
    if (e == 0) return 0.0f;
    return __uint_as_float((uint32_t)e << 23);
}
__device__ __forceinline__ float e2m1_2x_reg(uint32_t nib) {
    uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    float v = __uint2float_rn(mag);
    uint32_t bits = __float_as_uint(v) | ((nib & 8u) << 28);
    return __uint_as_float(bits);
}
__device__ __forceinline__ float bf16u(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ float dot8_exact(uint32_t packed, const uint16_t* x) {
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t nib = (packed >> (4 * j)) & 15u;
        s = fmaf(e2m1_2x_reg(nib), bf16u(x[j]), s);
    }
    return s;
}
__device__ __forceinline__ float dot32_exact(uint4 wv, const uint16_t* x, float sc_half) {
    float b = dot8_exact(wv.x, x + 0) + dot8_exact(wv.y, x + 8)
            + dot8_exact(wv.z, x + 16) + dot8_exact(wv.w, x + 24);
    return b * sc_half;
}
// Baseline: exact copy of k_mxfp4_w2_accum_direct_t1 / det (one warp per output row,
// 128-thread block, four rows; task blocks outside [exp_start,exp_end) return).
__global__ void __launch_bounds__(128, 4) k_w2_row(
    const __nv_bfloat16* __restrict__ inter_in, const uint8_t* __restrict__ pool,
    size_t eb, size_t off_w2, size_t off_s2, const int32_t* topk_ids,
    const float* topk_wts, float* accum, int exp_start, int exp_end,
    int latent_dim, int inter_dim) {
    const int task = blockIdx.y;
    const int e = topk_ids[task];
    if (e < exp_start || e >= exp_end) return;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= latent_dim) return;
    const uint8_t* base = pool + (size_t)(e - exp_start) * eb;
    const int nb = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(base + off_w2 + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = base + off_s2 + (int64_t)row * nb;
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(inter_in + (int64_t)task * inter_dim);
    float acc = 0.0f;
    for (int blk = lane; blk < nb; blk += 32) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * e8m0_to_f32(__ldg(sp + blk));
        acc += dot32_exact(wv, xp + (blk << 5), sc_half);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) atomicAdd(&accum[row], acc * topk_wts[task]);
}
// Column-major prototype: cell = 128 rows x 32 cols = 128 scale bytes + 32*64 weight bytes = 2176 B.
// One CTA per (task, 128-row stripe): 128 threads, one output row per thread.
// All threads share the same activation column, so exact BF16 zeros skip uniformly
// (no weight-byte load, no decode, no FMA for zero columns).
__global__ void __launch_bounds__(128, 2) k_w2_col(
    const __nv_bfloat16* __restrict__ inter_in, const uint8_t* __restrict__ colpool,
    size_t col_eb, const int32_t* topk_ids, const float* topk_wts,
    float* accum, int exp_start, int exp_end, int latent_dim, int inter_dim) {
    __shared__ uint16_t sx[4096];
    const int task = blockIdx.y;
    const int e = topk_ids[task];
    if (e < exp_start || e >= exp_end) return;
    const int stripe = blockIdx.x;
    const int r = threadIdx.x; // 0..127
    const int row = stripe * 128 + r;
    const uint16_t* xg = reinterpret_cast<const uint16_t*>(inter_in + (int64_t)task * inter_dim);
    for (int c = r; c < inter_dim; c += 128) sx[c] = xg[c];
    __syncthreads();
    const uint8_t* base = colpool + (size_t)(e - exp_start) * col_eb;
    const int ncell = inter_dim >> 5;
    const int j = r & 63;
    const bool high = (r >= 64);
    float acc = 0.0f;
    for (int b = 0; b < ncell; ++b) {
        const uint16_t* xcell = sx + (b << 5);
        bool any = false;
        #pragma unroll
        for (int c = 0; c < 32; ++c) any |= (xcell[c] != 0);
        if (!any) continue;
        const uint8_t* cell = base + ((size_t)stripe * ncell + b) * 2176u;
        const float sc_half = 0.5f * e8m0_to_f32(cell[r]);
        const uint8_t* wcol = cell + 128 + j;
        float local = 0.0f;
        #pragma unroll
        for (int c = 0; c < 32; ++c) {
            const uint16_t xb = xcell[c];
            if (xb == 0) continue;
            const uint8_t byte = __ldg(wcol + (size_t)c * 64u);
            const uint32_t nib = high ? (byte >> 4) : (byte & 15u);
            local = fmaf(e2m1_2x_reg(nib), bf16u(xb), local);
        }
        acc += local * sc_half;
    }
    atomicAdd(&accum[row], acc * topk_wts[task]);
}

static inline uint16_t f2bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

int main(int argc, char** argv) {
    const int K = 10, latent = 768, inter = 4096;
    const int active_e = 2; // per-rank active expert IDs 0..1; other tasks return (EP split)
    const int iters = argc > 1 ? std::atoi(argv[1]) : 120;
    const float zeros_list[] = {0.0f, 0.25f, 0.5f, 0.75f, 0.9f};
    const int E = 2;
    const size_t row_packed_per = (size_t)latent * inter / 2;
    const size_t row_scale_per = (size_t)latent * (inter / 32);
    const size_t row_eb = row_packed_per + row_scale_per;
    const size_t col_eb = (size_t)(latent / 128) * (inter / 32) * 2176u;
    if (col_eb != row_eb) { std::fprintf(stderr, "size mismatch %zu %zu\n", col_eb, row_eb); return 2; }
    std::mt19937 rng(424242);
    std::vector<uint8_t> hrow((size_t)E * row_eb), hcol((size_t)E * col_eb);
    for (size_t i = 0; i < hrow.size(); ++i) hrow[i] = (uint8_t)(rng() & 0xff);
    // Sanitize E8M0 scales to finite small powers around 0.03..1 so outputs are finite.
    for (int e = 0; e < E; ++e)
        for (size_t r = 0; r < (size_t)latent; ++r)
            for (int b = 0; b < inter / 32; ++b)
                hrow[(size_t)e * row_eb + row_packed_per + r * (inter / 32) + b] = (uint8_t)(122 + (rng() % 4));
    auto row_nib = [&](int e, int row, int col) -> uint8_t {
        const uint8_t* rp = hrow.data() + (size_t)e * row_eb;
        uint8_t byte = rp[(size_t)row * (inter / 2) + (col >> 1)];
        return (col & 1) ? (byte >> 4) : (byte & 15u);
    };
    for (int e = 0; e < E; ++e) {
        const uint8_t* rp = hrow.data() + (size_t)e * row_eb;
        const uint8_t* rs = rp + row_packed_per;
        uint8_t* cp = hcol.data() + (size_t)e * col_eb;
        for (int s = 0; s < latent / 128; ++s)
            for (int b = 0; b < inter / 32; ++b) {
                uint8_t* cell = cp + ((size_t)s * (inter / 32) + b) * 2176u;
                for (int j = 0; j < 128; ++j) cell[j] = rs[(size_t)(s * 128 + j) * (inter / 32) + b];
                for (int c = 0; c < 32; ++c)
                    for (int j = 0; j < 64; ++j) {
                        const int col = b * 32 + c;
                        const uint8_t lo = row_nib(e, s * 128 + j, col);
                        const uint8_t hi = row_nib(e, s * 128 + j + 64, col);
                        cell[128 + c * 64 + j] = (uint8_t)(lo | (hi << 4));
                    }
            }
    }
    uint8_t *d_row = nullptr, *d_col = nullptr;
    check(cudaMalloc(&d_row, hrow.size()), "drow");
    check(cudaMalloc(&d_col, hcol.size()), "dcol");
    check(cudaMemcpy(d_row, hrow.data(), hrow.size(), cudaMemcpyHostToDevice), "cpyrow");
    check(cudaMemcpy(d_col, hcol.data(), hcol.size(), cudaMemcpyHostToDevice), "cpycol");
    int32_t h_ids[10] = {0, 1, 256, 257, 258, 259, 260, 261, 262, 263};
    float h_wts[10] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    int32_t* d_ids = nullptr; float* d_wts = nullptr; float* d_acc = nullptr; __nv_bfloat16* d_x = nullptr;
    check(cudaMalloc(&d_ids, sizeof(h_ids)), "ids");
    check(cudaMalloc(&d_wts, sizeof(h_wts)), "wts");
    check(cudaMalloc(&d_acc, (size_t)latent * 4), "acc");
    check(cudaMalloc(&d_x, (size_t)K * inter * 2), "x");
    check(cudaMemcpy(d_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice), "cpids");
    check(cudaMemcpy(d_wts, h_wts, sizeof(h_wts), cudaMemcpyHostToDevice), "cpwts");
    cudaStream_t stream; check(cudaStreamCreate(&stream), "stream");
    cudaEvent_t e0, e1; check(cudaEventCreate(&e0), "e0"); check(cudaEventCreate(&e1), "e1");
    std::printf("W2 prototype K=%d active_local=%d latent=%d inter=%d row_bytes=%zu col_bytes=%zu\n",
                K, active_e, latent, inter, row_eb, col_eb);
    for (float zfrac : zeros_list) {
        std::vector<uint16_t> hx((size_t)K * inter);
        std::normal_distribution<float> nd(0.22f, 0.18f);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        for (int t = 0; t < K; ++t)
            for (int c = 0; c < inter; ++c) {
                float v = std::fabs(nd(rng));
                if (ud(rng) < zfrac) v = 0.0f;
                hx[(size_t)t * inter + c] = f2bf16(v);
            }
        check(cudaMemcpyAsync(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice, stream), "cpx");
        check(cudaStreamSynchronize(stream), "syncx");
        dim3 grow((latent + 3) / 4, K), gcol(latent / 128, K);
        auto launch_row = [&]() {
            check(cudaMemsetAsync(d_acc, 0, (size_t)latent * 4, stream), "z0");
            k_w2_row<<<grow, 128, 0, stream>>>((const __nv_bfloat16*)d_x, d_row, row_eb, 0,
                row_packed_per, d_ids, d_wts, d_acc, 0, E, latent, inter);
        };
        auto launch_col = [&]() {
            check(cudaMemsetAsync(d_acc, 0, (size_t)latent * 4, stream), "z1");
            k_w2_col<<<gcol, 128, 0, stream>>>((const __nv_bfloat16*)d_x, d_col, col_eb, d_ids, d_wts,
                d_acc, 0, E, latent, inter);
        };
        for (int w = 0; w < 20; ++w) { launch_row(); launch_col(); }
        check(cudaStreamSynchronize(stream), "warm");
        float ms_row = 0, ms_col = 0;
        std::vector<float> out_row(latent), out_col(latent);
        check(cudaEventRecord(e0, stream), "r0");
        for (int i = 0; i < iters; ++i) launch_row();
        check(cudaEventRecord(e1, stream), "r1");
        check(cudaStreamSynchronize(stream), "sr");
        check(cudaEventElapsedTime(&ms_row, e0, e1), "er");
        check(cudaMemcpy(out_row.data(), d_acc, (size_t)latent * 4, cudaMemcpyDeviceToHost), "or");
        check(cudaEventRecord(e0, stream), "c0");
        for (int i = 0; i < iters; ++i) launch_col();
        check(cudaEventRecord(e1, stream), "c1");
        check(cudaStreamSynchronize(stream), "sc");
        check(cudaEventElapsedTime(&ms_col, e0, e1), "ec");
        check(cudaMemcpy(out_col.data(), d_acc, (size_t)latent * 4, cudaMemcpyDeviceToHost), "oc");
        double max_abs = 0, max_rel = 0;
        for (int i = 0; i < latent; ++i) {
            double ad = std::fabs((double)out_row[i] - (double)out_col[i]);
            max_abs = std::max(max_abs, ad);
            max_rel = std::max(max_rel, ad / (std::fabs((double)out_row[i]) + 1e-5));
        }
        std::printf("zeros=%.2f row_us=%.2f col_us=%.2f speedup=%.2fx max_abs=%.3g max_rel=%.3g\n",
                    zfrac, 1000.0 * ms_row / iters, 1000.0 * ms_col / iters,
                    ms_row / std::max(ms_col, 1e-9f), max_abs, max_rel);
    }
    return 0;
}
