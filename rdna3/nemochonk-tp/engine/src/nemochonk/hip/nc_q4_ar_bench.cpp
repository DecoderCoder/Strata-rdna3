// Isolated Q4 GEMV microbenchmark on real production shapes: compute-only vs producer-fused TP2 AR.
#include "nc_kernels.cuh"
#include "nc_tp_allreduce.hpp"
#include "cuda_runtime.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::nemochonk;
static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "HIP error %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 300;
    const int N = 3072;
    const int Ks[2] = {768, 2048};
    std::string err;
    NcTpAllReduce ar;
    if (!ar.init({0, 1}, err, 1u << 20)) {
        std::fprintf(stderr, "ar init failed: %s\n", err.c_str());
        return 1;
    }
    cudaStream_t s[2] = {nullptr, nullptr};
    cudaEvent_t e0[2] = {nullptr, nullptr}, e1[2] = {nullptr, nullptr};
    for (int r = 0; r < 2; ++r) {
        check(cudaSetDevice(r), "set");
        check(cudaStreamCreateWithFlags(&s[r], cudaStreamNonBlocking), "stream");
        check(cudaEventCreate(&e0[r]), "ev0");
        check(cudaEventCreate(&e1[r]), "ev1");
    }
    std::mt19937 rng(99);
    for (int ki = 0; ki < 2; ++ki) {
        const int K = Ks[ki];
        NcLinearWeight W[2];
        __nv_bfloat16* A[2] = {nullptr, nullptr};
        __nv_bfloat16* C[2] = {nullptr, nullptr};
        uint8_t* scratch[2] = {nullptr, nullptr};
        NcTpProducerAr par[2];
        for (int r = 0; r < 2; ++r) {
            check(cudaSetDevice(r), "set");
            std::vector<uint8_t> hq((size_t)N * (K / 2));
            for (auto& v : hq) v = (uint8_t)(rng() & 0xff);
            std::vector<__nv_bfloat16> hs((size_t)N * (K / 128));
            for (auto& v : hs) v = __float2bfloat16(0.01f + 0.001f * (float)(rng() % 17));
            std::vector<__nv_bfloat16> ha((size_t)K);
            for (auto& v : ha) v = __float2bfloat16(((float)(int)(rng() % 17) - 8.0f) * 0.125f);
            W[r].N = N; W[r].K = K; W[r].is_q4 = true; W[r].qtype = NcQuantType::BF16;
            check(cudaMalloc(&W[r].q4_q, hq.size()), "q4_q");
            check(cudaMalloc(&W[r].q4_sc, hs.size() * sizeof(__nv_bfloat16)), "q4_sc");
            check(cudaMemcpy(W[r].q4_q, hq.data(), hq.size(), cudaMemcpyHostToDevice), "copy q");
            check(cudaMemcpy(W[r].q4_sc, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice), "copy sc");
            check(cudaMalloc(&A[r], ha.size() * 2), "A");
            check(cudaMemcpy(A[r], ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "copy A");
            check(cudaMalloc(&C[r], (size_t)N * 2), "C");
            const size_t sb = (size_t)K + (size_t)(K / 128) * 4u + 2048u;
            check(cudaMalloc(&scratch[r], sb), "scratch");
            check(cudaMemset(C[r], 0, (size_t)N * 2), "zero C");
        }
        for (int r = 0; r < 2; ++r) {
            check(cudaSetDevice(r), "set");
            par[r] = ar.producer_ar(r, nullptr, 0, C[r], N);
        }
        for (int mode = 0; mode < 2; ++mode) { // 0 compute only, 1 producer-fused AR
            for (int w = 0; w < 5000; ++w)
                for (int r = 0; r < 2; ++r) {
                    check(cudaSetDevice(r), "set");
                    nc_q4_linear(A[r], W[r], C[r], 1, scratch[r], s[r], mode ? &par[r] : nullptr, false);
                }
            for (int r = 0; r < 2; ++r) check(cudaStreamSynchronize(s[r]), "warm sync");
            for (int r = 0; r < 2; ++r) { check(cudaSetDevice(r), "set"); check(cudaEventRecord(e0[r], s[r]), "rec0"); }
            for (int i = 0; i < iters; ++i)
                for (int r = 0; r < 2; ++r) {
                    check(cudaSetDevice(r), "set");
                    nc_q4_linear(A[r], W[r], C[r], 1, scratch[r], s[r], mode ? &par[r] : nullptr, false);
                }
            for (int r = 0; r < 2; ++r) { check(cudaSetDevice(r), "set"); check(cudaEventRecord(e1[r], s[r]), "rec1"); }
            float ms[2] = {0, 0};
            for (int r = 0; r < 2; ++r) {
                check(cudaSetDevice(r), "set");
                check(cudaStreamSynchronize(s[r]), "sync");
                check(cudaEventElapsedTime(&ms[r], e0[r], e1[r]), "elapsed");
            }
            std::printf("shape N=%d K=%d mode=%s gpu0_us=%.2f gpu1_us=%.2f\n", N, K,
                        mode ? "fused_ar" : "compute_only", 1000.0 * ms[0] / iters, 1000.0 * ms[1] / iters);
        }
        for (int r = 0; r < 2; ++r) {
            check(cudaSetDevice(r), "set");
            cudaFree(W[r].q4_q); cudaFree(W[r].q4_sc); cudaFree(A[r]); cudaFree(C[r]); cudaFree(scratch[r]);
        }
    }
    for (int r = 0; r < 2; ++r) {
        check(cudaSetDevice(r), "set");
        cudaEventDestroy(e0[r]); cudaEventDestroy(e1[r]); cudaStreamDestroy(s[r]);
    }
    ar.destroy();
    return 0;
}
