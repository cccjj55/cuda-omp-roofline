/* Compare custom CUDA GEMM kernels (shared-mem 32x32 vs 4x4 register-tiled)
 * against NVIDIA cuBLAS FP32 SIMT, TF32, and FP16 Tensor Core (cublasGemmEx),
 * checking numerical error before timing.
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#include "gemm_checks.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define CHECK_CUDA(call)                                                                          \
    do {                                                                                          \
        cudaError_t e = (call);                                                                   \
        if (e != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e));  \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

#define CHECK_CUBLAS(call)                                                                        \
    do {                                                                                          \
        cublasStatus_t s = (call);                                                                \
        if (s != CUBLAS_STATUS_SUCCESS) {                                                         \
            std::fprintf(stderr, "cuBLAS %s:%d: code=%d\n", __FILE__, __LINE__, (int)s);          \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

// Baseline: simple 32x32 shared-memory tiled SGEMM (1 output element per thread)
__global__ void gemm_smem_32x32(const float* __restrict__ A, const float* __restrict__ B,
                                float* __restrict__ C, int n) {
    __shared__ float ta[32][33];
    __shared__ float tb[32][33];
    const int row = blockIdx.y * 32 + threadIdx.y;
    const int col = blockIdx.x * 32 + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < n; t += 32) {
        ta[threadIdx.y][threadIdx.x] = A[row * n + (t + threadIdx.x)];
        tb[threadIdx.y][threadIdx.x] = B[(t + threadIdx.y) * n + col];
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; ++k) acc += ta[threadIdx.y][k] * tb[k][threadIdx.x];
        __syncthreads();
    }
    C[row * n + col] = acc;
}

// Optimized: 64x64 block tile, BK=16, 16x16 threads computing 4x4 register tiles
// Bank-conflict-free B layout (tx + c*16 stride = 1 bank across half-warp)
template<bool Tail>
__global__ void gemm_reg_4x4(const float* __restrict__ A, const float* __restrict__ B,
                             float* __restrict__ C, int n) {
    __shared__ float As[16][65];
    __shared__ float Bs[16][65];
    const int tx = threadIdx.x;  // 0..15
    const int ty = threadIdx.y;  // 0..15
    const int tid = ty * 16 + tx;
    const int row0 = blockIdx.y * 64;
    const int col0 = blockIdx.x * 64;

    float acc[4][4] = {{0}};
    const int a_row = tid >> 2;          // 0..63
    const int a_col = (tid & 3) << 2;    // 0, 4, 8, 12
    const int b_row = tid >> 4;          // 0..15
    const int b_col = (tid & 15) << 2;   // 0, 4..60

    for (int t = 0; t < n; t += 16) {
        // n is a multiple of 32. A partial 64x64 tile can split rows/columns,
        // but never a float4 load or the K loop. All threads reach both barriers.
        const float4 va = Tail && row0 + a_row >= n ? make_float4(0, 0, 0, 0)
            : *reinterpret_cast<const float4*>(&A[(row0 + a_row) * n + (t + a_col)]);
        As[a_col + 0][a_row] = va.x;
        As[a_col + 1][a_row] = va.y;
        As[a_col + 2][a_row] = va.z;
        As[a_col + 3][a_row] = va.w;

        const float4 vb = Tail && col0 + b_col >= n ? make_float4(0, 0, 0, 0)
            : *reinterpret_cast<const float4*>(&B[(t + b_row) * n + (col0 + b_col)]);
        Bs[b_row][b_col + 0] = vb.x;
        Bs[b_row][b_col + 1] = vb.y;
        Bs[b_row][b_col + 2] = vb.z;
        Bs[b_row][b_col + 3] = vb.w;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float af[4];
            float bf[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) af[r] = As[k][ty * 4 + r];
            #pragma unroll
            for (int c = 0; c < 4; ++c) bf[c] = Bs[k][tx + c * 16];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) acc[r][c] += af[r] * bf[c];
            }
        }
        __syncthreads();
    }

    for (int r = 0; r < 4; ++r) {
        const int gr = row0 + ty * 4 + r;
        for (int c = 0; c < 4; ++c) {
            const int gc = col0 + tx + c * 16;
            if (!Tail || (gr < n && gc < n)) C[gr * n + gc] = acc[r][c];
        }
    }
}

__global__ void fp32_to_fp16(size_t total, const float* __restrict__ in, __half* __restrict__ out) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)blockDim.x * gridDim.x) {
        out[i] = __float2half(in[i]);
    }
}

static float time_ms(cudaEvent_t t0, cudaEvent_t t1) {
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
    return ms;
}

int main(int argc, char** argv) {
    const bool probe = argc == 2 && std::strcmp(argv[1], "--probe96") == 0;
    int n = probe ? 96 : 2048;
    int reps = 20;
    if (argc > 3 || (!probe && argc > 1 && !gemm::parse_positive(argv[1], n)) ||
        (argc > 2 && !gemm::parse_positive(argv[2], reps)) || !gemm::supported(n)) {
        std::fprintf(stderr, "usage: %s [n [reps]] | --probe96\n"
                     "n must be a positive multiple of 32 with n*n <= INT_MAX; reps must be positive\n", argv[0]);
        return 2;
    }

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("# GPU: %s (CC %d.%d, SMs=%d) | n=%d | ",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, n);
    if (probe) std::puts("coverage probe");
    else std::printf("reps=%d\n", reps);


    const size_t elems = (size_t)n * n;
    const double flops = 2.0 * (double)n * (double)n * (double)n;
    std::vector<float> hA(elems), hB(elems), hRef(elems), hOut(elems);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            hA[(size_t)i * n + j] = 0.25f * sinf(0.01f * (i + 1)) * cosf(0.02f * (j + 1));
            hB[(size_t)i * n + j] = 0.25f * (cosf(0.015f * (i + 1)) + 0.5f * sinf(0.01f * (j + 1)));
        }
    }

    float *dA, *dB, *dC;
    __half *dAh, *dBh;
    CHECK_CUDA(cudaMalloc(&dA, elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dB, elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dC, elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dAh, elems * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&dBh, elems * sizeof(__half)));
    CHECK_CUDA(cudaMemcpy(dA, hA.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
    fp32_to_fp16<<<(int)std::min<size_t>(4096, (elems + 255) / 256), 256>>>(elems, dA, dAh);
    fp32_to_fp16<<<(int)std::min<size_t>(4096, (elems + 255) / 256), 256>>>(elems, dB, dBh);

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));
    const float alpha = 1.0f, beta = 0.0f;

    cudaEvent_t t0, t1;
    CHECK_CUDA(cudaEventCreate(&t0));
    CHECK_CUDA(cudaEventCreate(&t1));

    // Row-major C=A*B is column-major C^T=B^T*A^T.
    auto fp32 = [&] {
        CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                                 &alpha, dB, n, dA, n, &beta, dC, n));
    };
    auto shared = [&] {
        gemm_smem_32x32<<<dim3(n / 32, n / 32), dim3(32, 32)>>>(dA, dB, dC, n);
    };
    auto reg = [&] {
        dim3 grid((n + 63) / 64, (n + 63) / 64);
        if (n % 64) gemm_reg_4x4<true><<<grid, dim3(16, 16)>>>(dA, dB, dC, n);
        else gemm_reg_4x4<false><<<grid, dim3(16, 16)>>>(dA, dB, dC, n);
    };
    auto tf32 = [&] {
        CHECK_CUBLAS(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha,
            dB, CUDA_R_32F, n, dA, CUDA_R_32F, n, &beta, dC, CUDA_R_32F, n,
            CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };
    auto fp16 = [&] {
        CHECK_CUBLAS(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha,
            dBh, CUDA_R_16F, n, dAh, CUDA_R_16F, n, &beta, dC, CUDA_R_32F, n,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };
    auto poison = [&] { CHECK_CUDA(cudaMemset(dC, 0xff, elems * sizeof(float))); };
    auto read_back = [&] {
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(hOut.data(), dC, elems * sizeof(float), cudaMemcpyDeviceToHost));
        return gemm::compare(hRef, hOut);
    };

    CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
    poison();
    fp32();
    CHECK_CUDA(cudaMemcpy(hRef.data(), dC, elems * sizeof(float), cudaMemcpyDeviceToHost));
    if (gemm::compare(hRef, hRef).nonfinite) {
        std::fprintf(stderr, "Non-finite cuBLAS FP32 reference\n");
        return 1;
    }
    constexpr double fp32_tol = 1e-4, mixed_tol = 5e-3;
    if (probe) {
        // Check row-major layout independently before using cuBLAS as the oracle.
        std::vector<float> cpu(elems);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                double acc = 0.0;
                for (int k = 0; k < n; ++k)
                    acc += double(hA[i*n+k]) * hB[k*n+j];
                cpu[i*n+j] = float(acc);
            }
        auto reference = gemm::compare(cpu, hRef);
        std::printf("# cuBLAS vs CPU (FP64 accumulation): %.6e\n", reference.error);
        if (!reference.passes(fp32_tol)) return 1;

        // Negative control. Replay the old floor grid only on the safe 96 x 96
        // case. The 32x32 kernel writes a complete answer before the first run.
        auto floor_grid = [&] {
            gemm_reg_4x4<false><<<dim3(1, 1), dim3(16, 16)>>>(dA, dB, dC, n);
        };
        std::printf("case,n,nonfinite,total,finite_error,verdict\n");
        auto observe = [&](const char* label) {
            auto c = read_back();
            std::printf("%s,%d,%zu,%zu,%.6e,%s\n", label, n, c.nonfinite, elems,
                        c.error, c.passes(fp32_tol) ? "pass" : "fail");
            return c;
        };
        poison();
        shared();
        floor_grid();
        auto stale = observe("legacy_reused");
        poison();
        floor_grid();
        auto missing = observe("legacy_isolated");
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                if (std::isfinite(hOut[i*n+j]) != (i < 64 && j < 64)) return 1;
        poison();
        reg();
        auto fixed = observe("tail_isolated");
        if (!stale.passes(fp32_tol) || missing.nonfinite != elems - 64*64 ||
            !fixed.passes(fp32_tol)) return 1;
    } else {
        // Poison before each independent correctness launch, outside timing.
        // Never publish a partial CSV if a later variant fails validation.
        struct Row { const char* name; float ms; double error; };
        std::vector<Row> rows;
        auto measure = [&](const char* name, auto launch, double tolerance) {
            poison();
            launch();
            auto c = read_back();
            if (!c.passes(tolerance)) {
                std::fprintf(stderr, "%s failed: nonfinite=%zu, finite error=%.6e, limit=%.6e\n",
                             name, c.nonfinite, c.error, tolerance);
                std::exit(1);
            }
            for (int w = 0; w < 3; ++w) launch();
            CHECK_CUDA(cudaEventRecord(t0));
            for (int r = 0; r < reps; ++r) launch();
            CHECK_CUDA(cudaEventRecord(t1));
            CHECK_CUDA(cudaEventSynchronize(t1));
            const float ms = time_ms(t0, t1) / reps;
            if (!(ms > 0)) std::exit(1);
            rows.push_back({name, ms, c.error});
        };
        measure("cublas_fp32_simt", fp32, fp32_tol);
        measure("custom_smem_32x32", shared, fp32_tol);
        measure("custom_reg_4x4", reg, fp32_tol);
        CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
        measure("cublas_tf32_tc", tf32, mixed_tol);
        CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
        measure("cublas_fp16_tc", fp16, mixed_tol);
        std::printf("variant,n,ms,tflops,rel_err_vs_cublas\n");
        for (const auto& row : rows)
            std::printf("%s,%d,%.6f,%.3f,%.6e\n", row.name, n, row.ms,
                        flops / (row.ms * 1e9), row.error);
    }

    CHECK_CUDA(cudaEventDestroy(t0));
    CHECK_CUDA(cudaEventDestroy(t1));
    CHECK_CUBLAS(cublasDestroy(handle));
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    cudaFree(dAh); cudaFree(dBh);
    return 0;
}
