# CUDA and OpenMP roofline benchmarks

This suite measures AXPY, sum reduction, softmax and matrix multiplication against CPU references. On an RTX 5070 Ti Laptop GPU, a grid-stride softmax kernel with device-resident scalars increased throughput from **0.268 to 8.65 billion elements/s** at the same measured error.

![Measured arithmetic intensity and throughput for CPU and GPU kernels](docs/roofline.svg)

[Build and run](#build-and-run) · [Kernel results](#gpu-results) · [GEMM tests](tests/gemm_gpu.py) · [Transformer inference](inference/README.md)

## GEMM edge tiles

A 96 × 96 matrix product models a projection of 96 tokens with 96 features. The old register-tiled kernel wrote only the top-left 64 × 64 tile. A reused output buffer still held **5,120 values from the previous kernel**, so the numerical check passed. Prefilling the buffer with NaN exposed every missing write.

![A NaN-prefilled output buffer exposes 5,120 missing values. The corrected kernel writes all 9,216 elements.](docs/gemm_coverage.png)

[GPU probe](docs/probe96.csv) · [CUDA implementation](src/cublas_tensor_bench.cu) · [GPU tests](tests/gemm_gpu.py) · [Throughput measurements](docs/gemm2048.csv) · [Plot script](scripts/plot_coverage.py)

The launch rounds up the number of 64 × 64 tiles. Partial tiles zero-fill out-of-bounds loads and mask stores. Aligned shapes retain their original fast path. Each variant runs a separate validation pass before timing. Nonfinite values or excessive error suppress timing for the group.

| Check | Result on RTX 5070 Ti Laptop |
| --- | ---: |
| Missing writes after the fix | 0 of 9,216 |
| Normalized error against cuBLAS FP32 | `6.05e-7` |
| cuBLAS FP32 error against CPU FP64 accumulation | `2.27e-7` |

For a separate 2,048² FP32 product, the 32 × 32 shared-memory kernel reached **1.388 TFLOP/s**, the 4 × 4 register tile reached **6.639 TFLOP/s** and cuBLAS reached **19.529 TFLOP/s**. This CUDA 12.8 run used synthetic inputs, three warmups and the mean of 20 device executions. Timing excluded transfers, verification and model inference.

```bash
make gemm-checks                             # C++17 only, tests arguments, NaN, Inf and error limits
make cublas-test CUDA_ARCH=sm_120            # CUDA and cuBLAS, seven sizes and five variants
./build/cublas_tensor_bench --probe96        # Replay the reused buffer, missing writes and fix
./build/cublas_tensor_bench 2048 20          # Print timing CSV
```

The GEMM benchmark accepts square matrices with sides divisible by 32 and indices that fit in a signed 32-bit integer. The error metric is `max|out-ref| / max(1, max|ref|)`. Limits are `1e-4` for FP32 and `5e-3` for TF32 or FP16. The probe computes `finite_error` over finite entries only and also requires `nonfinite=0`.

## Model inference

A [separate PyTorch experiment](inference/README.md) decodes synthetic warehouse events with eight input and eight output tokens per sequence. Increasing the offline batch from one to four raised aggregate throughput from 1,304 to 4,236 output tokens/s and median time to first token from 0.795 to 0.955 ms. This model uses PyTorch operators. The custom CUDA kernels above run independently.

## Kernel coverage

| kernel | CPU variants | GPU variants (`sm_120`) | Observed behavior |
| --- | --- | --- | --- |
| `axpy` (`y += a*x`) | `ref`, `omp` | `k_axpy` | 58.35 GB/s CPU and 402.40 GB/s GPU (6.9×) |
| `reduce` (sum) | N/A | warp-shuffle (`__shfl_down_sync`) two-stage | reduction throughput near device DRAM limit (417.9 GB/s) |
| `softmax` | `ref`, `omp` | 1-block naive vs grid-stride + device scalars | 0.22× CPU throughput with one block, **32.3×** improvement with grid-stride loops |
| `matmul` (`C=A*B`) | `naive`, `tiled 64`, `tiled+omp` | 32×32 shared-memory tiled (`fp32` & `fp64`) | cache blocking (~7×) + OpenMP (4.4×) + consumer FP64 cut (5.1×) |

## CPU results

![cuda-omp-roofline Cache Blocking & OpenMP Scaling](docs/kernels.svg)

Each run records the best and median of five measurements after one warmup. The two GitHub Actions runs used shared `ubuntu-latest` runners (Intel Xeon Platinum 8573C, 4 vCPU, GCC 15.2.0). The laptop used an i7-14650HX with 12 threads and GCC 16.2.0.

| kernel | variant | CI Run A (4 vCPU) | CI Run B (4 vCPU) | CI spread A / B | Laptop 12t | Laptop spread |
| --- | --- | --- | --- | --- | --- | --- |
| `axpy` | `ref` | 21.45 GB/s | 62.77 GB/s | 0.30% / 0.98% | 31.94 GB/s | 9.82% |
| `axpy` | `omp` | 40.22 GB/s | 72.96 GB/s | 0.09% / **47.17%** | **58.35 GB/s** | 5.77% |
| `softmax` | `ref` | 0.19 Gelem/s | 0.28 Gelem/s | 0.57% / 0.50% | 0.26 Gelem/s | 1.33% |
| `softmax` | `omp` | 0.47 Gelem/s | 0.88 Gelem/s | 4.13% / 0.88% | **1.20 Gelem/s** | 12.37% |
| `matmul` | `naive` | 1.15 GFLOP/s | 0.36 GFLOP/s | 0.58% / 0.48% | 2.28 GFLOP/s | 0.51% |
| `matmul` | `tiled 64` | 8.23 GFLOP/s | 12.35 GFLOP/s | 0.29% / 0.16% | 16.05 GFLOP/s | 0.93% |
| `matmul` | `tiled 64 + omp` | 18.41 GFLOP/s | 30.08 GFLOP/s | 0.48% / 0.12% | **70.62 GFLOP/s** | 3.81% |

The naive matrix product dropped from 1.15 to 0.36 GFLOP/s across CI runs. That changed the apparent gain from tiling from 7× to 34× with identical code. The OpenMP AXPY run on CI B exceeded the 20% spread limit (5.52 ms best, 8.12 ms median) and is excluded from speed comparisons.

## GPU results

These measurements used an RTX 5070 Ti Laptop GPU with CUDA 13.5 and `sm_120`.

The kernels in `src/kernels_cuda.cu` use deterministic non-zero inputs and compare against a CPU
reference before reporting milliseconds.

| kernel | CPU 12 threads | GPU | GPU / CPU | max\|diff\| vs CPU |
| --- | --- | --- | --- | --- |
| `axpy` (double, 16.7 M) | 58.35 GB/s | **402.40 GB/s** | 6.9× | `2.22e-16` |
| `reduce` (double, warp shuffle) | N/A | **417.9 GB/s** | N/A | `7.45e-16` |
| `matmul` (double, n=512 tiled) | 70.62 GFLOP/s | **444.42 GFLOP/s** | 6.3× | `7.82e-14` |
| `matmul` (float, n=512 tiled) | N/A | **2,285.91 GFLOP/s** | N/A | `2.08e-04` |
| `softmax` (double, 1-block naive) | 1.20 Gelem/s | 0.2679 Gelem/s | **0.22×** | `1.19e-18` |
| `softmax` (double, grid-stride + device scalars) | 1.20 Gelem/s | **8.6532 Gelem/s** | **7.2×** | `1.19e-18` |

![GPU vs CPU per kernel](docs/kernels_gpu.svg)

The original softmax used one block of 1,024 threads for one million elements, reaching 0.22× the throughput of 12 CPU threads. Grid-stride loops, `__shfl_down_sync` and device scalars raised this to 7.2× CPU throughput. Tiled matrix multiplication reached 5.1× more throughput in FP32 than in FP64.

The AXPY bandwidth measurements provide reference points for CSR SpMV in [fem-diffusion-cuda](https://github.com/cccjj55/fem-diffusion-cuda) and [chiplet-signoff-cuda](https://github.com/cccjj55/chiplet-signoff-cuda), and for the 2D stencil in [jacobi-halo-mpi](https://github.com/cccjj55/jacobi-halo-mpi).

## Historical GEMM measurements and profiling

Earlier measurements on the RTX 5070 Ti Laptop at two aligned sizes are retained for context. The fresh [2,048 run](docs/gemm2048.csv) above includes the new validation pass. Throughput varies by run. The custom FP32 kernels and reduced-precision cuBLAS modes use different arithmetic.

| Variant | 1,024 TFLOP/s | 2,048 TFLOP/s | Error vs FP32 at 2,048 | Nsight Compute occupancy |
| --- | ---: | ---: | ---: | ---: |
| Shared memory 32×32 | 1.42 | 1.33 | 8.14e-06 | 66.7% |
| Register tile 4×4 | 7.14 | 5.90 | 8.14e-06 | 89.7% |
| cuBLAS FP32 | 16.83 | 18.64 | 0 | 16.6% |
| cuBLAS TF32 | 20.87 | 24.69 | 4.23e-04 | 8.3% |
| cuBLAS FP16, FP32 accumulation | 38.46 | 55.33 | 4.23e-04 | 8.3% |

In this capture, ranking by occupancy alone would have selected the register-tiled kernel over faster cuBLAS variants. The original stall chart lacks raw counter definitions, so its percentages are excluded here.

## Build and run

```bash
make build      # gcc -O3 -march=native -fopenmp
make test       # CPU correctness check (aborts on mismatch)
make bench      # CPU sweep -> results/bench.csv
make gpu-bench  # nvcc -O3 -arch=sm_120 + CPU verification
```

## License

MIT
