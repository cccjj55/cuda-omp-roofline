# CUDA / OpenMP · 一个漏算 5,120 个元素却通过校验的 GEMM

给推理服务的线性层选算子时，先用一个小矩阵复现形状切换。假设有 96 个 token，每个 token 含 96 个特征，乘上 96 × 96 的投影矩阵。旧版寄存器分块只算了左上角 64 × 64，缓冲区里上个核留下的答案让误差检查照样通过。

[看 GPU 原始输出](docs/probe96.csv) · [定位 CUDA 实现](src/cublas_tensor_bench.cu) · [查看自动回归](tests/gemm_gpu.py) · [查看吞吐量](docs/gemm2048.csv)

**想看整模型推理？** [仓储事件续写实验](inference/README.md)单独测了一个小型因果 Transformer。固定 8 个输入和 8 个输出 token，离线 batch 从 1 增至 4 时，总吞吐从 1,304 提高到 4,236 token/s，首 token 延迟从 0.795 升至 0.955 ms。模型使用 PyTorch 算子和合成序列，下面的手写 GEMM 单独测试。

![96×96 GPU 对照。复用缓冲区时残留 5120 个值，预填 NaN 后暴露漏写，修复后全部 9216 个位置都有新结果。](docs/gemm_coverage.png)

**我做的改动**　把 64 × 64 网格向上取整，越界加载补零，写回时屏蔽越界位置。对齐尺寸保留原有快路径。每个变体先在预填 NaN 的独立校验轮上运行，非有限数或误差超限时整组停止输出计时。

- **正确性**　RTX 5070 Ti Laptop 上，漏写从 5,120 降到 0，修复后的归一化误差为 `6.05e-7`。探针同时用 CPU 双精度累加核对 cuBLAS FP32 参考，误差为 `2.27e-7`。
- **性能**　另一组 2,048 阶方阵上，同为 FP32，32 × 32 共享内存核与 4 × 4 寄存器核分别为 **1.388、6.639 TFLOP/s**，cuBLAS 为 **19.529 TFLOP/s**。这是一次 CUDA 12.8 的算子测试，采用合成输入、3 次预热和 20 次设备执行取均值，未计入传输、校验或模型推理。

```bash
make gemm-checks                             # 仅需 C++17，检查参数、NaN、Inf 和阈值
make cublas-test CUDA_ARCH=sm_120            # CUDA + cuBLAS，7 种尺寸 × 5 个变体
./build/cublas_tensor_bench --probe96        # 重放假通过、漏写与修复
./build/cublas_tensor_bench 2048 20          # 输出计时 CSV
```

只支持边长为 32 的正整数倍且索引能放进 32 位有符号整数的方阵。误差为 `max|out-ref| / max(1, max|ref|)`，FP32 限值 `1e-4`，TF32/FP16 限值 `5e-3`。探针里 `finite_error` 只统计有限元素，判定还要求 `nonfinite=0`。用 [绘图脚本](scripts/plot_coverage.py) 从探针输出重建上图。

## OpenMP and CUDA roofline benchmarks

![Measured Arithmetic Intensity vs Performance](docs/roofline.svg)

## What is inside

| kernel | CPU variants | GPU variants (`sm_120`) | what it exposes |
| --- | --- | --- | --- |
| `axpy` (`y += a*x`) | `ref`, `omp` | `k_axpy` | memory-bus wall: 58.35 GB/s CPU vs 402.40 GB/s GPU (6.9×) |
| `reduce` (sum) | — | warp-shuffle (`__shfl_down_sync`) two-stage | reduction throughput near device DRAM limit (417.9 GB/s) |
| `softmax` | `ref`, `omp` | 1-block naive vs grid-stride + device scalars | why a naive GPU port loses 4.5× to CPU, and gains **32.3×** on rewrite |
| `matmul` (`C=A*B`) | `naive`, `tiled 64`, `tiled+omp` | 32×32 shared-memory tiled (`fp32` & `fp64`) | cache blocking (~7×) + OpenMP (4.4×) + consumer FP64 cut (5.1×) |

## CPU Results: CI (`4 vCPU`) vs Laptop (`i7-14650HX`, 12 threads)

![cuda-omp-roofline Cache Blocking & OpenMP Scaling](docs/kernels.svg)

Best and median of 5 timed runs after one untimed warmup. Two separate GitHub Actions `ubuntu-latest`
runs (`Intel Xeon Platinum 8573C, 4 vCPU, gcc 15.2.0`) are shown alongside my laptop (`gcc 16.2.0`)
because the variance between shared CI runners is part of the lesson:

| kernel | variant | CI Run A (4 vCPU) | CI Run B (4 vCPU) | CI spread A / B | Laptop 12t | Laptop spread |
| --- | --- | --- | --- | --- | --- | --- |
| `axpy` | `ref` | 21.45 GB/s | 62.77 GB/s | 0.30% / 0.98% | 31.94 GB/s | 9.82% |
| `axpy` | `omp` | 40.22 GB/s | 72.96 GB/s | 0.09% / **47.17%** | **58.35 GB/s** | 5.77% |
| `softmax` | `ref` | 0.19 Gelem/s | 0.28 Gelem/s | 0.57% / 0.50% | 0.26 Gelem/s | 1.33% |
| `softmax` | `omp` | 0.47 Gelem/s | 0.88 Gelem/s | 4.13% / 0.88% | **1.20 Gelem/s** | 12.37% |
| `matmul` | `naive` | 1.15 GFLOP/s | 0.36 GFLOP/s | 0.58% / 0.48% | 2.28 GFLOP/s | 0.51% |
| `matmul` | `tiled 64` | 8.23 GFLOP/s | 12.35 GFLOP/s | 0.29% / 0.16% | 16.05 GFLOP/s | 0.93% |
| `matmul` | `tiled 64 + omp` | 18.41 GFLOP/s | 30.08 GFLOP/s | 0.48% / 0.12% | **70.62 GFLOP/s** | 3.81% |

- **Never quote a speedup whose denominator jitters:** `naive` matmul swung 3× across CI runs (`1.15 → 0.36 GFLOP/s`), turning `tiled` into "7×" or "34×" without changing a line of code.
- **Reject noisy rows (`spread > 20%`):** `axpy omp` in CI Run B had a 47% spread (`5.52 ms` best vs `8.12 ms` median)—shared-runner noise, not kernel behavior.

## GPU Results (`RTX 5070 Ti Laptop, sm_120, CUDA 13.5`)

The kernels in `src/kernels_cuda.cu` use deterministic non-zero inputs and compare against a CPU
reference before reporting milliseconds:

| kernel | CPU 12 threads | GPU | GPU / CPU | max\|diff\| vs CPU |
| --- | --- | --- | --- | --- |
| `axpy` (double, 16.7 M) | 58.35 GB/s | **402.40 GB/s** | 6.9× | `2.22e-16` |
| `reduce` (double, warp shuffle) | — | **417.9 GB/s** | — | `7.45e-16` |
| `matmul` (double, n=512 tiled) | 70.62 GFLOP/s | **444.42 GFLOP/s** | 6.3× | `7.82e-14` |
| `matmul` (float, n=512 tiled) | — | **2,285.91 GFLOP/s** | — | `2.08e-04` |
| `softmax` (double, 1-block naive) | 1.20 Gelem/s | 0.2679 Gelem/s | **0.22×** | `1.19e-18` |
| `softmax` (double, grid-stride + device scalars) | 1.20 Gelem/s | **8.6532 Gelem/s** | **7.2×** | `1.19e-18` |

![GPU vs CPU per kernel](docs/kernels_gpu.svg)

1. **A naive GPU port can lose 4.5× to 12 CPU threads—and then gain 32.3×.** One block of 1024 threads
   walked 1 M elements serially (`0.2679 Gelem/s`). Rewriting as grid-stride with `__shfl_down_sync`
   and device-resident scalars hit `8.6532 Gelem/s` (`7.2×` CPU).
2. **Consumer FP64 is cut:** `matmul` drops `5.1×` from float (`2,286 GFLOP/s`) to double (`444 GFLOP/s`).
3. **Bandwidth ceilings align across projects:** `axpy` hits `58.35 GB/s` (CPU) and `402.4 GB/s` (GPU)—the
   same memory walls hit by CSR SpMV in [fem-diffusion-cuda](https://github.com/cccjj55/fem-diffusion-cuda),
   [chiplet-signoff-cuda](https://github.com/cccjj55/chiplet-signoff-cuda), and 2D Jacobi in [jacobi-halo-mpi](https://github.com/cccjj55/jacobi-halo-mpi).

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
