CC      ?= gcc
CFLAGS  ?= -O3 -march=native -fopenmp -Wall -Wextra -std=c11
LDFLAGS ?= -fopenmp -lm

SRC := src/kernels.c src/main.c
BIN := build/bench

.PHONY: all build test bench clean gemm-checks cublas-test cublas-bench

all: build

build: $(BIN)

$(BIN): $(SRC) src/kernels.h
	@mkdir -p build
	$(CC) $(CFLAGS) $(SRC) -o $(BIN) $(LDFLAGS)

# correctness first: every optimized variant is diffed against the reference
test: build gemm-checks
	./$(BIN) --quick > build/quick.csv
	@echo "--- quick run ---"
	@cat build/quick.csv

bench: test
	@mkdir -p results
	./$(BIN) > results/bench.csv
	@echo "--- full run ---"
	@cat results/bench.csv

clean:
	rm -rf build results

NVCC ?= nvcc
CUDA_ARCH ?= sm_120
HOSTCXX ?= g++

cuda:
	@mkdir -p build
	$(NVCC) -O3 -Xcompiler -O3 -arch=$(CUDA_ARCH) -ccbin $(HOSTCXX) src/kernels_cuda.cu -o build/kernels_cuda

gpu-bench: cuda
	./build/kernels_cuda 16777216 1048576 512

gemm-checks:
	@mkdir -p build
	$(CXX) -std=c++17 -Wall -Wextra tests/gemm_checks.cpp -o build/gemm_checks
	./build/gemm_checks

build/cublas_tensor_bench: src/cublas_tensor_bench.cu src/gemm_checks.h
	@mkdir -p build
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) $< -lcublas -o $@

cublas-test: gemm-checks build/cublas_tensor_bench
	python3 tests/gemm_gpu.py ./build/cublas_tensor_bench

cublas-bench: build/cublas_tensor_bench
	./build/cublas_tensor_bench 2048 20
