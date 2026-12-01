// 02_matmul_tiled.cu
// Shared-memory tiled matrix multiplication: C[M, N] = A[M, K] @ B[K, N]
//
// Why tiling matters:
//  - Naive GEMM reads A and B from HBM for every multiply-accumulate (2 reads / 2 FLOPs).
//  - Loading TILE x TILE blocks into __shared__ memory reuses each element TILE times,
//    increasing arithmetic intensity by ~TILEx.
//
// Things to explore next:
//  - 1D/2D register tiling (each thread computes a TM x TN micro-tile of C)
//  - Vectorized float4 global loads & shared memory padding to avoid bank conflicts
//  - Double buffering (cp.async) and Tensor Cores (wmma / mma.sync)

#include "cuda_utils.cuh"

#include <cstdio>
#include <vector>

constexpr int TILE = 16;

__global__ void matmul_tiled_kernel(const float* __restrict__ A,
                                    const float* __restrict__ B,
                                    float* __restrict__ C, int M, int N,
                                    int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    const int row = blockIdx.y * TILE + threadIdx.y;
    const int col = blockIdx.x * TILE + threadIdx.x;

    float acc = 0.0f;
    const int num_tiles = cdiv(K, TILE);

    for (int t = 0; t < num_tiles; ++t) {
        const int a_col = t * TILE + threadIdx.x;
        const int b_row = t * TILE + threadIdx.y;

        As[threadIdx.y][threadIdx.x] =
            (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] =
            (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

static void matmul_cpu_ref(const std::vector<float>& A,
                           const std::vector<float>& B,
                           std::vector<float>& C, int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

int main() {
    print_device_info();

    // Keep default sizes modest so CPU reference verification finishes quickly.
    // Increase M, N, K (e.g., 2048) and skip CPU ref when benchmarking peak throughput.
    constexpr int M = 256;
    constexpr int N = 256;
    constexpr int K = 256;

    std::vector<float> h_A(M * K), h_B(K * N), h_C(M * N), h_ref(M * N);
    for (int i = 0; i < M * K; ++i) h_A[i] = static_cast<float>((i % 13) - 6) * 0.1f;
    for (int i = 0; i < K * N; ++i) h_B[i] = static_cast<float>((i % 17) - 8) * 0.1f;

    matmul_cpu_ref(h_A, h_B, h_ref, M, N, K);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, h_A.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, h_B.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, h_C.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), h_B.size() * sizeof(float), cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE);
    dim3 grid(cdiv(N, TILE), cdiv(M, TILE));

    auto launch = [&]() {
        matmul_tiled_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    };

    launch();
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, h_C.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (!verify_close(h_C.data(), h_ref.data(), M * N, 1e-3f, 1e-3f)) {
        return EXIT_FAILURE;
    }

    const float avg_ms = benchmark_ms(launch);
    const double flops = 2.0 * M * N * K;
    const double gflops = flops / (avg_ms * 1e6);
    std::printf("matmul_tiled (%dx%dx%d, TILE=%d): %.4f ms | %.2f GFLOP/s\n",
                M, N, K, TILE, avg_ms, gflops);

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    return EXIT_SUCCESS;
}
