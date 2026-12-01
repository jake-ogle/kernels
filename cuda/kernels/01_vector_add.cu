// 01_vector_add.cu
// Bandwidth-bound starter kernel: c[i] = a[i] + b[i]
//
// Things to explore next:
//  - Try vectorized float4 loads/stores (4 floats per thread)
//  - Compare grid-stride loops vs. one-element-per-thread launches
//  - Measure effective GB/s against your GPU's theoretical HBM bandwidth

#include "cuda_utils.cuh"

#include <cstdio>
#include <vector>

__global__ void vector_add_kernel(const float* __restrict__ a,
                                  const float* __restrict__ b,
                                  float* __restrict__ c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

int main() {
    print_device_info();

    constexpr int N = 1 << 22;  // 4,194,304 floats (~16 MB per array)
    constexpr size_t bytes = static_cast<size_t>(N) * sizeof(float);

    std::vector<float> h_a(N), h_b(N), h_c(N), h_ref(N);
    for (int i = 0; i < N; ++i) {
        h_a[i] = static_cast<float>(i % 100) * 0.01f;
        h_b[i] = static_cast<float>((i * 7) % 100) * 0.02f;
        h_ref[i] = h_a[i] + h_b[i];
    }

    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

    constexpr int block_size = 256;
    const int grid_size = cdiv(N, block_size);

    auto launch = [&]() {
        vector_add_kernel<<<grid_size, block_size>>>(d_a, d_b, d_c, N);
    };

    // Correctness check
    launch();
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
    if (!verify_close(h_c.data(), h_ref.data(), N)) {
        return EXIT_FAILURE;
    }

    // Performance benchmark: 2 reads (a, b) + 1 write (c) = 3 * bytes
    const float avg_ms = benchmark_ms(launch);
    const double gb_per_s = (3.0 * static_cast<double>(bytes)) / (avg_ms * 1e6);
    std::printf("vector_add (N=%d): %.4f ms | %.2f GB/s\n", N, avg_ms, gb_per_s);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    return EXIT_SUCCESS;
}
