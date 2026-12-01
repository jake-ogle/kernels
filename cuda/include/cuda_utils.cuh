#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err__ = (expr);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n", __FILE__,   \
                         __LINE__, #expr, cudaGetErrorString(err__));          \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

#define CUDA_CHECK_LAST()                                                      \
    do {                                                                       \
        CUDA_CHECK(cudaGetLastError());                                        \
        CUDA_CHECK(cudaDeviceSynchronize());                                   \
    } while (0)

constexpr int cdiv(int a, int b) { return (a + b - 1) / b; }

inline void print_device_info() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Device %d: %s (SM %d.%d, %d SMs, %.1f GB global mem)\n", dev,
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
}

// Measures average GPU execution time in milliseconds using CUDA events.
inline float benchmark_ms(const std::function<void()>& launch_fn,
                          int warmup = 10, int iters = 50) {
    for (int i = 0; i < warmup; ++i) {
        launch_fn();
    }
    CUDA_CHECK_LAST();

    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        launch_fn();
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return total_ms / static_cast<float>(iters);
}

inline bool verify_close(const float* actual, const float* expected, int n,
                         float atol = 1e-4f, float rtol = 1e-4f) {
    float max_abs_err = 0.0f;
    int worst_idx = -1;
    int mismatches = 0;

    for (int i = 0; i < n; ++i) {
        float diff = std::fabs(actual[i] - expected[i]);
        float tol = atol + rtol * std::fabs(expected[i]);
        if (diff > max_abs_err) {
            max_abs_err = diff;
            worst_idx = i;
        }
        if (diff > tol) {
            ++mismatches;
        }
    }

    if (mismatches > 0) {
        std::fprintf(stderr,
                     "FAIL: %d/%d mismatches (max abs err = %.6g at idx %d: "
                     "got %.6g, expected %.6g)\n",
                     mismatches, n, max_abs_err, worst_idx, actual[worst_idx],
                     expected[worst_idx]);
        return false;
    }

    std::printf("PASS (max abs err = %.6g)\n", max_abs_err);
    return true;
}
