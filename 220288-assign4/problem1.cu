#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cuda.h>
#include <iostream>
#include <numeric>

#define THRESHOLD (std::numeric_limits<double>::epsilon())
#define TILE 3
#define BLOCK 1

using std::cerr;
using std::cout;
using std::endl;

using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::microseconds;
using std::chrono::milliseconds;

#define cudaCheckError(ans)                                                                        \
    {                                                                                              \
        gpuAssert((ans), __FILE__, __LINE__);                                                      \
    }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort = true) {
    if (code != cudaSuccess) {
        fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort)
            exit(code);
    }
}

const int N = (512);

__global__ void naive_kernel(const double *in, double *out) {
    uint64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t j = blockIdx.y * blockDim.y + threadIdx.y;
    uint64_t k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= 1 && i < (N - 1) && j >= 1 && j < (N - 1) && k >= 1 && k < (N - 1)) {
        out[i * N * N + j * N + k] =
            0.8 * (in[(i - 1) * N * N + j * N + k] + in[(i + 1) * N * N + j * N + k] +
                   in[i * N * N + (j - 1) * N + k] + in[i * N * N + (j + 1) * N + k] +
                   in[i * N * N + j * N + (k - 1)] + in[i * N * N + j * N + (k + 1)]);
    }
}

__global__ void shmem_kernel(const double *in, double *out) {
    __shared__ double tile[TILE][TILE][TILE];

    int x = blockIdx.x * BLOCK + threadIdx.x;
    int y = blockIdx.y * BLOCK + threadIdx.y;
    int z = blockIdx.z * BLOCK + threadIdx.z;

    for (int tx = threadIdx.x; tx < TILE; tx += BLOCK) {
        for (int ty = threadIdx.y; ty < TILE; ty += BLOCK) {
            for (int tz = threadIdx.z; tz < TILE; tz += BLOCK) {
                int gx = blockIdx.x * BLOCK + tx - 1;
                int gy = blockIdx.y * BLOCK + ty - 1;
                int gz = blockIdx.z * BLOCK + tz - 1;

                gx = (gx < 0) ? 0 : ((gx > N - 1) ? (N - 1) : gx);
                gy = (gy < 0) ? 0 : ((gy > N - 1) ? (N - 1) : gy);
                gz = (gz < 0) ? 0 : ((gz > N - 1) ? (N - 1) : gz);

                tile[tx][ty][tz] = in[gx * N * N + gy * N + gz];
            }
        }
    }

    __syncthreads();

    if (x >= 1 && x < N - 1 && y >= 1 && y < N - 1 && z >= 1 && z < N - 1) {
        int lx = threadIdx.x + 1;
        int ly = threadIdx.y + 1;
        int lz = threadIdx.z + 1;

        double result = 0.8 * (tile[lx][ly][lz - 1] + tile[lx][ly][lz + 1] + tile[lx][ly - 1][lz] +
                               tile[lx][ly + 1][lz] + tile[lx - 1][ly][lz] + tile[lx + 1][ly][lz]);

        out[x * N * N + y * N + z] = result;
    }
}

__global__ void opt_kernel(const double *in, double *out) {
    __shared__ double tile[TILE][TILE][TILE];

    int x = blockIdx.x * BLOCK + threadIdx.x;
    int y = blockIdx.y * BLOCK + threadIdx.y;
    int z = blockIdx.z * BLOCK + threadIdx.z;
    const int gx0 = blockIdx.x * BLOCK - 1;
    const int gy0 = blockIdx.y * BLOCK - 1;
    const int gz0 = blockIdx.z * BLOCK - 1;

    for (int tx = threadIdx.x; tx < TILE; tx += BLOCK) {
        int gx = min(max(gx0 + tx, 0), N - 1);
        for (int ty = threadIdx.y; ty < TILE; ty += BLOCK) {
            int gy = min(max(gy0 + ty, 0), N - 1);
#pragma unroll 2
            for (int tz = threadIdx.z; tz < TILE; tz += BLOCK) {
                int gz = min(max(gz0 + tz, 0), N - 1);

                tile[tx][ty][tz] = in[gx * N * N + gy * N + gz];
            }
        }
    }

    __syncthreads();

    if (x >= 1 && x < N - 1 && y >= 1 && y < N - 1 && z >= 1 && z < N - 1) {
        int lx = threadIdx.x + 1;
        int ly = threadIdx.y + 1;
        int lz = threadIdx.z + 1;

        double result = 0.8 * (tile[lx][ly][lz - 1] + tile[lx][ly][lz + 1] + tile[lx][ly - 1][lz] +
                               tile[lx][ly + 1][lz] + tile[lx - 1][ly][lz] + tile[lx + 1][ly][lz]);

        out[x * N * N + y * N + z] = result;
    }
}

__global__ void pinned_kernel(const double *in, double *out) {
    __shared__ double tile[TILE][TILE][TILE];

    int x = blockIdx.x * BLOCK + threadIdx.x;
    int y = blockIdx.y * BLOCK + threadIdx.y;
    int z = blockIdx.z * BLOCK + threadIdx.z;

    const int gx0 = blockIdx.x * BLOCK - 1;
    const int gy0 = blockIdx.y * BLOCK - 1;
    const int gz0 = blockIdx.z * BLOCK - 1;

    for (int tx = threadIdx.x; tx < TILE; tx += BLOCK) {
        int gx = min(max(gx0 + tx, 0), N - 1);
        for (int ty = threadIdx.y; ty < TILE; ty += BLOCK) {
            int gy = min(max(gy0 + ty, 0), N - 1);
#pragma unroll 2
            for (int tz = threadIdx.z; tz < TILE; tz += BLOCK) {
                int gz = min(max(gz0 + tz, 0), N - 1);
                tile[tx][ty][tz] = in[gx * N * N + gy * N + gz];
            }
        }
    }

    __syncthreads();

    if (x >= 1 && x < N - 1 && y >= 1 && y < N - 1 && z >= 1 && z < N - 1) {
        int lx = threadIdx.x + 1;
        int ly = threadIdx.y + 1;
        int lz = threadIdx.z + 1;

        double result = 0.8 * (tile[lx][ly][lz - 1] + tile[lx][ly][lz + 1] + tile[lx][ly - 1][lz] +
                               tile[lx][ly + 1][lz] + tile[lx - 1][ly][lz] + tile[lx + 1][ly][lz]);
        out[x * N * N + y * N + z] = result;
    }
}

__host__ void stencil(const double *in, double *out) {
    for (uint64_t i = 1; i < (N - 1); i++) {
        for (uint64_t j = 1; j < (N - 1); j++) {
            for (uint64_t k = 1; k < (N - 1); k++) {
                out[i * N * N + j * N + k] =
                    0.8 * (in[(i - 1) * N * N + j * N + k] + in[(i + 1) * N * N + j * N + k] +
                           in[i * N * N + (j - 1) * N + k] + in[i * N * N + (j + 1) * N + k] +
                           in[i * N * N + j * N + (k - 1)] + in[i * N * N + j * N + (k + 1)]);
            }
        }
    }
}

__host__ void check_result(const double *w_ref, const double *w_opt, const uint64_t size) {
    double maxdiff = 0.0;
    int numdiffs = 0;

    for (uint64_t i = 0; i < size; i++) {
        for (uint64_t j = 0; j < size; j++) {
            for (uint64_t k = 0; k < size; k++) {
                double this_diff = w_ref[i + N * j + N * N * k] - w_opt[i + N * j + N * N * k];
                if (std::fabs(this_diff) > THRESHOLD) {
                    numdiffs++;
                    if (this_diff > maxdiff) {
                        maxdiff = this_diff;
                    }
                }
            }
        }
    }

    if (numdiffs > 0) {
        cout << numdiffs << " Diffs found over THRESHOLD " << THRESHOLD
             << "; Max Diff = " << maxdiff << endl;
    } else {
        cout << "No differences found between base and test versions\n";
    }
}

void print_mat(const double *A) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            for (int k = 0; k < N; ++k) {
                printf("%lf,", A[i * N * N + j * N + k]);
            }
            printf("      ");
        }
        printf("\n");
    }
}

int main() {
    uint64_t NUM_ELEMS = (N * N * N);
    uint64_t SIZE_BYTES = (N * N * N) * sizeof(double);

    cout << "-----------------------------------\n";

    auto *h_in = new double[NUM_ELEMS];
    auto *h_out_cpu = new double[NUM_ELEMS];
    auto *h_out_gpu = new double[NUM_ELEMS];
    double *h_in_pinned = nullptr;
    double *h_out_pinned = nullptr;

    srand(42);
    for (uint64_t i = 0; i < NUM_ELEMS; i++) {
        h_in[i] = static_cast<double>(rand());
    }
    std::fill_n(h_out_cpu, NUM_ELEMS, 0.0);
    std::fill_n(h_out_gpu, NUM_ELEMS, 0.0);

    cudaCheckError(
        cudaHostAlloc(reinterpret_cast<void **>(&h_in_pinned), SIZE_BYTES, cudaHostAllocDefault));
    cudaCheckError(
        cudaHostAlloc(reinterpret_cast<void **>(&h_out_pinned), SIZE_BYTES, cudaHostAllocDefault));
    std::copy(h_in, h_in + NUM_ELEMS, h_in_pinned);
    std::fill_n(h_out_pinned, NUM_ELEMS, 0.0);

    auto cpu_start = HR::now();
    stencil(h_in, h_out_cpu);
    auto cpu_end = HR::now();
    auto duration = duration_cast<milliseconds>(cpu_end - cpu_start).count();
    cout << "Stencil time on CPU: " << duration << " ms\n";

    cout << "-----------------------------------\n";

    dim3 threadsPerBlock(BLOCK, BLOCK, BLOCK);
    dim3 numBlocks((N + threadsPerBlock.x - 1) / threadsPerBlock.x,
                   (N + threadsPerBlock.y - 1) / threadsPerBlock.y,
                   (N + threadsPerBlock.z - 1) / threadsPerBlock.z);
    double *d_in = nullptr;
    double *d_out = nullptr;
    cudaMalloc(&d_in, SIZE_BYTES);
    cudaMalloc(&d_out, SIZE_BYTES);

    cudaEvent_t start, end, kernelStart, kernelEnd;
    cudaEventCreate(&start);
    cudaEventCreate(&end);
    cudaEventCreate(&kernelStart);
    cudaEventCreate(&kernelEnd);

    cudaEventRecord(start);

    cudaMemcpy(d_in, h_in, SIZE_BYTES, cudaMemcpyHostToDevice);

    cudaEventRecord(kernelStart);
    naive_kernel<<<numBlocks, threadsPerBlock>>>(d_in, d_out);
    cudaCheckError(cudaGetLastError());

    cudaEventRecord(kernelEnd);
    cudaCheckError(cudaGetLastError());

    cudaEventSynchronize(kernelEnd);
    cudaCheckError(cudaGetLastError());

    cudaMemcpy(h_out_gpu, d_out, SIZE_BYTES, cudaMemcpyDeviceToHost);
    cudaCheckError(cudaGetLastError());

    cudaEventRecord(end);
    cudaCheckError(cudaGetLastError());

    cudaEventSynchronize(end);
    cudaCheckError(cudaGetLastError());

    float kernel_time = 0.0f;
    float total_time = 0.0f;
    cudaEventElapsedTime(&kernel_time, kernelStart, kernelEnd);
    cudaEventElapsedTime(&total_time, start, end);
    check_result(h_out_cpu, h_out_gpu, N);
    cout << "Naive kernel time: " << kernel_time << " ms\n";
    cout << "Total GPU time: " << total_time << " ms\n";

    cout << "-----------------------------------\n";

    cudaEventRecord(start);

    cudaMemcpy(d_in, h_in, SIZE_BYTES, cudaMemcpyHostToDevice);

    cudaEventRecord(kernelStart);
    shmem_kernel<<<numBlocks, threadsPerBlock>>>(d_in, d_out);
    cudaCheckError(cudaGetLastError());

    cudaEventRecord(kernelEnd);
    cudaCheckError(cudaGetLastError());
    cudaEventSynchronize(kernelEnd);
    cudaCheckError(cudaGetLastError());

    cudaMemcpy(h_out_gpu, d_out, SIZE_BYTES, cudaMemcpyDeviceToHost);
    cudaCheckError(cudaGetLastError());

    cudaEventRecord(end);
    cudaCheckError(cudaGetLastError());
    cudaEventSynchronize(end);
    cudaCheckError(cudaGetLastError());
    kernel_time = 0.0f;
    total_time = 0.0f;
    cudaEventElapsedTime(&kernel_time, kernelStart, kernelEnd);
    cudaEventElapsedTime(&total_time, start, end);
    check_result(h_out_cpu, h_out_gpu, N);
    cudaCheckError(cudaDeviceSynchronize());
    std::cout << "Shmem kernel time: " << kernel_time << " ms\n";
    std::cout << "Total GPU time: " << total_time << " ms\n";

    cout << "-----------------------------------\n";
    cudaEventRecord(start);

    cudaMemcpy(d_in, h_in, SIZE_BYTES, cudaMemcpyHostToDevice);

    cudaEventRecord(kernelStart);
    opt_kernel<<<numBlocks, threadsPerBlock>>>(d_in, d_out);
    cudaCheckError(cudaGetLastError());

    cudaEventRecord(kernelEnd);
    cudaCheckError(cudaGetLastError());
    cudaEventSynchronize(kernelEnd);
    cudaCheckError(cudaGetLastError());

    cudaMemcpy(h_out_gpu, d_out, SIZE_BYTES, cudaMemcpyDeviceToHost);
    cudaCheckError(cudaGetLastError());

    cudaEventRecord(end);
    cudaCheckError(cudaGetLastError());
    cudaEventSynchronize(end);
    cudaCheckError(cudaGetLastError());
    kernel_time = 0.0f;
    total_time = 0.0f;
    cudaEventElapsedTime(&kernel_time, kernelStart, kernelEnd);
    cudaEventElapsedTime(&total_time, start, end);
    check_result(h_out_cpu, h_out_gpu, N);
    cudaCheckError(cudaDeviceSynchronize());
    std::cout << "Optimized kernel time: " << kernel_time << " ms\n";
    std::cout << "Total GPU time: " << total_time << " ms\n";

    cout << "-----------------------------------\n";

    cudaEventRecord(start);

    cudaMemcpy(d_in, h_in_pinned, SIZE_BYTES, cudaMemcpyHostToDevice);

    cudaEventRecord(kernelStart);
    pinned_kernel<<<numBlocks, threadsPerBlock>>>(d_in, d_out);
    cudaCheckError(cudaGetLastError());

    cudaEventRecord(kernelEnd);
    cudaCheckError(cudaGetLastError());
    cudaEventSynchronize(kernelEnd);
    cudaCheckError(cudaGetLastError());

    cudaMemcpy(h_out_pinned, d_out, SIZE_BYTES, cudaMemcpyDeviceToHost);
    cudaCheckError(cudaGetLastError());

    cudaEventRecord(end);
    cudaCheckError(cudaGetLastError());
    cudaEventSynchronize(end);
    cudaCheckError(cudaGetLastError());

    kernel_time = 0.0f;
    total_time = 0.0f;
    cudaEventElapsedTime(&kernel_time, kernelStart, kernelEnd);
    cudaEventElapsedTime(&total_time, start, end);
    check_result(h_out_cpu, h_out_pinned, N);
    cudaCheckError(cudaDeviceSynchronize());
    std::cout << "Pinned kernel time: " << kernel_time << " ms\n";
    std::cout << "Total GPU time: " << total_time << " ms\n";

    cout << "-----------------------------------\n";

    cudaFree(d_in);
    cudaFree(d_out);
    cudaEventDestroy(start);
    cudaEventDestroy(end);
    cudaFreeHost(h_in_pinned);
    cudaFreeHost(h_out_pinned);
    delete[] h_in;
    delete[] h_out_cpu;
    delete[] h_out_gpu;

    return EXIT_SUCCESS;
}
