#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cuda.h>
#include <iostream>
#include <iterator>
#include <numeric>

using std::cerr;
using std::cout;
using std::endl;

using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::microseconds;
using std::chrono::milliseconds;

const uint64_t N = (1LL << 30);

#define cudaCheckError(ans)                                                                        \
    {                                                                                              \
        gpuAssert((ans), __FILE__, __LINE__);                                                      \
    }
inline void gpuAssert(cudaError_t code, const char *file, uint32_t line, bool abort = true) {
    if (code != cudaSuccess) {
        fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort)
            exit(code);
    }
}

__global__ void cte_sum_blockwise(const uint64_t *input, uint64_t *output, uint64_t *block_sums) {
    extern __shared__ uint64_t tree[];

    uint64_t tid = threadIdx.x;
    uint64_t global_tid = blockDim.x * blockIdx.x + threadIdx.x;
    uint64_t block_start = blockIdx.x * blockDim.x;
    uint64_t block_end = min((uint64_t)(block_start + blockDim.x), N);
    uint64_t local_N = block_end - block_start;

    if (tid >= local_N)
        return;

    if (tid < local_N) {
        tree[local_N + tid] = input[global_tid];
    } else {
        tree[local_N + tid] = 0;
    }

    __syncthreads();

    uint64_t front = local_N / 2;
    for (uint64_t stride = 2; stride < local_N; stride *= 2) {
        if (tid % stride == 0) {
            tree[front + tid / stride] =
                tree[2 * (front + tid / stride)] + tree[2 * (front + tid / stride) + 1];
        }
        front /= 2;
        __syncthreads();
    }

    if (tid == 1) {
        tree[tid] = 0;
    }
    __syncthreads();

    for (uint64_t stride = local_N; stride >= 2; stride /= 2) {
        if (tid % stride == 0) {
            uint64_t root_index = front + tid / stride;
            uint64_t left_child_index = 2 * root_index;
            uint64_t right_child_index = 2 * root_index + 1;
            uint64_t temp = tree[left_child_index];
            tree[left_child_index] = tree[root_index];
            tree[right_child_index] = tree[root_index] + temp;
        }
        front *= 2;
        __syncthreads();
    }

    if (tid < local_N - 1) {
        output[global_tid] = tree[local_N + tid + 1];
    } else if (tid == local_N - 1) {
        output[global_tid] = tree[2 * local_N - 1] + input[global_tid];
        block_sums[blockIdx.x] = output[global_tid];
    }
}

__global__ void add_block_offsets(uint64_t *output, const uint64_t *block_offsets, uint64_t N,
                                  uint64_t block_size) {
    uint64_t global_tid = blockIdx.x * block_size + threadIdx.x;
    if (global_tid >= N)
        return;
    uint64_t offset = (blockIdx.x > 0) ? block_offsets[blockIdx.x - 1] : 0;
    output[global_tid] += offset;
}

__host__ void check_result(const uint64_t *w_ref, const uint64_t *w_opt, const uint64_t size) {
    for (uint64_t i = 0; i < size; i++) {
        if (w_ref[i] != w_opt[i]) {
            cout << "Differences found between the two arrays.\n";
            assert(false);
        }
    }
    cout << "No differences found between base and test versions\n";
}

__host__ void inclusive_prefix_sum(const uint64_t *input, uint64_t *output) {
    output[0] = input[0];
    for (uint64_t i = 1; i < N; i++) {
        output[i] = output[i - 1] + input[i];
    }
}

void gpu_recursive_prefix_sum(uint64_t *d_input, uint64_t *d_output, uint64_t N, uint64_t threads) {
    uint64_t blocks = (N + threads - 1) / threads;
    size_t shmem = 2 * threads * sizeof(uint64_t);
    uint64_t *d_block_sums = nullptr;
    cudaCheckError(cudaMalloc(&d_block_sums, blocks * sizeof(uint64_t)));
    cte_sum_blockwise<<<blocks, threads, shmem>>>(d_input, d_output, d_block_sums);
    cudaCheckError(cudaDeviceSynchronize());
    if (blocks > 1) {
        uint64_t *d_block_offsets = nullptr;
        cudaCheckError(cudaMalloc(&d_block_offsets, blocks * sizeof(uint64_t)));
        gpu_recursive_prefix_sum(d_block_sums, d_block_offsets, blocks, threads);
        add_block_offsets<<<blocks, threads>>>(d_output, d_block_offsets, N, threads);
        cudaCheckError(cudaDeviceSynchronize());
        cudaFree(d_block_offsets);
    }
    cudaFree(d_block_sums);
}

void uvm_recursive_prefix_sum(uint64_t *input, uint64_t *output, uint64_t N, uint64_t threads) {
    uint64_t blocks = (N + threads - 1) / threads;
    size_t shmem = 2 * threads * sizeof(uint64_t);
    uint64_t *block_sums = nullptr;
    cudaCheckError(cudaMallocManaged(&block_sums, blocks * sizeof(uint64_t)));
    cte_sum_blockwise<<<blocks, threads, shmem>>>(input, output, block_sums);
    cudaCheckError(cudaDeviceSynchronize());
    if (blocks > 1) {
        uint64_t *block_offsets = nullptr;
        cudaCheckError(cudaMallocManaged(&block_offsets, blocks * sizeof(uint64_t)));
        uvm_recursive_prefix_sum(block_sums, block_offsets, blocks, threads);
        add_block_offsets<<<blocks, threads>>>(output, block_offsets, N, threads);
        cudaCheckError(cudaDeviceSynchronize());
        cudaFree(block_offsets);
    }
    cudaFree(block_sums);
}

int main() {
    auto *h_input = new uint64_t[N];
    std::fill_n(h_input, N, 1);

    // std::inclusive_scan(h_input, h_input + N,
    //                     std::ostream_iterator<int>(std::cout, " "));
    // cout << "\n";

    auto *h_output_cpu = new uint64_t[N];
    inclusive_prefix_sum(h_input, h_output_cpu);
    cout << h_output_cpu[N - 1] << "\n";

    auto *h_output_gpu = new uint64_t[N];
    uint64_t *d_input = nullptr;
    uint64_t *d_output = nullptr;
    cudaCheckError(cudaMalloc(&d_input, N * sizeof(uint64_t)));
    cudaCheckError(cudaMalloc(&d_output, N * sizeof(uint64_t)));

    uint64_t *uvm_input = nullptr;
    uint64_t *uvm_output = nullptr;
    cudaMallocManaged(&uvm_input, N * sizeof(uint64_t));
    cudaMallocManaged(&uvm_output, N * sizeof(uint64_t));

    std::copy(h_input, h_input + N, uvm_input);

    cudaEvent_t start, stop, kernel_start, kernel_stop;
    float total_time = 0.0f;
    float kernel_time = 0.0f;
    uint64_t threads = 512;
    cudaCheckError(cudaEventCreate(&start));
    cudaCheckError(cudaEventCreate(&stop));
    cudaCheckError(cudaEventCreate(&kernel_start));
    cudaCheckError(cudaEventCreate(&kernel_stop));

    cudaCheckError(cudaEventRecord(start));
    cudaCheckError(cudaMemcpy(d_input, h_input, N * sizeof(uint64_t), cudaMemcpyHostToDevice));
    cudaCheckError(cudaEventRecord(kernel_start));

    gpu_recursive_prefix_sum(d_input, d_output, N, threads);

    cudaCheckError(cudaEventRecord(kernel_stop));
    cudaCheckError(
        cudaMemcpy(h_output_gpu, d_output, N * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    cudaCheckError(cudaEventRecord(stop));
    cudaCheckError(cudaEventSynchronize(stop));
    cudaCheckError(cudaEventElapsedTime(&total_time, start, stop));
    cudaCheckError(cudaEventElapsedTime(&kernel_time, kernel_start, kernel_stop));
    cudaCheckError(cudaFree(d_input));
    cudaCheckError(cudaFree(d_output));

    check_result(h_output_cpu, h_output_gpu, N);
    cout << "Total time without UVM: " << total_time << " ms\n";
    cout << "Kernel time without UVM: " << kernel_time << " ms\n";

    cudaCheckError(cudaEventRecord(start));
    cudaCheckError(cudaEventRecord(kernel_start));
    uvm_recursive_prefix_sum(uvm_input, uvm_output, N, threads);
    cudaCheckError(cudaEventRecord(kernel_stop));
    cudaCheckError(cudaEventRecord(stop));
    cudaCheckError(cudaEventSynchronize(stop));

    cudaCheckError(cudaEventElapsedTime(&total_time, start, stop));
    cudaCheckError(cudaEventElapsedTime(&kernel_time, kernel_start, kernel_stop));
    check_result(h_output_cpu, uvm_output, N);
    cout << "Total time with UVM: " << total_time << " ms\n";
    cout << "Kernel time with UVM: " << kernel_time << " ms\n";

    cudaCheckError(cudaFree(uvm_input));
    cudaCheckError(cudaFree(uvm_output));

    delete[] h_input;
    delete[] h_output_cpu;

    return EXIT_SUCCESS;
}