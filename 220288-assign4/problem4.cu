#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <iostream>
#include <random>

using std::cerr;
using std::cout;
using std::endl;

#define cudaCheck(call)                                                                            \
    do {                                                                                           \
        cudaError_t e = (call);                                                                    \
        if (e != cudaSuccess) {                                                                    \
            fprintf(stderr, "CUDA Error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e));  \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

const int N = (1 << 8);

const int K = 5;

void conv2d_cpu(const float *in, float *out, int N, const float *filter, int K) {
    int r = K / 2;
    for (int y = 0; y < N; ++y) {
        for (int x = 0; x < N; ++x) {
            float s = 0.0f;
            for (int dy = -r; dy <= r; ++dy) {
                for (int dx = -r; dx <= r; ++dx) {
                    int yy = y + dy;
                    int xx = x + dx;
                    float v = 0.0f;
                    if (yy >= 0 && yy < N && xx >= 0 && xx < N) {
                        v = in[yy * N + xx];
                    }
                    s += v * filter[(dy + r) * K + (dx + r)];
                }
            }
            out[y * N + x] = s;
        }
    }
}

void conv3d_cpu(const float *in, float *out, int N, const float *filter, int K) {
    int r = K / 2;
    for (int z = 0; z < N; ++z) {
        for (int y = 0; y < N; ++y) {
            for (int x = 0; x < N; ++x) {
                float s = 0.f;
                for (int dz = -r; dz <= r; ++dz) {
                    for (int dy = -r; dy <= r; ++dy) {
                        for (int dx = -r; dx <= r; ++dx) {
                            int zz = z + dz;
                            int yy = y + dy;
                            int xx = x + dx;
                            float v = 0.f;
                            if (zz >= 0 && zz < N && yy >= 0 && yy < N && xx >= 0 && xx < N) {
                                v = in[zz * N * N + yy * N + xx];
                            }
                            s += v * filter[(dz + r) * (K * K) + (dy + r) * K + (dx + r)];
                        }
                    }
                }
                out[z * N * N + y * N + x] = s;
            }
        }
    }
}

__constant__ float d_filt2D[K * K];
__constant__ float d_filt3D[K * K * K];

__global__ void kernel2D_basic(const float *in, float *out, int N) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= N || y >= N)
        return;

    const int r = K / 2;
    float s = 0.0f;
    for (int dy = -r; dy <= r; ++dy) {
        for (int dx = -r; dx <= r; ++dx) {
            int yy = y + dy;
            int xx = x + dx;
            float v = 0.0f;
            if (yy >= 0 && yy < N && xx >= 0 && xx < N) {
                v = in[yy * N + xx];
            }
            s += v * d_filt2D[(dy + r) * K + (dx + r)];
        }
    }
    out[y * N + x] = s;
}

#define TILE 16
__global__ void kernel2D_opt(const float *in, float *out, int N) {
    const int r = K / 2;
    const int ssz = TILE + 2 * r;
    __shared__ float tile[ssz][ssz];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x * TILE;
    int by = blockIdx.y * TILE;

    for (int dy = ty; dy < ssz; dy += blockDim.y) {
        for (int dx = tx; dx < ssz; dx += blockDim.x) {
            int gx = bx + dx - r;
            int gy = by + dy - r;
            float v = 0.f;
            if (gx >= 0 && gx < N && gy >= 0 && gy < N)
                v = in[gy * N + gx];
            tile[dy][dx] = v;
        }
    }

    __syncthreads();

    int out_x = bx + tx;
    int out_y = by + ty;
    if (tx < TILE && ty < TILE && out_x < N && out_y < N) {
        float s = 0.0f;
        for (int dy = 0; dy < K; ++dy) {
#pragma unroll 2
            for (int dx = 0; dx < K; ++dx) {
                int sx = tx + dx;
                int sy = ty + dy;
                s += tile[sy][sx] * d_filt2D[dy * K + dx];
            }
        }
        out[out_y * N + out_x] = s;
    }
}

__global__ void kernel3D_basic(const float *in, float *out, int N) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= N || y >= N || z >= N)
        return;

    const int r = K / 2;
    float s = 0.0f;
    for (int dz = -r; dz <= r; ++dz) {
        for (int dy = -r; dy <= r; ++dy) {
            for (int dx = -r; dx <= r; ++dx) {
                int zz = z + dz;
                int yy = y + dy;
                int xx = x + dx;
                float v = 0.0f;
                if (zz >= 0 && zz < N && yy >= 0 && yy < N && xx >= 0 && xx < N) {
                    v = in[zz * N * N + yy * N + xx];
                }
                s += v * d_filt3D[(dz + r) * (K * K) + (dy + r) * K + (dx + r)];
            }
        }
    }
    out[z * N * N + y * N + x] = s;
}

#define BZ 8
#define BY 8
#define BX 8
__global__ void kernel3D_opt(const float *in, float *out, int N) {
    const int r = K / 2;
    const int Sx = BX + 2 * r;
    const int Sy = BY + 2 * r;
    const int Sz = BZ + 2 * r;
    extern __shared__ float shmem[];
    auto idx3 = [&](int zz, int yy, int xx) -> int { return (zz * Sy + yy) * Sx + xx; };

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tz = threadIdx.z;

    int bx0 = blockIdx.x * BX;
    int by0 = blockIdx.y * BY;
    int bz0 = blockIdx.z * BZ;

    int total = Sx * Sy * Sz;
    int threads_per_block = blockDim.x * blockDim.y * blockDim.z;
    int linear_tid = tz * (blockDim.x * blockDim.y) + ty * blockDim.x + tx;
    for (int lin = linear_tid; lin < total; lin += threads_per_block) {
        int local_z = lin / (Sy * Sx);
        int rem = lin % (Sy * Sx);
        int local_y = rem / Sx;
        int local_x = rem % Sx;

        int gx = bx0 + local_x - r;
        int gy = by0 + local_y - r;
        int gz = bz0 + local_z - r;

        float v = 0.f;
        if (gx >= 0 && gx < N && gy >= 0 && gy < N && gz >= 0 && gz < N) {
            v = in[gz * N * N + gy * N + gx];
        }
        shmem[idx3(local_z, local_y, local_x)] = v;
    }
    __syncthreads();

    int out_x = bx0 + tx;
    int out_y = by0 + ty;
    int out_z = bz0 + tz;
    if (tx < BX && ty < BY && tz < BZ && out_x < N && out_y < N && out_z < N) {
        float s = 0.f;
        for (int dz = 0; dz < K; ++dz) {
            for (int dy = 0; dy < K; ++dy) {
                for (int dx = 0; dx < K; ++dx) {
                    int sx = tx + dx;
                    int sy = ty + dy;
                    int sz = tz + dz;
                    s += shmem[idx3(sz, sy, sx)] * d_filt3D[dz * (K * K) + dy * K + dx];
                }
            }
        }
        out[out_z * N * N + out_y * N + out_x] = s;
    }
}

void make_average_filter(float *h2d, float *h3d) {
    int K2 = K * K;
    float w2 = 1.0f / float(K2);
    for (int i = 0; i < K2; ++i)
        h2d[i] = w2;
    int K3 = K * K * K;
    float w3 = 1.0f / float(K3);
    for (int i = 0; i < K3; ++i)
        h3d[i] = w3;
}

int main() {
    cout << "N = " << N << ", K = " << K << "x" << K << " (2D), " << K << "^3 (3D)\n";

    size_t sz2 = size_t(N) * size_t(N);
    size_t sz3 = size_t(N) * size_t(N) * size_t(N);
    float *h_in2 = (float *)malloc(sz2 * sizeof(float));
    float *h_out2_basic = (float *)malloc(sz2 * sizeof(float));
    float *h_out2_opt = (float *)malloc(sz2 * sizeof(float));
    float *h_ref2 = (float *)malloc(sz2 * sizeof(float));

    float *h_in3 = (float *)malloc(sz3 * sizeof(float));
    float *h_out3_basic = (float *)malloc(sz3 * sizeof(float));
    float *h_out3_opt = (float *)malloc(sz3 * sizeof(float));
    float *h_ref3 = (float *)malloc(sz3 * sizeof(float));

    if (!h_in2 || !h_out2_basic || !h_out2_opt || !h_ref2 || !h_in3) {
        cerr << "Host malloc failed\n";
        return 1;
    }

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    for (size_t i = 0; i < sz2; ++i)
        h_in2[i] = ud(rng);
    for (size_t i = 0; i < sz3; ++i)
        h_in3[i] = ud(rng);

    float h_f2[K * K];
    float h_f3[K * K * K];
    make_average_filter(h_f2, h_f3);

    cudaCheck(cudaMemcpyToSymbol(d_filt2D, h_f2, sizeof(h_f2)));
    cudaCheck(cudaMemcpyToSymbol(d_filt3D, h_f3, sizeof(h_f3)));

    float *d_in2, *d_out2;
    float *d_in3, *d_out3;
    cudaCheck(cudaMalloc(&d_in2, sz2 * sizeof(float)));
    cudaCheck(cudaMalloc(&d_out2, sz2 * sizeof(float)));
    cudaCheck(cudaMalloc(&d_in3, sz3 * sizeof(float)));
    cudaCheck(cudaMalloc(&d_out3, sz3 * sizeof(float)));

    cudaCheck(cudaMemcpy(d_in2, h_in2, sz2 * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_in3, h_in3, sz3 * sizeof(float), cudaMemcpyHostToDevice));

    dim3 threads2(16, 16);
    dim3 blocks2((N + threads2.x - 1) / threads2.x, (N + threads2.y - 1) / threads2.y);

    cudaEvent_t s2b, e2b;
    cudaCheck(cudaEventCreate(&s2b));
    cudaCheck(cudaEventCreate(&e2b));
    cudaCheck(cudaEventRecord(s2b));
    kernel2D_basic<<<blocks2, threads2>>>(d_in2, d_out2, N);
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaEventRecord(e2b));
    cudaCheck(cudaEventSynchronize(e2b));
    float t2_basic = 0.f;
    cudaCheck(cudaEventElapsedTime(&t2_basic, s2b, e2b));
    cout << "kernel2D_basic time (ms): " << t2_basic << "\n";

    cudaCheck(cudaMemcpy(h_out2_basic, d_out2, sz2 * sizeof(float), cudaMemcpyDeviceToHost));
    conv2d_cpu(h_in2, h_ref2, N, h_f2, K);

    double maxdiff = 0.0;
    int cnt = 0;
    for (size_t i = 0; i < sz2; ++i) {
        double d = std::fabs(h_ref2[i] - h_out2_basic[i]);
        if (d > 1e-6) {
            cnt++;
            if (d > maxdiff)
                maxdiff = d;
        }
    }
    if (cnt)
        cout << "2D basic: mismatches = " << cnt << ", maxdiff = " << maxdiff << "\n";
    else
        cout << "2D basic: OK\n";

    dim3 threads2opt(TILE, TILE);
    dim3 blocks2opt((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);

    cudaEvent_t s2o, e2o;
    cudaCheck(cudaEventCreate(&s2o));
    cudaCheck(cudaEventCreate(&e2o));
    cudaCheck(cudaEventRecord(s2o));
    kernel2D_opt<<<blocks2opt, threads2opt>>>(d_in2, d_out2, N);
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaEventRecord(e2o));
    cudaCheck(cudaEventSynchronize(e2o));
    float t2_opt = 0.f;
    cudaCheck(cudaEventElapsedTime(&t2_opt, s2o, e2o));
    cout << "kernel2D_opt time (ms): " << t2_opt << "\n";

    cudaCheck(cudaMemcpy(h_out2_opt, d_out2, sz2 * sizeof(float), cudaMemcpyDeviceToHost));

    maxdiff = 0.0;
    cnt = 0;
    for (size_t i = 0; i < sz2; ++i) {
        double d = std::fabs(h_ref2[i] - h_out2_opt[i]);
        if (d > 1e-5) {
            cnt++;
            if (d > maxdiff)
                maxdiff = d;
        }
    }
    if (cnt)
        cout << "2D opt: mismatches = " << cnt << ", maxdiff = " << maxdiff << "\n";
    else
        cout << "2D opt: OK\n";

    dim3 threads3(8, 8, 8);
    dim3 blocks3((N + threads3.x - 1) / threads3.x, (N + threads3.y - 1) / threads3.y,
                 (N + threads3.z - 1) / threads3.z);

    cudaEvent_t s3b, e3b;
    cudaCheck(cudaEventCreate(&s3b));
    cudaCheck(cudaEventCreate(&e3b));
    cudaCheck(cudaEventRecord(s3b));
    kernel3D_basic<<<blocks3, threads3>>>(d_in3, d_out3, N);
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaEventRecord(e3b));
    cudaCheck(cudaEventSynchronize(e3b));
    float t3_basic = 0.f;
    cudaCheck(cudaEventElapsedTime(&t3_basic, s3b, e3b));
    cout << "Kernel3D_basic time (ms): " << t3_basic << "\n";

    cudaCheck(cudaMemcpy(h_out3_basic, d_out3, sz3 * sizeof(float), cudaMemcpyDeviceToHost));
    conv3d_cpu(h_in3, h_ref3, N, h_f3, K);

    maxdiff = 0.0;
    cnt = 0;
    for (size_t i = 0; i < sz3; ++i) {
        double d = std::fabs(h_ref3[i] - h_out3_basic[i]);
        if (d > 1e-5) {
            cnt++;
            if (d > maxdiff)
                maxdiff = d;
        }
    }
    if (cnt)
        cout << "3D basic: mismatches = " << cnt << ", maxdiff = " << maxdiff << "\n";
    else
        cout << "3D basic: OK\n";

    dim3 threads3opt(BX, BY, BZ);
    dim3 blocks3opt((N + BX - 1) / BX, (N + BY - 1) / BY, (N + BZ - 1) / BZ);
    size_t Sx = BX + 2 * (K / 2);
    size_t Sy = BY + 2 * (K / 2);
    size_t Sz = BZ + 2 * (K / 2);
    size_t shared_bytes = Sx * Sy * Sz * sizeof(float);

    cudaEvent_t s3o, e3o;
    cudaCheck(cudaEventCreate(&s3o));
    cudaCheck(cudaEventCreate(&e3o));
    cudaCheck(cudaEventRecord(s3o));
    kernel3D_opt<<<blocks3opt, threads3opt, shared_bytes>>>(d_in3, d_out3, N);
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaEventRecord(e3o));
    cudaCheck(cudaEventSynchronize(e3o));
    float t3_opt = 0.f;
    cudaCheck(cudaEventElapsedTime(&t3_opt, s3o, e3o));
    cout << "Kernel3D_opt time (ms): " << t3_opt << "\n";

    cudaCheck(cudaMemcpy(h_out3_opt, d_out3, sz3 * sizeof(float), cudaMemcpyDeviceToHost));

    maxdiff = 0.0;
    cnt = 0;
    for (size_t i = 0; i < sz3; ++i) {
        double d = std::fabs(h_ref3[i] - h_out3_opt[i]);
        if (d > 1e-4) {
            cnt++;
            if (d > maxdiff)
                maxdiff = d;
        }
    }
    if (cnt)
        cout << "3D opt: mismatches = " << cnt << ", maxdiff = " << maxdiff << "\n";
    else
        cout << "3D opt: OK\n";

    cudaCheck(cudaFree(d_in2));
    cudaCheck(cudaFree(d_out2));
    cudaCheck(cudaFree(d_in3));
    cudaCheck(cudaFree(d_out3));
    free(h_in2);
    free(h_out2_basic);
    free(h_out2_opt);
    free(h_ref2);
    free(h_in3);
    free(h_out3_basic);
    free(h_out3_opt);
    free(h_ref3);

    return 0;
}
