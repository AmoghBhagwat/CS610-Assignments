#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NSEC_SEC_MUL (1.0e9)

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

__global__ void gridloopsearch(
    double dd1, double dd2, double dd3, double dd4, double dd5, double dd6, double dd7, double dd8,
    double dd9, double dd10, double dd11, double dd12, double dd13, double dd14, double dd15,
    double dd16, double dd17, double dd18, double dd19, double dd20, double dd21, double dd22,
    double dd23, double dd24, double dd25, double dd26, double dd27, double dd28, double dd29,
    double dd30, double c11, double c12, double c13, double c14, double c15, double c16, double c17,
    double c18, double c19, double c110, double d1, double ey1, double c21, double c22, double c23,
    double c24, double c25, double c26, double c27, double c28, double c29, double c210, double d2,
    double ey2, double c31, double c32, double c33, double c34, double c35, double c36, double c37,
    double c38, double c39, double c310, double d3, double ey3, double c41, double c42, double c43,
    double c44, double c45, double c46, double c47, double c48, double c49, double c410, double d4,
    double ey4, double c51, double c52, double c53, double c54, double c55, double c56, double c57,
    double c58, double c59, double c510, double d5, double ey5, double c61, double c62, double c63,
    double c64, double c65, double c66, double c67, double c68, double c69, double c610, double d6,
    double ey6, double c71, double c72, double c73, double c74, double c75, double c76, double c77,
    double c78, double c79, double c710, double d7, double ey7, double c81, double c82, double c83,
    double c84, double c85, double c86, double c87, double c88, double c89, double c810, double d8,
    double ey8, double c91, double c92, double c93, double c94, double c95, double c96, double c97,
    double c98, double c99, double c910, double d9, double ey9, double c101, double c102,
    double c103, double c104, double c105, double c106, double c107, double c108, double c109,
    double c1010, double d10, double ey10, double kk, int s1, int s2, int s3, int s4, int s5,
    int s6, int s7, int s8, int s9, int s10, unsigned long long *pnts_dev, double *out_points,
    unsigned long long max_points, unsigned long long *overflow_dev);

struct timespec begin_grid, end_main;

double a[120];
double b[30];

int main() {
    int i, j;

    i = 0;
    FILE *fp = fopen("./disp.txt", "r");
    if (fp == NULL) {
        printf("Error: could not open file\n");
        return 1;
    }

    while (!feof(fp)) {
        if (!fscanf(fp, "%lf", &a[i])) {
            printf("Error: fscanf failed while reading disp.txt\n");
            exit(EXIT_FAILURE);
        }
        i++;
    }
    fclose(fp);

    j = 0;
    FILE *fpq = fopen("./grid.txt", "r");
    if (fpq == NULL) {
        printf("Error: could not open file\n");
        return 1;
    }

    while (!feof(fpq)) {
        if (!fscanf(fpq, "%lf", &b[j])) {
            printf("Error: fscanf failed while reading grid.txt\n");
            exit(EXIT_FAILURE);
        }
        j++;
    }
    fclose(fpq);

    double kk = 0.3;

    int s1 = (int)floor((b[1] - b[0]) / b[2]);
    int s2 = (int)floor((b[4] - b[3]) / b[5]);
    int s3 = (int)floor((b[7] - b[6]) / b[8]);
    int s4 = (int)floor((b[10] - b[9]) / b[11]);
    int s5 = (int)floor((b[13] - b[12]) / b[14]);
    int s6 = (int)floor((b[16] - b[15]) / b[17]);
    int s7 = (int)floor((b[19] - b[18]) / b[20]);
    int s8 = (int)floor((b[22] - b[21]) / b[23]);
    int s9 = (int)floor((b[25] - b[24]) / b[26]);
    int s10 = (int)floor((b[28] - b[27]) / b[29]);

    unsigned long long *d_pnts = nullptr;
    unsigned long long *d_overflow = nullptr;
    unsigned long long h_pnts = 0, h_overflow = 0;
    cudaCheckError(cudaMalloc(&d_pnts, sizeof(unsigned long long)));
    cudaCheckError(cudaMalloc(&d_overflow, sizeof(unsigned long long)));
    cudaCheckError(cudaMemset(d_pnts, 0, sizeof(unsigned long long)));
    cudaCheckError(cudaMemset(d_overflow, 0, sizeof(unsigned long long)));

    const unsigned long long max_points = 100000ULL;
    const size_t pts_elems_cap = (size_t)max_points * 10ULL;
    const size_t pts_bytes_cap = pts_elems_cap * sizeof(double);
    double *d_points = nullptr;
    cudaCheckError(cudaMalloc(&d_points, pts_bytes_cap));

    const int thread_dim_x = 4;
    const int thread_dim_y = 4;
    const int thread_dim_z = 4;
    dim3 threads(thread_dim_x, thread_dim_y, thread_dim_z);
    dim3 blocks((s1 + thread_dim_x - 1) / thread_dim_x, (s2 + thread_dim_y - 1) / thread_dim_y,
                (s3 + thread_dim_z - 1) / thread_dim_z);

    printf("Launching kernel with (%d,%d,%d) blocks and (%d,%d,%d) threads\n", blocks.x, blocks.y,
           blocks.z, threads.x, threads.y, threads.z);

    clock_gettime(CLOCK_MONOTONIC_RAW, &begin_grid);

    gridloopsearch<<<blocks, threads>>>(
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
        b[14], b[15], b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23], b[24], b[25], b[26],
        b[27], b[28], b[29], a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10],
        a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19], a[20], a[21], a[22], a[23],
        a[24], a[25], a[26], a[27], a[28], a[29], a[30], a[31], a[32], a[33], a[34], a[35], a[36],
        a[37], a[38], a[39], a[40], a[41], a[42], a[43], a[44], a[45], a[46], a[47], a[48], a[49],
        a[50], a[51], a[52], a[53], a[54], a[55], a[56], a[57], a[58], a[59], a[60], a[61], a[62],
        a[63], a[64], a[65], a[66], a[67], a[68], a[69], a[70], a[71], a[72], a[73], a[74], a[75],
        a[76], a[77], a[78], a[79], a[80], a[81], a[82], a[83], a[84], a[85], a[86], a[87], a[88],
        a[89], a[90], a[91], a[92], a[93], a[94], a[95], a[96], a[97], a[98], a[99], a[100], a[101],
        a[102], a[103], a[104], a[105], a[106], a[107], a[108], a[109], a[110], a[111], a[112],
        a[113], a[114], a[115], a[116], a[117], a[118], a[119], kk, s1, s2, s3, s4, s5, s6, s7, s8,
        s9, s10, d_pnts, d_points, max_points, d_overflow);
    cudaCheckError(cudaGetLastError());
    cudaCheckError(cudaDeviceSynchronize());

    cudaCheckError(cudaMemcpy(&h_pnts, d_pnts, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    cudaCheckError(
        cudaMemcpy(&h_overflow, d_overflow, sizeof(unsigned long long), cudaMemcpyDeviceToHost));

    unsigned long long write_points = h_pnts > max_points ? max_points : h_pnts;
    size_t write_elems = (size_t)write_points * 10ULL;
    size_t write_bytes = write_elems * sizeof(double);

    double *h_points = nullptr;
    if (write_points > 0) {
        h_points = (double *)malloc(write_bytes);
        cudaCheckError(cudaMemcpy(h_points, d_points, write_bytes, cudaMemcpyDeviceToHost));

        FILE *fptr = fopen("./results-v1.txt", "w");
        if (!fptr) {
            fprintf(stderr, "Error in creating file !\n");
            exit(1);
        }
        for (unsigned long long p = 0; p < write_points; ++p) {
            double *row = &h_points[p * 10];
            fprintf(fptr, "%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\n", row[0], row[1],
                    row[2], row[3], row[4], row[5], row[6], row[7], row[8], row[9]);
        }
        fclose(fptr);
    }

    clock_gettime(CLOCK_MONOTONIC_RAW, &end_main);

    if (h_overflow > 0) {
        fprintf(stderr,
                "Warning: output buffer full. Dropped %llu points (increase "
                "max_points).\n",
                (unsigned long long)h_overflow);
    }

    printf("Total time = %f seconds\n", (end_main.tv_nsec - begin_grid.tv_nsec) / NSEC_SEC_MUL +
                                            (end_main.tv_sec - begin_grid.tv_sec));
    printf("result pnts: %llu (written: %llu)\n", (unsigned long long)h_pnts,
           (unsigned long long)write_points);

    free(h_points);
    cudaFree(d_points);
    cudaFree(d_overflow);
    cudaFree(d_pnts);

    return EXIT_SUCCESS;
}

__global__ void gridloopsearch2(
    double dd1, double dd2, double dd3, double dd4, double dd5, double dd6, double dd7, double dd8,
    double dd9, double dd10, double dd11, double dd12, double dd13, double dd14, double dd15,
    double dd16, double dd17, double dd18, double dd19, double dd20, double dd21, double dd22,
    double dd23, double dd24, double dd25, double dd26, double dd27, double dd28, double dd29,
    double dd30, double c11, double c12, double c13, double c14, double c15, double c16, double c17,
    double c18, double c19, double c110, double d1, double ey1, double c21, double c22, double c23,
    double c24, double c25, double c26, double c27, double c28, double c29, double c210, double d2,
    double ey2, double c31, double c32, double c33, double c34, double c35, double c36, double c37,
    double c38, double c39, double c310, double d3, double ey3, double c41, double c42, double c43,
    double c44, double c45, double c46, double c47, double c48, double c49, double c410, double d4,
    double ey4, double c51, double c52, double c53, double c54, double c55, double c56, double c57,
    double c58, double c59, double c510, double d5, double ey5, double c61, double c62, double c63,
    double c64, double c65, double c66, double c67, double c68, double c69, double c610, double d6,
    double ey6, double c71, double c72, double c73, double c74, double c75, double c76, double c77,
    double c78, double c79, double c710, double d7, double ey7, double c81, double c82, double c83,
    double c84, double c85, double c86, double c87, double c88, double c89, double c810, double d8,
    double ey8, double c91, double c92, double c93, double c94, double c95, double c96, double c97,
    double c98, double c99, double c910, double d9, double ey9, double c101, double c102,
    double c103, double c104, double c105, double c106, double c107, double c108, double c109,
    double c1010, double d10, double ey10, double kk, int s1, int s2, int s3, int s4, int s5,
    int s6, int s7, int s8, int s9, int s10, unsigned long long *pnts_dev, double *out_points,
    unsigned long long max_points, unsigned long long *overflow_dev, int r1, int r2, int r3) {
    int r4 = blockIdx.x * blockDim.x + threadIdx.x;
    int r5 = blockIdx.y * blockDim.y + threadIdx.y;
    int r6 = blockIdx.z * blockDim.z + threadIdx.z;

    if (r4 >= s4 || r5 >= s5 || r6 >= s6)
        return;

    double e1 = kk * ey1;
    double e2 = kk * ey2;
    double e3 = kk * ey3;
    double e4 = kk * ey4;
    double e5 = kk * ey5;
    double e6 = kk * ey6;
    double e7 = kk * ey7;
    double e8 = kk * ey8;
    double e9 = kk * ey9;
    double e10 = kk * ey10;

    double x1 = dd1 + r1 * dd3;
    double x2 = dd4 + r2 * dd6;
    double x3 = dd7 + r3 * dd9;
    double x4 = dd10 + r4 * dd12;
    double x5 = dd13 + r5 * dd15;
    double x6 = dd16 + r6 * dd18;

    double x7, x8, x9, x10;
    double q1, q2, q3, q4, q5, q6, q7, q8, q9, q10;

    for (int r7 = 0; r7 < s7; ++r7) {
        x7 = dd19 + r7 * dd21;
        for (int r8 = 0; r8 < s8; ++r8) {
            x8 = dd22 + r8 * dd24;
            for (int r9 = 0; r9 < s9; ++r9) {
                x9 = dd25 + r9 * dd27;
                for (int r10 = 0; r10 < s10; ++r10) {
                    x10 = dd28 + r10 * dd30;

                    q1 = fabs(c11 * x1 + c12 * x2 + c13 * x3 + c14 * x4 + c15 * x5 + c16 * x6 +
                              c17 * x7 + c18 * x8 + c19 * x9 + c110 * x10 - d1);
                    q2 = fabs(c21 * x1 + c22 * x2 + c23 * x3 + c24 * x4 + c25 * x5 + c26 * x6 +
                              c27 * x7 + c28 * x8 + c29 * x9 + c210 * x10 - d2);
                    q3 = fabs(c31 * x1 + c32 * x2 + c33 * x3 + c34 * x4 + c35 * x5 + c36 * x6 +
                              c37 * x7 + c38 * x8 + c39 * x9 + c310 * x10 - d3);
                    q4 = fabs(c41 * x1 + c42 * x2 + c43 * x3 + c44 * x4 + c45 * x5 + c46 * x6 +
                              c47 * x7 + c48 * x8 + c49 * x9 + c410 * x10 - d4);
                    q5 = fabs(c51 * x1 + c52 * x2 + c53 * x3 + c54 * x4 + c55 * x5 + c56 * x6 +
                              c57 * x7 + c58 * x8 + c59 * x9 + c510 * x10 - d5);
                    q6 = fabs(c61 * x1 + c62 * x2 + c63 * x3 + c64 * x4 + c65 * x5 + c66 * x6 +
                              c67 * x7 + c68 * x8 + c69 * x9 + c610 * x10 - d6);
                    q7 = fabs(c71 * x1 + c72 * x2 + c73 * x3 + c74 * x4 + c75 * x5 + c76 * x6 +
                              c77 * x7 + c78 * x8 + c79 * x9 + c710 * x10 - d7);
                    q8 = fabs(c81 * x1 + c82 * x2 + c83 * x3 + c84 * x4 + c85 * x5 + c86 * x6 +
                              c87 * x7 + c88 * x8 + c89 * x9 + c810 * x10 - d8);
                    q9 = fabs(c91 * x1 + c92 * x2 + c93 * x3 + c94 * x4 + c95 * x5 + c96 * x6 +
                              c97 * x7 + c98 * x8 + c99 * x9 + c910 * x10 - d9);
                    q10 = fabs(c101 * x1 + c102 * x2 + c103 * x3 + c104 * x4 + c105 * x5 +
                               c106 * x6 + c107 * x7 + c108 * x8 + c109 * x9 + c1010 * x10 - d10);

                    if ((q1 <= e1) && (q2 <= e2) && (q3 <= e3) && (q4 <= e4) && (q5 <= e5) &&
                        (q6 <= e6) && (q7 <= e7) && (q8 <= e8) && (q9 <= e9) && (q10 <= e10)) {
                        unsigned long long pos = atomicAdd(pnts_dev, 1ULL);
                        if (pos < max_points) {
                            unsigned long long base = pos * 10ULL;
                            out_points[base + 0] = x1;
                            out_points[base + 1] = x2;
                            out_points[base + 2] = x3;
                            out_points[base + 3] = x4;
                            out_points[base + 4] = x5;
                            out_points[base + 5] = x6;
                            out_points[base + 6] = x7;
                            out_points[base + 7] = x8;
                            out_points[base + 8] = x9;
                            out_points[base + 9] = x10;
                        } else if (overflow_dev) {
                            atomicAdd(overflow_dev, 1ULL);
                        }
                    }
                }
            }
        }
    }
}

__global__ void gridloopsearch(
    double dd1, double dd2, double dd3, double dd4, double dd5, double dd6, double dd7, double dd8,
    double dd9, double dd10, double dd11, double dd12, double dd13, double dd14, double dd15,
    double dd16, double dd17, double dd18, double dd19, double dd20, double dd21, double dd22,
    double dd23, double dd24, double dd25, double dd26, double dd27, double dd28, double dd29,
    double dd30, double c11, double c12, double c13, double c14, double c15, double c16, double c17,
    double c18, double c19, double c110, double d1, double ey1, double c21, double c22, double c23,
    double c24, double c25, double c26, double c27, double c28, double c29, double c210, double d2,
    double ey2, double c31, double c32, double c33, double c34, double c35, double c36, double c37,
    double c38, double c39, double c310, double d3, double ey3, double c41, double c42, double c43,
    double c44, double c45, double c46, double c47, double c48, double c49, double c410, double d4,
    double ey4, double c51, double c52, double c53, double c54, double c55, double c56, double c57,
    double c58, double c59, double c510, double d5, double ey5, double c61, double c62, double c63,
    double c64, double c65, double c66, double c67, double c68, double c69, double c610, double d6,
    double ey6, double c71, double c72, double c73, double c74, double c75, double c76, double c77,
    double c78, double c79, double c710, double d7, double ey7, double c81, double c82, double c83,
    double c84, double c85, double c86, double c87, double c88, double c89, double c810, double d8,
    double ey8, double c91, double c92, double c93, double c94, double c95, double c96, double c97,
    double c98, double c99, double c910, double d9, double ey9, double c101, double c102,
    double c103, double c104, double c105, double c106, double c107, double c108, double c109,
    double c1010, double d10, double ey10, double kk, int s1, int s2, int s3, int s4, int s5,
    int s6, int s7, int s8, int s9, int s10, unsigned long long *pnts_dev, double *out_points,
    unsigned long long max_points, unsigned long long *overflow_dev) {
    int r1 = blockIdx.x * blockDim.x + threadIdx.x;
    int r2 = blockIdx.y * blockDim.y + threadIdx.y;
    int r3 = blockIdx.z * blockDim.z + threadIdx.z;
    if (r1 >= s1 || r2 >= s2 || r3 >= s3)
        return;

    dim3 blocks2((s4 + 3) / 4, (s5 + 3) / 4, (s6 + 3) / 4);
    dim3 threads2(4, 4, 4);

    gridloopsearch2<<<blocks2, threads2>>>(
        dd1, dd2, dd3, dd4, dd5, dd6, dd7, dd8, dd9, dd10, dd11, dd12, dd13, dd14, dd15, dd16, dd17,
        dd18, dd19, dd20, dd21, dd22, dd23, dd24, dd25, dd26, dd27, dd28, dd29, dd30, c11, c12, c13,
        c14, c15, c16, c17, c18, c19, c110, d1, ey1, c21, c22, c23, c24, c25, c26, c27, c28, c29,
        c210, d2, ey2, c31, c32, c33, c34, c35, c36, c37, c38, c39, c310, d3, ey3, c41, c42, c43,
        c44, c45, c46, c47, c48, c49, c410, d4, ey4, c51, c52, c53, c54, c55, c56, c57, c58, c59,
        c510, d5, ey5, c61, c62, c63, c64, c65, c66, c67, c68, c69, c610, d6, ey6, c71, c72, c73,
        c74, c75, c76, c77, c78, c79, c710, d7, ey7, c81, c82, c83, c84, c85, c86, c87, c88, c89,
        c810, d8, ey8, c91, c92, c93, c94, c95, c96, c97, c98, c99, c910, d9, ey9, c101, c102, c103,
        c104, c105, c106, c107, c108, c109, c1010, d10, ey10, kk, s1, s2, s3, s4, s5, s6, s7, s8,
        s9, s10, pnts_dev, out_points, max_points, overflow_dev, r1, r2, r3);
}
