#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits.h>
#include <omp.h>

using std::cout;
using std::endl;

using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::microseconds;
using std::chrono::milliseconds;

const uint64_t TIMESTEPS = 100;

const double W_OWN = (1.0 / 7.0);
const double W_NEIGHBORS = (1.0 / 7.0);

const uint64_t NX = 258; // 256 interior points + 2 boundary points
const uint64_t NY = 258;
const uint64_t NZ = 258;
const uint64_t TOTAL_SIZE = NX * NY * NZ;

const static double EPSILON = std::numeric_limits<double>::epsilon();

void stencil_3d_7pt(const double* curr, double* next) {
  for (int i = 1; i < NX - 1; ++i) {
    for (int j = 1; j < NY - 1; ++j) {
      for (int k = 1; k < NZ - 1; ++k) {
        double neighbors_sum = 0.0;
        neighbors_sum += curr[(i + 1) * NY * NZ + j * NZ + k];
        neighbors_sum += curr[(i - 1) * NY * NZ + j * NZ + k];
        neighbors_sum += curr[i * NY * NZ + (j + 1) * NZ + k];
        neighbors_sum += curr[i * NY * NZ + (j - 1) * NZ + k];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (k + 1)];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (k - 1)];

        next[i * NY * NZ + j * NZ + k] =
            W_OWN * curr[i * NY * NZ + j * NZ + k] +
            W_NEIGHBORS * neighbors_sum;
      }
    }
  }
}

void stencil_3d_7pt_unroll_gcc(const double* curr, double* next) {
  for (int i = 1; i < NX - 1; ++i) {
    for (int j = 1; j < NY - 1; ++j) {
      #pragma gcc unroll 4
      for (int k = 1; k < NZ - 1; ++k) {
        double neighbors_sum = 0.0;
        neighbors_sum += curr[(i + 1) * NY * NZ + j * NZ + k];
        neighbors_sum += curr[(i - 1) * NY * NZ + j * NZ + k];
        neighbors_sum += curr[i * NY * NZ + (j + 1) * NZ + k];
        neighbors_sum += curr[i * NY * NZ + (j - 1) * NZ + k];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (k + 1)];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (k - 1)];

        next[i * NY * NZ + j * NZ + k] =
            W_OWN * curr[i * NY * NZ + j * NZ + k] +
            W_NEIGHBORS * neighbors_sum;
      }
    }
  }
}

void stencil_3d_7pt_unroll(const double* curr, double* next) {
  for (int i = 1; i < NX - 1; ++i) {
    for (int j = 1; j < NY - 1; ++j) {
      int k = 1;
      for (; k < NZ - 1; k += 4) {
        int k0 = k;
        int k1 = k + 1;
        int k2 = k + 2;
        int k3 = k + 3;
        double neighbors_sum0 = 0.0;
        double neighbors_sum1 = 0.0;
        double neighbors_sum2 = 0.0;
        double neighbors_sum3 = 0.0;
        neighbors_sum0 += curr[(i + 1) * NY * NZ + j * NZ + k0];
        neighbors_sum0 += curr[(i - 1) * NY * NZ + j * NZ + k0];
        neighbors_sum0 += curr[i * NY * NZ + (j + 1) * NZ + k0];
        neighbors_sum0 += curr[i * NY * NZ + (j - 1) * NZ + k0];
        neighbors_sum0 += curr[i * NY * NZ + j * NZ + (k0 + 1)];
        neighbors_sum0 += curr[i * NY * NZ + j * NZ + (k0 - 1)];
        neighbors_sum1 += curr[(i + 1) * NY * NZ + j * NZ + k1];
        neighbors_sum1 += curr[(i - 1) * NY * NZ + j * NZ + k1];
        neighbors_sum1 += curr[i * NY * NZ + (j + 1) * NZ + k1];
        neighbors_sum1 += curr[i * NY * NZ + (j - 1) * NZ + k1];
        neighbors_sum1 += curr[i * NY * NZ + j * NZ + (k1 + 1)];
        neighbors_sum1 += curr[i * NY * NZ + j * NZ + (k1 - 1)];
        neighbors_sum2 += curr[(i + 1) * NY * NZ + j * NZ + k2];
        neighbors_sum2 += curr[(i - 1) * NY * NZ + j * NZ + k2];
        neighbors_sum2 += curr[i * NY * NZ + (j + 1) * NZ + k2];
        neighbors_sum2 += curr[i * NY * NZ + (j - 1) * NZ + k2];
        neighbors_sum2 += curr[i * NY * NZ + j * NZ + (k2 + 1)];
        neighbors_sum2 += curr[i * NY * NZ + j * NZ + (k2 - 1)];
        neighbors_sum3 += curr[(i + 1) * NY * NZ + j * NZ + k3];
        neighbors_sum3 += curr[(i - 1) * NY * NZ + j * NZ + k3];
        neighbors_sum3 += curr[i * NY * NZ + (j + 1) * NZ + k3];
        neighbors_sum3 += curr[i * NY * NZ + (j - 1) * NZ + k3];
        neighbors_sum3 += curr[i * NY * NZ + j * NZ + (k3 + 1)];
        neighbors_sum3 += curr[i * NY * NZ + j * NZ + (k3 - 1)];
        next[i * NY * NZ + j * NZ + k0] =
            W_OWN * curr[i * NY * NZ + j * NZ + k0] +
            W_NEIGHBORS * neighbors_sum0;
        next[i * NY * NZ + j * NZ + k1] =
            W_OWN * curr[i * NY * NZ + j * NZ + k1] +
            W_NEIGHBORS * neighbors_sum1;
        next[i * NY * NZ + j * NZ + k2] =
            W_OWN * curr[i * NY * NZ + j * NZ + k2] +
            W_NEIGHBORS * neighbors_sum2;
        next[i * NY * NZ + j * NZ + k3] =
            W_OWN * curr[i * NY * NZ + j * NZ + k3] +
            W_NEIGHBORS * neighbors_sum3;
      }
      for (; k < NZ - 1; ++k) {
        double neighbors_sum = 0.0;
        neighbors_sum += curr[(i + 1) * NY * NZ + j * NZ + k];
        neighbors_sum += curr[(i - 1) * NY * NZ + j * NZ + k];
        neighbors_sum += curr[i * NY * NZ + (j + 1) * NZ + k];
        neighbors_sum += curr[i * NY * NZ + (j - 1) * NZ + k];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (k + 1)];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (k - 1)];

        next[i * NY * NZ + j * NZ + k] =
            W_OWN * curr[i * NY * NZ + j * NZ + k] +
            W_NEIGHBORS * neighbors_sum;
      }
    }
  }
}

void stencil_3d_7pt_simd(const double* curr, double* next) {
  for (int i = 1; i < NX - 1; ++i) {
    for (int j = 1; j < NY - 1; ++j) {
      #pragma omp simd
      for (int k = 1; k < NZ - 1; ++k) {
        double neighbors_sum = 0.0;
        neighbors_sum += curr[(i + 1) * NY * NZ + j * NZ + k];
        neighbors_sum += curr[(i - 1) * NY * NZ + j * NZ + k];
        neighbors_sum += curr[i * NY * NZ + (j + 1) * NZ + k];
        neighbors_sum += curr[i * NY * NZ + (j - 1) * NZ + k];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (k + 1)];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (k - 1)];

        next[i * NY * NZ + j * NZ + k] =
            W_OWN * curr[i * NY * NZ + j * NZ + k] +
            W_NEIGHBORS * neighbors_sum;
      }
    }
  }
}

void stencil_3d_7pt_omp_parallel(const double* curr, double* next) {
  #pragma omp parallel for collapse(2)
  for (int i = 1; i < NX - 1; ++i) {
    for (int j = 1; j < NY - 1; ++j) {
      for (int k = 1; k < NZ - 1; ++k) {
        double neighbors_sum = 0.0;
        neighbors_sum += curr[(i + 1) * NY * NZ + j * NZ + k];
        neighbors_sum += curr[(i - 1) * NY * NZ + j * NZ + k];
        neighbors_sum += curr[i * NY * NZ + (j + 1) * NZ + k];
        neighbors_sum += curr[i * NY * NZ + (j - 1) * NZ + k];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (k + 1)];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (k - 1)];

        next[i * NY * NZ + j * NZ + k] =
            W_OWN * curr[i * NY * NZ + j * NZ + k] +
            W_NEIGHBORS * neighbors_sum;
      }
    }
  }
}

void stencil_3d_7pt_unroll_simd(const double* curr, double* next) {
  for (int i = 1; i < NX - 1; ++i) {
    for (int j = 1; j < NY - 1; ++j) {
      int last = 1;
      #pragma omp simd
      for (int k = 1; k < NZ - 1; k += 4) {
        int k0 = k;
        int k1 = k + 1;
        int k2 = k + 2;
        int k3 = k + 3;
        double neighbors_sum0 = 0.0;
        double neighbors_sum1 = 0.0;
        double neighbors_sum2 = 0.0;
        double neighbors_sum3 = 0.0;
        neighbors_sum0 += curr[(i + 1) * NY * NZ + j * NZ + k0];
        neighbors_sum0 += curr[(i - 1) * NY * NZ + j * NZ + k0];
        neighbors_sum0 += curr[i * NY * NZ + (j + 1) * NZ + k0];
        neighbors_sum0 += curr[i * NY * NZ + (j - 1) * NZ + k0];
        neighbors_sum0 += curr[i * NY * NZ + j * NZ + (k0 + 1)];
        neighbors_sum0 += curr[i * NY * NZ + j * NZ + (k0 - 1)];
        neighbors_sum1 += curr[(i + 1) * NY * NZ + j * NZ + k1];
        neighbors_sum1 += curr[(i - 1) * NY * NZ + j * NZ + k1];
        neighbors_sum1 += curr[i * NY * NZ + (j + 1) * NZ + k1];
        neighbors_sum1 += curr[i * NY * NZ + (j - 1) * NZ + k1];
        neighbors_sum1 += curr[i * NY * NZ + j * NZ + (k1 + 1)];
        neighbors_sum1 += curr[i * NY * NZ + j * NZ + (k1 - 1)];
        neighbors_sum2 += curr[(i + 1) * NY * NZ + j * NZ + k2];
        neighbors_sum2 += curr[(i - 1) * NY * NZ + j * NZ + k2];
        neighbors_sum2 += curr[i * NY * NZ + (j + 1) * NZ + k2];
        neighbors_sum2 += curr[i * NY * NZ + (j - 1) * NZ + k2];
        neighbors_sum2 += curr[i * NY * NZ + j * NZ + (k2 + 1)];
        neighbors_sum2 += curr[i * NY * NZ + j * NZ + (k2 - 1)];
        neighbors_sum3 += curr[(i + 1) * NY * NZ + j * NZ + k3];
        neighbors_sum3 += curr[(i - 1) * NY * NZ + j * NZ + k3];
        neighbors_sum3 += curr[i * NY * NZ + (j + 1) * NZ + k3];
        neighbors_sum3 += curr[i * NY * NZ + (j - 1) * NZ + k3];
        neighbors_sum3 += curr[i * NY * NZ + j * NZ + (k3 + 1)];
        neighbors_sum3 += curr[i * NY * NZ + j * NZ + (k3 - 1)];
        next[i * NY * NZ + j * NZ + k0] =
            W_OWN * curr[i * NY * NZ + j * NZ + k0] +
            W_NEIGHBORS * neighbors_sum0;
        next[i * NY * NZ + j * NZ + k1] =
            W_OWN * curr[i * NY * NZ + j * NZ + k1] +
            W_NEIGHBORS * neighbors_sum1;
        next[i * NY * NZ + j * NZ + k2] =
            W_OWN * curr[i * NY * NZ + j * NZ + k2] +
            W_NEIGHBORS * neighbors_sum2;
        next[i * NY * NZ + j * NZ + k3] =
            W_OWN * curr[i * NY * NZ + j * NZ + k3] +
            W_NEIGHBORS * neighbors_sum3;
        last = k+4;
      }
      for (; last < NZ - 1; ++last) {
        double neighbors_sum = 0.0;
        neighbors_sum += curr[(i + 1) * NY * NZ + j * NZ + last];
        neighbors_sum += curr[(i - 1) * NY * NZ + j * NZ + last];
        neighbors_sum += curr[i * NY * NZ + (j + 1) * NZ + last];
        neighbors_sum += curr[i * NY * NZ + (j - 1) * NZ + last];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (last + 1)];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (last - 1)];

        next[i * NY * NZ + j * NZ + last] =
            W_OWN * curr[i * NY * NZ + j * NZ + last] +
            W_NEIGHBORS * neighbors_sum;
      }
    }
  }
}

int main() {
  auto* grid1 = new double[TOTAL_SIZE];
  std::fill_n(grid1, TOTAL_SIZE, 0.0);
  grid1[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;

  auto* grid2 = new double[TOTAL_SIZE];
  std::fill_n(grid2, TOTAL_SIZE, 0.0);
  grid2[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;

  double* current_grid = grid1;
  double* next_grid = grid2;

  auto start = HR::now();
  for (int t = 0; t < TIMESTEPS; t++) {
    stencil_3d_7pt(current_grid, next_grid);
    std::swap(current_grid, next_grid);
  }
  auto end = HR::now();
  auto duration = duration_cast<milliseconds>(end - start).count();
  cout << "Scalar kernel time: " << duration << " ms" << endl;

  double final = current_grid[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)];
  cout << "Final value at center: " << final << "\n";
  double total_sum = 0.0;
  for (size_t i = 0; i < TOTAL_SIZE; i++) {
    total_sum += current_grid[i];
  }
  cout << "Total sum : " << total_sum << "\n\n";

  double* expected_grid = new double[TOTAL_SIZE];
  std::copy(current_grid, current_grid + TOTAL_SIZE, expected_grid);

  std::fill_n(grid1, TOTAL_SIZE, 0.0);
  std::fill_n(grid2, TOTAL_SIZE, 0.0);
  grid1[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;
  grid2[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;

  current_grid = grid1;
  next_grid = grid2;

  start = HR::now();
  for (int t = 0; t < TIMESTEPS; t++) {
    stencil_3d_7pt_unroll_gcc(current_grid, next_grid);
    std::swap(current_grid, next_grid);
  }
  end = HR::now();
  duration = duration_cast<milliseconds>(end - start).count();
  cout << "GCC Unrolled kernel time: " << duration << " ms" << endl;
  final = current_grid[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)];
  cout << "Final value at center: " << final << "\n";
  total_sum = 0.0;
  for (size_t i = 0; i < TOTAL_SIZE; i++) {
    total_sum += current_grid[i];
    assert(fabs(current_grid[i] - expected_grid[i]) < EPSILON);
  }
  cout << "Total sum : " << total_sum << "\n\n";

  std::fill_n(grid1, TOTAL_SIZE, 0.0);
  std::fill_n(grid2, TOTAL_SIZE, 0.0);
  grid1[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;
  grid2[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;

  current_grid = grid1;
  next_grid = grid2;

  start = HR::now();
  for (int t = 0; t < TIMESTEPS; t++) {
    stencil_3d_7pt_unroll(current_grid, next_grid);
    std::swap(current_grid, next_grid);
  }
  end = HR::now();
  duration = duration_cast<milliseconds>(end - start).count();
  cout << "Unrolled kernel time: " << duration << " ms" << endl;
  final = current_grid[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)];
  cout << "Final value at center: " << final << "\n";
  total_sum = 0.0;
  for (size_t i = 0; i < TOTAL_SIZE; i++) {
    total_sum += current_grid[i];
    assert(fabs(current_grid[i] - expected_grid[i]) < EPSILON);
  }
  cout << "Total sum : " << total_sum << "\n\n";

  std::fill_n(grid1, TOTAL_SIZE, 0.0);
  std::fill_n(grid2, TOTAL_SIZE, 0.0);
  grid1[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;
  grid2[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;

  current_grid = grid1;
  next_grid = grid2;

  start = HR::now();
  for (int t = 0; t < TIMESTEPS; t++) {
    stencil_3d_7pt_simd(current_grid, next_grid);
    std::swap(current_grid, next_grid);
  }
  end = HR::now();
  duration = duration_cast<milliseconds>(end - start).count();
  cout << "SIMD kernel time: " << duration << " ms" << endl;
  final = current_grid[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)];
  cout << "Final value at center: " << final << "\n";
  total_sum = 0.0;
  for (size_t i = 0; i < TOTAL_SIZE; i++) {
    total_sum += current_grid[i];
    assert(fabs(current_grid[i] - expected_grid[i]) < EPSILON);
  }
  cout << "Total sum : " << total_sum << "\n\n";

  std::fill_n(grid1, TOTAL_SIZE, 0.0);
  std::fill_n(grid2, TOTAL_SIZE, 0.0);
  grid1[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;
  grid2[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;

  current_grid = grid1;
  next_grid = grid2;

  start = HR::now();
  for (int t = 0; t < TIMESTEPS; t++) {
    stencil_3d_7pt_omp_parallel(current_grid, next_grid);
    std::swap(current_grid, next_grid);
  }
  end = HR::now();
  duration = duration_cast<milliseconds>(end - start).count();
  cout << "OpenMP parallel kernel time: " << duration << " ms" << endl;
  final = current_grid[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)];
  cout << "Final value at center: " << final << "\n";
  total_sum = 0.0;
  for (size_t i = 0; i < TOTAL_SIZE; i++) {
    total_sum += current_grid[i];
    assert(fabs(current_grid[i] - expected_grid[i]) < EPSILON);
  }
  cout << "Total sum : " << total_sum << "\n\n";

  std::fill_n(grid1, TOTAL_SIZE, 0.0);
  std::fill_n(grid2, TOTAL_SIZE, 0.0);
  grid1[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;
  grid2[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;

  current_grid = grid1;
  next_grid = grid2;

  start = HR::now();
  for (int t = 0; t < TIMESTEPS; t++) {
    stencil_3d_7pt_unroll_simd(current_grid, next_grid);
    std::swap(current_grid, next_grid);
  }
  end = HR::now();
  duration = duration_cast<milliseconds>(end - start).count();
  cout << "SIMD + unroll kernel time: " << duration << " ms" << endl;
  final = current_grid[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)];
  cout << "Final value at center: " << final << "\n";
  total_sum = 0.0;
  for (size_t i = 0; i < TOTAL_SIZE; i++) {
    total_sum += current_grid[i];
    assert(fabs(current_grid[i] - expected_grid[i]) < EPSILON);
  }
  cout << "Total sum : " << total_sum << "\n\n";

  delete[] grid1;
  delete[] grid2;

  return EXIT_SUCCESS;
}
