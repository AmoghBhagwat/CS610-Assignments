#include <chrono>
#include "papi.h"
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>

using std::cerr;
using std::cout;
using std::endl;
using std::left;
using std::setw;
using std::uint8_t, std::uint16_t, std::uint32_t, std::uint64_t;

#define INP_H (1 << 9)
#define INP_W (1 << 9)
#define INP_D (1 << 9)
#define FIL_H (3)
#define FIL_W (3)
#define FIL_D (3)

#define NUM_EVENTS (3)

int BLOCK_H = 2;
int BLOCK_W = 2;
int BLOCK_D = 2;

/** Cross-correlation without padding */
void cc_3d_no_padding(const uint64_t *input, const uint64_t (*kernel)[FIL_W][FIL_D],
                      uint64_t *result, const uint64_t outputHeight, const uint64_t outputWidth,
                      const uint64_t outputDepth) {
  for (uint64_t i = 0; i < outputHeight; i++) {
    for (uint64_t j = 0; j < outputWidth; j++) {
      for (uint64_t k = 0; k < outputDepth; k++) {
        uint64_t sum = 0;
        for (uint64_t ki = 0; ki < FIL_H; ki++) {
          for (uint64_t kj = 0; kj < FIL_W; kj++) {
            for (uint64_t kk = 0; kk < FIL_D; kk++) {
              sum +=
                input[(i + ki) * INP_W * INP_D + (j + kj) * INP_D + (k + kk)] * kernel[ki][kj][kk];
            }
          }
        }
        result[i * outputWidth * outputDepth + j * outputDepth + k] += sum;
      }
    }
  }
}

void cc_3d_input_blocking(const uint64_t *input, const uint64_t (*kernel)[FIL_W][FIL_D], uint64_t *result,
                    const uint64_t outputHeight, const uint64_t outputWidth,
                    const uint64_t outputDepth) {
  for (uint64_t i = 0; i < INP_H; i += BLOCK_H) {
    for (uint64_t j = 0; j < INP_W; j += BLOCK_W) {
      for (uint64_t k = 0; k < INP_D; k += BLOCK_D) {

        for (uint64_t inp_i = i; inp_i < i + BLOCK_H && inp_i < INP_H; inp_i++) {
          for (uint64_t inp_j = j; inp_j < j + BLOCK_W && inp_j < INP_W; inp_j++) {
            for (uint64_t inp_k = k; inp_k < k + BLOCK_D && inp_k < INP_D; inp_k++) {
              uint64_t temp = input[inp_i * INP_W * INP_D + inp_j * INP_D + inp_k];

              for (uint64_t ki = std::max(0, (int)inp_i - (int)outputHeight + 1); ki < FIL_H && ki <= inp_i; ki++) {
                for (uint64_t kj = std::max(0, (int)inp_j - (int)outputWidth + 1); kj < FIL_W && kj <= inp_j; kj++) {
                  for (uint64_t kk = std::max(0, (int)inp_k - (int)outputDepth + 1); kk < FIL_D && kk <= inp_k; kk++) {
                    uint64_t out_i = inp_i - ki;
                    uint64_t out_j = inp_j - kj;
                    uint64_t out_k = inp_k - kk;

                    result[out_i * outputWidth * outputDepth + out_j * outputDepth + out_k] += temp * kernel[ki][kj][kk];
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

void cc_3d_output_blocking(const uint64_t *input, const uint64_t (*kernel)[FIL_W][FIL_D], uint64_t *result,
                    const uint64_t outputHeight, const uint64_t outputWidth,
                    const uint64_t outputDepth) {
  for (uint64_t i = 0; i < outputHeight; i += BLOCK_H) {
    for (uint64_t j = 0; j < outputWidth; j += BLOCK_W) {
      for (uint64_t k = 0; k < outputDepth; k += BLOCK_D) {

        for (uint64_t out_i = i; out_i < i + BLOCK_H && out_i < outputHeight; out_i++) {
          for (uint64_t out_j = j; out_j < j + BLOCK_W && out_j < outputWidth; out_j++) {
            for (uint64_t out_k = k; out_k < k + BLOCK_D && out_k < outputDepth; out_k++) {
              uint64_t sum = 0;

              for (uint64_t ki = 0; ki < FIL_H; ki++) {
                for (uint64_t kj = 0; kj < FIL_W; kj++) {
                  for (uint64_t kk = 0; kk < FIL_D; kk++) {
                    sum += input[(out_i + ki) * INP_W * INP_D + (out_j + kj) * INP_D + (out_k + kk)] * kernel[ki][kj][kk];
                  }
                }
              }
              
              result[out_i * outputWidth * outputDepth + out_j * outputDepth + out_k] += sum;
            }
          }
        }
      }
    }
  }
}

int main(int argc, char **argv) {
  using HR = std::chrono::high_resolution_clock;
  using HRTimer = HR::time_point;
  using std::chrono::duration_cast;
  using std::chrono::microseconds;
  if (argc == 4) {
    BLOCK_H = atoi(argv[1]);
    BLOCK_W = atoi(argv[2]);
    BLOCK_D = atoi(argv[3]);
  }

  uint64_t *input = new uint64_t[INP_H * INP_W * INP_D];
  std::fill_n(input, INP_H * INP_W * INP_D, 1);

  uint64_t filter[FIL_H][FIL_W][FIL_D] = {{{2, 1, 3}, {2, 1, 3}, {2, 1, 3}},
                                          {{2, 1, 3}, {2, 1, 3}, {2, 1, 3}},
                                          {{2, 1, 3}, {2, 1, 3}, {2, 1, 3}}};

  uint64_t outputHeight = INP_H - FIL_H + 1;
  uint64_t outputWidth = INP_W - FIL_W + 1;
  uint64_t outputDepth = INP_D - FIL_D + 1;

  cout << setw(15) << left << "Version" << setw(15) << left << "L1_DCM" << setw(15) << left
       << "L2_DCM" << setw(15) << left << "TOT_CYC" << endl;

  auto *result_naive = new uint64_t[outputHeight * outputWidth * outputDepth]{0};
  auto *result_input_blocked = new uint64_t[outputHeight * outputWidth * outputDepth]{0};
  auto *result_output_blocked = new uint64_t[outputHeight * outputWidth * outputDepth]{0};

  int events[NUM_EVENTS] = {PAPI_L1_DCM, PAPI_L2_DCM, PAPI_TOT_CYC};
  long long values[NUM_EVENTS];
  int eventSet = PAPI_NULL;
  if (PAPI_library_init(PAPI_VER_CURRENT) != PAPI_VER_CURRENT) {
    cerr << "Cannot initialize PAPI!\n";
    exit(1);
  }
  if (PAPI_create_eventset(&eventSet) != PAPI_OK) {
    cerr << "Cannot create eventset!\n";
    exit(1);
  }
  if (PAPI_add_events(eventSet, events, NUM_EVENTS) != PAPI_OK) {
    cerr << "Cannot add events!\n";
    exit(1);
  }
  HRTimer t1 = HR::now();
  if (PAPI_start(eventSet) != PAPI_OK) {
    cerr << "Cannot start PAPI!\n";
    exit(1);
  }

  cc_3d_no_padding(input, filter, result_naive, outputHeight, outputWidth, outputDepth);

  if (PAPI_stop(eventSet, values) != PAPI_OK) {
    cout << "Cannot stop PAPI!\n";
    exit(1);
  };
  HRTimer t2 = HR::now();
  auto naive_us = duration_cast<microseconds>(t2 - t1).count();

  cout << setw(15) << left << "Naive" << setw(15) << left << values[0] << setw(15) << left
       << values[1] << setw(15) << left << values[2]
       << "  (" << naive_us << " us)" << endl;

  // flush all matrices from cache to prevent affecting metrics
  for (int i = 0; i < INP_H * INP_W * INP_D; i += 8) {
    asm volatile("clflush (%0)" : : "r"(input + i) : "memory");
  }
  for (int i = 0; i < outputHeight * outputWidth * outputDepth; i += 8) {
    asm volatile("clflush (%0)" : : "r"(result_naive + i) : "memory");
    asm volatile("clflush (%0)" : : "r"(result_input_blocked + i) : "memory");
    asm volatile("clflush (%0)" : : "r"(result_output_blocked + i) : "memory");
  }

  t1 = HR::now();
  if (PAPI_start(eventSet) != PAPI_OK) {
    cerr << "Cannot start PAPI!\n";
    exit(1);
  }

  cc_3d_input_blocking(input, filter, result_input_blocked, outputHeight, outputWidth, outputDepth);

  if (PAPI_stop(eventSet, values) != PAPI_OK) {
    cout << "Cannot stop PAPI!\n";
    exit(1);
  };
  t2 = HR::now();
  auto input_blocked_us = duration_cast<microseconds>(t2 - t1).count();

  cout << setw(15) << left << "Input Blocked" << setw(15) << left << values[0] << setw(15) << left
       << values[1] << setw(15) << left << values[2]
       << "  (" << input_blocked_us << " us)" << endl;

  // flush all matrices from cache to prevent affecting metrics for output-blocked
  for (int i = 0; i < INP_H * INP_W * INP_D; i += 8) {
    asm volatile("clflush (%0)" : : "r"(input + i) : "memory");
  }
  for (int i = 0; i < outputHeight * outputWidth * outputDepth; i += 8) {
    asm volatile("clflush (%0)" : : "r"(result_naive + i) : "memory");
    asm volatile("clflush (%0)" : : "r"(result_input_blocked + i) : "memory");
    asm volatile("clflush (%0)" : : "r"(result_output_blocked + i) : "memory");
  }

  t1 = HR::now();
  if (PAPI_start(eventSet) != PAPI_OK) {
    cerr << "Cannot start PAPI!\n";
    exit(1);
  }

  cc_3d_output_blocking(input, filter, result_output_blocked, outputHeight, outputWidth, outputDepth);

  if (PAPI_stop(eventSet, values) != PAPI_OK) {
    cout << "Cannot stop PAPI!\n";
    exit(1);
  };
  t2 = HR::now();
  auto output_blocked_us = duration_cast<microseconds>(t2 - t1).count();

  cout << setw(15) << left << "Output Blocked" << setw(15) << left << values[0] << setw(15) << left
       << values[1] << setw(15) << left << values[2]
       << "  (" << output_blocked_us << " us)" << endl;

  for (uint64_t i = 0; i < outputHeight; i++) {
    for (uint64_t j = 0; j < outputWidth; j++) {
      for (uint64_t k = 0; k < outputDepth; k++) {
        auto idx = i * outputWidth * outputDepth + j * outputDepth + k;
        assert(result_naive[idx] == result_input_blocked[idx]);
        assert(result_naive[idx] == result_output_blocked[idx]);
      }
    }
  }

  delete[] result_naive;
  delete[] result_input_blocked;
  delete[] result_output_blocked;

  return 0;
}
