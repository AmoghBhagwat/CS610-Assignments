#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NSEC_SEC_MUL (1.0e9)

void gridloopsearch(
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
  double c98, double c99, double c910, double d9, double ey9, double c101, double c102, double c103,
  double c104, double c105, double c106, double c107, double c108, double c109, double c1010,
  double d10, double ey10, double kk);

struct timespec begin_grid, end_main;

// to store values of disp.txt
double a[120];

// to store values of grid.txt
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

  // read grid file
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

  // grid value initialize
  // initialize value of kk;
  double kk = 0.3;

  clock_gettime(CLOCK_MONOTONIC_RAW, &begin_grid);
  gridloopsearch(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12],
                 b[13], b[14], b[15], b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23], b[24],
                 b[25], b[26], b[27], b[28], b[29], a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                 a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19],
                 a[20], a[21], a[22], a[23], a[24], a[25], a[26], a[27], a[28], a[29], a[30], a[31],
                 a[32], a[33], a[34], a[35], a[36], a[37], a[38], a[39], a[40], a[41], a[42], a[43],
                 a[44], a[45], a[46], a[47], a[48], a[49], a[50], a[51], a[52], a[53], a[54], a[55],
                 a[56], a[57], a[58], a[59], a[60], a[61], a[62], a[63], a[64], a[65], a[66], a[67],
                 a[68], a[69], a[70], a[71], a[72], a[73], a[74], a[75], a[76], a[77], a[78], a[79],
                 a[80], a[81], a[82], a[83], a[84], a[85], a[86], a[87], a[88], a[89], a[90], a[91],
                 a[92], a[93], a[94], a[95], a[96], a[97], a[98], a[99], a[100], a[101], a[102],
                 a[103], a[104], a[105], a[106], a[107], a[108], a[109], a[110], a[111], a[112],
                 a[113], a[114], a[115], a[116], a[117], a[118], a[119], kk);
  clock_gettime(CLOCK_MONOTONIC_RAW, &end_main);
  printf("Total time = %f seconds\n", (end_main.tv_nsec - begin_grid.tv_nsec) / NSEC_SEC_MUL +
                                        (end_main.tv_sec - begin_grid.tv_sec));

  return EXIT_SUCCESS;
}

// grid search function with loop variables

void gridloopsearch(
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
  double c98, double c99, double c910, double d9, double ey9, double c101, double c102, double c103,
  double c104, double c105, double c106, double c107, double c108, double c109, double c1010,
  double d10, double ey10, double kk) {

  // results points
  long pnts = 0;

  // opening the "results-v1.txt" for writing he results in append mode
  FILE *fptr = fopen("./results-v1.txt", "w");
  if (fptr == NULL) {
    printf("Error in creating file !");
    exit(1);
  }

  // initialization of re calculated limits, xi's.
  const double e1 = kk * ey1;
  const double e2 = kk * ey2;
  const double e3 = kk * ey3;
  const double e4 = kk * ey4;
  const double e5 = kk * ey5;
  const double e6 = kk * ey6;
  const double e7 = kk * ey7;
  const double e8 = kk * ey8;
  const double e9 = kk * ey9;
  const double e10 = kk * ey10;

  // for loop upper values
  const int s1 = floor((dd2 - dd1) / dd3);
  const int s2 = floor((dd5 - dd4) / dd6);
  const int s3 = floor((dd8 - dd7) / dd9);
  const int s4 = floor((dd11 - dd10) / dd12);
  const int s5 = floor((dd14 - dd13) / dd15);
  const int s6 = floor((dd17 - dd16) / dd18);
  const int s7 = floor((dd20 - dd19) / dd21);
  const int s8 = floor((dd23 - dd22) / dd24);
  const int s9 = floor((dd26 - dd25) / dd27);
  const int s10 = floor((dd29 - dd28) / dd30);

  double x1 = dd1;
  for (int r1 = 0; r1 < s1; ++r1, x1 += dd3) {
    double c11x1 = c11 * x1;
    double c21x1 = c21 * x1;
    double c31x1 = c31 * x1;
    double c41x1 = c41 * x1;
    double c51x1 = c51 * x1;
    double c61x1 = c61 * x1;
    double c71x1 = c71 * x1;
    double c81x1 = c81 * x1;
    double c91x1 = c91 * x1;
    double c101x1 = c101 * x1;

    double x2 = dd4;
    for (int r2 = 0; r2 < s2; ++r2, x2 += dd6) {
      double c12x2 = c12 * x2;
      double c22x2 = c22 * x2;
      double c32x2 = c32 * x2;
      double c42x2 = c42 * x2;
      double c52x2 = c52 * x2;
      double c62x2 = c62 * x2;
      double c72x2 = c72 * x2;
      double c82x2 = c82 * x2;
      double c92x2 = c92 * x2;
      double c102x2 = c102 * x2;

      double x3 = dd7;
      for (int r3 = 0; r3 < s3; ++r3, x3 += dd9) {
        double c13x3 = c13 * x3;
        double c23x3 = c23 * x3;
        double c33x3 = c33 * x3;
        double c43x3 = c43 * x3;
        double c53x3 = c53 * x3;
        double c63x3 = c63 * x3;
        double c73x3 = c73 * x3;
        double c83x3 = c83 * x3;
        double c93x3 = c93 * x3;
        double c103x3 = c103 * x3;

        double x4 = dd10;
        for (int r4 = 0; r4 < s4; ++r4, x4 += dd12) {
          double c14x4 = c14 * x4;
          double c24x4 = c24 * x4;
          double c34x4 = c34 * x4;
          double c44x4 = c44 * x4;
          double c54x4 = c54 * x4;
          double c64x4 = c64 * x4;
          double c74x4 = c74 * x4;
          double c84x4 = c84 * x4;
          double c94x4 = c94 * x4;
          double c104x4 = c104 * x4;

          double x5 = dd13;
          for (int r5 = 0; r5 < s5; ++r5, x5 += dd15) {
            double c15x5 = c15 * x5;
            double c25x5 = c25 * x5;
            double c35x5 = c35 * x5;
            double c45x5 = c45 * x5;
            double c55x5 = c55 * x5;
            double c65x5 = c65 * x5;
            double c75x5 = c75 * x5;
            double c85x5 = c85 * x5;
            double c95x5 = c95 * x5;
            double c105x5 = c105 * x5;

            double x6 = dd16;
            for (int r6 = 0; r6 < s6; ++r6, x6 += dd18) {
              double c16x6 = c16 * x6;
              double c26x6 = c26 * x6;
              double c36x6 = c36 * x6;
              double c46x6 = c46 * x6;
              double c56x6 = c56 * x6;
              double c66x6 = c66 * x6;
              double c76x6 = c76 * x6;
              double c86x6 = c86 * x6;
              double c96x6 = c96 * x6;
              double c106x6 = c106 * x6;

              double x7 = dd19;
              for (int r7 = 0; r7 < s7; ++r7, x7 += dd21) {
                double c17x7 = c17 * x7;
                double c27x7 = c27 * x7;
                double c37x7 = c37 * x7;
                double c47x7 = c47 * x7;
                double c57x7 = c57 * x7;
                double c67x7 = c67 * x7;
                double c77x7 = c77 * x7;
                double c87x7 = c87 * x7;
                double c97x7 = c97 * x7;
                double c107x7 = c107 * x7;

                double x8 = dd22;
                for (int r8 = 0; r8 < s8; ++r8, x8 += dd24) {
                  double c18x8 = c18 * x8;
                  double c28x8 = c28 * x8;
                  double c38x8 = c38 * x8;
                  double c48x8 = c48 * x8;
                  double c58x8 = c58 * x8;
                  double c68x8 = c68 * x8;
                  double c78x8 = c78 * x8;
                  double c88x8 = c88 * x8;
                  double c98x8 = c98 * x8;
                  double c108x8 = c108 * x8;

                  double x9 = dd25;
                  for (int r9 = 0; r9 < s9; ++r9, x9 += dd27) {
                    double c19x9 = c19 * x9;
                    double c29x9 = c29 * x9;
                    double c39x9 = c39 * x9;
                    double c49x9 = c49 * x9;
                    double c59x9 = c59 * x9;
                    double c69x9 = c69 * x9;
                    double c79x9 = c79 * x9;
                    double c89x9 = c89 * x9;
                    double c99x9 = c99 * x9;
                    double c109x9 = c109 * x9;

                    double x10 = dd28;
#pragma gcc unroll 4
                    for (int r10 = 0; r10 < s10; ++r10, x10 += dd30) {
                      double c110x10 = c110 * x10;
                      const double q1 = fabs(c11x1 + c12x2 + c13x3 + c14x4 + c15x5 + c16x6 + c17x7 + c18x8 +
                                             c19x9 + c110x10 - d1);
                      if (q1 > e1) {
                        continue;
                      }

                      double c210x10 = c210 * x10;
                      const double q2 = fabs(c21x1 + c22x2 + c23x3 + c24x4 + c25x5 + c26x6 + c27x7 + c28x8 +
                                c29x9 + c210x10 - d2);
                      if (q2 > e2) {
                        continue;
                      }

                      double c310x10 = c310 * x10;
                      const double q3 = fabs(c31x1 + c32x2 + c33x3 + c34x4 + c35x5 + c36x6 + c37x7 + c38x8 +
                                c39x9 + c310x10 - d3);
                      if (q3 > e3) {
                        continue;
                      }

                      double c410x10 = c410 * x10;
                      const double q4 = fabs(c41x1 + c42x2 + c43x3 + c44x4 + c45x5 + c46x6 + c47x7 + c48x8 +
                                c49x9 + c410x10 - d4);
                      if (q4 > e4) {
                        continue;
                      }

                      double c510x10 = c510 * x10;
                      const double q5 = fabs(c51x1 + c52x2 + c53x3 + c54x4 + c55x5 + c56x6 + c57x7 + c58x8 +
                                c59x9 + c510x10 - d5);
                      if (q5 > e5) {
                        continue;
                      }

                      double c610x10 = c610 * x10;
                      const double q6 = fabs(c61x1 + c62x2 + c63x3 + c64x4 + c65x5 + c66x6 + c67x7 + c68x8 +
                                c69x9 + c610x10 - d6);
                      if (q6 > e6) {
                        continue;
                      }

                      double c710x10 = c710 * x10;
                      const double q7 = fabs(c71x1 + c72x2 + c73x3 + c74x4 + c75x5 + c76x6 + c77x7 + c78x8 +
                                c79x9 + c710x10 - d7);
                      if (q7 > e7) {
                        continue;
                      }

                      double c810x10 = c810 * x10;
                      const double q8 = fabs(c81x1 + c82x2 + c83x3 + c84x4 + c85x5 + c86x6 + c87x7 + c88x8 +
                                c89x9 + c810x10 - d8);
                      if (q8 > e8) {
                        continue;
                      }

                      double c910x10 = c910 * x10;
                      const double q9 = fabs(c91x1 + c92x2 + c93x3 + c94x4 + c95x5 + c96x6 + c97x7 + c98x8 +
                                c99x9 + c910x10 - d9);
                      if (q9 > e9) {
                        continue;
                      }

                      double c1010x10 = c1010 * x10;
                      const double q10 = fabs(c101x1 + c102x2 + c103x3 + c104x4 + c105x5 + c106x6 + c107x7 +
                                 c108x8 + c109x9 + c1010x10 - d10);
                      if (q10 > e10) {
                        continue;
                      }

                      pnts = pnts + 1;

                      // xi's which satisfy the constraints to be written in file
                      fprintf(fptr, "%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\t%lf\n", x1, x2,
                              x3, x4, x5, x6, x7, x8, x9, x10);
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

  fclose(fptr);
  printf("result pnts: %ld\n", pnts);

  // end function gridloopsearch
}
