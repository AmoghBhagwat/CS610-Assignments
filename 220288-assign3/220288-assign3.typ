#set page(margin: 0.8in)
#set par(leading: 0.55em, spacing: 0.55em, first-line-indent: 1.8em, justify: true)
#set text(font: "New Computer Modern")
#show raw: set text(font: "Ubuntu Mono")
#show heading: set block(above: 1.4em, below: 1em)

#align(center, text(24pt)[
  *CS610: Assignment 3*
])
#align(center, text(17pt)[*Amogh Bhagwat (220288)*])

#set heading(numbering: "1.")

All the experiments have been performed on `csews4` machine with IP address: `172.27.19.4`.

= Problem 1
The task is to optimize the given 3D stencil code for better performance using various loop transformations and parallelization techniques. I have tried to optimize the code using the following methods:
- Loop Unrolling: I have performed loop unrolling in 2 ways - manual unrolling and compiler-assisted unrolling using `#pragma gcc unroll`. Differences in performance have been observed in the two methods. Based on experiments, unroll factor of 4 seems to give the best performance.
- SIMD Vectorization: I have used OpenMP vectorization using `#pragma omp simd` to enable SIMD vectorization for the innermost loop. This has led to significant performance improvements.
- Parallelization: I have used OpenMP to parallelize the outer loops of the stencil computation. This has given mixed results - array sizes of less than 66x66x66 have shown huge gains whereas larger sizes have shown performance drops. This is likely because the operations are more memory-bound for larger arrays and multiple threads might cause performance issues due to cache coherence overheads.
- Loop unrolling + SIMD: I have combined loop unrolling and SIMD vectorization to see if there are any further performance gains. Even this method has shown performance degradation, likely due to the memory-bound nature of the problem.

Here are the speedups for two different array sizes: 66x66x66 and 258x258x258. The numbers are averages of 5 runs each.

66x66x66 Array Size:
#align(center, table(
  columns: 3,
  align: center,
  [*Optimization Technique*], [*Time (ms)*], [*Speedup*],
  [Baseline], [19], [1.00],
  [GCC Unrolling], [18.4], [1.03],
  [Manual Unrolling], [17], [1.12],
  [OpenMP SIMD], [9.2], [2.07],
  [OpenMP Parallelization], [7], [2.71],
  [Manual Unrolling + OpenMP SIMD], [48.6], [0.39],
))

258x258x258 Array Size:
#align(center, table(
  columns: 3,
  align: center,
  [*Optimization Technique*], [*Time (ms)*], [*Speedup*],
  [Baseline (Scalar)], [1912.4], [1.00],
  [GCC Unrolling], [1835.6], [1.04],
  [Manual Unrolling], [1746.2], [1.10],
  [OpenMP SIMD], [1720.6], [1.11],
  [OpenMP Parallelization], [1934.6], [0.99],
  [Manual Unrolling + OpenMP SIMD], [2348.2], [0.81],
))

Note: the speedup of OpenMP parallelization is very huge (10x) for array size 130x130x130. This is likely because the array size fits well within the cache and multiple threads can work efficiently without causing memory bandwidth issues.

#pagebreak()

= Problem 2
The task is to implement prefix sum using AVX2 intrinsics. The difference between SSE4 and AVX2 is that in AVX2, the bit shift operation happens in two 128 bit registers simultaneously, unlike SSE4 where it happens in a single 128 bit register register. Hence, we need extra instructions to move data between the two 128 bit lanes in AVX2. This is done using the `_mm256_permutevar8x32_epi32` intrinsic. I have implemented 2 versions of prefix sum using AVX2, one naive version which tries to mimic the SSE4 implementation, and an optimized version which reduces the number of data movements between the two 128 bit lanes. The optimized version shows better performance. The speedup is reported on $N=65536$, across 5 runs.

#align(center, table(
  columns: 3,
  align: center,
  [*Optimization Technique*], [*Time (ms)*], [*Speedup*],
  [Serial version (Baseline)], [79.2], [1.00],
  [OMP version], [80.4], [0.99],
  [SSE version], [10.8], [7.33],
  [AVX2 version 1], [14.4], [5.50],
  [AVX2 version 2], [9.6], [8.25],
))

Version 2 of AVX2 sometimes shows very bad performance, which I am unable to account for, probably it is due to some system noise.

#linebreak()
#linebreak()
#linebreak()
#linebreak()
#linebreak()
#linebreak()
#linebreak()
#linebreak()
#linebreak()
#linebreak()
#linebreak()

= Problem 3
The results after vectorizing using SSE4 and AVX2 intrinsics are as follows. The speedup is reported on array size 128x128x128, across 5 runs.

#align(center, table(
  columns: 3,
  align: center,
  [*Optimization Technique*], [*Time (ms)*], [*Speedup*],
  [Scalar (Baseline)], [965.2], [1.00],
  [SSE4], [714.6], [1.35],
  [AVX2], [625.2], [1.54],
))

#pagebreak()

= Problem 4
The task is to optimize the grid search algorithm using various techniques.

== Part A: Single Core Execution
I have performed the following step-wise optimizations, and documented the speedup obtained after doing each step. The initial time was 11 ms.
- The multiplications inside the inner loop for calculating q1 to q10 were moved into the respective loop to save repeated computation. This brought down the time to 105 ms.
- In the innermost loop, all values q1 to q10 are computed, and condition is checked at the end. Instead, I moved the condition check after calculating each variable, and skip early if the condition is not satisfied. This brought the time down to 100 ms.
- In each loop, values x1 to x10 are computed by multiplication. However, the values form an arithmetic progression, so instead of doing the multiplications, we can reuse the values and do repeated addition. This brought time down to 95 ms.
- Unrolling innermost loop using `#pragma gcc unroll 8`. This improved signicantly, bringing time to 80 ms. The factor of 8 was found to be most efficient.
- Delaying the writes to the file was tried, however it did not show any improvement. Probably this is because `fprintf` is already buffered and the overhead of adding to vector nullifies any gain.

Running the baseline version takes 110 seconds on average. The optimized version takes 80 seconds on average. Hence the speedup obtained is 1.375x.

== Part B: Multi Core Execution
In this part, I have used OpenMP to parallelize the outer loop over particles. This has led to significant performance improvements. 

The OpenMP pragmas used are:
- `parallel for collapse(3)` to parallelize the outer 3 loops.
- `schedule(dynamic)` to dynamically schedule the iterations.
- `reduction(+:pnts)` to correctly compute the total count across threads.
- `private(x1 ... x10, q1 ... q10)` to ensure each thread has its own copy of these variables.

The time taken is 8.3 seconds on average, leading to a speedup of 13.25x over the baseline version.