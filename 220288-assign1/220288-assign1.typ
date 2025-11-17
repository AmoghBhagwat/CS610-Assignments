// #set page(margin: 1.75in)
#set par(leading: 0.55em, spacing: 0.55em, first-line-indent: 1.8em, justify: true)
#set text(font: "New Computer Modern")
#show raw: set text(font: "Ubuntu Mono")
#show heading: set block(above: 1.4em, below: 1em)

#align(center, text(24pt)[
  *CS610: Assignment 1*
])
#align(center, text(17pt)[*Amogh Bhagwat (220288)*])

#set heading(numbering: "1.")

= Problem 1
Consider the following code.

#box(fill: luma(240), inset: 10pt, width: 100%, raw(
  lang: "cpp",
  block: true,
  "#define N (1000)
#define SIZE (1<<15) // 32K
float s = 0.0f, A[SIZE], B[SIZE];
int i, it, stride;
for (it = 0; it < N; it++) {
    for (i = 0; i < SIZE; i += stride) {
        s += A[i] + B[i];
    }
}",
))

Cache details: 8 way set associative 128 KB, line size 128 B, word size 4 B. Address of A is `0x12345678` and address of B is `0xabcd5678`. Cache uses LRU replacement policy.

Since 1 line is 128 B and a set as 8 ways, the total capacity of a set is $128 * 8$ B $= 1$ KB. Hence there are total 128 sets. Since a cache line has capacity 128 B, the least significant 7 bits of the address determine the byte offset within the line. The next 7 bits determine the set index as there are 128 sets, and the remaining bits determine the tag.

The address of `A[i]` is `0x12345678 + 4*i` and the address of `B[i]` is `0xabcd5678 + 4*i`. Clearly, the two addresses modulo 128 map to the same set.

== Access Stride 1
`A[0]` maps to set index 44. So access to `A[0]` will be a cache miss, and `A[1]` will also be loaded into the cache. Now `A[2]` will be a cache miss because it belongs to set index 45, and it will load the next 31 entries along with it in the cache line. The same will continue, with cache misses for indices 34, 66, 98, ... (difference of 32). The next index which belongs to set index 44 is $(2 + 2^12 - 32 = 4066)$. Note that when index 4066 is accessed, 2 ways in the set are already filled by `A[0]` and `B[0]`. The same pattern repeats, with cache miss for every $32^text(n d)$ index. On index 8162, cache miss will result in 6 ways being filled in set index 44. On index 12258, all ways will get filled in set index 44. On index 16354, the cache line containing `A[0]` will be evicted. The same pattern continues. Hence in the first iteration, there will be a cache miss for indices 0, 2, 34, 66, ..., $2^15 - 30$. Hence total misses in first iteration is $(1 + (2^15 - 30 - 2)/32 + 1) = 1025$. Before the second iteration, the cache is filled with the last accesses. For example, set index 44 contains last 4 indices (not 8 because `A` and `B` map to the same set) of the sequence 0, 2, 4066, 8162, 12258, 16354, 20450, 24546, 28642, 32738, (which are 20450, 24546, 28642, 32738). So access to `A[0]` again results in a miss, and the same pattern continues. Hence, all iterations will have 2050 misses. Therefore total number of cache misses is $1025*1000 = 1025000$.

== Access Stride 16
Similar to previous question, `A[0]` will miss and load `A[0]` and `A[1]` into set index 44. Then, `A[16]` will miss, bringing indices from 2 to 33 in set index 45. `A[32]` will hit, then `A[48]` will miss. Therefore, the miss pattern is indices $0, 16, 48, 80, ..., 2^15 - 16$. Number of misses in first iteration = $(1 + (2^15 - 16 - 16)/32 + 1) = 1025$. By the same logic of previous question, by the second iteration the earlier indices would have been evicted, so again same cache miss pattern will appear. Therefore number of cache misses = $1025 * 1000 = 1025000$.

== Access Stride 32
Seeing the mapping from previous question, indices (0,1) are in set 44, then indices (2,3,...,33) are in set 45 and so on. So accesses to `A[0]`, `A[32]`, `A[64]`, ..., `A[2^15-32]` will all be misses. Therefore, total number of misses is $((2^15 - 32 - 0) / 32 + 1) = 1024$. By same logic of LRU, all iterations will have the same cache miss pattern. Therefore total misses = $1024 * 1000 = 1024000$.

== Access Stride 64
Same as previous question, indices `A[0]`, `A[64]`, `A[128]`, ... will miss. Therefore, total misses per iteration is $((2^15 - 64 - 0) / 64 + 1) = 512$. By same logic of LRU, all iterations will have the same cache miss pattern. Therefore total misses = $512 * 1000 = 512000$.

== Access Stride 2048
`A[0]`, `A[4096]`, `A[8192]` belong to set index 44 and `A[2048]`, `A[6144]`, ... belong to set index 108. Total elements of `A` accessed is $2^15/2048 = 16$, of which half are in set index 44 and rest in set index 108. At the end of first iteration, the last 4 entries of `A` will evict the first 4 entries in each set. So the same pattern will continue in subsequent iterations, leading to a total of $2^15 / 2048 * 1000 = 16000$ misses.

== Access Stride 8192
`A[0]`, `A[8192]`, `A[16384]`, `A[24576]` belong to set index 44, and these will miss in the first iteration. After this, there will be no misses in the second iteration because none of these will be evicted. Hence total misses = $4$.

#pagebreak()
= Problem 2
Cache design: 64K words, each cache line contains 16 words.\
Matrix dimensions: $1024 times 1024$

For direct mapped cache, there will be $(64 * 1024) / 16 = 4096$ sets, each set having 16 words. For any matrix `M`, the sets of each `M[i][j]` will be as follows:
- `M[0][0]` to `M[0][15]` in set 0
- `M[0][16]` to `M[0][31]` in set 1
- `M[0][32]` to `M[0][47]` in set 2
- ...
- `M[0][1008]` to `M[0][1023]` in set 63
- `M[1][0]` to `M[1][15]` in set 64
- ...
- `M[63][1008]` to `M[63][1023]` in set 4095
- `M[64][0]` to `M[64][15]` in set 0
- ... and so on

In general, set of `M[i][j]` is given by $floor((1024i + j)/16) mod 4096$

== `kij` form
#box(fill: luma(240), inset: 10pt, width: 100%, raw(
  lang: "cpp",
  block: true,
  "for (k = 0; k < N; k++)
      for (i = 0; i < N; i++)
          r = A[i][k]
          for (j = 0; j < N; j++)
              C[i][j] += r * B[k][j]",
))

#align(center, grid(
  columns: (auto, auto),
  figure(
    table(
      columns: (auto, auto, auto, auto),
      inset: 10pt,
      align: center,
      table.header([], [*A*], [*B*], [*C*]),
      [`k`], [$N$], [$N$], [$N$],
      [`i`], [$N$], [1], [$N$],
      [`j`], [1], [$N/16$], [$N/16$],
      table.footer([], [$N^2$], [$N^2/16$], [$N^3/16$]),
    ),
    caption: [Direct Mapped Cache],
  ),

  gutter: 50pt,
  figure(
    table(
      columns: (auto, auto, auto, auto),
      inset: 10pt,
      align: center,
      table.header([], [*A*], [*B*], [*C*]),
      [`k`], [$N/16$], [$N$], [$N$],
      [`i`], [$N$], [1], [$N$],
      [`j`], [1], [$N/16$], [$N/16$],
      table.footer([], [$N^2/16$], [$N^2/16$], [$N^3/16$]),
    ),
    caption: [Fully Associative Cache],
  ),
))

- `A`: There is no effect of `j` in either cache, so the factor is 1. For `i`, the factor is $N$ for both caches as `A[i][k]` never loads `A[i+1][k]`, resulting in misses for all `i`. For `k`, in direct mapped cache row `A[0]` is replaced by `A[64]` then `A[128]` and so on, resulting in miss when `A[0]` is accessed again. Hence the factor is $N/16$ for direct mapped cache. The factor is $N/16$ for fully associative cache as blocks containing `A[0][0] ... A[1023][0]` are present in cache, resulting in hits for `A[0][1] ... A[0][15]`.
- `B`: The factor of `j` is $N/16$ for both caches as `B[k][j]` loads the 16 entries in cache. The factor of `i` is 1 as entire `B[k]` is present in the cache and all accesses hit. The factor of `k` is $N$ for both caches as each new row will be a cold miss.
- `C`: The factor of `j` is $N/16$ for both caches as `C[i][j]` is accessed in a stride of 16. The factor of `i` is $N$ for direct mapped cache as each new row will have a cold miss. The factor of `k` is $N$ as when `C[0][0]` is accessed for the second time, it would have been evicted from the cache by last accesses to `C`.

== `jki` form
#box(fill: luma(240), inset: 10pt, width: 100%, raw(
  lang: "cpp",
  block: true,
  "for (j = 0; j < N; j++)
    for (k = 0; k < N; k++)
        r = B[k][j]
        for (i = 0; i < N; i++)
            C[i][j] += A[i][k] * r",
))

#align(center, grid(
  columns: (auto, auto),
  figure(
    table(
      columns: (auto, auto, auto, auto),
      inset: 10pt,
      align: center,
      table.header([], [*A*], [*B*], [*C*]),
      [`j`], [$N$], [$N$], [$N$],
      [`k`], [$N$], [$N$], [$N$],
      [`i`], [$N$], [$1$], [$N$],
      table.footer([], [$N^3$], [$N^2$], [$N^3$]),
    ),
    caption: [Direct Mapped Cache],
  ),

  gutter: 50pt,
  figure(
    table(
      columns: (auto, auto, auto, auto),
      inset: 10pt,
      align: center,
      table.header([], [*A*], [*B*], [*C*]),
      [`j`], [$N$], [$N/16$], [$N/16$],
      [`k`], [$N/16$], [$N$], [$1$],
      [`i`], [$N$], [$1$], [$N$],
      table.footer([], [$N^3/16$], [$N^2/16$], [$N^2/16$]),
    ),
    caption: [Fully Associative Cache],
  ),
))
- `A`: Factor for `i` is $N$ as all will cold miss. Factor for `k` is $N$ in direct mapped cache because the older rows will be replaced by newer rows, resulting in all misses. For fully associative, the factor is $N/16$ as all previous cache lines will be present in cache. Factor for `j` is $N$ as `A[0][0]` will be evicted by the time last element of `A` is accessed.
- `B`: Factor for `i` is 1 as it does not depend on it. Factor of `k` is $N$ as all will cold miss. Factors of `j` are $N$ and $N/16$ respectively by the same logic as previous cases.
- `C`: Factor of `i` is $N$ as all will cold miss. Factor of `k` is $N$ for direct cache as newer rows will evict older rows, resulting in misses. For fully associative cache, the factor is 1 as all previous cache lines will be present in cache. Factor of `j` is $N$ in direct mapped cache as older rows will be evicted by newer rows, resulting in misses. For fully associative cache, the factor is $N/16$ as all previous 16 entries will be present in the cache.

#pagebreak()
= Problem 3
Instructions to run the code:

#box(fill: luma(240), inset: 10pt, width: 100%, raw(
  lang: "bash",
  block: true,
  "$ make
$ bin/problem3.out <input_file> <num_threads> <min_lines> <max_lines> <buffer_size> <output_file>"
))

A sample input file `input.txt` is provided in the submission. To use this file, use the command:
#box(fill: luma(240), inset: 10pt, width: 100%, raw(
  lang: "bash",
  block: true,
  "$ make
$ bin/problem3.out input.txt 4 100 200 50 output.txt"
))

Brief working of the program is as follows: input file is protected by a mutex `inputFileMutex` to ensure that only 1 producer can read from it at  a time. After the producer is done reading its `L` lines, it releases the mutex so that other producers can read from the file. The shared buffer is protected by 2 mutexes `bufferMutex` and `bufferProducerMutex`. `bufferMutex` is used to ensure that only one producer or consumer is using the buffer at a time. The utility of `bufferProducerMutex` is evident when we consider the case $L > M$. In this case, the producer will write to the buffer in chunks of size $M$, and it will wait for the consumer to consume the data before writing more. We need to ensure that the same producer gets the `bufferMutex` until the producer is done writing all of its lines. The consumer uses `bufferMutex` to read from the buffer, and it waits on a condition variable `bufferOccupiedConditionVariable` until there is data in the buffer or all producers are done. After consuming data, it notifies the producers using `bufferFreeConditionVariable`. The `bufferFreeConditionVariable` is used to notify producers that it can resume writing to the buffer. The output file is protected by mutex `outputFileMutex` to ensure that only one consumer writes to it at a time. The number of active producers is tracked to ensure that consumer threads will terminate when there is no data in the buffer and all producers have terminated.