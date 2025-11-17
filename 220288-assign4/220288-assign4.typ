#set page(margin: 0.8in)
#set par(leading: 0.55em, spacing: 0.55em, first-line-indent: 1.8em, justify: true)
#set text(font: "New Computer Modern")
#show raw: set text(font: "Ubuntu Mono")
#show heading: set block(above: 1.4em, below: 1em)

#align(center, text(24pt)[
  *CS610: Assignment 4*
])
#align(center, text(17pt)[*Amogh Bhagwat (220288)*])

#set heading(numbering: "1.")

All the experiments have been performed on `gpu3.cse.iitk.ac.in` machine.

= Problem 1
The task is to optimize the given 3D stencil code to run on CUDA. The different versions implemented:
- Baseline: The original scalar code on CPU.
- Naive CUDA kernel
- Shared Memory + Tiled CUDA kernel
- Unrolling + Shared Memory + Tiled CUDA kernel
- Pinned Memory + Unrolling + Shared Memory + Tiled CUDA kernel
The results are reported for array size 512x512x512, across 5 runs. Note that I am using 1 to 1 mapping in a 3D kernel, so the unrolling is applicable only while copying to and from shared memory.

- Block size 8x8x8 and tile size 10x10x10:
#align(center, table(
  columns: 3,
  align: center,
  [*Optimization Technique*], [*Kernel Time (ms)*], [*Total Time (ms)*],
  [Baseline], [341], [341],
  [Naive CUDA], [16.24], [628.90],
  [Shared Memory + Tiled CUDA], [11.91], [1481.05],
  [Optimal CUDA Kernel], [11.05], [786.38],
  [Pinned Memory Optimal Kernel], [11.20], [280.49],
))

- Block size 4x4x4 and tile size 6x6x6:
#align(center, table(
  columns: 3,
  align: center,
  [*Optimization Technique*], [*Kernel Time (ms)*], [*Total Time (ms)*],
  [Baseline], [374], [374],
  [Naive CUDA], [23.78], [724.01],
  [Shared Memory + Tiled CUDA], [23.51], [792.86],
  [Optimal CUDA Kernel], [18.40], [519.26],
  [Pinned Memory Optimal Kernel], [18.55], [278.81],
))

- Block size 2x2x2 and tile size 4x4x4:
#align(center, table(
  columns: 3,
  align: center,
  [*Optimization Technique*], [*Kernel Time (ms)*], [*Total Time (ms)*],
  [Baseline], [341], [341],
  [Naive CUDA], [41.15], [741.90],
  [Shared Memory + Tiled CUDA], [48.40], [814.11],
  [Optimal CUDA Kernel], [41.20], [536.27],
  [Pinned Memory Optimal Kernel], [41.32], [301.86],
))

- Block size 1x1x1 and tile size 2x2x2:
#align(center, table(
  columns: 3,
  align: center,
  [*Optimization Technique*], [*Kernel Time (ms)*], [*Total Time (ms)*],
  [Baseline], [347], [347],
  [Naive CUDA], [140.37], [844.17],
  [Shared Memory + Tiled CUDA], [480.57], [1294.38],
  [Optimal CUDA Kernel], [497.87], [1300.16],
  [Pinned Memory Optimal Kernel], [497.99], [758.23],
))


= Problem 2
The task is to implement inclusive prefix sum in CUDA. 

I have implemented the Blelloch scan algorithm, although the implementation is somewhat different from the standard ones found online. The basic one works when all threads are in a single block, and `__syncthreads()` is used for synchronization. However, for large arrays, we need to use multiple blocks, and hence we cannot use `__syncthreads()`. To solve this, I have used a two-pass approach:
- In the first pass, each block computes the prefix sum of its assigned segment, and also stores the total sum of that segment in a separate array.
- In the second pass, we compute the prefix sum of the total sums array using a single block (since it is small enough).
- Finally, we add the appropriate offset from the total sums prefix array to each segment in parallel.

The second pass is done recursively if the total sums array is still too large to fit in a single block. The results are for an array of size $2^30$.

#linebreak()

#align(center, table(
  columns: 3,
  align: center,
  [*Technique*], [*Kernel Time (ms)*], [*Total Time (ms)*],
  [Naive CUDA], [140.68], [8649.24],
  [UVM CUDA], [2393.33], [2393.33],
))

Note that UVM version has one more advantage that it can handle arrays larger than the GPU memory, while the naive version cannot. Oversubscription is possible only with UVM.

= Problem 3
The task is to implement the 10 dimensional grid search algorithm using CUDA. I have implemented 3 versions:
- Naive CUDA kernel (3 dimensions map to 3 outer loops, and the remaining 7 dimensions are handled serially within each thread)
- 2 Kernels (First kernel distributes work among 3 dimensions, second one distributes among another 3 dimensions, and the remaining 4 dimensions are handled serially within each thread)
- Single kernel, dimension space is 10 dimensional, with each thread handling 1 element.
- Same as previous, but using UVM 
- Optimized using Thrust library

#linebreak()

#align(center, table(
  columns: 2,
  align: center,
  [*Technique*], [*Total Time (s)*],
  [Naive CUDA], [69.65],
  [2 Kernels], [43.12],
  [Single Kernel], [26.60],
  [UVM Single Kernel], [26.60],
  [Thrust Library], [26.90],
))

#linebreak()

Note that UVM does not help here since the data is in registers and not memory. The large register usage restricts the block size, and approriate block size has been choosen.

#pagebreak()

= Problem 4
The task is to implement convolution operation in 2D and 3D using CUDA. I am using filter length as 5 in each dimension. The array length is 512 in each dimension. Here are the results:

#linebreak()

#align(center, table(
  columns: 2,
  align: center,
  [*Type*], [*Time (ms)*],
  [2D Convulation Basic], [0.023],
  [2D Convulation Optimized], [0.053],
  [3D Convulation Basic], [19.78],
  [3D Convulation Shared Memory], [12.24],
))

#linebreak()

2D convolution optimized version is slower than basic version probably because of the less computation per thread and overhead of shared memory usage.