#set par(leading: 0.55em, spacing: 0.55em, first-line-indent: 1.8em, justify: true)
#set text(font: "New Computer Modern")
#show raw: set text(font: "Ubuntu Mono")
#show heading: set block(above: 1.4em, below: 1em)

#align(center, text(24pt)[
  *CS610: Assignment 2*
])
#align(center, text(17pt)[*Amogh Bhagwat (220288)*])

#set heading(numbering: "1.")

= Problem 1
We have to implement a blocked version of the 3D matrix convolution operation. There are 2 possible ways of implementing blocking - dividing the input matrix into blocks or dividing the output matrix. Both of these methods give drastically different results, some of which I am not able to understand and explain.
- In input blocking, the L1 and L2 data cache misses are significantly low (almost half of the naive version). However, the runtime and total cycles of this is very high (more than twice of the naive version). I think this is because of the increased control overhead, as a lot of branch instructions are now added and lot of comparison operations also.

- In output blocking, the L1 misses are almost same as naive version, and L2 misses are quite low (about two-thirds of naive version). The runtime is almost the same as the naive version, probably because the decreased cache misses are offset by control overhead. Note that the control overhead is not as much as in the earlier version because there is an extra `if` condition check in the previous version.

The problem is tested on input matrix size of $2^9 times 2^9 times 2^9$ entries of 8 bytes each. The `run.sh` script runs the code for all possible block size triplets of (1,2,4,8,16,32,64,128,256,512). The code is run on the machine `csews9`. On observing the results, it is very difficult to obtain the "best configuration" as in some cases L1 misses are less, in others L2 misses are less, but runtime is more etc. It seems to me that (2,2,512) is a good combination, but there are lot of other combinations which perform similarly. The average time for naive, input blocked, output blocked versions across 5 runs are:

- Naive:	1,007,629.2 us
- Input Blocked:	2,129,029.6 us
- Output Blocked:	1,379,347.0 us

Clearly, the naive version performs the best in terms of runtime. Probably this is due to the large control overhead.
#pagebreak()

= Problem 2
We have to optimize the given code which runs parallel threads to read multiple files and report the number of words, lines in each file. The given implementation has some bugs which result in a high number of cache contention issues. With the help of `perf`, we see the high number of shared cache lines.

#image("perf-old.png")
#image("perf-old-1.png")

On analyzing the `thread_runner` function, we see there is a high amount of sharing on the global variable `tracker`, which counts the word count per thread and total number of lines and words. This is highly inefficient because of the large number of coherence messages being passed around. The most logical optimization in this case is to keep local variables for each thread which counts the lines and words it processed, and before the thread returns we will update the global shared counters. Performing this approach eliminates any false sharing almost entirely. The perf report after doing the optimizations is as follows:

#image("perf-new.png")
#image("perf-new-1.png")

We see a drastic reduction in the number of cache misses and coherence messages. The runtime also reduces from 1.5s to 0.13s, which is a significant improvement, as tested on 10 files having 1000000 words each, across 1000 lines. The code is run on the machine `csews9`.

#pagebreak()

== Problem 3
It was noticed during testing that if the machine does not have more cores than the number of threads, the locks slow down by a very large factor, where the program did not terminate for several hours. Because of this, I was not able to collect data for 64 threads. This data is collected by running on the `image1.cse.iitk.ac.in`, which has 40 cores. The average times are in microseconds. 


#align(center, table(
  columns: 7,
  align: center,
  [*Lock Type*], [*1*], [*2*], [*4*], [*8*], [*16*], [*32*],
  [Pthread mutex], [27.0], [421.6], [1465.8], [8790.0], [53299.0], [182377.0],
  [Filter lock], [4.4], [957.2], [7792.8], [124026.8], [1106405.0], [7234448.6],
  [Bakery lock], [46.6], [968.0], [6526.4], [39963.2], [247712.4], [1010997.4],
  [Spin lock], [12.8], [411.6], [2530.8], [14879.6], [161287.6], [751527.8],
  [Ticket lock], [13.2], [566.8], [2713.6], [24822.6], [123829.8], [511734.2],
  [Array Q lock], [16.6], [811.2], [3079.2], [22512.0], [88153.2], [684972.2],
))

#image("lock_avg_times.png")

It is evident that filter lock has a very poor performance. This is because for acquiring a lock, a thread has to pass `n` levels, and in each level it has to check all other levels while spinning, making it highly inefficient.