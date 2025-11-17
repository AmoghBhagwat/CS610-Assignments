#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <pthread.h>
#include <vector>

using std::cerr;
using std::cout;
using std::endl;

using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::duration_cast;
using std::chrono::microseconds;
using std::chrono::milliseconds;

#define N (1e6)
#define NUM_THREADS (1)

// Shared variables
uint64_t var1 = 0, var2 = (N * NUM_THREADS + 1);

// Abstract base class
class LockBase {
public:
  // Pure virtual function
  virtual void acquire(uint16_t tid) = 0;
  virtual void release(uint16_t tid) = 0;
};

typedef struct thr_args {
  uint16_t m_id;
  LockBase *m_lock;
} ThreadArgs;

/** Use pthread mutex to implement lock routines */
class PthreadMutex : public LockBase {
public:
  void acquire(uint16_t tid) override { pthread_mutex_lock(&lock); }
  void release(uint16_t tid) override { pthread_mutex_unlock(&lock); }

private:
  pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
};

class FilterLock : public LockBase {
public:
  void acquire(uint16_t tid) override {
    for (int i = 1; i < NUM_THREADS; i++) {
      level[tid] = i;
      asm volatile("mfence" ::: "memory");
      victim[i] = tid;
      asm volatile("mfence" ::: "memory");
      bool loop = true;
      do {
        loop = false;
        for (int j = 0; j < NUM_THREADS; j++) {
          if (j == tid)
            continue;
          if (level[j] >= i && victim[i] == tid) {
            loop = true;
            asm volatile("pause" ::: "memory");
            break;
          }
        }
      } while (loop);
    }
  }
  void release(uint16_t tid) override { level[tid] = 0; }

  FilterLock() {
    for (int i = 0; i < NUM_THREADS; i++) {
      level[i] = 0;
      victim[i] = -1;
    }
  }

private:
  volatile int level[NUM_THREADS];
  volatile int victim[NUM_THREADS];
};

class BakeryLock : public LockBase {
public:
  void acquire(uint16_t tid) override {
    flag[tid] = true;
    asm volatile("mfence" ::: "memory");
    label[tid] = *std::max_element(label, label + NUM_THREADS) + 1;
    asm volatile("mfence" ::: "memory");

    bool loop = true;
    do {
      loop = false;
      for (int i = 0; i < NUM_THREADS; i++) {
        if (i == tid)
          continue;
        if (flag[i] && (label[i] < label[tid] || (label[i] == label[tid] && i < tid))) {
          loop = true;
          asm volatile("pause" ::: "memory");
          break;
        }
      }
    } while (loop);
  }

  void release(uint16_t tid) override { flag[tid] = false; }

  BakeryLock() {
    for (int i = 0; i < NUM_THREADS; i++) {
      flag[i] = false;
      label[i] = 0;
    }
  }

private:
  volatile bool flag[NUM_THREADS];
  volatile int label[NUM_THREADS];
};

class SpinLock : public LockBase {
public:
  void acquire(uint16_t tid) override {
    while (cmpxchg(&lock, 0, 1)) {
      asm volatile("pause" ::: "memory");
    }
  }

  void release(uint16_t tid) override { lock = 0; }

  SpinLock() { lock = 0; }

private:
  int lock;

  int cmpxchg(int *val, int expected, int newval) {
    asm volatile("lock cmpxchg %2, %0" : "+m"(*val), "+a"(expected) : "r"(newval) : "memory");
    return expected;
  }
};

class TicketLock : public LockBase {
public:
  void acquire(uint16_t tid) override {
    int myTicket = fetchAndAdd(&nextTicket, 1);
    while (serving != myTicket) {      asm volatile("pause" ::: "memory");}
  }
  void release(uint16_t tid) override { serving++; }

  TicketLock() {
    nextTicket = 0;
    serving = 0;
  }

private:
  volatile int nextTicket;
  volatile int serving;

  int fetchAndAdd(volatile int *ptr, int value) {
    asm volatile("lock xaddl %0, %1" : "+r"(value), "+m"(*ptr) : : "memory");
    return value;
  }
};

class ArrayQLock : public LockBase {
public:
  void acquire(uint16_t tid) override {
    lock_data[tid].slot = fetchAndAdd(&tail, 1);
    while (!lock_data[lock_data[tid].slot].flag) {
      asm volatile("pause" ::: "memory");
    }
  }

  void release(uint16_t tid) override {
    int slot = lock_data[tid].slot;
    lock_data[slot].flag = false;
    lock_data[(slot+1) % NUM_THREADS].flag = true;
  }

  ArrayQLock() {
    tail = 0;
    for (int i = 0; i < NUM_THREADS; i++) {
      lock_data[i].flag = false;
      lock_data[i].slot = 0;
    }
    lock_data[0].flag = true;
  }

private:
  struct alignas(64) LockData {
    volatile bool flag;
    volatile int slot;
  };

  int tail;
  LockData lock_data[NUM_THREADS];

  int fetchAndAdd(int *ptr, int value) {
    asm volatile("lock; xaddl %0, %1;" : "+r"(value), "+m"(*ptr) : : "memory");
    return value % NUM_THREADS;
  }
};

/** Estimate the time taken */
std::atomic_uint64_t sync_time{0};

inline void critical_section() {
  var1++;
  var2--;
}

/** Sync threads at the start to maximize contention */
pthread_barrier_t g_barrier;

void *thrBody(void *arguments) {
  ThreadArgs *tmp = static_cast<ThreadArgs *>(arguments);
  if (false) {
    cout << "Thread id: " << tmp->m_id << " starting\n";
  }

  // Wait for all other producer threads to launch before proceeding.
  pthread_barrier_wait(&g_barrier);

  HRTimer start = HR::now();
  for (int i = 0; i < N; i++) {
    tmp->m_lock->acquire(tmp->m_id);
    critical_section();
    tmp->m_lock->release(tmp->m_id);
  }
  HRTimer end = HR::now();
  auto duration = duration_cast<milliseconds>(end - start).count();

  // A barrier is not required here
  sync_time.fetch_add(duration);
  pthread_exit(NULL);
}

int main() {
  int error = pthread_barrier_init(&g_barrier, NULL, NUM_THREADS);
  if (error != 0) {
    cerr << "Error in barrier init.\n";
    exit(EXIT_FAILURE);
  }

  pthread_attr_t attr;
  pthread_attr_init(&attr);
  pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_JOINABLE);

  pthread_t tid[NUM_THREADS];
  ThreadArgs args[NUM_THREADS] = {{0}};

  // Pthread mutex
  LockBase *lock_obj = new PthreadMutex();
  uint16_t i = 0;
  while (i < NUM_THREADS) {
    args[i].m_id = i;
    args[i].m_lock = lock_obj;

    error = pthread_create(&tid[i], &attr, thrBody, (void *)(args + i));
    if (error != 0) {
      cerr << "\nThread cannot be created : " << strerror(error) << "\n";
      exit(EXIT_FAILURE);
    }
    i++;
  }

  i = 0;
  void *status;
  while (i < NUM_THREADS) {
    error = pthread_join(tid[i], &status);
    if (error) {
      cerr << "ERROR: return code from pthread_join() is " << error << "\n";
      exit(EXIT_FAILURE);
    }
    i++;
  }

  assert(var1 == N * NUM_THREADS && var2 == 1);
  // cout << "Var1: " << var1 << "\tVar2: " << var2 << "\n";
  cout << "Pthread mutex: Time taken (us): " << sync_time << "\n";

  // Filter lock
  var1 = 0;
  var2 = (N * NUM_THREADS + 1);
  sync_time.store(0);

  lock_obj = new FilterLock();
  i = 0;
  while (i < NUM_THREADS) {
    args[i].m_id = i;
    args[i].m_lock = lock_obj;

    error = pthread_create(&tid[i], &attr, thrBody, (void *)(args + i));
    if (error != 0) {
      printf("\nThread cannot be created : [%s]", strerror(error));
      exit(EXIT_FAILURE);
    }
    i++;
  }

  i = 0;
  while (i < NUM_THREADS) {
    error = pthread_join(tid[i], &status);
    if (error) {
      printf("ERROR: return code from pthread_join() is %d\n", error);
      exit(EXIT_FAILURE);
    }
    i++;
  }

  // cout << "Var1: " << var1 << "\tVar2: " << var2 << "\n";
  assert(var1 == N * NUM_THREADS && var2 == 1);
  cout << "Filter lock: Time taken (us): " << sync_time << "\n";

  // Bakery lock
  var1 = 0;
  var2 = (N * NUM_THREADS + 1);
  sync_time.store(0);

  lock_obj = new BakeryLock();
  i = 0;
  while (i < NUM_THREADS) {
    args[i].m_id = i;
    args[i].m_lock = lock_obj;

    error = pthread_create(&tid[i], &attr, thrBody, (void *)(args + i));
    if (error != 0) {
      printf("\nThread cannot be created : [%s]", strerror(error));
      exit(EXIT_FAILURE);
    }
    i++;
  }

  i = 0;
  while (i < NUM_THREADS) {
    error = pthread_join(tid[i], &status);
    if (error) {
      printf("ERROR: return code from pthread_join() is %d\n", error);
      exit(EXIT_FAILURE);
    }
    i++;
  }

  // cout << "Var1: " << var1 << "\tVar2: " << var2 << "\n";
  assert(var1 == N * NUM_THREADS && var2 == 1);
  cout << "Bakery lock: Time taken (us): " << sync_time << "\n";

  // Spin lock
  var1 = 0;
  var2 = (N * NUM_THREADS + 1);
  sync_time.store(0);

  lock_obj = new SpinLock();
  i = 0;
  while (i < NUM_THREADS) {
    args[i].m_id = i;
    args[i].m_lock = lock_obj;

    error = pthread_create(&tid[i], &attr, thrBody, (void *)(args + i));
    if (error != 0) {
      printf("\nThread cannot be created : [%s]", strerror(error));
      exit(EXIT_FAILURE);
    }
    i++;
  }

  i = 0;
  while (i < NUM_THREADS) {
    error = pthread_join(tid[i], &status);
    if (error) {
      printf("ERROR: return code from pthread_join() is %d\n", error);
      exit(EXIT_FAILURE);
    }
    i++;
  }

  // cout << "Var1: " << var1 << "\tVar2: " << var2 << "\n";
  assert(var1 == N * NUM_THREADS && var2 == 1);
  cout << "Spin lock: Time taken (us): " << sync_time << "\n";

  // Ticket lock
  var1 = 0;
  var2 = (N * NUM_THREADS + 1);
  sync_time.store(0);

  lock_obj = new TicketLock();
  i = 0;
  while (i < NUM_THREADS) {
    args[i].m_id = i;
    args[i].m_lock = lock_obj;

    error = pthread_create(&tid[i], &attr, thrBody, (void *)(args + i));
    if (error != 0) {
      printf("\nThread cannot be created : [%s]", strerror(error));
      exit(EXIT_FAILURE);
    }
    i++;
  }

  i = 0;
  while (i < NUM_THREADS) {
    error = pthread_join(tid[i], &status);
    if (error) {
      printf("ERROR: return code from pthread_join() is %d\n", error);
      exit(EXIT_FAILURE);
    }
    i++;
  }

  // cout << "Var1: " << var1 << "\tVar2: " << var2 << "\n";
  assert(var1 == N * NUM_THREADS && var2 == 1);
  cout << "Ticket lock: Time taken (us): " << sync_time << "\n";

  // Array Q lock
  var1 = 0;
  var2 = (N * NUM_THREADS + 1);
  sync_time.store(0);

  lock_obj = new ArrayQLock();
  i = 0;
  while (i < NUM_THREADS) {
    args[i].m_id = i;
    args[i].m_lock = lock_obj;

    error = pthread_create(&tid[i], &attr, thrBody, (void *)(args + i));
    if (error != 0) {
      printf("\nThread cannot be created : [%s]", strerror(error));
      exit(EXIT_FAILURE);
    }
    i++;
  }

  i = 0;
  while (i < NUM_THREADS) {
    error = pthread_join(tid[i], &status);
    if (error) {
      printf("ERROR: return code from pthread_join() is %d\n", error);
      exit(EXIT_FAILURE);
    }
    i++;
  }

  // cout << "Var1: " << var1 << "\tVar2: " << var2 << "\n";
  assert(var1 == N * NUM_THREADS && var2 == 1);
  cout << "Array Q lock: Time taken (us): " << sync_time << "\n";

  pthread_barrier_destroy(&g_barrier);
  pthread_attr_destroy(&attr);

  pthread_exit(NULL);
  
  return 0;
}
