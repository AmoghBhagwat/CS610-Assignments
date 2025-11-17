// Coarse-grained locking implies 1 lock for the whole map
// Fine-grained locking implies 1 lock for each key in the map, which is
// encouraged

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <pthread.h>
#include <queue>
#include <string>
#include <unistd.h>

using std::cerr;
using std::cout;
using std::endl;
using std::ios;

// Max different files
const int MAX_FILES = 10;
const int MAX_SIZE = 10;
const int MAX_THREADS = 10;
int num_threads = 5;

struct t_data {
  uint32_t tid;
};

uint64_t total_lines_processed = 0;
uint64_t total_words_processed = 0;
uint64_t word_count[MAX_THREADS] = {0};

// Shared queue, to be read by producers
std::queue<std::string> shared_pq;
// updates to shared queue
pthread_mutex_t pq_mutex = PTHREAD_MUTEX_INITIALIZER;

// lock var to update to total line and word counters
pthread_mutex_t total_count_mutex = PTHREAD_MUTEX_INITIALIZER;

// each thread read a file and put the tokens in line into std out
void *thread_runner(void *);

void print_usage(char *prog_name) {
  cerr << "usage: " << prog_name << " <producer count> <input file>\n";
  exit(EXIT_FAILURE);
}

void print_counters() {
  for (int id = 0; id < num_threads; ++id) {
    std::cout << "Thread " << id << " counter: " << word_count[id] << '\n';
  }
}

void fill_producer_buffer(std::string &input) {
  std::fstream input_file;
  input_file.open(input, ios::in);
  if (!input_file.is_open()) {
    cerr << "Error opening the top-level input file!" << endl;
    exit(EXIT_FAILURE);
  }

  std::filesystem::path p(input);
  std::string line;
  while (getline(input_file, line)) {
    shared_pq.push(p.parent_path() / line);
  }
}

int thread_count = 0;

int main(int argc, char *argv[]) {
  if (argc != 3) {
    print_usage(argv[0]);
  }

  thread_count = strtol(argv[1], NULL, 10);
  num_threads = thread_count;
  std::string input = argv[2];
  fill_producer_buffer(input);

  pthread_t threads_worker[thread_count];

  int file_count;

  struct t_data *args_array = (struct t_data *)malloc(sizeof(struct t_data) * thread_count);

  for (int i = 0; i < thread_count; i++) {
    args_array[i].tid = i;
    pthread_create(&threads_worker[i], nullptr, thread_runner, (void *)&args_array[i]);
  }

  for (int i = 0; i < thread_count; i++)
    pthread_join(threads_worker[i], NULL);

  print_counters();
  cout << "Total words processed: " << total_words_processed << "\n";
  cout << "Total line processed: " << total_lines_processed << "\n";

  return 0;
}

void *thread_runner(void *th_args) {
  struct t_data *args = (struct t_data *)th_args;
  uint32_t thread_id = args->tid;
  std::fstream input_file;
  std::string fileName;
  std::string line;

  pthread_mutex_lock(&pq_mutex);
  fileName = shared_pq.front();
  shared_pq.pop();
  pthread_mutex_unlock(&pq_mutex);

  input_file.open(fileName.c_str(), ios::in);
  if (!input_file.is_open()) {
    cerr << "Error opening input file from a thread!" << endl;
    exit(EXIT_FAILURE);
  }

  uint64_t lines_processed = 0;
  uint64_t words_processed = 0;

  while (getline(input_file, line)) {
    lines_processed++;
    std::string delimiter = " ";
    size_t pos = 0;
    std::string token;
    while ((pos = line.find(delimiter)) != std::string::npos) {
      token = line.substr(0, pos);
      words_processed++;
      line.erase(0, pos + delimiter.length());
    }
  }

  input_file.close();

  pthread_mutex_lock(&total_count_mutex);
  total_lines_processed += lines_processed;
  total_words_processed += words_processed;
  word_count[thread_id] = words_processed;
  pthread_mutex_unlock(&total_count_mutex);

  pthread_exit(nullptr);
}
