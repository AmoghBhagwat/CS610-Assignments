#include <atomic>
#include <condition_variable>
#include <fstream>
#include <memory>
#include <mutex>
#include <queue>
#include <string>

class Producer {
  private:
    const int mId;
    std::ifstream &mInputFileStream;
    std::queue<std::string> &mBuffer;
    std::mutex &mInputFileMutex;
    std::mutex &mBufferProducerMutex;
    std::mutex &mBufferMutex;
    std::condition_variable &mBufferFreeConditionVariable;
    std::condition_variable &mBufferOccupiedConditionVariable;
    std::atomic<int> &mActiveProducers;

  public:
    Producer(const int id, std::ifstream &inputFileStream,
             std::queue<std::string> &buffer, std::mutex &inputFileMutex,
             std::mutex &bufferProducerMutex, std::mutex &bufferMutex,
             std::condition_variable &bufferFreeConditionVariable,
             std::condition_variable &bufferOccupiedConditionVariable,
             std::atomic<int> &activeProducers)
        : mId(id), mInputFileStream(inputFileStream), mBuffer(buffer),
          mInputFileMutex(inputFileMutex), mBufferProducerMutex(bufferProducerMutex),
          mBufferMutex(bufferMutex), mBufferFreeConditionVariable(bufferFreeConditionVariable),
          mBufferOccupiedConditionVariable(bufferOccupiedConditionVariable), mActiveProducers(activeProducers) {}

    void Run();
};

class Consumer {
  private:
    const int mId;
    std::ofstream &mOutputFileStream;
    std::queue<std::string> &mBuffer;
    std::mutex &mBufferMutex;
    std::condition_variable &mBufferFreeConditionVariable;
    std::condition_variable &mBufferOccupiedConditionVariable;
    std::atomic<int> &mActiveProducers;

  public:
    Consumer(const int id, std::ofstream &outputFileStream,
             std::queue<std::string> &buffer, std::mutex &bufferMutex,
             std::condition_variable &bufferFreeConditionVariable,
             std::condition_variable &bufferOccupiedConditionVariable,
             std::atomic<int> &activeProducers)
        : mId(id), mOutputFileStream(outputFileStream), mBuffer(buffer),
          mBufferMutex(bufferMutex), mBufferFreeConditionVariable(bufferFreeConditionVariable),
          mBufferOccupiedConditionVariable(bufferOccupiedConditionVariable), mActiveProducers(activeProducers) {}

    void Run();
};

struct ProgramArgs {
    std::string mInputFilePath;
    int mProducerThreadsCount;
    int mMinLinesPerThread;
    int mMaxLinesPerThread;
    int mBufferSize;
    std::string mOutputFilePath;
};

bool ParseArguments(int argc, char *argv[]);
void PrintUsage(const char *programName);
