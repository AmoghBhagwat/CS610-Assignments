#include "220288.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <mutex>
#include <queue>
#include <random>
#include <thread>

ProgramArgs args;
std::uniform_int_distribution<int> lineCountDist;
std::default_random_engine gen;

void Producer::Run() {
    std::cout << "Producer " << mId << " started." << std::endl;
    mActiveProducers++;
    while (true) {
        std::vector<std::string> lines;

        // read from input file
        {
            std::lock_guard<std::mutex> inputFileLock(mInputFileMutex);
            std::string line;
            int linesToRead = lineCountDist(gen);

            for (int i = 0; i < linesToRead; i++) {
                if (std::getline(mInputFileStream, line)) {
                    lines.push_back(line);
                } else {
                    break;
                }
            }
        }

        if (lines.empty()) {
            break;
        }

        // write to shared buffer
        {
            std::lock_guard<std::mutex> bufferWriteLock(mBufferProducerMutex);
            int index = 0;
            while (index < lines.size()) {
                std::unique_lock<std::mutex> bufferLock(mBufferMutex);
                mBufferFreeConditionVariable.wait(bufferLock, [&] {
                    return mBuffer.size() < args.mBufferSize;
                });

                int freeSpace = args.mBufferSize - mBuffer.size();
                for (; index < std::min(index + freeSpace, (int)lines.size());
                     index++) {
                    mBuffer.push(lines[index]);
                }
                mBufferOccupiedConditionVariable.notify_all();
            }
        }
    }
    std::cout << "Producer " << mId << " finished." << std::endl;
    mActiveProducers--;
    mBufferOccupiedConditionVariable.notify_all();
}

void Consumer::Run() {
    std::cout << "Consumer " << mId << " started." << std::endl;
    while (true) {
        std::unique_lock<std::mutex> bufferLock(mBufferMutex);
        std::vector<std::string> lines;

        // read from shared buffer
        mBufferOccupiedConditionVariable.wait(bufferLock, [&] {
            return !mBuffer.empty() || (mActiveProducers == 0);
        });
        if (mActiveProducers == 0 && mBuffer.empty()) {
            break;
        }

        while (!mBuffer.empty()) {
            lines.push_back(mBuffer.front());
            mBuffer.pop();
        }
        mBufferFreeConditionVariable.notify_all();

        // write to output file
        for (const auto &line : lines) {
            mOutputFileStream << line << std::endl;
        }
    }
}

int main(int argc, char *argv[]) {
    if (!ParseArguments(argc, argv)) {
        PrintUsage(argv[0]);
        return 1;
    }

    std::cout << "Starting program with parameters:" << std::endl;
    std::cout << "Input file: " << args.mInputFilePath << std::endl;
    std::cout << "Producer threads: " << args.mProducerThreadsCount
              << std::endl;
    std::cout << "Lines per thread: " << args.mMinLinesPerThread << "-"
              << args.mMaxLinesPerThread << std::endl;
    std::cout << "Buffer size: " << args.mBufferSize << std::endl;
    std::cout << "Output file: " << args.mOutputFilePath << std::endl;
    std::cout << std::endl;

    std::ifstream inputFile(args.mInputFilePath);
    std::ofstream outputFile(args.mOutputFilePath);
    std::queue<std::string> buffer;

    std::mutex inputFileMutex;
    std::mutex bufferProducerMutex;
    std::mutex bufferMutex;
    std::condition_variable bufferFreeConditionVariable;
    std::condition_variable bufferOccupiedConditionVariable;

    std::vector<std::thread> producers;
    std::vector<std::thread> consumers;
    std::atomic<int> activeProducers(0);

    lineCountDist = std::uniform_int_distribution<int>(args.mMinLinesPerThread, args.mMaxLinesPerThread);

    for (int i = 0; i < args.mProducerThreadsCount; i++) {
        producers.emplace_back([&]() {
            Producer producer(i, inputFile, buffer,
                              inputFileMutex, bufferProducerMutex, bufferMutex,
                              bufferFreeConditionVariable, bufferOccupiedConditionVariable, activeProducers);
            producer.Run();
        });
    }

    for (int i = 0; i < std::max(1, args.mProducerThreadsCount / 2); i++) {
        consumers.emplace_back([&]() {
            Consumer consumer(i, outputFile, buffer, bufferMutex, bufferFreeConditionVariable, bufferOccupiedConditionVariable, activeProducers);
            consumer.Run();
        });
    }

    // start all producers and consumers
    for (auto &producer : producers) {
        producer.join();
    }

    for (auto &consumer : consumers) {
        consumer.join();
    }

    return 0;
}

bool ParseArguments(int argc, char *argv[]) {
    if (argc != 7) {
        return false;
    }

    try {
        args.mInputFilePath = argv[1];
        args.mProducerThreadsCount = std::stoi(argv[2]);
        args.mMinLinesPerThread = std::stoi(argv[3]);
        args.mMaxLinesPerThread = std::stoi(argv[4]);
        args.mBufferSize = std::stoi(argv[5]);
        args.mOutputFilePath = argv[6];

        // Validate arguments
        if (args.mProducerThreadsCount <= 0) {
            std::cerr << "Error: Number of producer threads must be positive"
                      << std::endl;
            return false;
        }

        if (args.mMinLinesPerThread <= 0 || args.mMaxLinesPerThread <= 0) {
            std::cerr << "Error: Minimum and maximum lines per thread must be "
                         "positive"
                      << std::endl;
            return false;
        }

        if (args.mMinLinesPerThread > args.mMaxLinesPerThread) {
            std::cerr << "Error: Minimum lines per thread cannot be greater "
                         "than maximum"
                      << std::endl;
            return false;
        }

        if (args.mBufferSize <= 0) {
            std::cerr << "Error: Buffer size must be positive" << std::endl;
            return false;
        }

    } catch (const std::exception &e) {
        std::cerr << "Error parsing arguments: " << e.what() << std::endl;
        return false;
    }

    return true;
}

void PrintUsage(const char *programName) {
    std::cout << "Usage: " << programName
              << " <input_file> <num_threads> <min_lines> <max_lines> "
                 "<buffer_size> <output_file>"
              << std::endl;
    std::cout << "Arguments:" << std::endl;
    std::cout << "  input_file: Absolute path to input file (R)" << std::endl;
    std::cout << "  num_threads: Number of producer threads (T)" << std::endl;
    std::cout << "  min_lines: Minimum lines each thread reads (Lmin)"
              << std::endl;
    std::cout << "  max_lines: Maximum lines each thread reads (Lmax)"
              << std::endl;
    std::cout << "  buffer_size: Size of shared buffer in lines (M)"
              << std::endl;
    std::cout << "  output_file: Path to output file (W)" << std::endl;
}
