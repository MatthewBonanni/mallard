/**
 * @file test_main.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Test entry point.
 * @version 0.2
 * @date 2024-01-17
 *
 * @copyright Copyright (c) 2024 Matthew Bonanni
 *
 */

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <unistd.h>

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include "comm.h"
#include "scratch.h"
#include "solver.h"

namespace {

/** @brief Failures of a rank other than 0, which prints nothing else. */
class RankFailures : public ::testing::EmptyTestEventListener {
    public:
        void OnTestStart(const ::testing::TestInfo & test) override {
            name = std::string(test.test_suite_name()) + "." + test.name();
        }

        void OnTestPartResult(const ::testing::TestPartResult & result) override {
            if (!result.failed()) return;
            std::cerr << "[rank " << comm::rank() << "] " << name << " "
                      << (result.file_name() ? result.file_name() : "unknown file") << ":" << result.line_number()
                      << ": " << result.summary() << std::endl;
        }

    private:
        std::string name;
};

/**
 * @brief Tests that failed only on other ranks, which rank 0 lists after its
 *        summary, which counts them as passed.
 */
class OtherRankFailures : public ::testing::EmptyTestEventListener {
    public:
        void OnTestEnd(const ::testing::TestInfo & test) override {
            const bool here = test.result()->Failed();
            const std::string name = std::string(test.test_suite_name()) + "." + test.name();
            // A test that failed here may have left early, with the other ranks waiting in one of its collectives
            const std::optional<comm::RankError> first = comm::agree_on_errors(here ? name : "", PATIENCE);
            if (!first) {
                std::cout.flush();
                std::cerr << "[rank " << comm::rank() << "] " << name << " failed here and the other ranks have not "
                          << "finished it after " << PATIENCE << " s, as if waiting in a collective it left: aborting"
                          << std::endl;
                comm::abort(1);
            }
            if (first->rank >= 0 && !here) names.push_back(name);
        }

        void report() const {
            if (!comm::is_root() || names.empty()) return;
            std::cout << "[  FAILED  ] " << names.size()
                      << " tests failed only on other ranks (their [rank N] lines say why):\n";
            for (const auto & name : names) std::cout << "[  FAILED  ] " << name << "\n";
            std::cout << std::flush;
        }

    private:
        static constexpr double PATIENCE = 10.0;
        std::vector<std::string> names;
};

/**
 * @brief Aborts the process when a test runs longer than the limit, naming it: a
 *        test that hangs (a collective some ranks never reach) fails in minutes.
 */
class Watchdog : public ::testing::EmptyTestEventListener {
    public:
        explicit Watchdog(const double limit) {
            // Never freed: the thread outlives the listener, which GoogleTest deletes at exit
            State * s = state;
            std::thread([s, limit] {
                while (true) {
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                    std::lock_guard<std::mutex> lock(s->mutex);
                    if (!s->running || std::chrono::steady_clock::now() - s->start < std::chrono::duration<double>(limit)) {
                        continue;
                    }
                    std::cout.flush();
                    std::cerr << "[rank " << comm::rank() << "] " << s->name << " still running after " << limit
                              << " s (MALLARD_TEST_TIMEOUT): aborting" << std::endl;
                    std::abort();
                }
            }).detach();
        }

        void OnTestStart(const ::testing::TestInfo & test) override {
            std::lock_guard<std::mutex> lock(state->mutex);
            state->name = std::string(test.test_suite_name()) + "." + test.name();
            state->start = std::chrono::steady_clock::now();
            state->running = true;
        }

        void OnTestEnd(const ::testing::TestInfo &) override {
            std::lock_guard<std::mutex> lock(state->mutex);
            state->running = false;
        }

    private:
        struct State {
            std::mutex mutex;
            std::string name;
            std::chrono::steady_clock::time_point start;
            bool running = false;
        };
        State * state = new State;
};

} // namespace

int main(int argc, char** argv) {
    // The help page starts neither MPI nor the device: MPI without its launcher (a singleton) can hang
    for (int i = 1; i < argc; i++) {
        const std::string_view arg = argv[i];
        if (arg == "--help" || arg == "--gtest_help") {
            ::testing::InitGoogleTest(&argc, argv);
            return 0;
        }
    }
    comm::Session session(argc, argv);
    // Tests run in their own directories, so tests that rerun this binary need its absolute path
    std::string self = argv[0];
    if (self.find('/') != std::string::npos) self = std::filesystem::absolute(self).string();
    argv[0] = self.data();
    // A JUnit report per process (ranks, concurrent copies), which the processes tests start do not inherit
    if (const char * dir = std::getenv("MALLARD_TEST_XML")) {
        GTEST_FLAG_SET(output, "xml:" + std::string(dir) + "/" + std::to_string(::getpid()) + ".xml");
        ::unsetenv("MALLARD_TEST_XML");
    }
    ::testing::InitGoogleTest(&argc, argv);
    if (!comm::is_root()) {
        // One report per run: other ranks print only their failures
        auto & listeners = ::testing::UnitTest::GetInstance()->listeners();
        delete listeners.Release(listeners.default_result_printer());
        listeners.Append(new RankFailures);
    }
    if (const char * limit = std::getenv("MALLARD_TEST_TIMEOUT")) {
        ::testing::UnitTest::GetInstance()->listeners().Append(new Watchdog(std::atof(limit)));
    }
    // compute-sanitizer misreports the step graph's kernels (#1076): tools/dev/gpu_runtime_tests.sh checks them kernel by kernel
    if (const char * graphs = std::getenv("MALLARD_TEST_CUDA_GRAPHS"); graphs && std::string_view(graphs) == "off") {
        Solver::set_cuda_graphs_off(true);
    }
    if (!install_scratch_directories()) return 1;
    // Appended last, so called first when a test ends: a failed rank must not enter another listener's collective before
    // the ranks agree
    auto * others = new OtherRankFailures;
    ::testing::UnitTest::GetInstance()->listeners().Append(others);
    Kokkos::initialize(argc, argv);
    const int result = comm::allreduce(int32_t(RUN_ALL_TESTS()), comm::Op::MAX);
    others->report();
    Kokkos::finalize();
    return result;
}
