/**
 * @file run_control_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Run control: requests acted on at step boundaries on every rank,
 *        runtime settings, divergence, the control socket, and the solver
 *        driven by signals and `mallard ctl` as a separate process.
 * @version 0.1
 * @date 2026-10-15
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iterator>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include "comm.h"
#include "data_paths.h"
#include "device_comm.h"
#include "json.h"
#include "run_control.h"
#include "scratch.h"
#include "solver.h"
#include "test_fixtures.h"

extern char ** environ;

namespace {

namespace fs = std::filesystem;

std::string case_input(const std::string & dir, const std::string & run, uint64_t restart_interval) {
    std::ostringstream s;
    s << "[run]\n" << run
      << "[mesh]\ntype = \"cartesian_tri\"\nNx = 12\nNy = 10\nLx = 1.0\nLy = 1.0\n"
      << "[initialize]\ntype = \"analytical\"\n"
      << "rho = \"1.0 + (x < 0.4 ? 1.0 : 0.0)\"\nu = [\"0.2\", \"0.1\"]\np = \"x < 0.4 ? 2.0 : 1.0\"\n"
      << "[[boundaries]]\nname = \"left\"\ntype = \"outlet_extrapolation\"\n"
      << "[[boundaries]]\nname = \"right\"\ntype = \"outlet_extrapolation\"\n"
      << "[[boundaries]]\nname = \"top\"\ntype = \"symmetry\"\n"
      << "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_adiabatic\"\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n"
      << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n"
      << "[[write_data]]\nprefix = \"" << dir << "/restart\"\nformat = \"restart\"\ninterval = " << restart_interval << "\n";
    return s.str();
}

/**
 * @brief A directory of the test's scratch directory, shared by all ranks.
 *        Relative, so the control socket's path stays within its length limit.
 */
std::string fresh_dir(const std::string & name) {
    if (comm::is_root()) fs::create_directories(name);
    comm::barrier();
    return name;
}

/** @brief The input with its run log in dir. */
std::string logged(std::string input, const std::string & dir) {
    const std::string section = "[output]\n";
    return input.insert(input.find(section) + section.size(), "run_log = \"" + dir + "/mallard.jsonl\"\n");
}

/** @brief The end record of the run log in dir (null if there is none). */
json::Value end_record(const std::string & dir) {
    json::Value end;
    std::ifstream in(dir + "/mallard.jsonl");
    for (std::string line; std::getline(in, line);) {
        json::Value v = json::parse(line);
        if (v["type"].string == "end") end = v;
    }
    return end;
}

std::string restart_file(const std::string & dir, uint64_t step) {
    std::ostringstream s;
    s << dir << "/restart_" << std::setw(6) << std::setfill('0') << step << ".restart";
    return s.str();
}

std::vector<rtype> owned_state(Solver & solver) {
    solver.copy_device_to_host();
    std::vector<rtype> U;
    for (uint32_t i = 0; i < solver.get_mesh()->n_owned(); i++) {
        for (uint8_t v = 0; v < N_CONSERVATIVE; v++) U.push_back(solver.h_conservatives(i, v));
    }
    return U;
}

/** @brief The state after n steps, straight through, and resumed from a restart file. */
void expect_restart_continues_exactly(const std::string & dir, const std::string & file, uint64_t n,
                                      const std::function<std::string(std::string)> & edit = {}) {
    const auto edited = [&](std::string input) { return edit ? edit(std::move(input)) : input; };
    Solver straight;
    straight.init(parse_toml(edited(case_input(dir + "/straight", "n_steps = " + std::to_string(n) + "\ncfl = 0.25\n", 1000))));
    straight.run();
    Solver resumed;
    std::string input = case_input(dir + "/resumed", "n_steps = " + std::to_string(n) + "\ncfl = 0.25\n", 1000);
    const size_t begin = input.find("type = \"analytical\""), end = input.find("[[boundaries]]");
    input.replace(begin, end - begin, "type = \"restart\"\nfile = \"" + file + "\"\n");
    resumed.init(parse_toml(edited(input)));
    resumed.run();
    EXPECT_EQ(resumed.get_step(), straight.get_step());
    EXPECT_EQ(resumed.get_time(), straight.get_time());
    EXPECT_EQ(owned_state(resumed), owned_state(straight));
}

void clear_requests() {
    run_control::clear(run_control::CHECKPOINT | run_control::STOP);
    run_control::take_commands();
}

} // namespace

TEST(RunControlTest, CheckpointRequestWritesARestartAfterTheNextStepAndTheRunContinues) {
    const std::string dir = fresh_dir("checkpoint");
    clear_requests();
    Solver solver;
    solver.init(parse_toml(case_input(dir, "n_steps = 6\ncfl = 0.25\n", 1000)));
    run_control::request(run_control::CHECKPOINT);
    EXPECT_EQ(solver.run(), 0);
    EXPECT_EQ(solver.get_step(), 6u);
    EXPECT_EQ(run_control::pending(), 0);
    ASSERT_TRUE(fs::exists(restart_file(dir, 1)));
    EXPECT_EQ(read_restart(restart_file(dir, 1)).step, 1u);
    expect_restart_continues_exactly(dir, restart_file(dir, 1), 6);
}

TEST(RunControlTest, CheckpointOfAnErrorControlledRunResumesExactly) {
    // The checkpoint carries the controller's state, as the scheduled restarts do
    const std::string dir = fresh_dir("checkpoint_error_control");
    const auto controlled = [](std::string input) {
        const std::string ssprk3 = "time_integrator = \"SSPRK3\"\n";
        input.replace(input.find(ssprk3), ssprk3.size(),
                      "time_integrator = \"RDPK3Sp35\"\n[numerics.error_control]\ntolerance = 1e-3\n");
        return input;
    };
    clear_requests();
    Solver solver;
    solver.init(parse_toml(controlled(case_input(dir, "n_steps = 6\ncfl = 0.25\n", 1000))));
    run_control::request(run_control::CHECKPOINT);
    EXPECT_EQ(solver.run(), 0);
    ASSERT_TRUE(fs::exists(restart_file(dir, 1)));
    expect_restart_continues_exactly(dir, restart_file(dir, 1), 6, controlled);
}

TEST(RunControlTest, StopRequestEndsTheRunAfterTheNextStepWithARestart) {
    const std::string dir = fresh_dir("stop");
    clear_requests();
    Solver solver;
    solver.init(parse_toml(logged(case_input(dir, "n_steps = 50\ncfl = 0.25\n", 1000), dir)));
    run_control::request(run_control::STOP);
    EXPECT_EQ(solver.run(), EXIT_STOPPED);
    EXPECT_EQ(solver.get_step(), 1u);
    EXPECT_EQ(run_control::pending(), 0);
    ASSERT_TRUE(fs::exists(restart_file(dir, 1)));
    if (comm::is_root()) {
        const json::Value end = end_record(dir);
        EXPECT_EQ(end["outcome"].string, "stopped");
        EXPECT_EQ(end["last_restart"]["path"].string, restart_file(dir, 1));
    }
    expect_restart_continues_exactly(dir, restart_file(dir, 1), 5);
}

TEST(RunControlTest, UndistributedSolverStopsAloneOnTheRankAsked) {
    // Every rank runs the whole mesh on its own; only rank 0 is asked to stop
    const std::string dir = (rank_scratch_dir() / "undistributed_stop").string();
    fs::create_directories(dir);
    clear_requests();
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(logged(case_input(dir, "n_steps = 8\ncfl = 0.25\ncontrol_socket = false\n", 1000), dir)));
    const bool asked = comm::is_root();
    if (asked) run_control::request(run_control::STOP);
    EXPECT_EQ(solver.run(), asked ? EXIT_STOPPED : 0);
    EXPECT_EQ(solver.get_step(), asked ? 1u : 8u);
    EXPECT_EQ(run_control::pending(), 0);
}

TEST(RunControlTest, CommandsChangeRuntimeSettingsAtTheNextStep) {
    const std::string dir = fresh_dir("set");
    clear_requests();
    Solver solver;
    solver.init(parse_toml(case_input(dir, "n_steps = 50\ncfl = 0.25\n", 1000)));
    run_control::submit("set n_steps=7 write_data.0.interval=3 cfl=0.5");
    EXPECT_EQ(solver.run(), 0);
    EXPECT_EQ(solver.get_step(), 7u);
    // On every rank: a request left pending would reach the next run
    EXPECT_EQ(run_control::pending(), 0);
    for (uint64_t step : {3u, 6u}) EXPECT_TRUE(fs::exists(restart_file(dir, step))) << step;
    EXPECT_FALSE(fs::exists(restart_file(dir, 4)));
}

TEST(RunControlTest, SettingsOutsideTheRuntimeSafeSetAreRejected) {
    const std::string dir = fresh_dir("reject");
    Solver solver;
    solver.init(parse_toml(case_input(dir, "n_steps = 5\ncfl = 0.25\n", 1000)));
    const auto [cfl_ok, cfl_why] = solver.apply_setting("cfl", "0.5");
    EXPECT_FALSE(cfl_ok);
    EXPECT_NE(cfl_why.find("cannot be changed"), std::string::npos) << cfl_why;
    EXPECT_FALSE(solver.apply_setting("n_steps", "-3").first);
    EXPECT_FALSE(solver.apply_setting("write_data.flow.interval", "3").first);
    EXPECT_FALSE(solver.apply_setting("probes.p.interval", "3").first);
    EXPECT_FALSE(solver.apply_setting("integrals.interval", "3").first);
    // The only stop condition cannot be removed
    EXPECT_FALSE(solver.apply_setting("n_steps", "0").first);
    EXPECT_FALSE(solver.apply_setting("t_stop", "10mm").first);
    EXPECT_TRUE(solver.apply_setting("t_stop", "10ms").first);
    EXPECT_TRUE(solver.apply_setting("n_steps", "0").first);
    solver.run();
    EXPECT_NEAR(double(solver.get_time()), 0.01, 1e-6);
}

TEST(RunControlTest, SetFileChangesSettingsAndTheRunLogAnswersIt) {
    const std::string dir = fresh_dir("set_file");
    clear_requests();
    Solver solver;
    solver.init(parse_toml(logged(case_input(dir, "n_steps = 50\ncfl = 0.25\ncontrol_socket = false\n", 1000), dir)));
    // Control files are off by default; control_file_interval is a setting like the others
    ASSERT_TRUE(solver.apply_setting("control_file_interval", "1").first);
    if (comm::is_root()) {
        std::ofstream("SET") << "# from a GUI\nn_steps = 20\n\nwrite_data.0.interval = \"8\"  # restarts\n"
                                "cfl = 0.5\nt_wall_stop = 2 h\n";
    }
    comm::barrier();
    EXPECT_EQ(solver.run(), 0);
    EXPECT_EQ(solver.get_step(), 20u);
    EXPECT_EQ(run_control::pending(), 0);
    for (uint64_t step : {8u, 16u}) EXPECT_TRUE(fs::exists(restart_file(dir, step))) << step;
    EXPECT_FALSE(fs::exists(restart_file(dir, 12)));
    if (!comm::is_root()) return;
    EXPECT_FALSE(fs::exists("SET"));
    std::vector<std::string> settings;
    std::string refused;
    std::ifstream in(dir + "/mallard.jsonl");
    for (std::string line; std::getline(in, line);) {
        const json::Value v = json::parse(line);
        if (v["type"].string == "event" && v["kind"].string == "set") {
            EXPECT_EQ(v["source"].string, "SET file");
            settings.push_back(v["setting"].string);
        }
        if (v["type"].string == "warning" && v["code"].string == "W-SET-REFUSED") refused += v["message"].string;
    }
    EXPECT_EQ(settings, (std::vector<std::string>{"n_steps=20", "write_data.0.interval=8", "t_wall_stop=2h"}));
    EXPECT_NE(refused.find("cfl: cannot be changed"), std::string::npos) << refused;
}

TEST(RunControlTest, ProbeIntervalsChangeOnlyInTheirOwnKind) {
    const std::string dir = fresh_dir("probe_set");
    clear_requests();
    Solver solver;
    solver.init(parse_toml(case_input(dir, "n_steps = 5\ncfl = 0.25\n", 1000) +
                           "[[probes]]\nname = \"mid\"\nfields = [\"P\"]\npoint = [0.5, 0.5]\n"
                           "time_interval = 0.1\nfile = \"" + dir + "/mid.csv\"\n"));
    EXPECT_FALSE(solver.apply_setting("probes.mid.interval", "3").first);
    EXPECT_FALSE(solver.apply_setting("probes.other.time_interval", "0.05").first);
    EXPECT_TRUE(solver.apply_setting("probes.mid.time_interval", "50ms").first);
}

TEST(RunControlTest, DivergenceReportsTheCellAndWritesTheLastValidState) {
    const std::string dir = fresh_dir("diverge");
    Solver solver;
    solver.init(parse_toml(logged(case_input(dir, "n_steps = 500\ndt = 0.04\n", 1000), dir)));
    std::string message;
    try {
        solver.run();
    } catch (const std::runtime_error & e) {
        message = e.what();
    }
    std::smatch m;
    ASSERT_TRUE(std::regex_search(message, m, std::regex("diverged at step ([0-9]+).*: ([0-9,]+) cells? ha")))
        << message;
    const uint64_t bad = std::stoull(m[1]);
    EXPECT_GT(bad, 1u);
    EXPECT_TRUE(std::regex_search(message, std::regex("(RHO|RHOU_X|RHOU_Y|RHOE|P) = \\S+ in cell [0-9]+ at \\(")))
        << message;
    const std::string last = restart_file(dir, bad - 1);
    EXPECT_NE(message.find("last valid state (step " + std::to_string(bad - 1)), std::string::npos) << message;
    EXPECT_NE(message.find("Most likely cause: time step too large"), std::string::npos) << message;
    EXPECT_NE(message.find("lower run.dt below"), std::string::npos) << message;
    EXPECT_NE(message.find("docs/guide/running.md#divergence"), std::string::npos) << message;
    ASSERT_TRUE(fs::exists(last)) << message;
    const RestartData restart = read_restart(last);
    EXPECT_EQ(restart.step, bad - 1);
    for (const auto & field : restart.fields) {
        for (rtype v : field) ASSERT_TRUE(std::isfinite(double(v)));
    }
    if (!comm::is_root()) return;
    const json::Value end = end_record(dir);
    ASSERT_TRUE(end.has("outcome")) << "no end record";
    EXPECT_EQ(end["outcome"].string, "diverged");
    EXPECT_EQ(end["reason"].string, message);
    EXPECT_EQ(end["last_restart"]["step"].number, double(bad - 1));
    EXPECT_EQ(end["last_restart"]["path"].string, last);
}

TEST(RunControlTest, WallTimeLimitStopsEveryRankAfterTheSameStep) {
    const std::string dir = fresh_dir("wall_time");
    clear_requests();
    Solver solver;
    // Reached before the first step on every rank, acted on after it
    solver.init(parse_toml(logged(case_input(dir, "n_steps = 50\ncfl = 0.25\nt_wall_stop = 1e-9\n", 1000), dir)));
    EXPECT_EQ(solver.run(), 0);
    EXPECT_EQ(solver.get_step(), 1u);
    EXPECT_EQ(run_control::pending(), 0);
    if (!comm::is_root()) return;
    const json::Value end = end_record(dir);
    ASSERT_TRUE(end.has("outcome")) << "no end record";
    EXPECT_EQ(end["outcome"].string, "wall_time_limit");
    EXPECT_FALSE(end.has("cause"));
    EXPECT_EQ(end["step"].number, 1);
}

TEST(RunControlTest, ControlSocketIsPrivateAnswersStatusAndQueuesCommands) {
    if (!comm::is_root()) GTEST_SKIP() << "the socket is rank 0's";
    const std::string dir = ".";
    clear_requests();
    {
        // A socket left by a run that died is replaced
        const int stale = socket(AF_UNIX, SOCK_STREAM, 0);
        sockaddr_un address {};
        address.sun_family = AF_UNIX;
        std::strcpy(address.sun_path, run_control::SOCKET_NAME);
        ASSERT_EQ(bind(stale, reinterpret_cast<const sockaddr *>(&address), sizeof(address)), 0);
        close(stale);
    }
    {
        run_control::Server server;
        ASSERT_TRUE(server.start());
        struct stat info {};
        ASSERT_EQ(stat(run_control::SOCKET_NAME, &info), 0);
        EXPECT_EQ(info.st_mode & 0777, 0600u);
        run_control::Server second;
        EXPECT_FALSE(second.start());

        EXPECT_EQ(run_control::send(dir, "status"), "state: starting\n");
        run_control::Status status;
        status.run.step = 42;
        status.monitors = {{"min_p", "0.5"}};
        status.triggers = {{"trigger hot", "armed"}};
        run_control::publish(status);
        const std::string text = run_control::send(dir, "status");
        EXPECT_NE(text.find("step: 42\n"), std::string::npos) << text;
        EXPECT_NE(text.find("min_p: 0.5\n"), std::string::npos) << text;
        EXPECT_NE(text.find("trigger hot: armed\n"), std::string::npos) << text;
        EXPECT_EQ(run_control::send(dir, "frobnicate").rfind("error", 0), 0u);

        std::string answer;
        std::thread client([&] { answer = run_control::send(dir, "checkpoint"); });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!(run_control::pending() & run_control::COMMAND) && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        auto commands = run_control::take_commands();
        ASSERT_EQ(commands.size(), 1u);
        EXPECT_EQ(commands[0].text, "checkpoint");
        run_control::reply(commands[0], "done");
        client.join();
        EXPECT_EQ(answer, "done\n");
    }
    EXPECT_FALSE(fs::exists(run_control::SOCKET_NAME));
}

namespace {

/** @brief Runs body in a forked child and returns its exit status, or 128 + the signal that ended it. */
int in_child(const std::function<int()> & body) {
    const pid_t pid = fork();
    if (pid == 0) _exit(body());
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

} // namespace

TEST(RunControlTest, StopSignalsAreDeferredWhileRunningAndASecondInterruptEndsAtOnce) {
    if (comm::size() > 1) GTEST_SKIP() << "forks";
    // Before the time loop, there is nothing to save
    EXPECT_EQ(in_child([] {
        run_control::install_signal_handlers();
        raise(SIGTERM);
        return 0;
    }), 128 + SIGTERM);
    EXPECT_EQ(in_child([] {
        run_control::install_signal_handlers();
        run_control::clear(run_control::STOP | run_control::CHECKPOINT);
        run_control::set_accepting(true);
        raise(SIGTERM);
        raise(SIGUSR1);
        const bool deferred = run_control::pending() == (run_control::STOP | run_control::CHECKPOINT) &&
                              run_control::stop_signal() == SIGTERM;
        return deferred ? 0 : 1;
    }), 0);
    // A library that takes a signal over during setup loses it when the loop starts
    EXPECT_EQ(in_child([] {
        run_control::install_signal_handlers();
        run_control::clear(run_control::STOP | run_control::CHECKPOINT);
        signal(SIGUSR1, SIG_DFL);
        run_control::set_accepting(true);
        raise(SIGUSR1);
        return run_control::pending() == run_control::CHECKPOINT ? 0 : 1;
    }), 0);
    EXPECT_EQ(in_child([] {
        run_control::install_signal_handlers();
        run_control::set_accepting(true);
        raise(SIGINT);
        if (!(run_control::pending() & run_control::STOP)) return 1;
        raise(SIGINT);
        return 2;
    }), 128 + SIGINT);
}

TEST(MPITest, RequestsOfAnyRankStopEveryRankAfterTheSameStep) {
    const std::string dir = fresh_dir("mpi_stop");
    clear_requests();
    Solver solver;
    solver.init(parse_toml(case_input(dir, "n_steps = 50\ncfl = 0.25\n", 1000)));
    if (comm::rank() == comm::size() - 1) run_control::request(run_control::STOP | run_control::CHECKPOINT);
    EXPECT_EQ(solver.run(), EXIT_STOPPED);
    EXPECT_EQ(comm::allreduce(solver.get_step(), comm::Op::MAX), 1u);
    EXPECT_EQ(comm::allreduce(solver.get_step(), comm::Op::MIN), 1u);
    EXPECT_EQ(run_control::pending(), 0);
    EXPECT_EQ(read_restart(restart_file(dir, 1)).step, 1u);
}

TEST(MPITest, CommandsOfRankZeroReachEveryRank) {
    const std::string dir = fresh_dir("mpi_set");
    clear_requests();
    Solver solver;
    solver.init(parse_toml(case_input(dir, "n_steps = 50\ncfl = 0.25\n", 1000)));
    if (comm::is_root()) run_control::submit("set n_steps=4 write_data.0.interval=2");
    EXPECT_EQ(solver.run(), 0);
    EXPECT_EQ(comm::allreduce(solver.get_step(), comm::Op::MAX), 4u);
    EXPECT_EQ(comm::allreduce(solver.get_step(), comm::Op::MIN), 4u);
    EXPECT_TRUE(fs::exists(restart_file(dir, 2)));
}

TEST(MPITest, DivergenceIsReportedAlikeOnEveryRank) {
    const std::string dir = fresh_dir("mpi_diverge");
    Solver solver;
    solver.init(parse_toml(case_input(dir, "n_steps = 500\ndt = 0.04\n", 1000)));
    std::string message;
    try {
        solver.run();
    } catch (const std::runtime_error & e) {
        message = e.what();
    }
    ASSERT_NE(message.find("diverged at step"), std::string::npos) << message;
    std::string root = message;
    root = comm::broadcast(root);
    EXPECT_EQ(message, root);
}

namespace {

#ifdef MALLARD_EXECUTABLE

/** @brief Environment without the variables of the MPI launcher this test may run under. */
std::vector<std::string> child_environment() {
    std::vector<std::string> env;
    for (char ** e = environ; *e; e++) {
        const std::string var = *e;
        bool launcher = false;
        for (const char * prefix : {"OMPI_", "PMIX_", "PRTE_", "PMI_", "HYDRA_", "MPIR_", "I_MPI_"}) {
            launcher = launcher || var.rfind(prefix, 0) == 0;
        }
        if (!launcher) env.push_back(var);
    }
    if (geteuid() == 0) {
        env.push_back("OMPI_ALLOW_RUN_AS_ROOT=1");
        env.push_back("OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1");
    }
    return env;
}

/** @brief Starts the command in dir with its output in dir/run.log. */
pid_t spawn(const std::vector<std::string> & args, const std::string & dir) {
    std::vector<std::string> env = child_environment();
    std::vector<char *> argv, envp;
    for (const auto & a : args) argv.push_back(const_cast<char *>(a.c_str()));
    for (const auto & e : env) envp.push_back(const_cast<char *>(e.c_str()));
    argv.push_back(nullptr);
    envp.push_back(nullptr);
    const std::string log = dir + "/run.log";
    const pid_t pid = fork();
    if (pid == 0) {
        setpgid(0, 0);
        const int fd = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0 || chdir(dir.c_str()) != 0) _exit(126);
        dup2(fd, 1);
        dup2(fd, 2);
        execve(argv[0], argv.data(), envp.data());
        _exit(127);
    }
    return pid;
}

std::string read_text(const std::string & path) {
    std::ifstream in(path);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

/** @brief Waits for the process to end: its exit status, 128 + signal, or -1 (killed after the timeout). */
int wait_exit(pid_t pid, double seconds) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    int status = 0;
    while (waitpid(pid, &status, WNOHANG) == 0) {
        if (std::chrono::steady_clock::now() > deadline) {
            kill(-pid, SIGKILL);
            waitpid(pid, &status, 0);
            return -1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

bool wait_until(const std::function<bool()> & done, double seconds = 120.0) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (!done()) {
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return true;
}

std::string status_of(const std::string & dir) {
    try {
        return run_control::send(dir, "status");
    } catch (const std::exception &) {
        return "";
    }
}

uint64_t status_step(const std::string & text) {
    std::smatch m;
    return std::regex_search(text, m, std::regex("step: ([0-9]+)")) ? std::stoull(m[1]) : 0;
}

std::vector<std::string> restart_files(const std::string & dir) {
    std::vector<std::string> files;
    for (const auto & entry : fs::directory_iterator(dir)) {
        if (entry.path().extension() == ".restart") files.push_back(entry.path().string());
    }
    std::sort(files.begin(), files.end());
    return files;
}

/** @brief Starts a long run in a fresh directory and waits until it answers on its socket. */
pid_t start_run(const std::string & dir, int ranks) {
    std::string input = case_input(".", "n_steps = 100000000\nt_wall_stop = 300\ncfl = 0.25\n", 100000000);
    // The ranks may share one GPU, which NCCL refuses
    if (comm::nccl_available() && ranks > 1) input += "[parallel]\nhalo_exchange = \"mpi\"\n";
    std::ofstream(dir + "/input.toml") << input;
    std::vector<std::string> args;
#ifdef MALLARD_MPIEXEC
    // An MPI library need not start a process without its launcher (a singleton)
    args = {MALLARD_MPIEXEC, "-n", std::to_string(ranks)};
#ifdef MALLARD_MPIEXEC_OPEN_MPI
    args.push_back("--oversubscribe");
#endif
#endif
    args.insert(args.end(), {mallard_executable(), "-i", "input.toml"});
    const pid_t pid = spawn(args, dir);
    int status = 0;
    pid_t ended = 0;
    const bool up = wait_until([&] {
        ended = waitpid(pid, &status, WNOHANG);
        return ended != 0 || status_step(status_of(dir)) > 2;
    });
    EXPECT_TRUE(up && ended == 0) << (ended == 0 ? "no status after 120 s" : "ended with status " + std::to_string(status))
                                  << "\n" << read_text(dir + "/run.log");
    return pid;
}

void signals_checkpoint_and_stop(const std::string & name, int ranks, int stop_signal) {
    const std::string dir = fresh_dir(name);
    const pid_t pid = start_run(dir, ranks);
    const size_t before = restart_files(dir).size();  // the one of step 0
    ASSERT_EQ(kill(pid, SIGUSR1), 0);
    ASSERT_TRUE(wait_until([&] { return restart_files(dir).size() > before; })) << read_text(dir + "/run.log");
    const std::string checkpoint = restart_files(dir).back();
    const uint64_t checkpoint_step = read_restart(checkpoint).step;
    EXPECT_GT(status_step(status_of(dir)), 0u);
    ASSERT_EQ(kill(pid, stop_signal), 0);
    EXPECT_EQ(wait_exit(pid, 120.0), EXIT_STOPPED) << read_text(dir + "/run.log");
    const std::string log = read_text(dir + "/run.log");
    EXPECT_NE(log.find(run_control::signal_name(stop_signal) + " received"), std::string::npos) << log;
    const std::string last = restart_files(dir).back();
    const json::Value end = end_record(dir);
    ASSERT_TRUE(end.has("outcome")) << "no end record\n" << log;
    EXPECT_EQ(end["outcome"].string, "signal");
    EXPECT_EQ(end["cause"].string, run_control::signal_name(stop_signal));
    EXPECT_EQ((fs::path(dir) / end["last_restart"]["path"].string).lexically_normal(), fs::path(last).lexically_normal());
    const RestartData restart = read_restart(last);
    EXPECT_GT(restart.step, checkpoint_step);
    EXPECT_EQ(restart.n_cells, 240u);
    for (const auto & field : restart.fields) {
        for (rtype v : field) ASSERT_TRUE(std::isfinite(double(v)));
    }
    EXPECT_FALSE(fs::exists(dir + "/" + run_control::SOCKET_NAME));
}

void ctl_set_checkpoint_and_stop(const std::string & name, int ranks) {
    const std::string dir = fresh_dir(name);
    const pid_t pid = start_run(dir, ranks);
    const std::string status = status_of(dir);
    for (const char * key : {"step:", "t:", "dt:", "cfl: 0.25", "eta:", "memory_host:", "min_p:"}) {
        EXPECT_NE(status.find(key), std::string::npos) << key << "\n" << status;
    }
    EXPECT_EQ(run_control::send(dir, "set cfl=0.5").rfind("error", 0), 0u);
    EXPECT_EQ(run_control::send(dir, "set check_interval=1000"), "check_interval = 1000 (was 1000000)\n");
    const std::string checkpoint = run_control::send(dir, "checkpoint");
    std::smatch m;
    ASSERT_TRUE(std::regex_search(checkpoint, m, std::regex("checkpoint at step ([0-9]+), t = \\S+: (\\S+)")))
        << checkpoint;
    EXPECT_EQ(read_restart(dir + "/" + m[2].str()).step, std::stoull(m[1]));
    const std::string stopped = run_control::send(dir, "stop");
    ASSERT_TRUE(std::regex_search(stopped, m, std::regex("stopped at step ([0-9]+), t = \\S+; restart: (\\S+)")))
        << stopped;
    EXPECT_EQ(read_restart(dir + "/" + m[2].str()).step, std::stoull(m[1]));
    EXPECT_EQ(wait_exit(pid, 120.0), EXIT_STOPPED) << read_text(dir + "/run.log");
    EXPECT_FALSE(fs::exists(dir + "/" + run_control::SOCKET_NAME));
}

#endif

} // namespace

TEST(RunControlProcessTest, SignalsCheckpointAndStopARun) {
#ifndef MALLARD_EXECUTABLE
    GTEST_SKIP() << "no solver executable";
#else
    if (comm::size() > 1) GTEST_SKIP() << "starts its own run";
#ifdef MALLARD_MPIEXEC
    // Launched by mpiexec, as an MPI build is; Open MPI ends the job on SIGTERM
    signals_checkpoint_and_stop("process_signals", 1, SIGUSR2);
#else
    signals_checkpoint_and_stop("process_signals", 1, SIGTERM);
#endif
#endif
}

TEST(RunControlProcessTest, CtlSetsCheckpointsAndStopsARun) {
#ifndef MALLARD_EXECUTABLE
    GTEST_SKIP() << "no solver executable";
#else
    if (comm::size() > 1) GTEST_SKIP() << "starts its own run";
    ctl_set_checkpoint_and_stop("process_ctl", 1);
#endif
}

TEST(RunControlProcessTest, SignalsForwardedByMpiexecCheckpointAndStopEveryRank) {
#if !defined(MALLARD_EXECUTABLE) || !defined(MALLARD_MPIEXEC)
    GTEST_SKIP() << "no MPI launcher";
#else
    if (comm::size() > 1) GTEST_SKIP() << "starts its own run";
    // mpiexec forwards SIGUSR1 and SIGUSR2; Open MPI ends the job on SIGTERM
    signals_checkpoint_and_stop("process_mpi_signals", 2, SIGUSR2);
#endif
}

TEST(RunControlProcessTest, CtlControlsAnMpiRun) {
#if !defined(MALLARD_EXECUTABLE) || !defined(MALLARD_MPIEXEC)
    GTEST_SKIP() << "no MPI launcher";
#else
    if (comm::size() > 1) GTEST_SKIP() << "starts its own run";
    ctl_set_checkpoint_and_stop("process_mpi_ctl", 2);
#endif
}

#if defined(MALLARD_EXECUTABLE) && defined(MALLARD_MPIEXEC)
namespace {

/** @brief The launcher with these parts of an MPMD job, each its process count and command. */
std::vector<std::string> mpiexec(const std::vector<std::vector<std::string>> & parts) {
    std::vector<std::string> args = {MALLARD_MPIEXEC};
#ifdef MALLARD_MPIEXEC_OPEN_MPI
    args.push_back("--oversubscribe");
#endif
    for (size_t i = 0; i < parts.size(); i++) {
        if (i > 0) args.push_back(":");
        args.insert(args.end(), parts[i].begin(), parts[i].end());
    }
    return args;
}

std::vector<std::string> solver_on(int ranks, const std::string & input) {
    return {"-n", std::to_string(ranks), mallard_executable(), "-i", input, "--kokkos-num-threads=1"};
}

/** @brief A short run writing a VTU snapshot every 2 steps, one piece per rank. */
std::string snapshot_case(const std::string & run = "") {
    return case_input(".", "n_steps = 6\ncfl = 0.25\n" + run, 1000000) +
           "[[write_data]]\nprefix = \"flow\"\nformat = \"vtu\"\ninterval = 2\nfields = [\"RHO\"]\n";
}

size_t occurrences(const std::string & text, const std::string & part) {
    size_t n = 0;
    for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1)) n++;
    return n;
}

} // namespace
#endif

TEST(MPITest, AnErrorOnOneRankEndsTheRunWithItsMessage) {
#if !defined(MALLARD_EXECUTABLE) || !defined(MALLARD_MPIEXEC)
    GTEST_SKIP() << "no MPI launcher";
#else
    if (comm::size() > 1) GTEST_SKIP() << "starts its own run";
    const std::string dir = fresh_dir("error_one_rank");
    std::ofstream(dir + "/good.toml") << snapshot_case();
    std::ofstream(dir + "/bad.toml") << snapshot_case("unknown = 1\n");
    // In the setup: only rank 1's input has an unused key, so rank 0 goes on into the setup's collectives
    int status = wait_exit(spawn(mpiexec({solver_on(1, "good.toml"), solver_on(1, "bad.toml")}), dir), 60.0);
    std::string log = read_text(dir + "/run.log");
    EXPECT_GT(status, 0) << log;
    EXPECT_NE(log.find("[rank 1] error E-KEY-UNUSED: bad.toml"), std::string::npos) << log;
    // During the run: rank 1 cannot write its piece of the snapshot of step 2
    fs::create_directory(dir + "/flow_000002_p0001.vtu.partial");
    status = wait_exit(spawn(mpiexec({solver_on(2, "good.toml")}), dir), 60.0);
    log = read_text(dir + "/run.log");
    EXPECT_GT(status, 0) << log;
    EXPECT_NE(log.find("[rank 1] error E-RUN: cannot write the snapshot flow_000002_p0001.vtu.partial"),
              std::string::npos)
        << log;
#endif
}

TEST(MPITest, AnErrorOnEveryRankIsReportedOnceAndEndsTheRunWithoutAnAbort) {
#if !defined(MALLARD_EXECUTABLE) || !defined(MALLARD_MPIEXEC)
    GTEST_SKIP() << "no MPI launcher";
#else
    if (comm::size() > 1) GTEST_SKIP() << "starts its own run";
    const std::string dir = fresh_dir("error_every_rank");
    std::ofstream(dir + "/bad.toml") << snapshot_case("unknown = 1\n");
    const int status = wait_exit(spawn(mpiexec({solver_on(3, "bad.toml")}), dir), 60.0);
    const std::string log = read_text(dir + "/run.log");
    EXPECT_EQ(status, 1) << log;
    EXPECT_EQ(occurrences(log, "error E-KEY-UNUSED"), 1u) << log;
    EXPECT_NE(log.find("[rank 0] error E-KEY-UNUSED: bad.toml"), std::string::npos) << log;
#ifdef MALLARD_MPIEXEC_OPEN_MPI
    EXPECT_EQ(log.find("MPI_ABORT"), std::string::npos) << log;
#endif
#endif
}

TEST(MPITest, ThrowsOnRankOneAlone) {
    if (!std::getenv("MALLARD_TEST_THROW_ON_RANK_1")) GTEST_SKIP() << "run by MPITest.ATestThatThrowsOnOneRankEndsTheTestRun";
    if (comm::rank() == 1) throw std::runtime_error("thrown on rank 1 alone");
    comm::barrier();
}

TEST(MPITest, ATestThatThrowsOnOneRankEndsTheTestRun) {
#if !defined(MALLARD_EXECUTABLE) || !defined(MALLARD_MPIEXEC)
    GTEST_SKIP() << "no MPI launcher";
#else
    if (comm::size() > 1) GTEST_SKIP() << "starts its own test run";
    const std::string dir = fresh_dir("test_throws_on_one_rank");
    ::setenv("MALLARD_TEST_THROW_ON_RANK_1", "1", 1);
    const pid_t pid = spawn(mpiexec({{"-n", "2", ::testing::internal::GetArgvs()[0],
                                      "--gtest_filter=MPITest.ThrowsOnRankOneAlone"}}),
                            dir);
    ::unsetenv("MALLARD_TEST_THROW_ON_RANK_1");
    const int status = wait_exit(pid, 60.0);
    const std::string log = read_text(dir + "/run.log");
    EXPECT_GT(status, 0) << log;
    EXPECT_NE(log.find("thrown on rank 1 alone"), std::string::npos) << log;
#endif
}
