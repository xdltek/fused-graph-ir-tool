// Host-only runtime replacement for the real CLI supervisor integration test.
#include "tool.h"
#include <unistd.h>
#include <signal.h>
#include <cstdlib>
#include <fstream>
#include <iostream>
namespace {
const pid_t loadedPid = getpid();
std::string marker;
bool runtimeClosed = false;
void pluginExitCallback() {
    // Model plugin callbacks that cannot access the driver after rppExit.
    if(runtimeClosed)std::abort();
}
struct Cleanup {
    ~Cleanup() {
        std::ofstream(marker) << "scope cleanup " << getpid() << '\n';
        runtimeClosed = true;
    }
};
}
namespace fgt {
int execute(const std::string& command, const Config& config, const fs::path& package,
            const std::string& selection, int warmup, int iterations) {
    require(loadedPid == getpid(), "test", "Worker inherited module identity across fork");
    marker = package.string() + ".cleanup";
    require(std::atexit(pluginExitCallback) == 0, "test", "Cannot register plugin exit callback");
    Cleanup cleanup;
    const auto mode = config.root["name"].as<std::string>();
    std::cerr << "worker stderr " << getpid() << '\n';
    if(mode == "timeout") { signal(SIGTERM, SIG_IGN); for(;;)pause(); }
    if(mode == "signal") { raise(SIGUSR1); return 99; }
    if(mode == "error")throw Error("test", "requested worker failure");
    YAML::Node result;
    result["worker_pid"] = int(getpid());
    result["loaded_pid"] = int(loadedPid);
    result["command"] = command;
    result["selection"] = selection;
    result["config"] = config.file.string();
    result["package"] = package.string();
    result["warmup"] = warmup;
    result["iterations"] = iterations;
    std::cout << json(result) << '\n';
    return mode == "exit2" ? 2 : 0;
}
}
