#pragma once
#include <map>
#include <string>

namespace fgt {
enum class CliProgram { Tool, Replay, Compare };
struct CommandLine {
    std::string command;
    std::map<std::string, std::string> options;
    bool help = false;
};
CommandLine parseCommandLine(CliProgram, int argc, const char* const argv[]);
std::string commandLineHelp(CliProgram, const std::string& command = "");
}
