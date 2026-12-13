#include "cli.h"
#include "tool.h"
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace fgt;
static void check(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
static CommandLine parse(CliProgram role, std::initializer_list<const char*> args) {
    std::vector<const char*> argv{"renamed-program"};
    argv.insert(argv.end(), args.begin(), args.end());
    return parseCommandLine(role, static_cast<int>(argv.size()), argv.data());
}
static void rejects(CliProgram role, std::initializer_list<const char*> args, const std::string& message) {
    try { parse(role, args); }
    catch (const Error& e) {
        check(e.phase == "cli" && std::string(e.what()).find(message) != std::string::npos, e.what());
        return;
    }
    throw std::runtime_error("accepted unsupported argument: " + message);
}
int main() {
    try {
        for (auto role : {CliProgram::Tool, CliProgram::Replay, CliProgram::Compare}) {
            check(parse(role, {}).help, "no-argument help");
            check(parse(role, {"--help"}).help, "long help");
            check(parse(role, {"-h"}).help, "short help");
        }
        const auto run = commandLineHelp(CliProgram::Replay);
        const auto ut = commandLineHelp(CliProgram::Compare);
        const auto tool = commandLineHelp(CliProgram::Tool);
        check(run != ut && run != tool && ut != tool, "identical executable help");
        check(run.find("Usage: fused-graph-run --package DIR") != std::string::npos, "replay usage");
        check(run.find("fused-native") == std::string::npos && run.find("--model") == std::string::npos &&
              run.find("--variants") == std::string::npos, "unsupported replay help");
        check(ut.find("--variant") == std::string::npos && ut.find("--level") == std::string::npos, "unsupported UT help");
        check(parse(CliProgram::Tool, {"export", "--help"}).help, "subcommand help");
        check(commandLineHelp(CliProgram::Tool, "export").find("--variants") != std::string::npos, "export help");
        check(commandLineHelp(CliProgram::Tool, "export").find("--warmup") == std::string::npos, "irrelevant export options");
        for (const char* variant : {"fused-ir", "baseline-ir"})
            check(parse(CliProgram::Replay, {"--variant", variant}).command == "run", "IR selection");
        for (const char* variant : {"fused-native", "baseline-native"}) {
            rejects(CliProgram::Replay, {"--package", "/missing", "--variant", variant}, "expected fused-ir|baseline-ir");
            check(parse(CliProgram::Tool, {"run", "--variant", variant}).command == "run", "general native selection");
        }
        rejects(CliProgram::Replay, {"export"}, "Unexpected argument export");
        rejects(CliProgram::Replay, {"--variants", "all"}, "not supported");
        rejects(CliProgram::Compare, {"--variant", "fused-ir"}, "not supported");
        rejects(CliProgram::Compare, {"--level", "schema"}, "not supported");
        rejects(CliProgram::Tool, {"compare", "--variant", "fused-ir"}, "not supported");
        rejects(CliProgram::Tool, {"export", "--variant", "fused-ir"}, "not supported");
        rejects(CliProgram::Tool, {"run", "--variants", "all"}, "not supported");
        rejects(CliProgram::Tool, {"export", "--variants", "invalid"}, "Invalid --variants");
        rejects(CliProgram::Tool, {"validate", "--level", "invalid"}, "Invalid --level");
        rejects(CliProgram::Replay, {"--package"}, "Missing value");
        rejects(CliProgram::Replay, {"--package", "--variant", "fused-ir"}, "Missing value");
        rejects(CliProgram::Replay, {"--package", "one", "--package", "two"}, "Duplicate option");
        rejects(CliProgram::Replay, {"--package", ""}, "Missing value");
        rejects(CliProgram::Replay, {"--iterations", "2.5"}, "Invalid --iterations");
        rejects(CliProgram::Replay, {"--iterations", "0"}, "Invalid --iterations");
        rejects(CliProgram::Replay, {"--warmup", "-1"}, "Invalid --warmup");
        rejects(CliProgram::Tool, {"export", "--timeout", "99999999999"}, "Invalid --timeout");
        check(parse(CliProgram::Replay, {"--warmup", "0"}).options.at("--warmup") == "0", "zero warmup");
        rejects(CliProgram::Tool, {"unknown"}, "Unknown command");
        std::cout << "CLI role, scoped help, allowed options, variant boundaries and malformed arguments PASS\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
