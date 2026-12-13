#include "cli.h"
#include "tool.h"
#include <charconv>
#include <set>
#include <sstream>

namespace fgt {
namespace {
using Options = std::set<std::string>;
const std::map<std::string, Options>& commandOptions() {
    static const std::map<std::string, Options> options{
        {"resolve", {"--config", "--model", "--image", "--preset", "--output"}},
        {"validate", {"--config", "--model", "--image", "--preset", "--package", "--level", "--timeout"}},
        {"export", {"--config", "--model", "--image", "--preset", "--package", "--variants", "--timeout"}},
        {"inspect", {"--package", "--config"}},
        {"run", {"--package", "--config", "--image", "--variant", "--warmup", "--iterations", "--timeout"}},
        {"compare", {"--package", "--config", "--image", "--warmup", "--iterations", "--timeout"}},
        {"import", {"--config", "--output"}}
    };
    return options;
}
const char* programName(CliProgram program) {
    if (program == CliProgram::Replay) return "fused-graph-run";
    if (program == CliProgram::Compare) return "fused-graph-ut";
    return "fused-graph-tool";
}
bool isHelp(const std::string& arg) { return arg == "--help" || arg == "-h"; }
}

CommandLine parseCommandLine(CliProgram program, int argc, const char* const argv[]) {
    CommandLine result;
    int first = 1;
    if (program == CliProgram::Tool) {
        if (argc < 2 || isHelp(argv[1])) {
            result.help = true;
            return result;
        }
        result.command = argv[1];
        first = 2;
        require(commandOptions().count(result.command), "cli", "Unknown command " + result.command);
    } else {
        result.command = program == CliProgram::Replay ? "run" : "compare";
        if (argc < 2) {
            result.help = true;
            return result;
        }
    }
    const auto& allowed = commandOptions().at(result.command);
    for (int i = first; i < argc; ++i) {
        const std::string key = argv[i];
        if (isHelp(key)) {
            result.help = true;
            return result;
        }
        require(key.rfind("--", 0) == 0, "cli",
                "Unexpected argument " + key + "; see " + programName(program) + " --help");
        require(allowed.count(key), "cli", "Option " + key + " is not supported by " +
                programName(program) + (program == CliProgram::Tool ? " " + result.command : ""));
        require(!result.options.count(key), "cli", "Duplicate option " + key);
        require(i + 1 < argc, "cli", "Missing value for " + key);
        const std::string value = argv[++i];
        require(value.rfind("--", 0) != 0 && value != "-h", "cli", "Missing value for " + key);
        require(!value.empty(), "cli", "Missing value for " + key);
        if (key == "--warmup" || key == "--iterations" || key == "--timeout") {
            int count = 0;
            const auto end = value.data() + value.size();
            const auto parsed = std::from_chars(value.data(), end, count);
            require(parsed.ec == std::errc{} && parsed.ptr == end &&
                    count >= (key == "--warmup" ? 0 : 1), "cli",
                    "Invalid " + key + " " + value + (key == "--warmup"
                        ? ", expected a nonnegative integer" : ", expected a positive integer"));
        }
        result.options[key] = value;
    }
    const auto checkChoice = [&](const std::string& option, const Options& choices, const std::string& usage) {
        const auto it = result.options.find(option);
        if (it != result.options.end())
            require(choices.count(it->second), "cli", "Invalid " + option + " " + it->second + "; expected " + usage);
    };
    if (result.command == "run") {
        if (program == CliProgram::Replay)
            checkChoice("--variant", {"fused-ir", "baseline-ir"}, "fused-ir|baseline-ir");
        else
            checkChoice("--variant", {"fused-ir", "baseline-ir", "fused-native", "baseline-native"},
                        "fused-ir|baseline-ir|fused-native|baseline-native");
    }
    if (result.command == "validate")
        checkChoice("--level", {"schema", "engine", "capture"}, "schema|engine|capture");
    if (result.command == "export")
        checkChoice("--variants", {"all", "fused", "baseline", "fused,baseline"}, "all|fused|baseline");
    return result;
}

std::string commandLineHelp(CliProgram program, const std::string& command) {
    std::ostringstream out;
    if (program == CliProgram::Tool && command.empty()) {
        out << "Usage: fused-graph-tool COMMAND [options]\n\n"
            "Commands:\n"
            "  resolve   Expand YAML and model metadata into a full configuration\n"
            "  validate  Check schema, engine construction or graph capture\n"
            "  export    Build networks and write a Graph IR package\n"
            "  inspect   Verify an exported package and its resources\n"
            "  run       Execute an IR or native path (includes RPPRT engine support)\n"
            "  compare   Compare fused/staged native and IR paths\n"
            "  import    Convert a legacy configuration to a full graph YAML\n\n"
            "Use fused-graph-tool COMMAND --help for that command's options.\n"
            "  -h, --help  Show help\n";
        return out.str();
    }
    const std::string selected = program == CliProgram::Replay ? "run" :
                                 program == CliProgram::Compare ? "compare" : command;
    const auto& allowed = commandOptions().at(selected);
    out << "Usage: " << programName(program);
    if (program == CliProgram::Tool) out << ' ' << selected;
    if (selected == "run" || selected == "compare" || selected == "inspect")
        out << " --package DIR";
    else if (selected == "import") out << " --config FILE --output FILE";
    else out << " (--config FILE | --model FILE --image FILE)";
    out << " [options]\n\n";
    if (program == CliProgram::Replay)
        out << "Replay exported Graph IR packages without rebuilding native engines.\n\n";
    if (selected == "compare")
        out << "Compare fused-native, fused-ir, baseline-native and baseline-ir.\n"
               "Requires original ONNX/plugin resources and both exported variants.\n\n";
    if (selected == "export")
        out << "Build and execute the selected networks before exporting.\n"
               "Default package: ./artifacts/<model-stem> for --model, or export.directory in YAML.\n\n";
    out << "Options:\n";
    const char* packageDescription = selected == "export"
        ? "DIR       Export destination; must not exist"
        : selected == "validate" ? "DIR       Diagnostic output base (default: YAML export.directory)"
        : "DIR       Required complete Graph IR package";
    const char* configDescription = selected == "run" || selected == "compare" || selected == "inspect"
        ? "FILE      Optional graph-equivalent YAML for validation/input overrides"
        : "FILE      Network YAML configuration";
    const char* imageDescription = selected == "run" || selected == "compare"
        ? "FILE       Override packaged JPEG/PNG; source resolution must match"
        : "FILE       JPEG/PNG input with --model";
    const char* outputDescription = selected == "import"
        ? "FILE      Required imported YAML destination"
        : "FILE      Resolved YAML destination (default: stdout)";
    const std::pair<const char*, const char*> descriptions[] = {
        {"--package", packageDescription},
        {"--config", configDescription},
        {"--model", "FILE       ONNX model instead of --config; requires --image"},
        {"--image", imageDescription},
        {"--preset", "NAME      onnx|yolo_seg|yolo_detect|yolo_detect_staged with --model (default: onnx)"},
        {"--output", outputDescription},
        {"--level", "NAME       schema|engine|capture (default: engine)"},
        {"--variants", "NAME    all|fused|baseline (default: all)"},
        {"--warmup", "N         Warmup executions (default: packaged settings, otherwise 10)"},
        {"--iterations", "N     Measured executions (default: packaged settings, otherwise 100)"},
        {"--timeout", "SECONDS  Worker time limit (default: configured timeout, otherwise 300)"}
    };
    for (const auto& description : descriptions)
        if (allowed.count(description.first)) out << "  " << description.first << ' ' << description.second << '\n';
    if (allowed.count("--variant")) {
        out << "  --variant NAME     fused-ir|baseline-ir";
        if (program != CliProgram::Replay) out << "|fused-native|baseline-native";
        out << " (default: fused-ir)\n";
    }
    out << "  -h, --help         Show this help\n";
    return out.str();
}
}
