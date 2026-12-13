#include "engine.h"
#include <algorithm>
#include <charconv>
#include <fstream>
#include <iostream>
#include <set>

namespace {
using namespace ir;
const char* help = R"(Usage: graphir-run --package DIR [options]
  --package PATH    Export directory, variant, single stage or GraphIR JSON
  --variant NAME    fused (default) or baseline, with an export directory
  --input PATH      Image, tensor file or sorted input directory
                    Default: input stored by the exporter
                    Multiple inputs: repeat --input TENSOR=FILE for every input
  --output DIR      New or empty directory for tensors and timings (default: results)
  --device N        Device ordinal (default: 0)
  --warmup N        Warmup launches using the first input (default: 2)
  --repeat N        Measured passes over all inputs (default: 1)
  -h, --help        Show this help
)";

struct Options {
    fs::path root, output = "results";
    std::string variant;
    std::vector<std::string> inputs;
    int device = 0, warmup = 2, repeat = 1;
};

Options parse(int argc, char** argv) {
    Options options;
    std::set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        require(key == "--input" || seen.insert(key).second, "Duplicate option " + key);
        require(i + 1 < argc, "Missing value for " + key);
        const std::string value = argv[++i];
        require(!value.empty() && value.rfind("--", 0) != 0, "Missing value for " + key);
        if (key == "--package") options.root = value;
        else if (key == "--output") options.output = value;
        else if (key == "--input") options.inputs.push_back(value);
        else if (key == "--variant") {
            require(value == "fused" || value == "baseline", "Expected --variant fused or baseline");
            options.variant = value;
        } else if (key == "--device" || key == "--repeat" || key == "--warmup") {
            int n = 0;
            const auto end = value.data() + value.size();
            const auto result = std::from_chars(value.data(), end, n);
            require(result.ec == std::errc{} && result.ptr == end && n >= (key == "--repeat" ? 1 : 0),
                    "Invalid " + key + " " + value);
            if (key == "--device") options.device = n;
            if (key == "--repeat") options.repeat = n;
            if (key == "--warmup") options.warmup = n;
        } else throw std::runtime_error("Unknown option: " + key);
    }
    require(!options.root.empty(), "--package is required");
    require(!fs::exists(options.output) || (fs::is_directory(options.output) && fs::is_empty(options.output)),
            "Select a new or empty output directory: " + options.output.string());
    return options;
}

std::vector<Files> jobs(const std::vector<std::string>& names, const std::vector<std::string>& paths) {
    if (paths.empty()) return {Files{}};
    if (names.size() == 1 && paths.size() == 1 && fs::is_directory(paths[0])) {
        std::vector<fs::path> files;
        for (const auto& item : fs::directory_iterator(paths[0]))
            if (item.is_regular_file() && isInput(item.path())) files.push_back(item.path());
        require(!files.empty(), "No supported files in input directory");
        std::sort(files.begin(), files.end());
        std::vector<Files> result;
        for (const auto& file : files) result.push_back({{names[0], file}});
        return result;
    }
    Files inputs;
    for (const auto& item : paths) {
        const auto pos = item.find('=');
        const bool named = pos != std::string::npos && !fs::exists(item);
        require(named || names.size() == 1, "Use --input TENSOR=FILE for every input");
        const auto name = named ? item.substr(0, pos) : names.front();
        const fs::path file = named ? item.substr(pos + 1) : item;
        require(fs::is_regular_file(file), "Missing input file: " + file.string());
        require(inputs.emplace(name, file).second, "Duplicate input: " + name);
    }
    for (const auto& name : names) require(inputs.count(name), "Missing --input " + name + "=FILE");
    return {inputs};
}

void execute(const Options& options) {
    const auto package = readPackage(options.root, options.variant);
    Engine engine(package, options.device);
    const auto batch = jobs(engine.inputs(), options.inputs);
    engine.prepare(batch.front());
    for (int i = 0; i < options.warmup; ++i) engine.run(nullptr);
    fs::create_directories(options.output);
    std::ofstream index(options.output / "frames.tsv");
    index << "frame\tinput\tfile\n";
    Times times;
    for (int pass = 0; pass < options.repeat; ++pass) {
        for (size_t i = 0; i < batch.size(); ++i) {
            if (batch.size() > 1 && (pass || i)) engine.prepare(batch[i]);
            engine.run(&times);
            if (pass + 1 != options.repeat) continue;
            const std::string frame = "frame" + std::to_string(i);
            engine.save(options.output / frame);
            if (batch[i].empty()) index << frame << "\t-\t<stored>\n";
            for (const auto& [name, path] : batch[i])
                index << frame << '\t' << name << '\t' << path.filename().string() << '\n';
        }
    }
    index.close();
    require(bool(index), "Cannot write frames.tsv");
    const auto count = batch.size() * options.repeat;
    std::ofstream perf(options.output / "performance.json");
    perf << "{\n  \"stages\": " << package.graphs.size()
         << ",\n  \"warmup\": " << options.warmup << ",\n  \"repeat\": " << options.repeat
         << ",\n  \"frames\": " << count << ",\n  \"mean_h2d_ms\": " << times.h2d / count
         << ",\n  \"mean_graph_ms\": " << times.graph / count
         << ",\n  \"mean_d2h_ms\": " << times.d2h / count
         << ",\n  \"mean_host_ms\": " << times.host / count << "\n}\n";
    perf.close();
    require(bool(perf), "Cannot write performance.json");
    std::cout << "Executed " << count << " frames, " << package.graphs.size()
              << (package.graphs.size() == 1 ? " stage" : " stages") << " per frame. Mean graph time " << times.graph / count
              << " ms. Results: " << options.output << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
            std::cout << help;
            return 0;
        }
        execute(parse(argc, argv));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "graphir-run: " << e.what() << '\n';
        return 1;
    }
}
