#include "engine.h"
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>

namespace ir {
namespace {
std::string checksum(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    uint64_t value = 14695981039346656037ULL;
    char buf[65536];
    while (file) {
        file.read(buf, sizeof(buf));
        for (std::streamsize i = 0; i < file.gcount(); ++i) {
            value ^= static_cast<unsigned char>(buf[i]);
            value *= 1099511628211ULL;
        }
    }
    require(file.eof() && !file.bad(), "Cannot read " + path.string());
    std::ostringstream result;
    result << std::hex << std::setw(16) << std::setfill('0') << value;
    return result.str();
}

Package indexed(const fs::path& root) {
    Package package;
    std::ifstream in(root / "run.txt");
    std::string tag, name, value;
    size_t version = 0, count = 0;
    require((in >> tag >> version >> count) && tag == "graphir-run" && version == 1 && count > 0,
            "Invalid run.txt header");
    std::set<std::string> resources;
    while (in >> tag) {
        if (tag == "file") {
            uint64_t bytes = 0;
            require(bool(in >> bytes >> value >> std::quoted(name)), "Invalid file record");
            fs::path rel(name);
            require(!rel.empty() && !rel.is_absolute() && rel.lexically_normal() == rel && *rel.begin() != ".." &&
                    resources.insert(name).second, "Invalid file name: " + name);
            const auto file = root / rel;
            require(fs::is_regular_file(file) && fs::file_size(file) == bytes &&
                    checksum(file) == value, "Missing or corrupt resource: " + name);
        } else if (tag == "output") {
            require((in >> name >> value) && package.outputs.emplace(name, value).second, "Invalid output record");
        } else if (tag == "host") {
            size_t index = 0;
            require((in >> index >> name >> value) && index < count &&
                    package.hosts[index].emplace(name, value).second, "Invalid host record");
        } else {
            throw std::runtime_error("Unknown run.txt entry: " + tag);
        }
    }
    require(in.eof() && !package.outputs.empty(), "Incomplete run.txt");
    for (size_t i = 0; i < count; ++i) {
        auto rel = "stage" + std::to_string(i) + "/ir_rpp_graph.json";
        require(resources.count(rel), "Missing stage in run.txt: " + rel);
        package.graphs.push_back(root / rel);
    }
    return package;
}
} // namespace

Package readPackage(fs::path root, const std::string& variant) {
    root = fs::canonical(root);
    Package package;
    if (fs::is_regular_file(root)) {
        require(root.extension() == ".json" && variant.empty(), "Specify a graph JSON without --variant");
        package.graphs.push_back(root);
        return package;
    }
    if (!variant.empty() || fs::is_directory(root / "fused") || fs::is_directory(root / "baseline"))
        root /= variant.empty() ? "fused" : variant;
    require(fs::is_directory(root), "Missing graph directory: " + root.string());
    if (fs::exists(root / "run.txt")) return indexed(root);

    // Older exporters and single-graph applications already persist tensor descriptors in the IR.
    if (fs::is_regular_file(root / "ir_rpp_graph.json")) {
        package.graphs.push_back(root / "ir_rpp_graph.json");
    } else {
        size_t count = 0;
        for (const auto& item : fs::directory_iterator(root))
            if (item.is_directory() && item.path().filename().string().rfind("stage", 0) == 0) ++count;
        for (size_t i = 0; i < count; ++i) {
            auto file = root / ("stage" + std::to_string(i)) / "ir_rpp_graph.json";
            require(fs::is_regular_file(file), "Missing stage: " + file.string());
            package.graphs.push_back(file);
        }
    }
    require(!package.graphs.empty(), "No GraphIR found in " + root.string());
    return package;
}
} // namespace ir
