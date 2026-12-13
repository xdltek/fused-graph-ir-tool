#pragma once
#include <rpp_drv_api.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ir {
namespace fs = std::filesystem;
using Desc = RPP_GRAPH_IR_TENSOR_DESC;
using Bytes = std::vector<unsigned char>;
using Files = std::map<std::string, fs::path>;

inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

struct Package {
    std::vector<fs::path> graphs;
    std::map<std::string, std::string> outputs; // driver tensor -> public name
    std::map<size_t, std::map<std::string, std::string>> hosts; // stage -> output -> host memory
};

Package readPackage(fs::path root, const std::string& variant);
Bytes readRange(const fs::path& file, uint64_t offset, uint64_t bytes, bool exact = false);
Bytes readInput(const Desc& desc, const fs::path& graph, const fs::path& file);
bool isInput(const fs::path& path);

struct Times {
    double h2d = 0, graph = 0, d2h = 0, host = 0;
};

class Engine {
public:
    Engine(const Package& package, int device);
    ~Engine();
    std::vector<std::string> inputs() const;
    void prepare(const Files& files);
    void run(Times* timings);
    void save(const fs::path& folder) const;
private:
    struct State;
    std::unique_ptr<State> state;
};
} // namespace ir
