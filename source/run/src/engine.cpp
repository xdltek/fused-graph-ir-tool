#include "engine.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <set>

namespace ir {
namespace {
void check(RPPresult result, const std::string& action) {
    if (result != RPP_SUCCESS)
        throw std::runtime_error(action + " failed (driver code " + std::to_string(int(result)) + ")");
}

struct Pinned {
    void* ptr = nullptr;
    explicit Pinned(size_t bytes) { check(rppMemAllocHost(&ptr, bytes), "Allocate host buffer"); }
    ~Pinned() { if (ptr) rppMemFreeHost(ptr); }
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
};
struct Port {
    Desc desc;
    RPPdeviceptr address;
    fs::path graph;
    std::shared_ptr<Pinned> host;
};
struct Upload {
    const void* from;
    RPPdeviceptr to;
    size_t bytes;
};
struct Copy {
    RPPdeviceptr from, to;
    size_t bytes;
};
struct Stage {
    RPPgraphIR ir = nullptr;
    RPPgraphIRExec exec = nullptr;
    RPPgraphExec graph = nullptr;
    std::vector<Copy> copies;
    std::map<std::string, std::shared_ptr<Pinned>> bound;

    ~Stage() {
        if (exec) rppGraphIRExecDestroy(exec);
        if (ir) rppGraphIRDestroy(ir);
    }
};

bool compatible(const Desc& a, const Desc& b) {
    return a.bytes == b.bytes && a.dimCount == b.dimCount &&
           std::equal(a.dims, a.dims + a.dimCount, b.dims) &&
           std::strcmp(a.dtype, b.dtype) == 0 && std::strcmp(a.layout, b.layout) == 0;
}

RPPdeviceptr address(Stage& stage, const Desc& desc) {
    RPPdeviceptr ptr = 0;
    size_t size = 0;
    check(rppGraphIRExecGetMemoryAddress(stage.exec, desc.memory, &ptr, &size), "Resolve " + std::string(desc.name));
    require(desc.memoryOffset <= size && desc.bytes <= size - desc.memoryOffset,
            "Tensor exceeds its allocation: " + std::string(desc.name));
    return ptr + desc.memoryOffset;
}

void writeTensor(const fs::path& file, const Port& port) {
    std::ofstream out(file, std::ios::binary);
    out.write(static_cast<const char*>(port.host->ptr), port.desc.bytes);
    out.close();
    require(bool(out), "Failed to write " + file.string());
}
} // namespace

struct Engine::State {
    bool initialized = false;
    RPPcontext context = nullptr;
    RPPstream stream = nullptr;
    std::array<RPPevent, 4> events{};
    std::vector<std::unique_ptr<Stage>> stages;
    std::map<std::string, Port> inputs, outputs;
    std::vector<Upload> uploads;
    std::set<std::string> internalReadbacks;

    ~State() {
        if (stream) rppStreamSynchronize(stream);
        for (auto event : events) if (event) rppEventDestroy(event);
        stages.clear();
        inputs.clear();
        outputs.clear();
        if (stream) rppStreamDestroy(stream);
        if (context) rppCtxDestroy(context);
        if (initialized) rppExit(0);
    }

    void load(const Package& package, size_t index, std::map<std::string, Port>& produced) {
        const auto& file = package.graphs[index];
        stages.emplace_back(std::make_unique<Stage>());
        auto& stage = *stages.back();
        check(rppGraphIRLoad(&stage.ir, file.c_str(), 0), "Load " + file.string());
        check(rppGraphIRSetBaseDir(stage.ir, file.parent_path().c_str()), "Set resource directory");
        size_t count = 0;
        check(rppGraphIRGetTensorCount(stage.ir, &count), "Query tensors");
        std::vector<Desc> tensors(count);
        for (size_t i = 0; i < count; ++i) {
            auto& desc = tensors[i];
            desc.version = 1;
            check(rppGraphIRGetTensorDescByIndex(stage.ir, i, &desc), "Read tensor descriptor");
            require(desc.dimCount <= RPP_GRAPH_IR_TENSOR_DIMS_MAX, "Invalid tensor rank");
        }
        if (package.hosts.count(index)) {
            for (const auto& [name, memory] : package.hosts.at(index)) {
                const auto it = std::find_if(tensors.begin(), tensors.end(), [&](const Desc& d) {
                    return d.role == RPP_GRAPH_IR_TENSOR_ROLE_OUTPUT && d.name == name;
                });
                require(it != tensors.end(), "Missing graph host output: " + name);
                auto host = std::make_shared<Pinned>(it->bytes);
                check(rppGraphIRBindMemory(stage.ir, memory.c_str(),
                      reinterpret_cast<RPPdeviceptr>(host->ptr), it->bytes), "Bind host output " + name);
                stage.bound.emplace(name, host);
            }
        }
        const auto result = rppGraphIRInstantiate(&stage.exec, stage.ir, context, 0);
        if (result != RPP_SUCCESS) {
            int code = 0;
            char message[512]{};
            rppGraphIRGetLastError(stage.ir, &code, message, sizeof(message));
            check(result, "Instantiate " + file.string() + " " + message);
        }
        check(rppGraphIRExecGetRuntimeGraphExec(stage.exec, &stage.graph), "Get executable graph");
        for (size_t i = 0; i < count; ++i) {
            const auto& d = tensors[i];
            const std::string name = d.name;
            if (d.role == RPP_GRAPH_IR_TENSOR_ROLE_INTERMEDIATE) continue;
            require(d.bytes > 0 && !name.empty(), "Empty tensor or name");
            if (d.role == RPP_GRAPH_IR_TENSOR_ROLE_WEIGHT) {
                require(*d.persistPath && d.persistBytes == d.bytes, "Incomplete weight: " + name);
                auto data = readRange(file.parent_path() / d.persistPath, d.persistOffset, d.bytes);
                check(rppGraphIRWriteTensorByIndex(stage.exec, i, data.data(), data.size()), "Upload " + name);
                continue;
            }
            Port port{d, address(stage, d), file, nullptr};
            if (d.role == RPP_GRAPH_IR_TENSOR_ROLE_OUTPUT) {
                if (stage.bound.count(name)) port.host = stage.bound.at(name);
                require(produced.emplace(name, port).second, "Duplicate output: " + name);
            } else if (d.role == RPP_GRAPH_IR_TENSOR_ROLE_INPUT) {
                if (produced.count(name)) {
                    const auto& source = produced.at(name);
                    require(source.graph != file && compatible(source.desc, d), "Incompatible stage input: " + name);
                    stage.copies.push_back({source.address, port.address, d.bytes});
                } else {
                    require(package.graphs.size() == 1 || name.rfind("_input_", 0) == 0,
                            "Missing producer for " + name);
                    auto [it, inserted] = inputs.emplace(name, port);
                    if (inserted) it->second.host = std::make_shared<Pinned>(d.bytes);
                    require(compatible(it->second.desc, d), "Inconsistent input: " + name);
                    uploads.push_back({it->second.host->ptr, port.address, d.bytes});
                }
            } else {
                throw std::runtime_error("Unexpected tensor role for " + name);
            }
        }
    }
};

Engine::Engine(const Package& package, int device) : state(std::make_unique<State>()) {
    auto& s = *state;
    check(rppInit(0), "Initialize driver");
    s.initialized = true;
    RPPdevice ordinal;
    check(rppDeviceGet(&ordinal, device), "Select device");
    check(rppCtxCreate(&s.context, 0, ordinal), "Create context");
    check(rppStreamCreate(&s.stream, 0), "Create stream");
    for (auto& event : s.events) check(rppEventCreate(&event, RPP_EVENT_ENABLE_TIMING), "Create event");

    std::map<std::string, Port> produced;
    for (size_t i = 0; i < package.graphs.size(); ++i) s.load(package, i, produced);
    auto outputs = package.outputs;
    if (outputs.empty())
        for (const auto& item : produced) outputs.emplace(item.first, item.first);
    require(!outputs.empty(), "The graph has no output tensors");
    for (const auto& [name, alias] : outputs) {
        require(!alias.empty() && alias.find_first_of("/\\\t\r\n") == std::string::npos,
                "Invalid output filename");
        require(produced.count(name), "Missing output tensor: " + name);
        auto port = produced.at(name);
        if (port.host) s.internalReadbacks.insert(alias);
        else port.host = std::make_shared<Pinned>(port.desc.bytes);
        require(s.outputs.emplace(alias, port).second, "Duplicate output file: " + alias);
    }
}
Engine::~Engine() = default;

std::vector<std::string> Engine::inputs() const {
    std::vector<std::string> names;
    for (const auto& item : state->inputs) names.push_back(item.first);
    return names;
}

void Engine::prepare(const Files& files) {
    require(files.empty() || files.size() == state->inputs.size(), "Expected one file per input");
    for (const auto& item : files) require(state->inputs.count(item.first), "Unknown input: " + item.first);
    for (const auto& [name, port] : state->inputs) {
        auto bytes = readInput(port.desc, port.graph, files.empty() ? fs::path{} : files.at(name));
        std::memcpy(port.host->ptr, bytes.data(), bytes.size());
    }
}

void Engine::run(Times* times) {
    auto& s = *state;
    const auto start = std::chrono::steady_clock::now();
    auto record = [&](size_t i) { check(rppEventRecord(s.events[i], s.stream), "Record event"); };
    record(0);
    for (auto copy : s.uploads)
        check(rppMemcpyHtoDAsync(copy.to, copy.from, copy.bytes, s.stream), "Input H2D");
    record(1);
    for (const auto& stage : s.stages) {
        for (auto copy : stage->copies)
            check(rppMemcpyDtoDAsync(copy.to, copy.from, copy.bytes, s.stream), "Stage D2D");
        check(rppGraphLaunch(stage->graph, s.stream), "Launch graph");
    }
    record(2);
    for (const auto& [name, port] : s.outputs) {
        if (s.internalReadbacks.count(name)) continue;
        check(rppMemcpyDtoHAsync(port.host->ptr, port.address, port.desc.bytes, s.stream), "Output D2H");
    }
    record(3);
    check(rppEventSynchronize(s.events[3]), "Wait for output");
    if (!times) return;
    times->host += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    auto elapsed = [&](size_t i) {
        float ms = 0;
        check(rppEventElapsedTime(&ms, s.events[i], s.events[i + 1]), "Measure execution");
        return ms;
    };
    times->h2d += elapsed(0);
    times->graph += elapsed(1);
    times->d2h += elapsed(2);
}

void Engine::save(const fs::path& folder) const {
    fs::create_directories(folder);
    std::ofstream table(folder / "tensors.tsv");
    table << "file\ttensor\tdtype\tdims\tbytes\n";
    for (const auto& [name, port] : state->outputs) {
        const auto& d = port.desc;
        writeTensor(folder / (name + ".bin"), port);
        table << name << ".bin\t" << d.name << '\t' << d.dtype << '\t';
        for (unsigned i = 0; i < d.dimCount; ++i) table << (i ? "x" : "") << d.dims[i];
        table << '\t' << d.bytes << '\n';
    }
    table.close();
    require(bool(table), "Cannot write output table");
}
} // namespace ir
