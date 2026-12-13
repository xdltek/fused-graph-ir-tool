#pragma once
#include <Infer.h>
#include <OnnxParser.h>
#include <yaml-cpp/yaml.h>
#include <map>
#include <memory>
#include <string>
#include <vector>
namespace aeosgraph {
    using Ports = std::map<std::string, infer1::ITensor*>;
    infer1::DataType dtype(const std::string& name);
    std::string dtypeName(infer1::DataType type);
    infer1::Dims dimensions(const YAML::Node& shape);
    size_t tensorBytes(const infer1::Dims&, infer1::DataType);
    // Own this object until after buildEngineWithConfig: parsers and constants own
    // storage referenced by network layers. No video/pipeline dependencies.
    class NodeBuilder {
        public:
        explicit NodeBuilder(infer1::ILogger& logger) : logger_(logger) {
        }
        void append(const YAML::Node& node, infer1::INetworkDefinition& network,
        Ports& ports, const std::string& baseDirectory);
        private:
        infer1::ILogger& logger_;
        std::vector<std::shared_ptr<onnxparser::IParser>> parsers_;
        std::vector<std::shared_ptr<infer1::IPluginV2>> plugins_;
        std::vector<std::vector<float>> floats_;
        std::vector<std::vector<int32_t>> ints_;
        infer1::Weights scalar(float);
        infer1::ITensor* constant(infer1::INetworkDefinition&, float);
    };
}
