#pragma once
#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <map>
#include <functional>
#include <string>
#include <vector>
#include <stdexcept>
namespace fgt {
    namespace fs=std::filesystem;
    struct Error : std::runtime_error {
        std::string phase,node;
        Error(std::string p,std::string m,std::string n="") : std::runtime_error(m),phase(p),node(n) {
        }
    };
    void require(bool,const std::string&,const std::string&);
    struct Config {
        YAML::Node root;
        fs::path file,base;
        std::vector<YAML::Node> nodes;
        std::vector<std::vector<std::string>> partitions;
    };
    struct TensorInfo { std::string name,dtype; std::vector<int> shape; };
    struct ModelInfo { std::vector<TensorInfo> inputs,outputs; };
    struct Image { int width=0,height=0; std::vector<unsigned char> rgb; };
    bool isImagePath(const fs::path&);
    Image readImage(const fs::path&); // JPEG/PNG -> planar UINT8 RGB; no resize/normalization.
    using ModelInspector=std::function<ModelInfo(const fs::path&,const std::map<std::string,std::vector<int>>&)>;
    void setModelInspector(ModelInspector);
    struct PreprocessPlan {
        std::string input_name, output, rgb;
        std::vector<std::string> nodes;
        bool image_input=false;
    };
    YAML::Node defaultImagePreprocess(bool letterbox);
    PreprocessPlan appendPreprocess(const YAML::Node& input,const YAML::Node& preprocess,
                                   const fs::path& base,const TensorInfo& modelInput,
                                   const std::vector<int>& modelShape,YAML::Node graph);
    YAML::Node expandSimple(const YAML::Node&,const fs::path&,const std::string&);
    ModelInfo inspectModel(const fs::path&,const std::map<std::string,std::vector<int>>&);
    Config loadConfig(const fs::path&, bool resources=true);
    YAML::Node importLegacy(const YAML::Node&,const fs::path&);
    std::string safeName(const std::string&);
    std::string json(const YAML::Node&);
    void writeYaml(const fs::path&,const YAML::Node&);
    void writeJson(const fs::path&,const YAML::Node&);
    std::vector<unsigned char> readBytes(const fs::path&);
    void writeBytes(const fs::path&,const std::vector<unsigned char>&);
    std::string hashFile(const fs::path&);
    void inspectPackage(const fs::path&);
    YAML::Node compareTensor(const std::vector<unsigned char>&,const std::vector<unsigned char>&,const std::string&,double,double,bool);
    using Outputs=std::map<std::string,std::vector<unsigned char>>;
    YAML::Node compareDetections(const Outputs&,const Outputs&,double);
    int execute(const std::string&,const Config&,const fs::path&,const std::string&,int,int);
}
