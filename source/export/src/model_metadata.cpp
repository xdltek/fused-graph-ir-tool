#include "tool.h"
#include "aeos_graph_builder.h"
#include <memory>
#include <iostream>
#include <unistd.h>
#include <cstdio>
namespace fgt {
ModelInfo inspectModel(const fs::path& path,const std::map<std::string,std::vector<int>>& overrides) {
    // Some SDK parser versions write progress to stdout; reserve resolve stdout for YAML.
    struct ParserOutput {
        int saved=-1;
        ParserOutput() {std::cout.flush();std::fflush(stdout);saved=dup(STDOUT_FILENO);if(saved>=0)dup2(STDERR_FILENO,STDOUT_FILENO);}
        ~ParserOutput() {if(saved>=0) {std::fflush(stdout);dup2(saved,STDOUT_FILENO);close(saved);}}
    } parserOutput;
    struct Log:infer1::ILogger {
        void log(Severity s,const char* m) noexcept override {
            if(s<=Severity::kWARNING)std::cerr<<"ONNX inspection: "<<m<<'\n';
        }
    } log;
    std::unique_ptr<infer1::IBuilder> builder(infer1::createInferBuilder(log));
    require(bool(builder),"model","Cannot create ONNX inspection builder");
    std::unique_ptr<infer1::INetworkDefinition> network(builder->createNetwork());
    require(bool(network),"model","Cannot create ONNX inspection network");
    auto destroy=[](onnxparser::IParser* p){if(p)p->destroy();};
    std::unique_ptr<onnxparser::IParser,decltype(destroy)> parser(onnxparser::createParser(*network,log),destroy);
    require(bool(parser),"model","Cannot create ONNX inspection parser");
    if(!parser->parseFromFile(path.c_str(),int(infer1::ILogger::Severity::kWARNING))) {
        std::string why="ONNX parse failed: "+path.string();
        for(int i=0;i<parser->getNbErrors();++i)why+="\n"+std::string(parser->getError(i)->desc());
        throw Error("model",why);
    }
    ModelInfo info;
    for(int i=0;i<network->getNbInputs();++i) {
        auto* t=network->getInput(i);auto d=t->getDimensions();
        TensorInfo value{t->getName(),aeosgraph::dtypeName(t->getType()),{}};
        for(int j=0;j<d.nbDims;++j)value.shape.push_back(d.d[j]);
        auto ov=overrides.find(value.name);if(ov==overrides.end()&&network->getNbInputs()==1)ov=overrides.find("");
        if(ov!=overrides.end()) {
            auto dims=ov->second;
            if(dims.size()+1==value.shape.size()&&value.shape.size()==4)dims.insert(dims.begin(),1);
            else if(dims.size()==value.shape.size()+1&&dims[0]==1&&value.shape.size()==3)dims.erase(dims.begin());
            require(dims.size()==value.shape.size(),"model","input.shape rank differs from ONNX: "+value.name);
            for(size_t j=0;j<dims.size();++j) {
                require(dims[j]>0&&(value.shape[j]<=0||value.shape[j]==dims[j]),"model","input.shape conflicts with ONNX: "+value.name);
                value.shape[j]=dims[j];d.d[j]=dims[j];
            }
            t->setDimensions(d);
        }
        info.inputs.push_back(value);
    }
    for(int i=0;i<network->getNbOutputs();++i) {
        auto* t=network->getOutput(i);auto d=t->getDimensions();
        TensorInfo value{t->getName(),aeosgraph::dtypeName(t->getType()),{}};
        for(int j=0;j<d.nbDims;++j)value.shape.push_back(d.d[j]);
        info.outputs.push_back(value);
    }
    require(!info.inputs.empty()&&!info.outputs.empty(),"model","ONNX has no inputs or outputs");
    return info;
}
}
