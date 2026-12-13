#include "tool.h"
#ifndef FGT_REPLAY_ONLY
#include "aeos_graph_builder.h"
#endif
#include <rpp_drv_api.h>
#include <chrono>
#include <iostream>
#include <set>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <dlfcn.h>
#include <cmath>
#include <functional>
#include <unistd.h>
#include <memory>
namespace fgt {
#ifndef FGT_REPLAY_ONLY
    using namespace infer1;
#endif
    using Clock=std::chrono::steady_clock;
    static void ck(RPPresult r,const std::string&what) {
        if(r!=RPP_SUCCESS)throw Error("runtime",what+" ret="+std::to_string(int(r)));
    }
    struct Device {
        RPPcontext context=nullptr;
        RPPstream main=nullptr,copy=nullptr;
        Device(int ordinal) {
            ck(rppInit(0),"rppInit");
            try {
                RPPdevice d;
                ck(rppDeviceGet(&d,ordinal),"rppDeviceGet");
                ck(rppCtxCreate(&context,0,d),"rppCtxCreate");
                ck(rppStreamCreate(&main,0),"main stream");
                ck(rppStreamCreate(&copy,0),"copy stream");
            }
            catch(...) {
                if(main)rppStreamDestroy(main);
                if(context)rppCtxDestroy(context);
                (void)rppExit(0);
                throw;
            }
        }
        void sync() {
            ck(rppStreamSynchronize(main),"main sync");
            ck(rppStreamSynchronize(copy),"copy sync");
        }
        ~Device() {
            if(main)rppStreamSynchronize(main);
            if(copy)rppStreamSynchronize(copy);
            if(copy)rppStreamDestroy(copy);
            if(main)rppStreamDestroy(main);
            if(context)rppCtxDestroy(context);
            // Drain driver-owned trace sessions while the collector is alive.
            auto result=rppExit(0);
            if(result!=RPP_SUCCESS)std::cerr<<"rppExit cleanup ret="<<int(result)<<'\n';
        }
    };
    struct HostBuffer {
        void*p=nullptr;
        size_t bytes=0;
        explicit HostBuffer(size_t b):bytes(b) {
            ck(rppMemAllocHost(&p,b),"host allocation");
        }
        ~HostBuffer() {
            if(p)rppMemFreeHost(p);
        }
        std::vector<unsigned char> vector()const {
            auto*b=static_cast<unsigned char*>(p);
            return {
                b,b+bytes
            };
        }
    };
    struct Buffer {
        RPPdeviceptr address=0;
        size_t bytes=0;
        std::string dtype;
        YAML::Node shape;
        int layout=0;
    };
#ifndef FGT_REPLAY_ONLY
    struct Spec {
        Dims dims {
        };
        DataType type;
        TensorFormat format=TensorFormat::kNCHW;
    };
    using Specs=std::map<std::string,Spec>;
    struct Log:ILogger {
        std::vector<std::string> errors;
        bool verbose=true;
        void log(Severity s,const char*m)noexcept override {
            try {
                if(verbose||s==Severity::kWARNING||s==Severity::kERROR||s==Severity::kINTERNAL_ERROR)std::cerr<<"RPPRT: "<<m<<'\n';
                if(s==Severity::kERROR||s==Severity::kINTERNAL_ERROR)errors.push_back(m);
            }
            catch(...) {
            }
        }
    };
#endif
    struct Stage {
        YAML::Node description;
        std::map<std::string,Buffer> buffers;
        std::map<std::string,std::shared_ptr<HostBuffer>> graphHost;
        virtual void bindHostOutput(const std::string&,const std::shared_ptr<HostBuffer>&) {}
        bool ran=false;
        RPPevent gate=nullptr;
        virtual~Stage() {
            if(gate)rppEventDestroy(gate);
        }
        virtual void launch(RPPstream)=0;
        virtual void exportTo(const fs::path&) {
            throw Error("export","Cannot export an IR stage");
        }
    };
#ifndef FGT_REPLAY_ONLY
    static YAML::Node shapeNode(const Dims&d) {
        YAML::Node s(YAML::NodeType::Sequence);
        for(int i=0;i<d.nbDims;++i)s.push_back(d.d[i]);
        return s;
    }
    struct NativeStage:Stage {
        Log log;
        std::unique_ptr<aeosgraph::NodeBuilder> builderState;
        std::unique_ptr<IEngine> engine;
        std::unique_ptr<IExecutionContext> context;
        std::vector<void*> bindings;
        std::vector<RPPdeviceptr> allocations;
        std::set<std::string> earlyOutputs;
        ~NativeStage() {
            if(context) {
                context->destroy();
                context.reset();
            }
            if(engine) {
                engine->destroy();
                engine.reset();
            }
            for(auto a:allocations)rppMemFree(a);
        }
        NativeStage(const Config&c,const std::vector<std::string>&ids,Specs&specs,const fs::path&folder) {
            description["directory"]=folder.filename().string();
            std::set<std::string> selected(ids.begin(),ids.end()),inputRefs,outputRefs;
            for(auto n:c.nodes)if(selected.count(n["id"].as<std::string>()))for(auto kv:n["inputs"]) {
                auto ref=kv.second.as<std::string>();
                if(!selected.count(ref.substr(0,ref.find('.'))))inputRefs.insert(ref);
            }
            for(auto out:c.root["graph"]["outputs"]) {
                auto ref=out["source"].as<std::string>();
                if(selected.count(ref.substr(0,ref.find('.'))))outputRefs.insert(ref);
            }
            for(auto n:c.nodes)if(!selected.count(n["id"].as<std::string>()))for(auto kv:n["inputs"]) {
                auto ref=kv.second.as<std::string>();
                if(selected.count(ref.substr(0,ref.find('.'))))outputRefs.insert(ref);
            }
            builderState.reset(new aeosgraph::NodeBuilder(log));
            auto& nodes=*builderState;
            std::unique_ptr<IBuilder> builder(createInferBuilder(log));
            require(bool(builder),"build_engine","Cannot create builder");
            std::unique_ptr<INetworkDefinition> net(builder->createNetwork());
            std::unique_ptr<IBuilderConfig> cfg(builder->createBuilderConfig());
            require(bool(net)&&bool(cfg),"build_engine","Cannot create network/config");
            aeosgraph::Ports ports;
            for(auto ref:inputRefs) {
                require(specs.count(ref),"network","Missing cross-stage shape: "+ref);
                auto s=specs.at(ref);
                auto name=safeName(ref);
                ports[ref]=net->addInput(name.c_str(),s.type,s.dims);
                require(ports[ref],"network","Cannot add input "+ref);
                ports[ref]->setAllowedFormats(1U<<static_cast<int>(s.format));
            }
            for(auto n:c.nodes)if(selected.count(n["id"].as<std::string>())) {
                try {
                    nodes.append(n,*net,ports,c.base.string());
                }
                catch(const std::exception&e) {
                    throw Error("network",e.what(),n["id"].as<std::string>());
                }
            }
            for(auto ref:outputRefs) {
                require(ports.count(ref),"network","Missing output port "+ref);
                auto*t=ports.at(ref);
                t->setName(safeName(ref).c_str());
                // The tool's file and stage-copy contract is planar. In particular,
                // segmentation prototype outputs must not silently become packed.
                t->setAllowedFormats(1U<<static_cast<int>(TensorFormat::kLINEAR));
                net->markOutput(*t);
                specs[ref]= {
                    t->getDimensions(),t->getType()
                };
            }
            for(auto out:c.root["graph"]["outputs"]) {
                auto ref=out["source"].as<std::string>();
                auto boundary=out["sram"]["release_after"];
                if(outputRefs.count(ref)&&boundary&&boundary.as<std::string>()!="auto") {
                    auto b=boundary.as<std::string>();
                    if(ports.count(b))require(setOutputSramReleaseAfter(*ports.at(ref),*ports.at(b)),"network","Cannot set SRAM boundary "+b);
                }
            }
            fs::create_directories(folder);
            YAML::Node settings,entry;
            entry["use_dyn_freq"]=false;
            entry["enable_fusion_extensions"]=c.root["build"]["enable_fusion_extensions"].as<bool>(true);
            entry["weight_buffer"]=c.root["build"]["weight_buffer_bytes"].as<int>(2097152);
            entry["sram_default_size_efficiency"]=1.0;
            entry["infer_flag"]=c.root["build"]["infer_flags"]?c.root["build"]["infer_flags"]:YAML::Load("[ASYNC_CONSUMED_OUTPUT]");
            auto configFile=fs::absolute(folder/"build_config.json");
            settings[configFile.filename().string()].push_back(entry);
            writeJson(configFile,settings);
            net->setConfigFile(configFile.c_str());
            builder->setMaxBatchSize(1);
            cfg->setMaxWorkspaceSize(size_t(1)<<30);
            cfg->setFlag(BuilderFlag::kFP16);
            engine.reset(builder->buildEngineWithConfig(*net,*cfg));
            std::string cause="Engine build failed";
            for(auto&e:log.errors)cause+="\n"+e;
            require(bool(engine),"build_engine",cause);
            context.reset(engine->createExecutionContext());
            require(bool(context),"build_engine","Execution context creation failed");
            bindings.resize(engine->getNbBindings());
            std::set<std::string> matched;
            for(auto refs: {
                inputRefs,outputRefs
            })for(auto ref:refs) {
                auto name=safeName(ref);
                int i=engine->getBindingIndex(name.c_str());
                require(i>=0,"binding","Missing binding "+name);
                auto type=engine->getBindingDataType(i);
                auto dims=engine->getBindingDimensions(i);
                auto format=engine->getBindingFormat(i);
                // RPPRT labels the flat rank-2 NMS score matrix NHWC. With no
                // spatial/channel permutation at rank <=2 this is the same byte order.
                bool flatNhwc=format==TensorFormat::kNHWC&&dims.nbDims<=2;
                require(format==TensorFormat::kLINEAR||flatNhwc,"binding","Packed/permuted external format needs an adapter: "+name);
                int externalLayout=flatNhwc?int(TensorFormat::kLINEAR):int(format);
                auto bytes=aeosgraph::tensorBytes(dims,type);
                RPPdeviceptr a;
                ck(rppMemAlloc(&a,bytes),"binding allocation");
                allocations.push_back(a);
                bindings[i]=reinterpret_cast<void*>(a);
                buffers[ref]= {
                    a,bytes,aeosgraph::dtypeName(type),shapeNode(dims),externalLayout
                };
                matched.insert(name);
                YAML::Node b;
                b["port"]=ref;
                b["name"]=name;
                b["dtype"]=buffers[ref].dtype;
                b["shape"]=buffers[ref].shape;
                b["bytes"]=bytes;
                b["layout"]=externalLayout;
                b["rpprt_format"]=static_cast<int>(format);
                b["input"]=engine->bindingIsInput(i);
                description["bindings"].push_back(b);
                if(outputRefs.count(ref))specs[ref]= {
                    dims,type,format
                };
            }
            require(matched.size()==bindings.size(),"binding","Unexpected extra engine binding");
            for(auto o:c.root["graph"]["outputs"]) {
                auto ref=o["source"].as<std::string>();
                if(!buffers.count(ref))continue;
                auto b=buffers.at(ref);
                if(o["expected_dtype"])require(o["expected_dtype"].as<std::string>()==b.dtype,"binding","Unexpected dtype for "+ref);
                if(o["expected_shape"])require(YAML::Dump(o["expected_shape"])==YAML::Dump(b.shape),"binding","Unexpected shape for "+ref);
            }
            ck(rppEventCreate(&gate,RPP_EVENT_DEFAULT),"gate create");
            for(auto out:c.root["graph"]["outputs"]) {
                auto ref=out["source"].as<std::string>();
                if(!outputRefs.count(ref)||out["transfer"]["d2h"].as<std::string>("after_graph")!="early")continue;
                earlyOutputs.insert(ref);
            }
        }
        void bindHostOutput(const std::string& ref,const std::shared_ptr<HostBuffer>& host)override {
            if(!earlyOutputs.count(ref))return;
            require(infer1::setBindingHostOutput(*context,engine->getBindingIndex(safeName(ref).c_str()),host->p,host->bytes),
                    "capture","Graph D2H requires a complete unsplit output: "+ref);
            graphHost[ref]=host;
        }
        void launch(RPPstream s)override {
            require(context->enqueue(1,bindings.data(),reinterpret_cast<rtStream_t>(s),nullptr),"execute","enqueue failed");
            log.verbose=false;
        }
        void exportTo(const fs::path&dir)override {
            auto abs=fs::absolute(dir);
            require(context->exportIR(1,bindings.data(),abs.c_str(),IRDumpPhase::kAfterInfer),"export","exportIR failed; inspect RPPRT/server logs");
            auto path=abs/"ir_rpp_graph.json";
            auto ir=YAML::LoadFile(path.string());
            for(auto graph:ir["graphs"])for(auto t:graph["tensors"]) {
                // Runtime workspaces have no initial contents or sidecar.
                if(!t["persist"]) {
                    require(t["role"].as<std::string>("")=="intermediate","export","Missing persist metadata for non-intermediate tensor");
                    continue;
                }
                auto old=fs::path(t["persist"]["path"].as<std::string>());
                auto source=old.is_absolute()?old:abs/old;
                require(fs::is_regular_file(source),"export","Missing tensor sidecar "+source.string());
                require(fs::file_size(source)>=t["persist"]["offset"].as<size_t>(0)+t["persist"]["bytes"].as<size_t>(),"export","Short tensor sidecar");
                auto dest=abs/old.filename();
                if(source!=dest)fs::copy_file(source,dest,fs::copy_options::overwrite_existing);
                t["persist"]["path"]=dest.filename().string();
            }
            for(auto kv:graphHost) {
                bool found=false;
                for(auto graph:ir["graphs"])for(auto tensor:graph["tensors"]) {
                    if(tensor["name"].as<std::string>()!=safeName(kv.first))continue;
                    const auto memory=tensor["memory_ref"].as<std::string>();
                    const auto offset=tensor["memory_offset"].as<size_t>(0);
                    for(auto lane:graph["streams"])for(auto node:lane.second) {
                        if(node["type"].as<std::string>()!="transfer")continue;
                        auto params=node["params"];
                        if(params["src"]["memory_ref"].as<std::string>()!=memory ||
                           params["src"]["offset"].as<size_t>(0)!=offset)continue;
                        auto destination=params["dst"]["memory_ref"].as<std::string>();
                        auto allocation=ir["memory"][destination];
                        if(!allocation || allocation["type"].as<std::string>()!="host")continue;
                        require(!found,"export","Ambiguous graph host output "+kv.first);
                        require(params["dst"]["offset"].as<size_t>(0)==0,"export","Unsupported host output offset");
                        description["host_outputs"][kv.first]=destination;
                        found=true;
                    }
                }
                require(found,"export","Missing graph D2H for "+kv.first);
            }
            writeJson(path,ir);
            description["ir"]="ir_rpp_graph.json";
        }
    };
#endif
    struct IRStage:Stage {
        RPPgraphIR ir=nullptr;
        RPPgraphIRExec exec=nullptr;
        RPPgraphExec graph=nullptr;
        ~IRStage() {
            if(exec)rppGraphIRExecDestroy(exec);
            if(ir)rppGraphIRDestroy(ir);
        }
        IRStage(const YAML::Node&d,const fs::path&folder,Device&device) {
            description=YAML::Clone(d);
            require(!d["notifications"] || d["notifications"].size()==0,"package",
                    "External notification package: re-export with graph-internal D2H");
            ck(rppGraphIRLoad(&ir,fs::absolute(folder/d["ir"].as<std::string>()).c_str(),0),"IR load");
            if(d["host_outputs"])for(auto kv:d["host_outputs"]) {
                auto ref=kv.first.as<std::string>(); size_t bytes=0;
                for(auto b:d["bindings"])if(b["port"].as<std::string>()==ref)bytes=b["bytes"].as<size_t>();
                require(bytes>0,"package","Missing host output binding "+ref);
                auto host=std::make_shared<HostBuffer>(bytes);
                ck(rppGraphIRBindMemory(ir,kv.second.as<std::string>().c_str(),reinterpret_cast<RPPdeviceptr>(host->p),bytes),"IR host binding");
                graphHost[ref]=host;
            }
            auto instantiateResult=rppGraphIRInstantiate(&exec,ir,device.context,0);
            if(instantiateResult!=RPP_SUCCESS) {
                int code=0;
                char message[512]= {
                    0
                };
                rppGraphIRGetLastError(ir,&code,message,sizeof(message));
                throw Error("ir_instantiate","ret="+std::to_string(int(instantiateResult))+" "+message);
            }
            ck(rppGraphIRExecGetRuntimeGraphExec(exec,&graph),"IR graphExec");
            ck(rppEventCreate(&gate,0),"IR gate");
            for(auto b:d["bindings"]) {
                RPPdeviceptr address;
                size_t bytes;
                auto name=b["name"].as<std::string>();
                RPP_GRAPH_IR_TENSOR_DESC tensor{};
                ck(rppGraphIRGetTensorDescByName(ir,name.c_str(),&tensor),"IR tensor desc "+name);
                size_t allocationBytes=0;
                ck(rppGraphIRExecGetMemoryAddress(exec,tensor.memory,&address,&allocationBytes),"IR tensor memory "+name);
                require(tensor.memoryOffset<=allocationBytes&&tensor.bytes<=allocationBytes-tensor.memoryOffset,"package","IR tensor outside memory");
                address+=tensor.memoryOffset; bytes=tensor.bytes;
                require(bytes==b["bytes"].as<size_t>(),"package","IR tensor size mismatch");
                buffers[b["port"].as<std::string>()]= {
                    address,bytes,b["dtype"].as<std::string>(),b["shape"],b["layout"].as<int>()
                };
            }
            size_t count;
            ck(rppGraphIRGetTensorCount(ir,&count),"IR tensors");
            for(size_t i=0;i<count;++i) {
                RPP_GRAPH_IR_TENSOR_DESC t {
                };
                ck(rppGraphIRGetTensorDescByIndex(ir,i,&t),"IR tensor desc");
                if(t.role!=RPP_GRAPH_IR_TENSOR_ROLE_WEIGHT)continue;
                auto file=fs::path(t.persistPath);
                auto b=readBytes(file.is_absolute()?file:folder/file);
                require(t.persistOffset<=b.size()&&t.bytes<=b.size()-t.persistOffset,"package","Short weight file");
                ck(rppGraphIRWriteTensorByIndex(exec,i,b.data()+t.persistOffset,t.bytes),"IR weight upload");
            }

        }
        void launch(RPPstream s)override {
            ck(rppGraphLaunch(graph,s),"IR graph launch");
        }
    };
    struct Chain {
        Device&dev;
        const Config&cfg;
        std::vector<std::unique_ptr<Stage>> stages;
        std::map<std::string,std::shared_ptr<HostBuffer>> inputHost,outputHost;
        std::vector<YAML::Node> inputs;
        std::map<std::string,std::vector<unsigned char>> output;
        double lastSubmissionMs=0;
        Chain(Device&d,const Config&c):dev(d),cfg(c) {
            for(auto x:c.root["graph"]["inputs"])inputs.push_back(x);
        }
        void prepare() {
            for(auto in:inputs) {
                auto ref="$input."+in["name"].as<std::string>();
                size_t bytes=0;
                for(auto&s:stages)if(s->buffers.count(ref))bytes=s->buffers.at(ref).bytes;
                require(bytes>0,"binding","Unused external input "+ref);
                inputHost[ref]=std::make_shared<HostBuffer>(bytes);
            }
            for(auto o:cfg.root["graph"]["outputs"]) {
                auto ref=o["source"].as<std::string>();
                size_t bytes=0;
                for(auto&s:stages)if(s->buffers.count(ref))bytes=s->buffers.at(ref).bytes;
                require(bytes>0,"binding","Missing final output "+ref);
                for(auto&s:stages)if(s->graphHost.count(ref))outputHost[ref]=s->graphHost.at(ref);
                if(!outputHost.count(ref))outputHost[ref]=std::make_shared<HostBuffer>(bytes);
                for(auto&s:stages)s->bindHostOutput(ref,outputHost.at(ref));
            }
        }
        void frame(size_t frameIndex) {
            for(auto in:inputs) {
                auto name=in["name"].as<std::string>(),ref="$input."+name;
                auto path=cfg.root["validation"]["inputs"][name];
                require(bool(path),"input","No validation.inputs."+name);
                std::string file;
                if(path.IsSequence()) {
                    require(path.size()>0,"input","Empty frame list");
                    file=path[frameIndex%path.size()].as<std::string>();
                }
                else file=path.as<std::string>();
                std::vector<unsigned char> data;
                if(in["encoding"].as<std::string>("tensor")=="image") {
                    auto image=readImage(cfg.base/file);
                    require(image.height==in["shape"][1].as<int>()&&image.width==in["shape"][2].as<int>(),
                        "image","Source image resolution differs from exported graph input: "+file);
                    data=std::move(image.rgb);
                } else data=readBytes(cfg.base/file);
                auto host=inputHost.at(ref);
                require(data.size()==host->bytes,"input","Input size mismatch: "+file);
                std::memcpy(host->p,data.data(),data.size());
            }
        }
        double run() {
            auto start=Clock::now();
            std::map<std::string,Buffer> produced;
            std::set<std::string> early;
            try {
                for(auto&s:stages) {
                    for(auto b:s->description["bindings"]) {
                        if(!b["input"].as<bool>())continue;
                        auto ref=b["port"].as<std::string>();
                        auto dst=s->buffers.at(ref);
                        if(ref.rfind("$input.",0)==0) {
                            ck(rppMemcpyHtoDAsync(dst.address,inputHost.at(ref)->p,dst.bytes,dev.main),"input H2D");
                        }
                        else {
                            require(produced.count(ref),"execute","Missing producer "+ref);
                            auto src=produced.at(ref);
                            require(src.bytes==dst.bytes&&src.dtype==dst.dtype&&src.layout==dst.layout&&YAML::Dump(src.shape)==YAML::Dump(dst.shape),"execute","Stage boundary dtype/size mismatch "+ref);
                            ck(rppMemcpyDtoDAsync(dst.address,src.address,dst.bytes,dev.main),"stage D2D");
                        }
                    }
                    s->launch(dev.main);
                    s->ran=true;
                    for(auto b:s->description["bindings"])if(!b["input"].as<bool>())produced[b["port"].as<std::string>()]=s->buffers.at(b["port"].as<std::string>());
                    for(auto kv:s->graphHost)early.insert(kv.first);
                }
                for(auto o:cfg.root["graph"]["outputs"]) {
                    auto ref=o["source"].as<std::string>();
                    if(early.count(ref)||o["transfer"]["d2h"].as<std::string>("after_graph")=="none")continue;
                    auto src=produced.at(ref);
                    ck(rppMemcpyDtoHAsync(outputHost.at(ref)->p,src.address,src.bytes,dev.main),"output D2H");
                }
                lastSubmissionMs=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                dev.sync();
            }
            catch(...) {
                rppStreamSynchronize(dev.main);
                rppStreamSynchronize(dev.copy);
                throw;
            }
            double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            // Correctness readback for outputs excluded from timed D2H.
            for(auto o:cfg.root["graph"]["outputs"]) {
                auto ref=o["source"].as<std::string>();
                if(o["transfer"]["d2h"].as<std::string>("after_graph")=="none") {
                    auto b=produced.at(ref);
                    ck(rppMemcpyDtoH(outputHost.at(ref)->p,b.address,b.bytes),"validation readback");
                }
                output[o["name"].as<std::string>()]=outputHost.at(ref)->vector();
            }
            return ms;
        }
    };
#ifndef FGT_REPLAY_ONLY
    static Specs initialSpecs(const Config&c) {
        Specs s;
        for(auto in:c.root["graph"]["inputs"])s["$input."+in["name"].as<std::string>()]= {
            aeosgraph::dimensions(in["shape"]),aeosgraph::dtype(in["dtype"].as<std::string>())
        };
        return s;
    }
#endif
    static std::vector<std::vector<std::string>> groups(const Config&c,const std::string&variant) {
        if(variant=="baseline")return c.partitions;
        // Keep the detector output and NMS workspaces in different SRAM lifetimes.
        // Baseline groups are preprocess, detector, score preparation and NMS.
        if(c.root["build"]["fuse_preprocess_only"].as<bool>(false)) {
            auto stages=c.partitions;
            require(stages.size()==4 && stages[1]==std::vector<std::string>{"detector"} &&
                    stages[2]==std::vector<std::string>{"prenms"} && stages[3]==std::vector<std::string>{"nms"},
                    "schema","Staged detection requires the default detection partitions");
            stages[0].insert(stages[0].end(),stages[1].begin(),stages[1].end());
            stages.erase(stages.begin()+1);
            return stages;
        }
        std::vector<std::string>ids;
        for(auto n:c.nodes)ids.push_back(n["id"].as<std::string>());
        return {
            ids
        };
    }
    static YAML::Node manifest(const fs::path&p) {
        auto m=YAML::LoadFile((p/"manifest.yaml").string());
        require(m["complete"].as<bool>(false),"package","Incomplete export package");
        return m;
    }
    static YAML::Node stats(std::vector<double> v) {
        std::sort(v.begin(),v.end());
        YAML::Node r;
        double sum=0;
        for(auto x:v)sum+=x;
        r["mean_ms"]=sum/v.size();
        r["median_ms"]=v[v.size()/2];
        r["p95_ms"]=v[std::min(v.size()-1,size_t(std::ceil(v.size()*.95)-1))];
        r["min_ms"]=v.front();
        r["max_ms"]=v.back();
        r["serial_fps"]=1000/(sum/v.size());
        return r;
    }
    struct RunResult {
        YAML::Node timing;
        std::vector<std::map<std::string,std::vector<unsigned char>>> frames;
        std::vector<std::map<std::string,std::vector<unsigned char>>> repeatFrames;
        std::map<std::string,std::string> types;
    };
    static size_t frameCount(const Config&c) {
        size_t count=1;
        for(auto kv:c.root["validation"]["inputs"])if(kv.second.IsSequence())count=std::max(count,kv.second.size());
        for(auto kv:c.root["validation"]["inputs"])if(kv.second.IsSequence())require(kv.second.size()==1||kv.second.size()==count,"input","Input frame-list lengths differ");
        return count;
    }
#ifndef FGT_REPLAY_ONLY
    static void nativeStages(Chain&chain,const std::string&variant,const fs::path&dir) {
        auto specs=initialSpecs(chain.cfg);
        int index=0;
        for(auto ids:groups(chain.cfg,variant)) {
            auto path=dir/("stage"+std::to_string(index++));
            chain.stages.emplace_back(new NativeStage(chain.cfg,ids,specs,path));
        }
    }
#else
    static void nativeStages(Chain&,const std::string&,const fs::path&) {
        throw Error("runtime","This replay-only executable cannot build native engines");
    }
#endif
    static RunResult evaluate(Device&device,const Config&c,const fs::path&package,const std::string&path,int warmup,int iterations) {
        Chain chain(device,c);
        auto begin=Clock::now();
        bool native=path.find("native")!=std::string::npos;
        std::string variant=path.rfind("baseline",0)==0?"baseline":"fused";
        fs::path scratch=fs::temp_directory_path()/("fgt-native-"+std::to_string(getpid())+"-"+variant);
        if(native) {
            auto m=manifest(package);
            for(auto source:m["sources"]) {
                auto file=source["path"].as<std::string>();
                require(fs::is_regular_file(file)&&hashFile(file)==source["fnv1a64"].as<std::string>(),"resource","Native source model missing/changed: "+file);
            }
            nativeStages(chain,variant,scratch);
        }
        else {
            auto m=manifest(package);
            require(bool(m["variants"][variant]),"package","Variant not exported "+variant);
            for(auto stage:m["variants"][variant]) {
                auto folder=package/stage["directory"].as<std::string>();
                chain.stages.emplace_back(new IRStage(stage,folder,device));
            }
        }
        chain.prepare();
        RunResult result;
        result.timing["setup_ms"]=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
        for(auto out:c.root["graph"]["outputs"]) {
            auto ref=out["source"].as<std::string>();
            for(auto&s:chain.stages)if(s->buffers.count(ref))result.types[out["name"].as<std::string>()]=s->buffers.at(ref).dtype;
        }
        auto count=frameCount(c);
        for(size_t f=0;f<count;++f) {
            chain.frame(f);
            chain.run();
            result.frames.push_back(chain.output);
            chain.run();
            result.repeatFrames.push_back(chain.output);
            for(auto out:c.root["graph"]["outputs"]) {
                auto name=out["name"].as<std::string>();
                auto first=result.frames.back().at(name),repeat=chain.output.at(name);
                if(name=="indices"&&chain.output.count("count")) {
                    int32_t count=0;
                    memcpy(&count,chain.output.at("count").data(),4);
                    if(count>=0&&size_t(count)*8<=first.size()&&size_t(count)*8<=repeat.size()) {
                        first.resize(size_t(count)*8);
                        repeat.resize(size_t(count)*8);
                    }
                }
                auto check=compareTensor(first,repeat,result.types.at(name),0,0,true);
                check["frame"]=f;
                check["output"]=name;
                result.timing["repeatability"].push_back(check);
            }
        }
        for(int i=0;i<warmup;++i) {
            chain.frame(i%count);
            chain.run();
        }
        std::vector<double> samples,submissions;
        for(int i=0;i<iterations;++i) {
            chain.frame(i%count);
            samples.push_back(chain.run());
            submissions.push_back(chain.lastSubmissionMs);
        }
        auto setup=result.timing["setup_ms"].as<double>();
        auto repeatability=YAML::Clone(result.timing["repeatability"]);
        result.timing=stats(samples);
        result.timing["repeatability"]=repeatability;
        result.timing["setup_ms"]=setup;
        result.timing["host_submission"]=stats(submissions);
        result.timing["iterations"]=iterations;
        result.timing["warmup"]=warmup;
        result.timing["scope"]="input H2D + graph chain + stage D2D + requested output D2H + both streams sync; excludes disk IO/setup";
        if(native) {
            chain.stages.clear();
            fs::remove_all(scratch);
        }
        return result;
    }
    static YAML::Node checkResults(const Config&c,const RunResult&a,const RunResult&b,bool strict) {
        YAML::Node report;
        bool pass=true;
        double atol=c.root["validation"]["tensor_tolerance"]["atol"].as<double>(.001),rtol=c.root["validation"]["tensor_tolerance"]["rtol"].as<double>(.01);
        require(a.frames.size()==b.frames.size(),"compare","Frame count mismatch");
        for(size_t f=0;f<a.frames.size();++f)for(auto out:c.root["graph"]["outputs"]) {
            auto name=out["name"].as<std::string>();
            if(!strict&&(name=="indices"||name=="count")&&c.root["validation"]["detection_match"])continue;
            require(a.types.at(name)==b.types.at(name),"compare","Output dtype mismatch "+name);
            bool exact=strict;
            for(auto n:c.root["validation"]["exact_outputs"])exact=exact||n.as<std::string>()==name;
            auto av=a.frames[f].at(name),bv=b.frames[f].at(name);
            if(name=="indices"&&a.frames[f].count("count")&&b.frames[f].count("count")) {
                int32_t na=0,nb=0;
                require(a.frames[f].at("count").size()>=4&&b.frames[f].at("count").size()>=4,"compare","Missing NMS count");
                memcpy(&na,a.frames[f].at("count").data(),4);
                memcpy(&nb,b.frames[f].at("count").data(),4);
                require(na>=0&&nb>=0&&size_t(na)*8<=av.size()&&size_t(nb)*8<=bv.size(),"compare","Invalid NMS count");
                av.resize(size_t(na)*8);
                bv.resize(size_t(nb)*8);
            }
            auto r=compareTensor(av,bv,a.types.at(name),atol,rtol,exact);
            r["output"]=name;
            r["frame"]=f;
            pass=pass&&r["pass"].as<bool>();
            report["tensors"].push_back(r);
        }
        // NMS class/index pairs are order-independent across different partitions.
        if(!strict&&c.root["validation"]["detection_match"]) {
            for(size_t f=0;f<a.frames.size();++f) {
                auto r=compareDetections(a.frames[f],b.frames[f],c.root["validation"]["detection_match"]["iou_min"].as<double>(.99));
                r["frame"]=f;
                pass=pass&&r["pass"].as<bool>();
                report["detections"].push_back(r);
            }
        }
        report["pass"]=pass;
        return report;
    }
    // A variant can travel on its own, without YAML, source model paths or build metadata.
    static void writeRunIndex(const fs::path& root, const std::string& variant, const YAML::Node& manifest) {
        const auto stages=manifest["variants"][variant];
        std::ostringstream out;
        out << "graphir-run 1 " << stages.size() << '\n';
        for(auto o:manifest["outputs"])
            out << "output " << safeName(o["source"].as<std::string>()) << ' '
                << o["name"].as<std::string>() << '\n';
        for(size_t i=0;i<stages.size();++i) {
            const auto hosts=stages[i]["host_outputs"];
            if(hosts)for(auto kv:hosts)
                out << "host " << i << ' ' << safeName(kv.first.as<std::string>()) << ' '
                    << kv.second.as<std::string>() << '\n';
        }
        for(auto f:manifest["files"]) {
            const auto file=f["path"].as<std::string>();
            if(file.rfind(variant+"/stage",0)!=0)continue;
            out << "file " << f["bytes"].as<size_t>() << ' ' << f["fnv1a64"].as<std::string>()
                << ' ' << std::quoted(file.substr(variant.size()+1)) << '\n';
        }
        const auto text=out.str();
        writeBytes(root/variant/"run.txt",{text.begin(),text.end()});
    }
    int execute(const std::string&command,const Config&c,const fs::path&package,const std::string&selection,int warmup,int iterations) {
        if(command=="inspect") {
            inspectPackage(package);
            std::cout<<"Package inventory verified: "<<package<<'\n';
            return 0;
        }
        // Startup-only opt-in: check before plugins or contexts can load modules.
        // Pure IR replay uses modules already packaged in the exported graph.
        const bool needsNative = command=="export" || command=="validate" ||
                                 command=="compare" || selection.find("native")!=std::string::npos;
        const char* intercept = std::getenv("AEOS_MODULE_INTERCEPT");
        if(needsNative && intercept && std::strcmp(intercept,"1")==0) {
            using Query = int (*)();
            auto query = reinterpret_cast<Query>(dlsym(RTLD_DEFAULT,"aeosModuleInterceptEnabled"));
            require(query && query()==1,"module_intercept",
                    "Module interception was requested but is not active; start a new process with "
                    "scripts/run-fused-graph-tool.sh --module-intercept -- COMMAND ...");
        }
        // Keep dynamically loaded plugin libraries alive until all engines are destroyed.
        std::vector<void*> libraries;
        if(needsNative)for(auto p:c.root["plugins"]) {
            auto path=p["library"].as<std::string>();
            if(path.find('/')!=std::string::npos)path=(c.base/path).string();
            void*h=dlopen(path.c_str(),RTLD_NOW|RTLD_GLOBAL);
            if(!h)throw Error("resource",std::string("Cannot load plugin ")+path+": "+dlerror());
            libraries.push_back(h);
        }
        if(command=="validate") {
            Device device(c.root["runtime"]["device"].as<int>(0));
            Chain chain(device,c);
            auto dir=fs::temp_directory_path()/("fgt-validate-"+std::to_string(getpid()));
            nativeStages(chain,"fused",dir);
            if(selection=="capture") {
                chain.prepare();
                chain.frame(0);
                chain.run();
            }
            std::cout<<"Validation passed: "<<selection<<'\n';
            chain.stages.clear();
            fs::remove_all(dir);
            return 0;
        }
        if(command=="export") {
            require(!fs::exists(package),"export","Destination exists; select a new export directory: "+package.string());
            fs::path temp=package.string()+".partial-"+std::to_string(getpid());
            require(!fs::exists(temp),"export","Partial directory already exists: "+temp.string());
            fs::create_directories(temp);
            Config resolved=c;
            resolved.root.reset(YAML::Clone(c.root));
            resolved.base=temp;
            resolved.file=temp/"resolved.yaml";
            for(auto node:resolved.root["graph"]["nodes"])if(node["kind"].as<std::string>()=="onnx")node["file"]=fs::absolute(c.base/node["file"].as<std::string>()).string();
            for(auto in:c.root["graph"]["inputs"]) {
                auto name=in["name"].as<std::string>();
                auto files=c.root["validation"]["inputs"][name];
                require(bool(files),"input","Missing input file "+name);
                YAML::Node copied;
                size_t count=files.IsSequence()?files.size():1;
                for(size_t i=0;i<count;++i) {
                    auto file=files.IsSequence()?files[i].as<std::string>():files.as<std::string>();
                    auto extension=in["encoding"].as<std::string>("tensor")=="image"?fs::path(file).extension().string():".bin";
                    auto rel=fs::path("inputs")/(name+"_"+std::to_string(i)+extension);
                    writeBytes(temp/rel,readBytes(c.base/file));
                    copied.push_back(rel.string());
                }
                resolved.root["validation"]["inputs"][name]=copied;
            }
            writeYaml(resolved.file,resolved.root);
            resolved=loadConfig(resolved.file);
            YAML::Node m;
            m["schema_version"]=1;
            m["complete"]=false;
            m["config"]="resolved.yaml";
            m["name"]=c.root["name"].as<std::string>("network");
            m["outputs"]=c.root["graph"]["outputs"];
            m["checksum_algorithm"]="fnv1a64";
            int version=0;
            ck(rppDriverGetVersion(&version),"driver version");
            m["driver_version"]=version;
            m["source_config_fnv1a64"]=hashFile(c.file);
#ifndef FGT_REPLAY_ONLY
            m["rpprt_header_version"]=OPENRT_VERSION;
            Dl_info sdk {
            };
            auto symbol=dlsym(RTLD_DEFAULT,"createInferBuilder_INTERNAL");
            if(symbol&&dladdr(symbol,&sdk)&&sdk.dli_fname) {
                m["rpprt_library"]=sdk.dli_fname;
                m["rpprt_library_fnv1a64"]=hashFile(sdk.dli_fname);
            }
#endif
            m["tool_fnv1a64"]=hashFile("/proc/self/exe");
            for(auto node:resolved.nodes)if(node["kind"].as<std::string>()=="onnx") {
                YAML::Node source;
                source["kind"]="onnx";
                source["node"]=node["id"].as<std::string>();
                source["path"]=node["file"].as<std::string>();
                source["fnv1a64"]=hashFile(source["path"].as<std::string>());
                m["sources"].push_back(source);
            }
            // The runtime plugin loader caches per-context module/function handles.
            // Keep this context alive across every partition and export variant.
            Device device(c.root["runtime"]["device"].as<int>(0));
            for(std::string variant: {
                "fused","baseline"
            }) {
                if(selection!="all"&&selection.find(variant)==std::string::npos)continue;
                Chain chain(device,resolved);
                nativeStages(chain,variant,temp/variant);
                chain.prepare();
                chain.frame(0);
                chain.run();
                int i=0;
                for(auto&s:chain.stages) {
                    auto dir=temp/variant/("stage"+std::to_string(i++));
                    s->exportTo(dir);
                    auto d=YAML::Clone(s->description);
                    d["directory"]=fs::relative(dir,temp).string();
                    m["variants"][variant].push_back(d);
                }
                for(auto kv:chain.output)writeBytes(temp/variant/"reference"/(kv.first+".bin"),kv.second);
            }
            require(m["variants"].size()>0,"export","No variants selected");
            for(auto f:fs::recursive_directory_iterator(temp))if(f.is_regular_file()) {
                YAML::Node item;
                item["path"]=fs::relative(f.path(),temp).string();
                item["bytes"]=fs::file_size(f.path());
                item["fnv1a64"]=hashFile(f.path());
                m["files"].push_back(item);
            }
            for(auto entry:m["variants"]) {
                const auto variant=entry.first.as<std::string>();
                writeRunIndex(temp,variant,m);
                const auto file=variant+"/run.txt";
                YAML::Node item;
                item["path"]=file;
                item["bytes"]=fs::file_size(temp/file);
                item["fnv1a64"]=hashFile(temp/file);
                m["files"].push_back(item);
            }
            m["complete"]=true;
            writeYaml(temp/"manifest.yaml",m);
            inspectPackage(temp);
            fs::rename(temp,package);
            std::cout<<"Export complete: "<<package<<'\n';
            return 0;
        }
        inspectPackage(package);
        Device device(c.root["runtime"]["device"].as<int>(0));
        if(command=="run") {
            auto r=evaluate(device,c,package,selection,warmup,iterations);
            writeJson(package/"reports"/(selection+"-timing.json"),r.timing);
            for(size_t f=0;f<r.frames.size();++f)for(auto kv:r.frames[f])writeBytes(package/"reports"/selection/("frame"+std::to_string(f))/(kv.first+".bin"),kv.second);
            for(size_t f=0;f<r.repeatFrames.size();++f)for(auto kv:r.repeatFrames[f])writeBytes(package/"reports"/selection/("repeat"+std::to_string(f))/(kv.first+".bin"),kv.second);
            std::cout<<json(r.timing)<<'\n';
            return 0;
        }
        require(command=="compare","cli","Unknown command");
        std::map<std::string,RunResult>results;
        YAML::Node report;
        for(std::string path: {
            "fused-native","fused-ir","baseline-native","baseline-ir"
        }) {
            results[path]=evaluate(device,c,package,path,warmup,iterations);
            report["timing"][path]=results[path].timing;
            for(size_t f=0;f<results[path].frames.size();++f)for(auto kv:results[path].frames[f])writeBytes(package/"reports"/path/("frame"+std::to_string(f))/(kv.first+".bin"),kv.second);
            for(size_t f=0;f<results[path].repeatFrames.size();++f)for(auto kv:results[path].repeatFrames[f])writeBytes(package/"reports"/path/("repeat"+std::to_string(f))/(kv.first+".bin"),kv.second);
        }
        bool ok=true;
        bool repeatable=true;
        for(const auto& result:results)for(auto check:result.second.timing["repeatability"])repeatable=repeatable&&check["pass"].as<bool>();
        report["repeatability_pass"]=repeatable;
        if(c.root["validation"]["require_repeatability"].as<bool>(true))ok=ok&&repeatable;
        for(auto pair:std::vector<std::pair<std::string,std::string>> {
            {
                "fused-native","fused-ir"
            }, {
                "baseline-native","baseline-ir"
            }, {
                "baseline-ir","fused-ir"
            }
        }) {
            auto r=checkResults(c,results.at(pair.first),results.at(pair.second),pair.first.find("native")!=std::string::npos&&c.root["validation"]["native_ir_exact"].as<bool>(true));
            ok=ok&&r["pass"].as<bool>();
            report["comparisons"][pair.first+"_vs_"+pair.second]=r;
        }
        report["pass"]=ok;
        report["speedup"]=results["baseline-ir"].timing["median_ms"].as<double>()/results["fused-ir"].timing["median_ms"].as<double>();
        report["speedup_valid"]=ok;
        report["source_config_fnv1a64"]=hashFile(c.file);
        writeJson(package/"reports"/"summary.json",report);
        writeJson(package/"reports"/"correctness.json",report["comparisons"]);
        std::string csv="path,mean_ms,median_ms,p95_ms,serial_fps\n";
        for(const auto& kv:results) {
            csv+=kv.first;
            for(auto key: {
                "mean_ms","median_ms","p95_ms","serial_fps"
            })csv+=","+kv.second.timing[key].as<std::string>();
            csv+="\n";
        }
        writeBytes(package/"reports"/"timing.csv", {
            csv.begin(),csv.end()
        });
        std::cout<<"Comparison "<<(ok?"passed":"FAILED")<<", report: "<<package/"reports"/"summary.json"<<'\n';
        return ok?0:2;
    }
}
