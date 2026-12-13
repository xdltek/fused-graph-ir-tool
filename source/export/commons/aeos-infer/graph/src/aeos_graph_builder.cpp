#include "aeos_graph_builder.h"
#include "yuv2rgb_plugin.h"
#include "nmspre_plugin.h"
#include "seg_nms_prepare_plugin.h"
#include <filesystem>
#include <set>
#include <stdexcept>
#include <limits>
#include <cmath>
namespace aeosgraph {
    using namespace infer1;
    static void need(bool ok, const std::string& why) {
        if (!ok) throw std::runtime_error(why);
    }
    DataType dtype(const std::string& s) {
        static const std::map<std::string,DataType> types {
            {
                "float32",DataType::kFLOAT
            }, {
                "float16",DataType::kHALF
            },
            {
                "bf16",DataType::kBF
            }, {
                "uint8",DataType::kUINT8
            }, {
                "int8",DataType::kINT8
            }, {
                "int32",DataType::kINT32
            },
            {
                "uint32",DataType::kUINT32
            }, {
                "int16",DataType::kINT16
            }, {
                "uint16",DataType::kUINT16
            }
        };
        auto it=types.find(s);
        need(it!=types.end(),"Unsupported dtype: "+s);
        return it->second;
    }
    std::string dtypeName(DataType t) {
        for(auto s: {
            "float32","float16","bf16","uint8","int8","int32","uint32","int16","uint16"
        }) if(dtype(s)==t)return s;
        throw std::runtime_error("Unsupported binding dtype");
    }
    Dims dimensions(const YAML::Node& n) {
        need(n.IsSequence() && n.size()>0 && n.size()<=8,"Shape requires 1..8 fixed positive dimensions");
        Dims d {
        };
        d.nbDims=n.size();
        for(int i=0;i<d.nbDims;++i) {
            d.d[i]=n[i].as<int>();
            need(d.d[i]>0,"Dynamic/zero shape is unsupported");
        }
        return d;
    }
    size_t tensorBytes(const Dims& d,DataType t) {
        need(d.nbDims>0 && d.nbDims<=8,"Invalid tensor rank");
        size_t b=(t==DataType::kUINT8||t==DataType::kINT8)?1:(t==DataType::kFLOAT||t==DataType::kINT32||t==DataType::kUINT32)?4:2;
        for(int i=0;i<d.nbDims;++i) {
            need(d.d[i]>0 && b<=std::numeric_limits<size_t>::max()/d.d[i],"Invalid/overflow tensor size");
            b*=d.d[i];
        }
        return b;
    }
    Weights NodeBuilder::scalar(float x) {
        floats_.push_back( {
            x
        });
        return {
            DataType::kFLOAT,floats_.back().data(),1
        };
    }
    ITensor* NodeBuilder::constant(INetworkDefinition& n,float x) {
        auto*l=n.addConstant(Dims {
            1, {
                1
            }
        },scalar(x));
        need(l,"Cannot add constant");
        return l->getOutput(0);
    }
    void NodeBuilder::append(const YAML::Node& cfg,INetworkDefinition& net,Ports& ports,const std::string& base) {
        auto id=cfg["id"].as<std::string>(),kind=cfg["kind"].as<std::string>();
        auto p=cfg["params"];
        auto input=[&](const std::string& name)->ITensor* {
            need(bool(cfg["inputs"][name]),id+": missing input "+name);
            auto ref=cfg["inputs"][name].as<std::string>();
            need(ports.count(ref),id+": missing port "+ref);
            return ports.at(ref);
        };
        auto put=[&](const std::string& port,ITensor* t) {
            need(t,id+": null output "+port);
            need(!ports.count(id+"."+port),"Duplicate port");
            ports[id+"."+port]=t;
        };
        ILayer* layer=nullptr;
        if(kind=="onnx") {
            std::set<ITensor*> oldIn,oldOut;
            for(int i=0;i<net.getNbInputs();++i)oldIn.insert(net.getInput(i));
            for(int i=0;i<net.getNbOutputs();++i)oldOut.insert(net.getOutput(i));
            auto parser=std::shared_ptr<onnxparser::IParser>(onnxparser::createParser(net,logger_),[](auto*x) {
                x->destroy();
            });
            need(bool(parser),id+": cannot create ONNX parser");
            auto file=(std::filesystem::path(base)/cfg["file"].as<std::string>()).lexically_normal().string();
            if(!parser->parseFromFile(file.c_str(),int(ILogger::Severity::kWARNING))) {
                std::string why=id+": ONNX parse failed";
                for(int i=0;i<parser->getNbErrors();++i)why+="\n"+std::string(parser->getError(i)->desc());
                throw std::runtime_error(why);
            }
            parsers_.push_back(parser);
            std::vector<ITensor*> added;
            for(int i=0;i<net.getNbInputs();++i)if(!oldIn.count(net.getInput(i)))added.push_back(net.getInput(i));
            need(added.size()==cfg["inputs"].size(),id+": ONNX input mapping must cover every input");
            for(auto* original:added) {
                auto name=std::string(original->getName());
                auto*replacement=input(name);
                const auto declared=original->getType();
                if(declared==DataType::kFLOAT || declared==DataType::kBF || declared==DataType::kHALF) {
                    if(replacement->getType()!=DataType::kBF) {
                        // External FLOAT/HALF bindings are storage formats. Build
                        // a real BF16 input conversion before arithmetic. Internal
                        // plugin/op edges require a user-visible conversion node.
                        need(oldIn.count(replacement) && (replacement->getType()==DataType::kFLOAT || replacement->getType()==DataType::kHALF),
                             id+": ONNX arithmetic input "+name+" requires BF16; add Identity/Convert(dtype: bf16) after its producer");
                        auto*cast=net.addIdentity(*replacement);
                        need(cast,id+": cannot convert external input to BF16");
                        cast->setName((id+"_input_"+name+"_bf16").c_str());
                        cast->setOutputType(0,DataType::kBF);cast->getOutput(0)->setType(DataType::kBF);
                        replacement=cast->getOutput(0);
                    }
                    original->setType(DataType::kBF);
                } else need(replacement->getType()==declared,id+": ONNX non-floating input dtype mismatch "+name);
                auto a=original->getDimensions(),b=replacement->getDimensions();
                int offset=(a.nbDims==b.nbDims+1&&a.d[0]==1)?1:0;
                need(a.nbDims-offset==b.nbDims,id+": ONNX rank mismatch "+name);
                bool dynamicInput=false;
                for(int i=0;i<b.nbDims;++i) {
                    need(a.d[i+offset]<=0||a.d[i+offset]==b.d[i],id+": ONNX shape mismatch "+name);
                    dynamicInput=dynamicInput||a.d[i+offset]<=0;
                    a.d[i+offset]=b.d[i];
                }
                if(dynamicInput)original->setDimensions(a);
                int count=0;
                for(int i=0;i<net.getNbLayers();++i) {
                    auto*l=net.getLayer(i);
                    for(int j=0;j<l->getNbInputs();++j)if(l->getInput(j)==original) {
                        l->setInput(j,*replacement);
                        ++count;
                    }
                }
                need(count>0,id+": ONNX input is unused");
                net.removeTensor(*original);
            }
            std::vector<ITensor*> outs;
            for(int i=0;i<net.getNbOutputs();++i)if(!oldOut.count(net.getOutput(i)))outs.push_back(net.getOutput(i));
            std::set<ITensor*> mapped;
            for(auto kv:cfg["outputs"]) {
                auto port=kv.first.as<std::string>(),name=kv.second.as<std::string>();
                ITensor*t=nullptr;
                for(auto*x:outs)if(name==x->getName())t=x;
                need(t,id+": ONNX output not found "+name);
                if(cfg["output_types"][port])t->setType(dtype(cfg["output_types"][port].as<std::string>()));
                put(port,t);
                mapped.insert(t);
            }
            need(mapped.size()==outs.size(),id+": ONNX output mapping must cover every output");
            for(auto*t:outs)net.unmarkOutput(*t);
            return;
        }
        if(kind=="plugin") {
            auto creator=cfg["creator"].as<std::string>();
            std::shared_ptr<IPluginV2> plugin;
            if(creator=="YUV2RGB"||creator=="YUV2RGBPlugin") {
                auto*d=input("input");
                auto shape=d->getDimensions();
                need(shape.nbDims==3&&shape.d[2]==3,id+": YUV2RGB requires [storage_height,width/2,3]");
                need(shape.d[0]%2==0&&shape.d[1]>0&&shape.d[1]*2<=4095,id+": I420 width must be even and <=4094 for current kernel launch");
                plugin=std::make_shared<YUV2RGBPlugin>();
            }
            else if(creator=="NMSPRE"||creator=="NMSPREPlugin") {
                auto*q=new NMSPREPlugin;
                plugin=std::shared_ptr<NMSPREPlugin>(q);
                auto*t=input("input");
                q->setInputType(t->getType());
                q->setParams(0.25f,0.45f,200,p["transpose"].as<bool>(true));
            }
            else if(creator=="SegNMSPrepare") {
                auto*t=input("input");
                auto d=t->getDimensions();
                const int offset=d.nbDims==3&&d.d[0]==1?1:0;
                int classes=p["classes"].as<int>(80),masks=p["mask_channels"].as<int>(32),anchors=p["anchors"].as<int>(8400);
                float threshold=p["score_threshold"].as<float>(.25f);
                need(classes>0&&masks>0&&anchors>0&&threshold>0&&threshold<=1,id+": invalid segmentation parameters");
                need(t->getType()==DataType::kFLOAT && d.nbDims-offset==2 &&
                     d.d[offset]==4+classes+masks && d.d[offset+1]==anchors,
                     id+": SegNMSPrepare FP32 shape disagrees with classes/mask_channels/anchors");
                plugin=std::make_shared<SegNMSPreparePlugin>(anchors,classes,masks,threshold);
            }
            else {
                auto*c=getPluginRegistry()->getPluginCreator(creator.c_str(),cfg["version"].as<std::string>("1").c_str(),cfg["namespace"].as<std::string>("").c_str());
                need(c,id+": plugin creator not registered "+creator);
                need(!p || p.size()==0,id+": generic plugin fields need a typed adapter");
                PluginFieldCollection fields {
                };
                plugin.reset(c->createPlugin(id.c_str(),&fields),[](auto*x) {
                    if(x)x->destroy();
                });
            }
            need(bool(plugin),id+": plugin creation failed");
            std::vector<ITensor*> inputs;
            for(auto kv:cfg["inputs"])inputs.push_back(input(kv.first.as<std::string>()));
            layer=net.addPluginV2(inputs.data(),inputs.size(),*plugin);
            need(layer,id+": addPluginV2 failed");
            plugins_.push_back(plugin);
            layer->setPrecision(inputs[0]->getType());
            if(creator=="YUV2RGB"||creator=="YUV2RGBPlugin") {
                layer->setOutputType(0,DataType::kUINT8);
                layer->getOutput(0)->setType(DataType::kUINT8);
            }
            const bool nmsPrepare=creator=="NMSPRE"||creator=="NMSPREPlugin"||creator=="SegNMSPrepare";
            if(nmsPrepare) {
                layer->setOutputType(0,DataType::kFLOAT);
                layer->setOutputType(1,DataType::kFLOAT);
                layer->getOutput(1)->setAllowedFormats(1U<<static_cast<int>(TensorFormat::kLINEAR));
            }
            if(cfg["outputs"]) {
                for(auto kv:cfg["outputs"]) {
                    int i=kv.second.as<int>();
                    need(i>=0&&i<layer->getNbOutputs(),id+": invalid plugin output index");
                    put(kv.first.as<std::string>(),layer->getOutput(i));
                }
            }
            else if(nmsPrepare) {
                put("boxes",layer->getOutput(0));
                put("scores",layer->getOutput(1));
            }
            else put("output",layer->getOutput(0));
        }
        else if(kind=="op") {
            auto op=cfg["op"].as<std::string>();
            if(op=="Normalize" || op=="Standardize" || op=="Pad")
                need(input("input")->getType()==DataType::kBF,id+": "+op+" requires BF16 arithmetic; add Identity/Convert(dtype: bf16)");
            if(op=="Resize")need(input("input")->getType()==DataType::kUINT8 || input("input")->getType()==DataType::kBF,
                                 id+": Resize requires UINT8 or BF16 input");
            if(op=="Resize") {
                auto*l=net.addResize(*input("input"));
                need(l,id+": Resize failed");
                l->setOutputDimensions(dimensions(p["shape"]));
                auto mode=p["mode"].as<std::string>("nearest");
                need(mode=="nearest"||mode=="linear","Unsupported resize mode");
                l->setResizeMode(mode=="linear"?ResizeMode::kLINEAR:ResizeMode::kNEAREST);
                if(p["coordinate_transformation"]) {
                    auto coordinate=p["coordinate_transformation"].as<std::string>();
                    need(coordinate=="asymmetric"||coordinate=="half_pixel","Unsupported resize coordinate transformation");
                    l->setCoordinateTransformation(coordinate=="asymmetric"?ResizeCoordinateTransformation::kASYMMETRIC:ResizeCoordinateTransformation::kHALF_PIXEL);
                }
                if(p["nearest_rounding"]) {
                    need(p["nearest_rounding"].as<std::string>()=="floor","Unsupported nearest rounding");
                    l->setNearestRounding(ResizeRoundMode::kFLOOR);
                }
                layer=l;
            }
            else if(op=="Pad") {
                auto*t=input("input");auto dims=t->getDimensions();
                auto before=p["before"].as<std::vector<int>>(),after=p["after"].as<std::vector<int>>();
                float value=p["value"].as<float>(114);
                need(dims.nbDims==3&&before.size()==2&&after.size()==2,id+": Pad requires CHW and two spatial offsets");
                need(t->getType()==DataType::kBF||t->getType()==DataType::kFLOAT,id+": Pad requires BF16 or FP32 input");
                need(value>=0&&value<=255,id+": padding value outside [0,255]");
                // Expand a tiny per-channel fill constant, rather than storing a
                // full image-sized constant (unsupported by RPPRT graph splitting).
                for(int spatial=1;spatial>=0;--spatial) {
                    need(before[spatial]>=0&&after[spatial]>=0,id+": negative padding");
                    need(int64_t(dims.d[spatial+1])+before[spatial]+after[spatial]<=std::numeric_limits<int>::max(),id+": padding shape overflow");
                    std::vector<ITensor*> pieces;
                    auto band=[&](int size)->ITensor* {
                        auto d=dims;d.d[spatial+1]=size;
                        floats_.emplace_back(d.d[0],value);
                        auto*c=net.addConstant(Dims3{d.d[0],1,1},Weights{DataType::kFLOAT,floats_.back().data(),d.d[0]});
                        need(c,id+": padding constant failed");
                        c->setOutputType(0,t->getType());c->getOutput(0)->setType(t->getType());
                        auto*fill=net.addResize(*c->getOutput(0));need(fill,id+": fill resize failed");
                        fill->setOutputDimensions(d);fill->setResizeMode(ResizeMode::kNEAREST);
                        fill->setPrecision(t->getType());fill->setOutputType(0,t->getType());fill->getOutput(0)->setType(t->getType());
                        return fill->getOutput(0);
                    };
                    ITensor*first=before[spatial]?band(before[spatial]):nullptr;
                    if(first)pieces.push_back(first);
                    pieces.push_back(t);
                    if(after[spatial])pieces.push_back(first&&after[spatial]==before[spatial]?first:band(after[spatial]));
                    if(pieces.size()>1) {
                        auto*c=net.addConcatenation(pieces.data(),pieces.size());need(c,id+": padding concat failed");
                        c->setAxis(spatial+1);c->setPrecision(t->getType());c->setOutputType(0,t->getType());
                        t=c->getOutput(0);layer=c;dims=t->getDimensions();
                    }
                }
                if(!layer)layer=net.addIdentity(*t);
            }
            else if(op=="Convert"||op=="Identity") {
                layer=net.addIdentity(*input("input"));
            }
            else if(op=="Normalize") {
                float min=p["min"].as<float>(0),max=p["max"].as<float>(255);
                need(max>min,id+": invalid normalization range");
                Weights empty {
                    DataType::kFLOAT,nullptr,0
                };
                layer=net.addScale(*input("input"),ScaleMode::kUNIFORM,empty,scalar(1.f/(max-min)),empty);
            }
            else if(op=="Standardize") {
                auto*t=input("input");auto d=t->getDimensions();
                auto mean=p["mean"].as<std::vector<float>>(),stddev=p["std"].as<std::vector<float>>();
                need(d.nbDims==3 && mean.size()==size_t(d.d[0]) && stddev.size()==mean.size(),id+": Standardize requires one mean/std per CHW channel");
                need(t->getType()==DataType::kBF,id+": Standardize requires BF16 input");
                for(size_t i=0;i<mean.size();++i) {
                    need(std::isfinite(mean[i]) && std::isfinite(stddev[i]) && stddev[i]>0 && std::isfinite(1.f/stddev[i]),id+": invalid mean/std");
                    mean[i]=-mean[i];stddev[i]=1.f/stddev[i];
                }
                Weights empty{DataType::kFLOAT,nullptr,0};
                floats_.push_back(std::move(mean));
                Weights shift{DataType::kFLOAT,floats_.back().data(),int64_t(floats_.back().size())};
                auto*center=net.addScale(*t,ScaleMode::kCHANNEL,shift,empty,empty);
                need(center,id+": channel mean subtraction failed");
                center->setName((id+"_center").c_str());
                center->setOutputType(0,DataType::kBF);center->getOutput(0)->setType(DataType::kBF);
                floats_.push_back(std::move(stddev));
                Weights scale{DataType::kFLOAT,floats_.back().data(),int64_t(floats_.back().size())};
                layer=net.addScale(*center->getOutput(0),ScaleMode::kCHANNEL,empty,scale,empty);
            }
            else if(op=="NMS") {
                ints_.push_back( {
                    p["max_output_boxes_per_class"].as<int>(200)
                });
                auto*limit=net.addConstant(Dims {
                    1, {
                        1
                    }
                },Weights {
                    DataType::kINT32,ints_.back().data(),1
                });
                need(limit,id+": limit constant failed");
                limit->setOutputType(0,DataType::kINT32);
                auto*l=net.addNMS(*input("boxes"),*input("scores"),*limit->getOutput(0));
                need(l,id+": NMS failed");
                l->setBoundingBoxFormat(BoundingBoxFormat::kCENTER_SIZES);
                l->setInput(3,*constant(net,p["iou_threshold"].as<float>(.45)));
                l->setInput(4,*constant(net,p["score_threshold"].as<float>(.25)));
                l->setHasBoxConfidence(p["has_box_confidence"].as<bool>(false));
                l->setIsAgnostic(p["agnostic"].as<bool>(true));
                l->setOutputType(0,DataType::kINT32);
                l->setOutputType(1,DataType::kINT32);
                auto d=input("boxes")->getDimensions();
                int count=d.d[0];
                if(count==1&&d.nbDims==3)count=d.d[1];
                need(count>1,id+": invalid boxes shape");
                l->getOutput(0)->setDimensions(Dims {
                    2, {
                        count,2
                    }
                });
                put("indices",l->getOutput(0));
                put("count",l->getOutput(1));
                layer=l;
            }
            else throw std::runtime_error(id+": unsupported op "+op);
            need(layer,id+": layer creation failed");
            if(op!="NMS") {
                auto type=p["dtype"]?dtype(p["dtype"].as<std::string>()):input("input")->getType();
                need(op=="Convert" || op=="Identity" || type==input("input")->getType(),id+": use Identity/Convert to change dtype");
                if(op!="Normalize" && op!="Standardize")layer->setPrecision(type);
                layer->setOutputType(0,type);
                layer->getOutput(0)->setType(type);
                if(cfg["outputs"]) {
                    for(auto kv:cfg["outputs"]) {
                        need(kv.second.as<int>()==0,id+": operator has only output 0");
                        put(kv.first.as<std::string>(),layer->getOutput(0));
                    }
                } else put("output",layer->getOutput(0));
            }
        }
        else throw std::runtime_error(id+": unsupported node kind "+kind);
        layer->setName(id.c_str());
    }
}
