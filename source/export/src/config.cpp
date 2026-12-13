#include "tool.h"
#include <cmath>
#include <fstream>
#include <sstream>
#include <regex>
#include <set>
#include <functional>
#include <iomanip>
#include <limits>
#include <cctype>
namespace fgt {
    void require(bool b,const std::string& phase,const std::string& message) {
        if(!b)throw Error(phase,message);
    }
    std::string safeName(const std::string&s) {
        std::string r;
        for(char c:s)r+=std::isalnum(static_cast<unsigned char>(c))||c=='_'?c:'_';
        return r;
    }
    static std::string quote(const std::string&s) {
        std::ostringstream o;
        o<<'"';
        for(unsigned char c:s) {
            if(c=='"'||c=='\\')o<<'\\'<<c;
            else if(c=='\n')o<<"\\n";
            else if(c=='\r')o<<"\\r";
            else if(c=='\t')o<<"\\t";
            else if(c<32)o<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<int(c)<<std::dec;
            else o<<c;
        }
        o<<'"';
        return o.str();
    }
    std::string json(const YAML::Node&n) {
        if(!n||n.IsNull())return "null";
        if(n.IsScalar()) {
            auto s=n.Scalar();
            static std::regex number("-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?");
            if(n.Tag()!="!"&&(s=="true"||s=="false"||std::regex_match(s,number)))return s;
            return quote(s);
        }
        std::string r=n.IsMap()?"{":"[";
        bool first=true;
        if(n.IsMap()) {
            std::map<std::string,YAML::Node> sorted;
            for(auto kv:n)sorted[kv.first.as<std::string>()]=kv.second;
            for(auto kv:sorted) {
                if(!first)r+=",";
                first=false;
                r+=quote(kv.first)+":"+json(kv.second);
            }
        }
        else for(auto element:n) {
            if(!first)r+=",";
            first=false;
            r+=json(element);
        }
        return r+(n.IsMap()?"}":"]");
    }
    void writeBytes(const fs::path&p,const std::vector<unsigned char>&b) {
        if(!p.parent_path().empty())fs::create_directories(p.parent_path());
        std::ofstream f(p,std::ios::binary);
        require(bool(f),"io","Cannot write "+p.string());
        f.write(reinterpret_cast<const char*>(b.data()),b.size());
        require(bool(f),"io","Short write "+p.string());
    }
    std::vector<unsigned char> readBytes(const fs::path&p) {
        std::ifstream f(p,std::ios::binary|std::ios::ate);
        require(bool(f),"io","Cannot read "+p.string());
        auto len=f.tellg();
        require(len>=0,"io","Cannot size file");
        std::vector<unsigned char>b(static_cast<size_t>(len));
        f.seekg(0);
        f.read(reinterpret_cast<char*>(b.data()),b.size());
        require(bool(f)||b.empty(),"io","Short read "+p.string());
        return b;
    }
    void writeYaml(const fs::path&p,const YAML::Node&n) {
        std::string s=YAML::Dump(n);
        writeBytes(p, {
            s.begin(),s.end()
        });
    }
    void writeJson(const fs::path&p,const YAML::Node&n) {
        std::string s=json(n)+"\n";
        writeBytes(p, {
            s.begin(),s.end()
        });
    }
    // Reproducibility checksum, not a cryptographic integrity mechanism.
    std::string hashFile(const fs::path&p) {
        std::ifstream f(p,std::ios::binary);
        require(bool(f),"io","Cannot hash "+p.string());
        uint64_t h=14695981039346656037ULL;
        char buf[65536];
        while(f) {
            f.read(buf,sizeof(buf));
            for(std::streamsize i=0;i<f.gcount();++i) {
                h^=static_cast<unsigned char>(buf[i]);
                h*=1099511628211ULL;
            }
        }
        std::ostringstream s;
        s<<std::hex<<std::setw(16)<<std::setfill('0')<<h;
        return s.str();
    }
    static void knownKeys(const YAML::Node&node,const std::set<std::string>&allowed,const std::string&where) {
        require(node.IsMap(),"schema",where+" must be a map");
        std::set<std::string> seen;
        for(auto kv:node) {
            auto key=kv.first.as<std::string>();
            require(allowed.count(key),"schema","Unknown key "+where+"."+key);
            require(seen.insert(key).second,"schema","Duplicate key "+where+"."+key);
        }
    }
    static void mergeMap(YAML::Node destination,const YAML::Node&source) {
        for(auto kv:source) {
            auto k=kv.first.as<std::string>();
            if(kv.second.IsMap()&&destination[k].IsMap())mergeMap(destination[k],kv.second);
            else destination[k]=YAML::Clone(kv.second);
        }
    }
    YAML::Node importLegacy(const YAML::Node&old,const fs::path&base) {
        require(old["pre_process"]&&old["infer"]&&old["post_process"],"schema","Legacy config requires pre_process/infer/post_process");
        auto pre=old["pre_process"],inf=old["infer"],post=old["post_process"];
        require(pre["flag"].as<bool>(false)&&inf["flag"].as<bool>(false)&&post["flag"].as<bool>(false)&&post["RT_NMS"].as<bool>(false),"schema","Legacy import requires GPU pre/infer/RT_NMS");
        require(!pre["use_cpu"].as<bool>(false),"schema","CPU preprocess unsupported");
        require(!pre["roi"]["flag"].as<bool>(false),"schema","Legacy ROI preprocessing is unsupported");
        require(!post["lib_file"]||post["lib_file"].as<std::string>().empty(),"schema","Legacy custom postprocessing needs an explicit graph adapter");
        require(inf["onnx_algorithm"].as<std::string>("yolov8")=="yolov8"||inf["onnx_algorithm"].as<std::string>()=="yolov5","schema","Legacy preset supports YOLOv5/YOLOv8 only");
        require(!pre["standardization"]["flag"].as<bool>(false),"schema","Legacy standardization not yet supported; use explicit op");
        auto n=YAML::Load("schema_version: 1\nname: yolov8_nms\nruntime: {device: 0, batch: 1}\ngraph: {inputs: [], nodes: [], outputs: []}\nbuild: {infer_flags: [ASYNC_CONSUMED_OUTPUT], baseline: {partitions: []}}\nvalidation: {warmup: 10, iterations: 100, inputs: {}}\nexport: {variants: [fused, baseline], directory: ./artifacts/yolov8_nms}\n");
        int w=pre["input_width"].as<int>(),h=pre["input_height"].as<int>();
        int storage=pre["storage_height"].as<int>(h==1080?1088:h);
        require(w>0&&w%2==0&&storage%2==0,"schema","Invalid legacy I420 dimensions");
        YAML::Node input;
        input["name"]="yuv";
        input["dtype"]="uint8";
        for(int x: {
            storage,w/2,3
        })input["shape"].push_back(x);
        n["graph"]["inputs"].push_back(input);
        std::string prev="$input.yuv";
        std::vector<std::string> preids;
        auto node=[&](std::string id,std::string kind,std::string op,YAML::Node params) {
            YAML::Node a;
            a["id"]=id;
            a["kind"]=kind;
            a[kind=="plugin"?"creator":"op"]=op;
            a["inputs"]["input"]=prev;
            a["params"]=params;
            n["graph"]["nodes"].push_back(a);
            prev=id+".output";
            preids.push_back(id);
        };
        require(pre["yuv2rgb"]["flag"].as<bool>(false),"schema","Legacy preset requires YUV2RGB");
        node("rgb","plugin","YUV2RGB",YAML::Node(YAML::NodeType::Map));
        if(pre["resize"]["flag"].as<bool>(false)) {
            YAML::Node p;
            p["shape"]=pre["resize"]["output_dims"];
            p["mode"]=pre["resize"]["resize_mode"].as<std::string>("kNEAREST")=="kLINEAR"?"linear":"nearest";
            node("resize","op","Resize",p);
        }
        if(pre["identify"]["flag"].as<bool>(false)) {
            std::vector<std::string>types= {
                "float32","float16","int8","int32","uint32","bf16","uint8","int16","uint16"
            };
            int t=pre["identify"]["type"].as<int>();
            require(t>=0&&t<int(types.size()),"schema","Invalid legacy dtype");
            YAML::Node p;
            p["dtype"]=types[t];
            node("convert","op","Convert",p);
        }
        if(pre["normalization"]["flag"].as<bool>(false)) {
            YAML::Node p;
            p["min"]=pre["normalization"]["min"].as<float>();
            p["max"]=pre["normalization"]["max"].as<float>();
            node("feature","op","Normalize",p);
        }
        n["build"]["baseline"]["partitions"].push_back(preids);
        YAML::Node det=YAML::Load("{id: detector, kind: onnx, inputs: {}, outputs: {prediction: output0}, output_types: {prediction: bf16}}");
        auto onnx=base/inf["onnx_file"].as<std::string>();
        if(!fs::is_regular_file(onnx)&&fs::is_regular_file(base.parent_path()/inf["onnx_file"].as<std::string>()))onnx=base.parent_path()/inf["onnx_file"].as<std::string>();
        det["file"]=onnx.lexically_normal().string();
        det["inputs"][inf["input_name"].as<std::string>("images")]=prev;
        det["outputs"]["prediction"]=inf["output_name"].as<std::string>("output0");
        n["graph"]["nodes"].push_back(det);
        n["build"]["baseline"]["partitions"].push_back(std::vector<std::string> {
            "detector"
        });
        auto a=YAML::Load("{id: prenms, kind: plugin, creator: NMSPRE, inputs: {input: detector.prediction}, params: {transpose: true}}");
        a["params"]["transpose"]=post["needtranspose"].as<bool>(inf["onnx_algorithm"].as<std::string>("yolov8")=="yolov8");
        n["graph"]["nodes"].push_back(a);
        n["build"]["baseline"]["partitions"].push_back(std::vector<std::string> {
            "prenms"
        });
        a.reset(YAML::Load("{id: nms, kind: op, op: NMS, inputs: {boxes: prenms.boxes, scores: prenms.scores}, params: {max_output_boxes_per_class: 200}}"));
        for(auto k: {
            "obj_threshold","nms_threshold"
        })a["params"][std::string(k)=="obj_threshold"?"score_threshold":"iou_threshold"]=post[k].as<float>();
        a["params"]["agnostic"]=post["agnostic"].as<bool>(true);
        a["params"]["has_box_confidence"]=post["has_box_confidence"].as<bool>(inf["onnx_algorithm"].as<std::string>("yolov8")!="yolov8");
        n["graph"]["nodes"].push_back(a);
        n["build"]["baseline"]["partitions"].push_back(std::vector<std::string> {
            "nms"
        });
        for(auto pair:std::vector<std::pair<std::string,std::string>> {
            {
                "rgb","rgb.output"
            }, {
                "boxes","prenms.boxes"
            }, {
                "indices","nms.indices"
            }, {
                "count","nms.count"
            }
        }) {
            YAML::Node o;
            o["name"]=pair.first;
            o["source"]=pair.second;
            o["transfer"]["d2h"]=pair.first=="rgb"?"early":"after_graph";
            if(pair.first=="rgb")o["sram"]["release_after"]=prev;
            n["graph"]["outputs"].push_back(o);
        }
        if(inf["onnx_opt_enable"].as<bool>(false))n["build"]["infer_flags"].push_back("YOLOV8M_CONV_SWISH_FUSE");
        if(old["tool"])mergeMap(n,old["tool"]);
        return n;
    }
    static void lowerOutputTypes(YAML::Node graph,YAML::Node build) {
        if(!graph["outputs"].IsSequence())return;
        std::set<std::string> ids;
        for(auto n:graph["nodes"])ids.insert(n["id"].as<std::string>());
        std::map<std::string,std::vector<YAML::Node>> branches;
        std::map<std::string,YAML::Node> producers;
        std::map<std::string,std::string> knownTypes;
        for(auto n:graph["nodes"])producers.emplace(n["id"].as<std::string>(),n);
        for(auto input:graph["inputs"])knownTypes["$input."+input["name"].as<std::string>()]=input["dtype"].as<std::string>();
        std::function<std::string(const std::string&,std::set<std::string>&)> inferType;
        inferType=[&](const std::string& ref,std::set<std::string>& visiting)->std::string {
            if(knownTypes.count(ref))return knownTypes.at(ref);
            if(!visiting.insert(ref).second)return ""; // Cycles are rejected by normal graph validation.
            const auto dot=ref.find('.');
            const auto owner=ref.substr(0,dot),port=ref.substr(dot+1);
            std::string type;
            auto found=producers.find(owner);
            if(found!=producers.end()) {
                const YAML::Node n=found->second;
                const auto kind=n["kind"].as<std::string>();
                if(kind=="onnx") {
                    if(n["output_types"] && n["output_types"][port])type=n["output_types"][port].as<std::string>();
                } else if(kind=="plugin") {
                    const auto creator=n["creator"].as<std::string>();
                    if(creator=="YUV2RGB" || creator=="YUV2RGBPlugin")type="uint8";
                    if(creator=="NMSPRE" || creator=="NMSPREPlugin" || creator=="SegNMSPrepare")type="float32";
                } else if(kind=="op") {
                    const auto op=n["op"].as<std::string>();
                    if(op=="NMS")type="int32";
                    else if(n["params"] && n["params"]["dtype"])type=n["params"]["dtype"].as<std::string>();
                    else if(n["inputs"] && n["inputs"]["input"])type=inferType(n["inputs"]["input"].as<std::string>(),visiting);
                }
            }
            visiting.erase(ref);
            if(!type.empty())knownTypes[ref]=type;
            return type;
        };
        for(auto out:graph["outputs"]) {
            if(!out["dtype"])continue;
            const auto type=out["dtype"].as<std::string>();
            require(std::set<std::string>{"float32","bf16","uint8","int32"}.count(type),"schema","output.dtype must be float32, bf16, uint8 or int32");
            const auto source=out["source"].as<std::string>();
            const auto owner=source.substr(0,source.find('.'));
            bool ownerFound=owner=="$input";
            for(auto n:graph["nodes"])if(n["id"].as<std::string>()==owner) {
                ownerFound=true;
                if(n["kind"].as<std::string>()=="op" && n["op"].as<std::string>()=="NMS")
                    require(type=="int32","schema","NMS indices/count outputs must remain int32");
            }
            require(ownerFound,"schema","Unknown output producer "+owner);
            require(!out["expected_dtype"] || out["expected_dtype"].as<std::string>()==type,"schema","Conflicting output dtype and expected_dtype");
            // Preserve layout and release dependencies when no conversion is
            // needed. Redundant Identity branches may change packed layouts or
            // make an unrelated release boundary unreachable.
            std::set<std::string> visiting;
            if(inferType(source,visiting)==type) {
                out["expected_dtype"]=type;out.remove("dtype");
                continue;
            }
            std::string id="export_"+out["name"].as<std::string>();
            while(ids.count(id))id+="_copy";
            ids.insert(id);
            YAML::Node n;n["id"]=id;n["kind"]="op";n["op"]="Identity";
            n["inputs"]["input"]=source;n["params"]["dtype"]=type;
            n["output_types"]=YAML::Node(YAML::NodeType::Map);
            branches[owner].push_back(n);
            out["source"]=id+".output";out["expected_dtype"]=type;out.remove("dtype");
            auto part=build["baseline"]["partitions"];
            if(part) {
                bool assigned=false;
                for(auto stage:part) {
                    bool owns=owner=="$input" && !assigned;
                    for(auto item:stage)owns=owns || item.as<std::string>()==owner;
                    if(owns) {stage.push_back(id);assigned=true;break;}
                }
                require(assigned,"schema","Output producer missing from baseline partitions: "+owner);
            }
        }
        if(branches.empty())return;
        YAML::Node nodes(YAML::NodeType::Sequence);
        for(auto n:branches["$input"])nodes.push_back(n);
        for(auto n:graph["nodes"]) {
            nodes.push_back(n);
            for(auto branch:branches[n["id"].as<std::string>()])nodes.push_back(branch);
        }
        graph["nodes"]=nodes;
    }
    static void validateComputeTypes(const Config& c) {
        std::map<std::string,std::string> types;
        std::set<std::string> external;
        for(auto in:c.root["graph"]["inputs"]) {
            const auto ref="$input."+in["name"].as<std::string>();
            types[ref]=in["dtype"].as<std::string>();external.insert(ref);
        }
        for(auto n:c.nodes) {
            const auto id=n["id"].as<std::string>(),kind=n["kind"].as<std::string>();
            auto check=[&](bool ok,const std::string& why) {require(ok,"precision",id+": "+why);};
            if(kind=="onnx") {
                for(auto kv:n["inputs"]) {
                    const auto ref=kv.second.as<std::string>(),t=types[ref];
                    if(t=="float32" || t=="float16")check(external.count(ref),"internal ONNX arithmetic input requires BF16; add Identity/Convert(dtype: bf16)");
                }
                for(auto kv:n["outputs"])types[id+"."+kv.first.as<std::string>()]=n["output_types"][kv.first.as<std::string>()].as<std::string>("");
                continue;
            }
            std::string type;
            if(kind=="op") {
                const auto op=n["op"].as<std::string>();
                if(op=="NMS") {types[id+".indices"]="int32";types[id+".count"]="int32";continue;}
                type=types[n["inputs"]["input"].as<std::string>()];
                if(!type.empty()) {
                    if(op=="Normalize" || op=="Standardize" || op=="Pad")check(type=="bf16",op+" requires BF16 input; add Identity/Convert(dtype: bf16)");
                    if(op=="Resize")check(type=="bf16" || type=="uint8","Resize requires BF16 or UINT8 input");
                }
                if(n["params"]["dtype"]) {
                    const auto target=n["params"]["dtype"].as<std::string>();
                    check(op=="Convert" || op=="Identity" || type.empty() || target==type,"use Identity/Convert to change dtype");type=target;
                }
            } else {
                const auto creator=n["creator"].as<std::string>();
                if(creator=="YUV2RGB" || creator=="YUV2RGBPlugin")type="uint8";
                if(creator=="NMSPRE" || creator=="NMSPREPlugin" || creator=="SegNMSPrepare")type="float32";
                if(!n["outputs"] && (creator=="NMSPRE" || creator=="NMSPREPlugin" || creator=="SegNMSPrepare")) {
                    types[id+".boxes"]=type;types[id+".scores"]=type;continue;
                }
            }
            if(n["outputs"])for(auto kv:n["outputs"])types[id+"."+kv.first.as<std::string>()]=type;
            else types[id+".output"]=type;
        }
    }
    Config loadConfig(const fs::path&file,bool resources) {
        Config c;
        c.file=fs::absolute(file);
        c.base=c.file.parent_path();
        c.root=YAML::LoadFile(c.file.string());
        if(c.root["model"]) {
            require(!c.root["graph"],"schema","Cannot combine model and graph configuration");
            c.root=expandSimple(c.root,c.base,c.file.stem().string());
        }
        else if(!c.root["schema_version"])c.root=importLegacy(c.root,c.base);
        auto r=c.root;
        knownKeys(r, {
            "schema_version","name","runtime","plugins","graph","build","validation","export"
        },"root");
        for(auto key: {
            "runtime","build","validation","export"
        })if(!r[key])r[key]=YAML::Node(YAML::NodeType::Map);
        if(!r["plugins"])r["plugins"]=YAML::Node(YAML::NodeType::Sequence);
        if(!r["validation"]["inputs"])r["validation"]["inputs"]=YAML::Node(YAML::NodeType::Map);
        if(!r["validation"]["tensor_tolerance"])r["validation"]["tensor_tolerance"]=YAML::Node(YAML::NodeType::Map);
        if(!r["validation"]["exact_outputs"])r["validation"]["exact_outputs"]=YAML::Node(YAML::NodeType::Sequence);
        if(!r["build"]["baseline"])r["build"]["baseline"]=YAML::Node(YAML::NodeType::Map);
        for(auto n:r["graph"]["nodes"]) {
            if(!n["params"])n["params"]=YAML::Node(YAML::NodeType::Map);
            if(!n["output_types"])n["output_types"]=YAML::Node(YAML::NodeType::Map);
        }
        for(auto o:r["graph"]["outputs"]) {
            if(!o["transfer"])o["transfer"]=YAML::Node(YAML::NodeType::Map);
            if(!o["sram"])o["sram"]=YAML::Node(YAML::NodeType::Map);
        }
        lowerOutputTypes(r["graph"],r["build"]);
        require(r["runtime"]["device"].as<int>(0)>=0,"schema","Device ordinal must be nonnegative");
        require(r["schema_version"].as<int>()==1,"schema","Unsupported schema version");
        require(r["runtime"]["batch"].as<int>(1)==1,"schema","Only fixed batch=1 supported");
        auto g=r["graph"];
        bool automaticOutputs=g["outputs"].IsScalar()&&g["outputs"].as<std::string>()=="auto";
        require(g["inputs"].IsSequence()&&g["nodes"].IsSequence()&&(g["outputs"].IsSequence()||automaticOutputs),"schema","graph inputs/nodes must be sequences; outputs must be a sequence or auto");
        require(automaticOutputs||g["outputs"].size()>0,"schema","No graph outputs");
        require(g["nodes"].size()>0,"schema","Graph requires at least one node");
        std::set<std::string> ports,ids,names;
        std::regex ident("[A-Za-z_][A-Za-z0-9_]*");
        std::map<std::string,size_t> index;
        size_t i=0;
        for(auto in:g["inputs"]) {
            knownKeys(in, {
                "name","dtype","shape","layout","encoding"
            },"input");
            auto layout=in["layout"].as<std::string>("linear");
            require(layout=="linear"||layout=="nchw","schema","Input layout requires an explicit adapter: "+layout);
            auto name=in["name"].as<std::string>();
            require(std::regex_match(name,ident)&&ports.insert("$input."+name).second,"schema","Duplicate/invalid input "+name);
            require(std::set<std::string> {
                "float32","float16","bf16","uint8","int8","int32","uint32","int16","uint16"
            }
            .count(in["dtype"].as<std::string>()),"schema","Unknown dtype");
            require(bool(in["dtype"])&&in["shape"].IsSequence()&&in["shape"].size()>0,"schema","Input requires dtype and shape");
            auto type=in["dtype"].as<std::string>();
            uint64_t bytes=type=="uint8"||type=="int8"?1:type=="float32"||type=="int32"||type=="uint32"?4:2;
            for(auto d:in["shape"]) {
                auto x=d.as<int64_t>();
                require(x>0&&x<=INT32_MAX&&bytes<=SIZE_MAX/uint64_t(x),"schema","Invalid/overflow input dimensions");
                bytes*=x;
            }
            require(in["shape"].size()<=8,"schema","Rank exceeds 8");
            auto encoding=in["encoding"].as<std::string>("tensor");
            require(encoding=="tensor"||encoding=="image","schema","Unknown input encoding");
            if(encoding=="image")require(type=="uint8"&&in["shape"].size()==3&&in["shape"][0].as<int>()==3,
                "schema","Image input must be planar UINT8 RGB [3,H,W]");
        }
        for(auto node:g["nodes"]) {
            knownKeys(node, {
                "id","kind","file","op","creator","version","namespace","inputs","outputs","output_types","params"
            },"node");
            auto id=node["id"].as<std::string>();
            require(std::regex_match(id,ident)&&ids.insert(id).second,"schema","Duplicate/invalid node "+id);
            index[id]=i++;
            auto kind=node["kind"].as<std::string>();
            require(kind=="plugin"||kind=="op"||kind=="onnx","schema","Unsupported kind "+kind);
            require(node["inputs"].IsMap(),"schema","Node requires named inputs "+id);
            if(kind=="op")require(std::set<std::string> {
                "Resize","Pad","Convert","Identity","Normalize","Standardize","NMS"
            }
            .count(node["op"].as<std::string>()),"schema","Unregistered operator "+id);
            if(node["params"]["min"])require(node["params"]["min"].as<double>()==0,"schema","Normalize currently matches demo scale-only semantics; min must be 0");
            if(kind=="onnx")require(node["outputs"].IsMap(),"schema","ONNX requires output mapping");
            if(kind=="op") {
                auto op=node["op"].as<std::string>();
                std::set<std::string> params;
                if(op=="Resize")params= {
                    "shape","mode","dtype","coordinate_transformation","nearest_rounding"
                };
                if(op=="Convert"||op=="Identity")params= {
                    "dtype"
                };
                if(op=="Pad")params={"before","after","value","dtype"};
                if(op=="Normalize")params= {
                    "min","max","dtype"
                };
                if(op=="Standardize")params={"mean","std"};
                if(op=="NMS")params= {
                    "box_format","max_output_boxes_per_class","score_threshold","iou_threshold","agnostic","has_box_confidence"
                };
                knownKeys(node["params"],params,id+".params");
                if(op=="Standardize") {
                    auto mean=node["params"]["mean"],stddev=node["params"]["std"];
                    require(mean.IsSequence() && stddev.IsSequence() && mean.size()>0 && mean.size()==stddev.size(),"schema",id+": Standardize requires matching mean/std arrays");
                    for(size_t i=0;i<mean.size();++i) {
                        const float m=mean[i].as<float>(),v=stddev[i].as<float>();
                        require(std::isfinite(m) && std::isfinite(v) && v>0 && std::isfinite(1.f/v),"schema",id+": invalid standardization mean/std");
                    }
                }
                if(op=="Pad") {
                    for(auto key:{"before","after"}) {
                        auto offsets=node["params"][key];
                        require(offsets&&offsets.IsSequence()&&offsets.size()==2,"schema",id+": Pad offsets require [height,width]");
                        for(auto v:offsets)require(v.as<int>()>=0,"schema",id+": Pad offsets must be nonnegative");
                    }
                    auto value=node["params"]["value"].as<float>(114);
                    require(std::isfinite(value)&&value>=0&&value<=255,"schema",id+": invalid padding value");
                }
                if(op=="NMS")require(node["params"]["box_format"].as<std::string>("center_sizes")=="center_sizes","schema","Only center_sizes NMS is supported");
            }
            if(kind=="plugin") {
                auto creator=node["creator"].as<std::string>();
                if(creator=="YUV2RGB"||creator=="YUV2RGBPlugin")knownKeys(node["params"], {
                },id+".params");
                if(creator=="NMSPRE"||creator=="NMSPREPlugin")knownKeys(node["params"], {
                    "transpose"
                },id+".params");
                if(creator=="SegNMSPrepare") {
                    knownKeys(node["params"], {"classes","mask_channels","anchors","score_threshold"},id+".params");
                    for(auto k:{"classes","mask_channels","anchors"})require(node["params"][k].as<int>(k==std::string("classes")?80:k==std::string("mask_channels")?32:8400)>0,"schema",id+": invalid "+k);
                    auto threshold=node["params"]["score_threshold"].as<double>(.25);
                    require(threshold>0&&threshold<=1,"schema",id+": invalid score_threshold");
                }
            }
        }
        std::set<std::string> done;
        while(c.nodes.size()<g["nodes"].size()) {
            bool progress=false;
            for(auto node:g["nodes"]) {
                auto id=node["id"].as<std::string>();
                if(done.count(id))continue;
                bool ready=true;
                for(auto kv:node["inputs"]) {
                    auto ref=kv.second.as<std::string>();
                    auto dot=ref.find('.');
                    require(dot!=std::string::npos,"schema","Bad reference "+ref);
                    auto parent=ref.substr(0,dot);
                    if(parent=="$input")require(ports.count(ref),"schema","Unknown input "+ref);
                    else {
                        require(ids.count(parent),"schema","Unknown producer "+ref);
                        if(!done.count(parent))ready=false;
                        else require(ports.count(ref),"schema","Unknown port "+ref);
                    }
                }
                if(!ready)continue;
                auto kind=node["kind"].as<std::string>();
                if(kind=="onnx") {
                    for(auto kv:node["outputs"])ports.insert(id+"."+kv.first.as<std::string>());
                    if(resources)require(fs::is_regular_file(c.base/node["file"].as<std::string>()),"resource","Missing ONNX file");
                }
                else if(kind=="op"&&node["op"].as<std::string>()=="NMS") {
                    ports.insert(id+".indices");
                    ports.insert(id+".count");
                }
                else if(kind=="plugin"&&!node["outputs"]&&(node["creator"].as<std::string>()=="NMSPRE"||node["creator"].as<std::string>()=="NMSPREPlugin"||node["creator"].as<std::string>()=="SegNMSPrepare")) {
                    ports.insert(id+".boxes");
                    ports.insert(id+".scores");
                }
                else if(node["outputs"]) {
                    for(auto kv:node["outputs"])ports.insert(id+"."+kv.first.as<std::string>());
                }
                else ports.insert(id+".output");
                done.insert(id);
                c.nodes.push_back(node);
                progress=true;
            }
            require(progress,"schema","Graph contains a cycle");
        }
        if(automaticOutputs) {
            std::set<std::string> consumed;
            for(auto n:c.nodes)for(auto kv:n["inputs"])consumed.insert(kv.second.as<std::string>());
            g["outputs"]=YAML::Node(YAML::NodeType::Sequence);
            for(auto ref:ports)if(ref.rfind("$input.",0)!=0&&!consumed.count(ref)) {
                YAML::Node out;
                out["name"]=safeName(ref);
                out["source"]=ref;
                out["transfer"]["d2h"]="after_graph";
                out["sram"]=YAML::Node(YAML::NodeType::Map);
                g["outputs"].push_back(out);
            }
        }
        validateComputeTypes(c);
        std::set<std::string> bindingNames;
        for(auto ref:ports)require(safeName(ref).size()<64&&bindingNames.insert(safeName(ref)).second,"schema","Ambiguous/overlong binding name "+ref);
        std::map<std::string,size_t> order;
        for(size_t pos=0;pos<c.nodes.size();++pos)order[c.nodes[pos]["id"].as<std::string>()]=pos;
        std::set<std::string> sourceOutputs;
        for(auto out:g["outputs"]) {
            knownKeys(out, {
                "name","source","transfer","sram","expected_dtype","expected_shape"
            },"output");
            knownKeys(out["transfer"], {
                "d2h","notify"
            },"output.transfer");
            knownKeys(out["sram"], {
                "release_after"
            },"output.sram");
            require(out["transfer"]["notify"].as<std::string>("auto")=="auto","schema","Only notify:auto is supported");
            auto name=out["name"].as<std::string>(),source=out["source"].as<std::string>();
            require(std::regex_match(name,ident)&&names.insert(name).second,"schema","Duplicate/invalid output "+name);
            require(ports.count(source)&&sourceOutputs.insert(source).second,"schema","Unknown/duplicate output source "+source);
            auto transfer=out["transfer"]["d2h"].as<std::string>("after_graph");
            require(transfer=="early"||transfer=="after_graph"||transfer=="none","schema","Invalid D2H strategy");
            if(out["sram"]["release_after"]) {
                auto ref=out["sram"]["release_after"].as<std::string>();
                require(ref=="auto"||ports.count(ref),"schema","Unknown SRAM boundary "+ref);
                if(ref!="auto") {
                    auto owner=source.substr(0,source.find('.')),boundary=ref.substr(0,ref.find('.'));
                    require(order.count(boundary)&&order.count(owner)&&order[boundary]>order[owner],"schema","SRAM boundary must follow its producer");
                    for(auto n:c.nodes)for(auto kv:n["inputs"])if(kv.second.as<std::string>()==source)require(order[n["id"].as<std::string>()]<=order[boundary],"schema","SRAM boundary precedes a graph reader");
                }
            }
        }
        auto part=r["build"]["baseline"]["partitions"];
        if(part) {
            std::set<std::string> covered;
            std::map<std::string,int> pi;
            int p=0;
            for(auto stage:part) {
                require(stage.IsSequence()&&stage.size()>0,"schema","Empty partition");
                std::vector<std::string> v;
                for(auto idn:stage) {
                    auto id=idn.as<std::string>();
                    require(ids.count(id)&&covered.insert(id).second,"schema","Invalid/duplicate partition node "+id);
                    v.push_back(id);
                    pi[id]=p;
                }
                c.partitions.push_back(v);
                ++p;
            }
            require(covered==ids,"schema","Partitions must cover every node exactly once");
            for(auto node:c.nodes)for(auto kv:node["inputs"]) {
                auto ref=kv.second.as<std::string>();
                auto parent=ref.substr(0,ref.find('.'));
                if(parent!="$input")require(pi[parent]<=pi[node["id"].as<std::string>()],"schema","Backward partition edge");
            }
        }
        else for(auto node:c.nodes)c.partitions.push_back( {
            node["id"].as<std::string>()
        });
        require(r["validation"]["warmup"].as<int>(10)>=0&&r["validation"]["iterations"].as<int>(100)>0,"schema","Invalid benchmark counts");
        return c;
    }
    void inspectPackage(const fs::path&p) {
        auto m=YAML::LoadFile((p/"manifest.yaml").string());
        require(m["complete"].as<bool>(false),"package","Incomplete export package");
        require(m["files"].IsSequence(),"package","Missing file inventory");
        for(auto f:m["files"]) {
            auto rel=fs::path(f["path"].as<std::string>());
            require(!rel.is_absolute()&&rel.string().find("..") == std::string::npos,"package","Unsafe package path");
            auto path=p/rel;
            require(fs::is_regular_file(path)&&fs::file_size(path)==f["bytes"].as<size_t>(),"package","Missing/short package file "+path.string());
            require(hashFile(path)==f["fnv1a64"].as<std::string>(),"package","Checksum mismatch "+path.string());
        }
    }
}
