#include "tool.h"
#include <set>
#include <algorithm>
#include <cmath>
namespace fgt {
namespace {
ModelInspector inspector;
void keys(const YAML::Node& n,std::initializer_list<const char*> allowed,const std::string& where) {
    require(!n||n.IsMap(),"schema",where+" must be a map");
    std::set<std::string> names;for(auto k:allowed)names.insert(k);
    if(n)for(auto kv:n)require(names.count(kv.first.as<std::string>()),"schema","Unknown "+where+" option: "+kv.first.as<std::string>());
}
void defaults(YAML::Node dst,const YAML::Node& src) {
    for(auto kv:src) {
        auto k=kv.first.as<std::string>();
        if(!dst[k])dst[k]=YAML::Clone(kv.second);
        else if(kv.second.IsMap()&&dst[k].IsMap())defaults(dst[k],kv.second);
    }
}
std::vector<int> shape(const TensorInfo& t) {
    auto d=t.shape;
    if(d.size()==4) {require(d[0]==1,"model","Only batch=1 supported: "+t.name);d.erase(d.begin());}
    for(int v:d)require(v>0,"model","Dynamic shape needs input.model_shape (or input.shape without preprocess); unresolved tensor: "+t.name);
    return d;
}

}
void setModelInspector(ModelInspector f) {inspector=std::move(f);}
YAML::Node expandSimple(const YAML::Node& source,const fs::path& base,const std::string& name) {
    keys(source,{"schema_version","name","model","preset","input","preprocess","pre_process","postprocess","outputs","runtime","build","validation","export","plugins"},"root");
    require(!source["schema_version"]||source["schema_version"].as<int>()==1,"schema","Unsupported schema version");
    require(bool(inspector),"model","ONNX inspection unavailable; use fused-graph-tool to resolve the configuration before replay");
    require(source["model"]&&source["model"].IsScalar(),"schema","model must be an ONNX path");
    auto file=fs::absolute(base/source["model"].as<std::string>()).lexically_normal();
    require(fs::is_regular_file(file),"resource","Missing ONNX file: "+file.string());
    auto in=source["input"]?YAML::Clone(source["input"]):YAML::Node(YAML::NodeType::Map);
    keys(in,{"file","name","shape","dtype","format","width","height","storage_height","stride","plane_offsets","model_shape"},"input");
    require(!source["preprocess"] || !source["pre_process"],"schema","Use pre_process or preprocess, not both");
    const auto pre=source["pre_process"]?source["pre_process"]:source["preprocess"];
    std::map<std::string,std::vector<int>> overrides;
    auto modelOverride=in["model_shape"]?in["model_shape"]:(!pre?in["shape"]:YAML::Node(YAML::NodeType::Undefined));
    if(modelOverride) {
        auto dims=modelOverride.as<std::vector<int>>();
        require(!dims.empty()&&std::all_of(dims.begin(),dims.end(),[](int x){return x>0;}),"schema","input model shape requires positive dimensions");
        overrides[in["name"].as<std::string>("")]=dims;
    }
    auto info=inspector(file,overrides);
    require(info.inputs.size()==1,"model","Simple mode requires one model input; use graph for multiple inputs");
    auto input=info.inputs.front();
    require(!in["name"]||in["name"].as<std::string>()==input.name,"model","input.name does not match ONNX input "+input.name);
    auto modelShape=shape(input);
    auto preset=source["preset"].as<std::string>("onnx");
    require(preset=="onnx"||preset=="yolo_seg"||preset=="yolo_detect","schema","Unknown preset: "+preset);
    auto n=YAML::Load("schema_version: 1\ngraph: {inputs: [], nodes: [], outputs: []}\n");
    for(auto key:{"runtime","build","validation","export"})n[key]=source[key]?YAML::Clone(source[key]):YAML::Node(YAML::NodeType::Map);
    n["plugins"]=source["plugins"]?YAML::Clone(source["plugins"]):YAML::Node(YAML::NodeType::Sequence);
    n["name"]=source["name"].as<std::string>(name);
    auto nodes=n["graph"]["nodes"];
    std::string previous;
    auto add=[&](const std::string& id,const std::string& kind,const std::string& op,YAML::Node params) {
        YAML::Node v;v["id"]=id;v["kind"]=kind;v[kind=="plugin"?"creator":"op"]=op;
        v["inputs"]["input"]=previous;v["params"]=params;nodes.push_back(v);previous=id+".output";
    };
    auto preprocessing=appendPreprocess(in,pre,base,input,modelShape,n["graph"]);
    previous=preprocessing.output;
    if(in["file"]) {
        require(!n["validation"]["inputs"],"schema","Use input.file or validation.inputs, not both");
        n["validation"]["inputs"][preprocessing.input_name]=in["file"];
    }
    auto post=source["postprocess"]?YAML::Clone(source["postprocess"]):YAML::Node(YAML::NodeType::Map);
    keys(post,{"score_threshold","iou_threshold","max_output_boxes_per_class","agnostic","prediction","prototype"},"postprocess");
    if(preset=="onnx")require(!post||post.size()==0,"schema","postprocess requires a YOLO preset");
    YAML::Node model;model["id"]=preset=="yolo_seg"?"segmenter":preset=="yolo_detect"?"detector":"model";
    model["kind"]="onnx";model["file"]=file.string();model["inputs"][input.name]=previous;
    std::string id=model["id"].as<std::string>();
    int pred=-1,proto=-1,classes=0,masks=0,anchors=0;
    bool objectness=false;
    if(preset!="onnx") {
        for(size_t i=0;i<info.outputs.size();++i) {
            auto d=info.outputs[i].shape;
            // Classic YOLOv5 exports row-major [xywh, objectness, classes].
            const bool v5=preset=="yolo_detect" &&
                (d==std::vector<int>{1,25200,85} || d==std::vector<int>{25200,85});
            const bool planar=(d.size()==2&&d[0]>4&&d[1]>d[0]) ||
                              (d.size()==3&&d[0]==1&&d[1]>4&&d[2]>d[1]);
            bool p=post["prediction"]?info.outputs[i].name==post["prediction"].as<std::string>():(v5||planar);
            bool m=post["prototype"]?info.outputs[i].name==post["prototype"].as<std::string>():((d.size()==3&&d[0]>1&&d[1]>0&&d[2]>0)||(d.size()==4&&d[0]==1&&d[1]>0));
            if(p) {require(pred<0,"model","Ambiguous prediction output; set postprocess.prediction");pred=i;objectness=v5;}
            if(m) {require(proto<0,"model","Ambiguous prototype output; set postprocess.prototype");proto=i;}
        }
        require(pred>=0,"model","Expected YOLO prediction [1,C,N] or classic [1,25200,85]");
        auto d=info.outputs[pred].shape;
        if(d.size()==3&&d[0]==1)d.erase(d.begin());
        if(objectness)std::swap(d[0],d[1]);
        require(d.size()==2&&d[0]>4&&d[1]>0,"model","Invalid YOLO prediction dimensions");
        if(preset=="yolo_seg") {require(proto>=0&&proto!=pred,"model","Missing segmentation prototype output");auto s=shape(info.outputs[proto]);require(s.size()==3,"model","Prototype must be [1,M,H,W]");masks=s[0];}
        classes=d[0]-(objectness?5:4)-masks;anchors=d[1];require(classes>0,"model","Invalid YOLO class/mask dimensions");
        require(info.outputs.size()==size_t(preset=="yolo_seg"?2:1),"model","Extra YOLO outputs require an explicit graph");
    }
    for(size_t i=0;i<info.outputs.size();++i) {
        auto alias=int(i)==pred?"prediction":int(i)==proto?"prototype":"output_"+std::to_string(i);
        model["outputs"][alias]=info.outputs[i].name;
        if(preset=="yolo_seg" || (preset=="onnx" && preprocessing.image_input))model["output_types"][alias]="float32";
        else if(preset=="yolo_detect")model["output_types"][alias]=preprocessing.image_input?"float32":"bf16";
    }
    nodes.push_back(model);
    auto output=[&](const std::string& name,const std::string& ref,const std::string& transfer="after_graph") {
        YAML::Node o;o["name"]=name;o["source"]=ref;o["transfer"]["d2h"]=transfer;n["graph"]["outputs"].push_back(o);
    };
    if(preset!="onnx") {
        float threshold=post["score_threshold"].as<float>(.25f),iou=post["iou_threshold"].as<float>(.45f);
        int limit=post["max_output_boxes_per_class"].as<int>(preset=="yolo_seg"?512:200);
        require(std::isfinite(threshold)&&threshold>0&&threshold<=1&&std::isfinite(iou)&&iou>=0&&iou<=1&&limit>0,"schema","Invalid NMS thresholds/limit");
        previous=id+".prediction";YAML::Node p;
        if(preset=="yolo_seg") {p["classes"]=classes;p["mask_channels"]=masks;p["anchors"]=anchors;p["score_threshold"]=threshold;}
        else p["transpose"]=!objectness;
        add("prenms","plugin",preset=="yolo_seg"?"SegNMSPrepare":"NMSPRE",p);
        YAML::Node nm=YAML::Load("{id: nms, kind: op, op: NMS, inputs: {boxes: prenms.boxes, scores: prenms.scores}, params: {has_box_confidence: false}}");
        auto np=nm["params"];
        np["has_box_confidence"]=objectness;
        np["score_threshold"]=preset=="yolo_seg"?threshold/2:threshold;np["iou_threshold"]=iou;
        np["agnostic"]=post["agnostic"].as<bool>(preset=="yolo_detect"&&!preprocessing.image_input);np["max_output_boxes_per_class"]=limit;nodes.push_back(nm);
        if(preset=="yolo_seg") {output("prediction",id+".prediction");output("prototype",id+".prototype");}
        else if(preprocessing.image_input)output("prediction",id+".prediction");
        output("boxes","prenms.boxes");output("indices","nms.indices");output("count","nms.count");
    } else for(auto kv:model["outputs"])output(kv.first.as<std::string>(),id+"."+kv.first.as<std::string>());
    auto outputs=source["outputs"]?YAML::Clone(source["outputs"]):YAML::Node(YAML::NodeType::Map);keys(outputs,{"rgb","dtypes"},"outputs");auto rgb=outputs["rgb"];keys(rgb,{"enabled","d2h"},"outputs.rgb");
    if(rgb&&rgb["enabled"].as<bool>(false)) {
        require(!preprocessing.rgb.empty(),"schema","outputs.rgb requires an enabled YUV2RGB preprocessing step");
        auto transfer=rgb["d2h"].as<std::string>("after_graph");require(transfer=="early"||transfer=="after_graph","schema","Unsupported RGB d2h policy");
        output("rgb",preprocessing.rgb,transfer);
        if(preprocessing.output!=preprocessing.rgb)
            n["graph"]["outputs"][n["graph"]["outputs"].size()-1]["sram"]["release_after"]=preprocessing.output;
        if(!n["validation"]["exact_outputs"])n["validation"]["exact_outputs"].push_back("rgb");
    }
    if(outputs["dtypes"]) {
        require(outputs["dtypes"].IsMap(),"schema","outputs.dtypes must map output names to storage types");
        for(auto kv:outputs["dtypes"]) {
            bool found=false;
            for(auto o:n["graph"]["outputs"])if(o["name"].as<std::string>()==kv.first.as<std::string>()) {
                o["dtype"]=kv.second.as<std::string>();found=true;
            }
            require(found,"schema","Unknown output in outputs.dtypes: "+kv.first.as<std::string>());
        }
    }
    if(preprocessing.image_input && !preprocessing.nodes.empty() && !n["build"]["baseline"]["partitions"]) {
        auto partitions=n["build"]["baseline"]["partitions"];
        partitions.push_back(preprocessing.nodes);
        partitions.push_back(std::vector<std::string>{id});
        if(preset!="onnx") {
            partitions.push_back(std::vector<std::string>{"prenms"});
            partitions.push_back(std::vector<std::string>{"nms"});
        }
    }
    auto d=YAML::Load("runtime: {device: 0, batch: 1}\nbuild: {infer_flags: [ASYNC_CONSUMED_OUTPUT], weight_buffer_bytes: 2097152, timeout_seconds: 300}\nvalidation: {warmup: 10, iterations: 100, native_ir_exact: true, require_repeatability: true, tensor_tolerance: {atol: 0.001, rtol: 0.01}}\nexport: {}\n");
    if(preset!="onnx")d["validation"]["detection_match"]["iou_min"]=0.99;
    // The YOLOv8-specific swish approximation changes YOLOv5u confidence
    // scores and is unsupported by some large split convolutions.
    if(preset=="yolo_detect"&&!objectness&&!preprocessing.image_input)
        d["build"]["infer_flags"].push_back("YOLOV8M_CONV_SWISH_FUSE");
    d["export"]["directory"]="artifacts/"+n["name"].as<std::string>();defaults(n,d);
    auto graph=n["graph"];graph.SetStyle(YAML::EmitterStyle::Block);
    for(auto key:{"inputs","nodes","outputs"}) {
        graph[key].SetStyle(YAML::EmitterStyle::Block);
        for(auto element:graph[key])element.SetStyle(YAML::EmitterStyle::Block);
    }
    return n;
}
}
