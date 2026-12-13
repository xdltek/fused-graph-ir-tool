#include "tool.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <regex>
#include <set>

namespace fgt {
namespace {
void allowed(const YAML::Node& n,std::initializer_list<const char*> names,const std::string& where) {
    require(!n || n.IsMap(),"preprocess",where+" must be a map");
    std::set<std::string> set; for(auto name:names)set.insert(name);
    if(n)for(auto kv:n)require(set.count(kv.first.as<std::string>()),"preprocess","Unknown "+where+" option: "+kv.first.as<std::string>());
}
std::vector<int> dimensions(const YAML::Node& value,const std::vector<int>& model,const std::string& where) {
    if(!value || (value.IsScalar() && value.as<std::string>()=="model"))return model;
    require(value.IsSequence() && value.size()>0 && value.size()<=8,"preprocess",where+" must be model or positive dimensions");
    auto d=value.as<std::vector<int>>();
    for(int x:d)require(x>0,"preprocess",where+" dimensions must be positive");
    return d;
}
void validateType(const std::string& dtype) {
    static const std::set<std::string> types{"float32","float16","bf16","uint8","int8","int32","uint32","int16","uint16"};
    require(types.count(dtype),"preprocess","Unsupported dtype: "+dtype);
}
}

YAML::Node defaultImagePreprocess(bool letterbox) {
    auto n=YAML::Load(R"(flag: true
yuv2rgb: {flag: false}
resize: {flag: true, output_dims: model, resize_mode: kNEAREST}
identify: {flag: true, type: 5}
normalization: {flag: true, min: 0, max: 255}
standardization: {flag: false}
)");
    if(letterbox) {
        n["resize"]["resize_mode"]="kLINEAR";
        n["resize"]["keep_aspect_ratio"]=true;
        // Place Pad between Identify and Normalization in the compiled chain.
        n["pad"]=YAML::Load("{flag: true, output_dims: model, alignment: center, value: 114}");
    }
    return n;
}

static PreprocessPlan appendSteps(const YAML::Node& in,const YAML::Node& pre,const fs::path& base,
                               const TensorInfo& modelInput,const std::vector<int>& modelShape,YAML::Node graph,
                               const std::string& externalName) {
    allowed(pre,{"steps"},"preprocess (use preprocess.steps to list operators/plugins)");
    require(!pre || pre["steps"].IsSequence(),"preprocess","preprocess requires steps: [...] (use steps: [] for no preprocessing)");
    const auto steps=pre ? pre["steps"] : YAML::Node(YAML::NodeType::Sequence);
    const auto fileValue=in["file"];
    const auto firstFile=fileValue && fileValue.IsSequence() && fileValue.size() ? fileValue[0] : fileValue;
    const auto format=in["format"].as<std::string>(firstFile && firstFile.IsScalar() && isImagePath(firstFile.as<std::string>())?"image":"tensor");
    require(format=="image" || format=="i420" || format=="tensor","preprocess","input.format must be image, i420 or tensor");
    PreprocessPlan plan;plan.image_input=format=="image";
    plan.input_name=externalName.empty()?(format=="i420"?"yuv":modelInput.name):externalName;
    plan.output="$input."+plan.input_name;
    std::vector<int> currentShape;
    std::string currentType;
    bool i420=format=="i420";
    if(format=="image") {
        require(firstFile && firstFile.IsScalar(),"image","Image input requires input.file");
        for(auto key:{"shape","storage_height","stride","plane_offsets"})require(!in[key],"preprocess",std::string("input.")+key+" is not valid for decoded images");
        const auto image=readImage(base/firstFile.as<std::string>());
        require(!in["width"] || in["width"].as<int>()==image.width,"image","input.width differs from decoded image");
        require(!in["height"] || in["height"].as<int>()==image.height,"image","input.height differs from decoded image");
        if(fileValue.IsSequence())for(auto f:fileValue) {
            const auto other=readImage(base/f.as<std::string>());
            require(other.width==image.width && other.height==image.height,"image","Image sequence must have one fixed source size");
        }
        currentShape={3,image.height,image.width};currentType="uint8";
    } else if(i420) {
        require(!in["shape"],"preprocess","I420 shape is derived from width, height and storage_height");
        const int w=in["width"].as<int>(0),h=in["height"].as<int>(0),storage=in["storage_height"].as<int>(h==1080?1088:h);
        require(w>0 && w%2==0 && w<=4094 && h>0 && h%2==0,"preprocess","I420 requires positive even width/height; width <=4094");
        require(storage==(h==1080?1088:h) && h!=1088,"preprocess","Unsupported I420 storage_height; 1080 visible rows require 1088 storage rows");
        require(!in["stride"] || in["stride"].as<int>()==w,"preprocess","Padded I420 stride requires a layout adapter");
        if(in["plane_offsets"])require(in["plane_offsets"].as<std::vector<long long>>()==std::vector<long long>{0,1LL*w*storage,1LL*w*storage*5/4},"preprocess","Non-contiguous I420 plane offsets require an adapter");
        require(1LL*w*storage*9/2<=24LL*1024*1024,"preprocess","I420/RGB footprint exceeds current plugin SRAM support");
        currentShape={storage,w/2,3};currentType="uint8";
    } else {
        for(auto key:{"width","height","storage_height","stride","plane_offsets"})require(!in[key],"preprocess",std::string("input.")+key+" requires image or I420 input");
        currentShape=pre && in["shape"]?dimensions(in["shape"],modelShape,"input.shape"):modelShape;
        currentType=in["dtype"].as<std::string>(modelInput.dtype);
    }
    validateType(currentType);
    if(format!="tensor")require(!in["dtype"] || in["dtype"].as<std::string>()=="uint8","preprocess","Image/I420 input.dtype must be uint8");
    YAML::Node external;external["name"]=plan.input_name;external["dtype"]=currentType;external["shape"]=currentShape;
    if(format=="image")external["encoding"]="image";
    graph["inputs"].push_back(external);
    std::set<std::string> ids;
    const std::regex identifier("[A-Za-z_][A-Za-z0-9_]*");
    for(auto step:steps) {
        allowed(step,{"id","enabled","kind","op","creator","version","namespace","params","outputs","output"},"preprocess step");
        const auto id=step["id"].as<std::string>("");
        require(std::regex_match(id,identifier) && ids.insert(id).second,"preprocess","Each preprocess step requires a unique identifier: "+id);
        const auto kind=step["kind"].as<std::string>(step["op"]?"op":step["creator"]?"plugin":"");
        require(kind=="op" || kind=="plugin","preprocess",id+": kind must be op or plugin");
        require(kind=="op" ? bool(step["op"]) && !step["creator"] : bool(step["creator"]) && !step["op"],"preprocess",id+": specify op or creator for the selected kind");
        if(!step["enabled"].as<bool>(true))continue;
        auto params=step["params"]?YAML::Clone(step["params"]):YAML::Node(YAML::NodeType::Map);
        require(params.IsMap(),"preprocess",id+": params must be a map");
        YAML::Node node;node["id"]=id;node["kind"]=kind;node["inputs"]["input"]=plan.output;
        std::string port="output";
        if(kind=="plugin") {
            const auto creator=step["creator"].as<std::string>();node["creator"]=creator;
            for(auto key:{"version","namespace","outputs"})if(step[key])node[key]=YAML::Clone(step[key]);
            if(step["output"])port=step["output"].as<std::string>();
            else if(step["outputs"]) {
                require(step["outputs"].IsMap() && step["outputs"].size()==1,"preprocess",id+": select output when a plugin exposes multiple outputs");
                port=step["outputs"].begin()->first.as<std::string>();
            }
            if(step["outputs"])require(bool(step["outputs"][port]),"preprocess",id+": selected plugin output is not mapped");
            else require(port=="output","preprocess",id+": named plugin output requires outputs mapping");
            if(creator=="YUV2RGB" || creator=="YUV2RGBPlugin") {
                allowed(params,{},id+".params");
                require(i420 && currentShape.size()==3 && currentType=="uint8","preprocess",id+": YUV2RGB must consume the original I420 input");
                currentShape={3,in["height"].as<int>(),in["width"].as<int>()};currentType="uint8";i420=false;
                plan.rgb=id+"."+port;
            } else {
                // Dimensions/types are determined by the plugin at engine build.
                // Automatic Resize/Pad geometry needs a known shape; an explicit
                // Resize and Convert can establish it after this step.
                currentShape.clear();currentType.clear();i420=false;
            }
        } else {
            for(auto key:{"version","namespace","outputs","output"})require(!step[key],"preprocess",id+": plugin-only field: "+key);
            const auto op=step["op"].as<std::string>();node["op"]=op;
            require(!i420,"preprocess",id+": I420 requires an explicit YUV2RGB plugin step before operators");
            if(op=="Resize") {
                allowed(params,{"shape","mode","keep_aspect_ratio","dtype","coordinate_transformation","nearest_rounding"},id+".params");
                auto target=dimensions(params["shape"],modelShape,id+".shape");
                const bool keep=params["keep_aspect_ratio"].as<bool>(false);
                if(keep) {
                    require(currentShape.size()==3 && target.size()==3 && currentShape[0]==target[0],"preprocess",id+": keep_aspect_ratio requires known CHW shapes with equal channels");
                    const double gain=std::min(double(target[1])/currentShape[1],double(target[2])/currentShape[2]);
                    target[1]=std::min(target[1],std::max(1,int(std::nearbyint(currentShape[1]*gain))));
                    target[2]=std::min(target[2],std::max(1,int(std::nearbyint(currentShape[2]*gain))));
                }
                params.remove("keep_aspect_ratio");params["shape"]=target;
                const auto mode=params["mode"].as<std::string>("nearest");
                require(mode=="nearest" || mode=="linear","preprocess",id+": mode must be nearest or linear");
                params["mode"]=mode;
                if(format=="image" && !params["coordinate_transformation"])params["coordinate_transformation"]=mode=="nearest"?"asymmetric":"half_pixel";
                if(format=="image" && mode=="nearest" && !params["nearest_rounding"])params["nearest_rounding"]="floor";
                currentShape=target;
            } else if(op=="Convert" || op=="Identity") {
                allowed(params,{"dtype"},id+".params");
                require(op!="Convert" || params["dtype"],"preprocess",id+": Convert requires params.dtype");
            } else if(op=="Pad") {
                allowed(params,{"shape","alignment","before","after","value","dtype"},id+".params");
                require(currentShape.size()==3 && currentType=="bf16","preprocess",id+": Pad requires a known BF16 CHW input; add Resize and identify.type: 5 first");
                std::vector<int> before,after;
                if(params["shape"]) {
                    require(!params["before"] && !params["after"],"preprocess",id+": use shape or before/after for Pad");
                    const auto target=dimensions(params["shape"],modelShape,id+".shape");
                    require(target.size()==3 && target[0]==currentShape[0] && target[1]>=currentShape[1] && target[2]>=currentShape[2],"preprocess",id+": Pad target must cover the input with equal channels");
                    const auto alignment=params["alignment"].as<std::string>("center");
                    require(alignment=="center" || alignment=="top_left","preprocess",id+": alignment must be center or top_left");
                    before={alignment=="center"?(target[1]-currentShape[1])/2:0,alignment=="center"?(target[2]-currentShape[2])/2:0};
                    after={target[1]-currentShape[1]-before[0],target[2]-currentShape[2]-before[1]};
                } else {
                    require(!params["alignment"],"preprocess",id+": alignment requires Pad shape");
                    require(params["before"].IsSequence() && params["after"].IsSequence(),"preprocess",id+": Pad requires shape or before/after");
                    before=params["before"].as<std::vector<int>>();after=params["after"].as<std::vector<int>>();
                    require(before.size()==2 && after.size()==2,"preprocess",id+": Pad offsets require [height,width]");
                }
                for(int i=0;i<2;++i) {
                    require(before[i]>=0 && after[i]>=0 && int64_t(currentShape[i+1])+before[i]+after[i]<=std::numeric_limits<int>::max(),"preprocess",id+": invalid Pad offsets");
                    currentShape[i+1]+=before[i]+after[i];
                }
                params.remove("shape");params.remove("alignment");params["before"]=before;params["after"]=after;
                if(params["dtype"])require(params["dtype"].as<std::string>()==currentType,"preprocess",id+": change dtype with Convert before Pad");
            } else if(op=="Normalize") {
                allowed(params,{"min","max","dtype"},id+".params");
                require(currentType=="bf16","preprocess",id+": Normalize requires BF16 arithmetic; enable identify.type: 5 first");
                const float min=params["min"].as<float>(0),max=params["max"].as<float>(255);
                require(min==0 && std::isfinite(max) && max>0,"preprocess",id+": Normalize requires min=0 and finite max>0");
                params["min"]=min;params["max"]=max;
            } else if(op=="Standardize") {
                allowed(params,{"mean","std"},id+".params");
                require(currentShape.size()==3 && currentType=="bf16","preprocess",id+": Standardize requires known BF16 CHW input; enable identify.type: 5 first");
                const auto mean=params["mean"].as<std::vector<float>>(),stddev=params["std"].as<std::vector<float>>();
                require(mean.size()==size_t(currentShape[0]) && stddev.size()==mean.size(),"preprocess",id+": mean/std must match the channel count");
                for(size_t i=0;i<mean.size();++i)
                    require(std::isfinite(mean[i]) && std::isfinite(stddev[i]) && stddev[i]>0 && std::isfinite(1.f/stddev[i]),"preprocess",id+": mean must be finite and std must be positive with finite reciprocal");
            } else throw Error("preprocess",id+": unsupported preprocessing operator "+op,id);
            if(op=="Resize" && !currentType.empty())require(currentType=="uint8" || currentType=="bf16","preprocess",id+": Resize requires UINT8 or BF16 input; add an explicit conversion first");
            if(params["dtype"]) {
                const auto target=params["dtype"].as<std::string>();validateType(target);
                require(op=="Convert" || op=="Identity" || target==currentType,"preprocess",id+": use an explicit Identity/Convert to change dtype");
                currentType=target;
            }
        }
        node["params"]=params;graph["nodes"].push_back(node);plan.nodes.push_back(id);plan.output=id+"."+port;
    }
    require(!i420,"preprocess","I420 input requires an enabled YUV2RGB or custom conversion plugin step");
    if(!currentShape.empty())require(currentShape==modelShape,"preprocess","Preprocess output shape does not match ONNX input; configure Resize and Pad explicitly");
    if(!currentType.empty())require(currentType==modelInput.dtype || (modelInput.dtype=="float32" && currentType=="bf16"),"preprocess","Preprocess output dtype does not match ONNX input; configure Convert/Identity explicitly");
    return plan;
}

PreprocessPlan appendPreprocess(const YAML::Node& input,const YAML::Node& pre,const fs::path& base,
                               const TensorInfo& modelInput,const std::vector<int>& modelShape,YAML::Node graph) {
    allowed(pre,{"flag","batch_size","input_width","input_height","input_name","output_Name","input_channel",
                 "yuv2rgb","plugin","resize","identify","pad","normalization","standardization"},"pre_process");
    const bool active=pre && pre["flag"].as<bool>(true);
    if(pre)require(pre["batch_size"].as<int>(1)==1,"preprocess","pre_process.batch_size must be 1");
    auto block=[&](const char* key,std::initializer_list<const char*> fields) {
        const YAML::Node n=pre?pre[key]:YAML::Node(YAML::NodeType::Undefined);
        allowed(n,fields,std::string("pre_process.")+key);
        return n;
    };
    const auto yuv=block("yuv2rgb",{"flag"});
    const auto plugin=block("plugin",{"flag","creator","version","namespace","params","outputs","output"});
    const auto resize=block("resize",{"flag","output_dims","resize_mode","keep_aspect_ratio","coordinate_transformation","nearest_rounding"});
    const auto identity=block("identify",{"flag","type"});
    const auto pad=block("pad",{"flag","output_dims","alignment","before","after","value"});
    const auto norm=block("normalization",{"flag","min","max"});
    const auto standard=block("standardization",{"flag","mean","std"});
    auto enabled=[&](const YAML::Node& n) {return active && n && n["flag"].as<bool>(false);};
    auto in=YAML::Clone(input);
    const auto files=in["file"];
    const auto first=files && files.IsSequence() && files.size()?files[0]:files;
    const auto format=in["format"].as<std::string>(first && first.IsScalar() && isImagePath(first.as<std::string>())?"image":enabled(yuv)?"i420":"tensor");
    in["format"]=format;
    std::string externalName;
    if(active) {
        if(pre["input_name"])externalName=pre["input_name"].as<std::string>();
        if(pre["input_name"])require(std::regex_match(externalName,std::regex("[A-Za-z_][A-Za-z0-9_]*")),"preprocess","Invalid pre_process.input_name");
        for(auto pair:{std::pair<const char*,const char*>{"input_width","width"},{"input_height","height"}}) {
            if(!pre[pair.first])continue;
            const int value=pre[pair.first].as<int>();
            require(value>0,"preprocess",std::string("pre_process.")+pair.first+" must be positive");
            require(!in[pair.second] || in[pair.second].as<int>()==value,"preprocess",std::string("Conflicting input and pre_process ")+pair.second);
            in[pair.second]=value;
        }
        if(format=="tensor") {
            require(!in["width"]==!in["height"],"preprocess","Raw pre_process input_width and input_height must be set together");
            if(in["width"]) {
                const std::vector<int> dims{pre["input_channel"].as<int>(3),in["height"].as<int>(),in["width"].as<int>()};
                require(!in["shape"] || in["shape"].as<std::vector<int>>()==dims,"preprocess","input.shape conflicts with pre_process input dimensions");
                in["shape"]=dims;
            }
            in.remove("width");in.remove("height");
            if(!in["dtype"])in["dtype"]="uint8";
        }
    }
    auto lowered=YAML::Load("steps: []");
    auto add=[&](const char* id,const char* op,YAML::Node params) {
        YAML::Node n;n["id"]=id;n["kind"]="op";n["op"]=op;n["params"]=params;lowered["steps"].push_back(n);
    };
    if(enabled(yuv))lowered["steps"].push_back(YAML::Load("{id: rgb, kind: plugin, creator: YUV2RGB}"));
    if(enabled(plugin)) {
        require(plugin["creator"] && plugin["creator"].IsScalar(),"preprocess","pre_process.plugin requires creator");
        auto n=YAML::Clone(plugin);n.remove("flag");n["id"]="custom_pre";n["kind"]="plugin";lowered["steps"].push_back(n);
    }
    if(enabled(resize)) {
        auto params=YAML::Node(YAML::NodeType::Map);
        params["shape"]=resize["output_dims"]?YAML::Clone(resize["output_dims"]):YAML::Node("model");
        const auto mode=resize["resize_mode"].as<std::string>("kNEAREST");
        require(mode=="kNEAREST" || mode=="kLINEAR" || mode=="nearest" || mode=="linear","preprocess","resize.resize_mode must be kNEAREST or kLINEAR");
        params["mode"]=(mode=="kLINEAR" || mode=="linear")?"linear":"nearest";
        for(auto key:{"keep_aspect_ratio","coordinate_transformation","nearest_rounding"})if(resize[key])params[key]=YAML::Clone(resize[key]);
        add("resize","Resize",params);
    }
    if(enabled(identity)) {
        const auto type=identity["type"].as<std::string>("5");
        static const std::map<std::string,std::string> types{
            {"0","float32"},{"1","float16"},{"2","int8"},{"3","int32"},{"4","uint32"},
            {"5","bf16"},{"6","uint8"},{"7","int16"},{"8","uint16"},
            {"kFLOAT","float32"},{"kHALF","float16"},{"kINT8","int8"},{"kINT32","int32"},{"kUINT32","uint32"},
            {"kBF","bf16"},{"kUINT8","uint8"},{"kINT16","int16"},{"kUINT16","uint16"}};
        const auto it=types.find(type);
        require(it!=types.end(),"preprocess","identify.type must be an RPPRT type 0..8 or its enum name");
        YAML::Node params;params["dtype"]=it->second;add("identity","Identity",params);
    }
    if(enabled(pad)) {
        auto params=YAML::Clone(pad);params.remove("flag");
        if(params["output_dims"]) {params["shape"]=YAML::Clone(params["output_dims"]);params.remove("output_dims");}
        if(!params["shape"] && !params["before"] && !params["after"])params["shape"]="model";
        add("letterbox","Pad",params);
    }
    if(enabled(norm)) {
        auto params=YAML::Clone(norm);params.remove("flag");add("feature","Normalize",params);
    }
    if(enabled(standard)) {
        require(standard["mean"].IsSequence() && standard["std"].IsSequence(),"preprocess","standardization requires mean and std arrays");
        auto params=YAML::Clone(standard);params.remove("flag");add("standardization","Standardize",params);
    }
    const auto privateConfig=pre?lowered:YAML::Node(YAML::NodeType::Undefined);
    auto plan=appendSteps(in,privateConfig,base,modelInput,modelShape,graph,externalName);
    if(active && pre["input_channel"]) {
        const int channels=pre["input_channel"].as<int>();
        const auto dims=graph["inputs"][graph["inputs"].size()-1]["shape"].as<std::vector<int>>();
        require(channels>0 && channels==(format=="i420"?3:dims[0]),"preprocess","pre_process.input_channel differs from input data");
    }
    if(active && pre["output_Name"]) {
        const auto port=pre["output_Name"].as<std::string>();
        require(std::regex_match(port,std::regex("[A-Za-z_][A-Za-z0-9_]*")),"preprocess","Invalid pre_process.output_Name");
        require(!plan.nodes.empty(),"preprocess","output_Name requires an enabled preprocessing operator/plugin");
        auto last=graph["nodes"][graph["nodes"].size()-1];
        int outputIndex=0;
        if(last["kind"].as<std::string>()=="plugin" && last["outputs"]) {
            const auto selected=plan.output.substr(plan.output.find('.')+1);
            require(bool(last["outputs"][selected]),"preprocess","Selected plugin output is not mapped");
            outputIndex=last["outputs"][selected].as<int>();
        }
        last["outputs"]=YAML::Node(YAML::NodeType::Map);last["outputs"][port]=outputIndex;
        const auto alias=plan.nodes.back()+"."+port;
        if(plan.rgb==plan.output)plan.rgb=alias;
        plan.output=alias;
    }
    return plan;
}
}
