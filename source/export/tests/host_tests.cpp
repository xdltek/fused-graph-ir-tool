#include "tool.h"
#include <iostream>
#include <limits>
#include <cstring>
#include <unistd.h>
using namespace fgt;
static void test(bool ok,const char*m) {
    if(!ok)throw std::runtime_error(m);
}
int main() {
    auto dir=fs::temp_directory_path()/("fgt-host-"+std::to_string(getpid()));
    fs::create_directories(dir);
    auto file=dir/"network.yaml";
    try {
        auto source=fs::path(__FILE__).parent_path().parent_path();
        test(loadConfig(source/"tests/fixtures/yolov8_nms.yaml",false).nodes.size()==7,"YOLO example schema");
        test(loadConfig(source/"tests/fixtures/identity.yaml",false).nodes.size()==2,"Identity example schema");
        for(const auto *name : {"yolov8_seg_nms.yaml", "yolo11_seg_nms.yaml"}) {
            auto segmentation=loadConfig(source/"tests/fixtures"/name,false);
            test(segmentation.nodes.size()==3,"Segmentation example schema");
            test(segmentation.nodes[1]["creator"].as<std::string>()=="SegNMSPrepare",
                 "Segmentation must use mask-aware preparation");
            test(segmentation.root["graph"]["outputs"].size()==5,"Missing segmentation outputs");
        }
        auto config=YAML::Load("schema_version: 1\ngraph:\n inputs: [{name: x, dtype: float32, shape: [2]}]\n nodes:\n  - {id: b, kind: op, op: Identity, inputs: {input: a.output}}\n  - {id: a, kind: op, op: Identity, inputs: {input: '$input.x'}}\n outputs: [{name: y, source: b.output}]\nbuild: {baseline: {partitions: [[a], [b]]}}\n");
        writeYaml(file,config);
        auto c=loadConfig(file,false);
        test(c.nodes[0]["id"].as<std::string>()=="a","Topological sort");
        auto typedOutput=YAML::Clone(config);
        typedOutput["graph"]["inputs"][0]["dtype"]="bf16";
        typedOutput["graph"]["outputs"][0]["source"]="a.output";
        typedOutput["graph"]["outputs"][0]["dtype"]="float32";
        writeYaml(file,typedOutput);auto outputGraph=loadConfig(file,false);
        test(outputGraph.nodes.size()==3 && outputGraph.root["graph"]["outputs"][0]["expected_dtype"].as<std::string>()=="float32",
             "Output storage dtype creates a separate conversion node");
        test(outputGraph.root["graph"]["outputs"][0]["source"].as<std::string>()=="export_y.output" &&
             outputGraph.partitions[0]==std::vector<std::string>({"a","export_y"}),
             "Output conversion remains with its producer's baseline partition");
        for(auto node:outputGraph.nodes)if(node["id"].as<std::string>()=="b")
            test(node["inputs"]["input"].as<std::string>()=="a.output","FP32 export branch must not relabel a shared BF16 computation edge");
        writeYaml(file,outputGraph.root);auto reloadOutput=loadConfig(file,false);
        test(reloadOutput.nodes.size()==3,"Resolved output dtype lowering is idempotent");
        auto sameOutput=YAML::Clone(typedOutput);sameOutput["graph"]["outputs"][0]["dtype"]="bf16";
        writeYaml(file,sameOutput);auto sameGraph=loadConfig(file,false);
        test(sameGraph.nodes.size()==2 && sameGraph.root["graph"]["outputs"][0]["source"].as<std::string>()=="a.output" &&
             sameGraph.root["graph"]["outputs"][0]["expected_dtype"].as<std::string>()=="bf16" &&
             sameGraph.partitions[0]==std::vector<std::string>({"a"}),"Same-dtype output must not add a conversion or change its partition");
        auto sameRgb=YAML::LoadFile((source/"tests/fixtures/yolov8_nms.yaml").string());
        sameRgb["graph"]["outputs"][0]["dtype"]="uint8";
        writeYaml(file,sameRgb);auto sameRgbGraph=loadConfig(file,false);
        test(sameRgbGraph.nodes.size()==7 && sameRgbGraph.root["graph"]["outputs"][0]["source"].as<std::string>()=="rgb.output" &&
             sameRgbGraph.root["graph"]["outputs"][0]["sram"]["release_after"].as<std::string>()=="feature.output",
             "Same-dtype RGB export preserves the original SRAM release dependency");
        auto automatic=YAML::Clone(config);
        automatic["graph"]["outputs"]="auto";
        writeYaml(file,automatic);
        auto leaf=loadConfig(file,false);
        test(leaf.root["graph"]["outputs"].size()==1&&leaf.root["graph"]["outputs"][0]["source"].as<std::string>()=="b.output","Automatic leaf outputs");
        auto legacy=YAML::Load("pre_process: {flag: true, input_width: 1280, input_height: 720, yuv2rgb: {flag: true}, resize: {flag: true, output_dims: [3,640,640]}, identify: {flag: true, type: 5}, normalization: {flag: true, min: 0, max: 255}}\ninfer: {flag: true, onnx_file: missing.onnx, onnx_algorithm: yolov8}\npost_process: {flag: true, RT_NMS: true, isbox: true, obj_threshold: 0.25, nms_threshold: 0.45}\ntool: {validation: {warmup: 3, iterations: 7}}\n");
        writeYaml(file,legacy);
        auto imported=loadConfig(file,false);
        test(imported.nodes.size()==7,"Legacy DAG import");
        test(!imported.nodes.back()["params"]["has_box_confidence"].as<bool>(),"YOLOv8 isbox incorrectly interpreted as objectness");
        test(imported.root["validation"]["iterations"].as<int>()==7,"Legacy tool overrides");
        auto invalid=[&](YAML::Node n) {
            writeYaml(file,n);
            bool rejected=false;
            try {
                loadConfig(file,false);
            }
            catch(...) {
                rejected=true;
            }
            test(rejected,"Invalid graph accepted");
        };
        auto invalidOutput=YAML::Clone(typedOutput);invalidOutput["graph"]["outputs"][0]["dtype"]="fp32_typo";invalid(invalidOutput);
        auto nmsOutput=YAML::LoadFile((source/"tests/fixtures/yolov8_nms.yaml").string());
        nmsOutput["graph"]["outputs"][2]["dtype"]="float32";invalid(nmsOutput);
        auto fp32Scale=YAML::Clone(config);
        fp32Scale["graph"]["nodes"][0]["op"]="Normalize";
        fp32Scale["graph"]["nodes"][0]["params"]=YAML::Load("{min: 0, max: 255}");invalid(fp32Scale);
        // Exercise normalization independently of SDK/device availability.
        auto fakeModel=dir/"model.onnx";writeBytes(fakeModel,{0});
        setModelInspector([](const fs::path&,const std::map<std::string,std::vector<int>>&) {
            return ModelInfo{{{"images","float32",{1,3,640,640}}},
                             {{"output0","float32",{1,116,8400}},{"output1","float32",{1,32,160,160}}}};
        });
        auto simple=YAML::Load("model: model.onnx\npreset: yolo_seg\ninput: {file: frame.bin}\n");
        writeYaml(file,simple);auto expanded=loadConfig(file,false);
        test(expanded.nodes.size()==3,"Simple segmentation expansion");
        test(expanded.root["graph"]["inputs"][0]["shape"].as<std::vector<int>>()==std::vector<int>({3,640,640}),"Inferred input shape");
        test(expanded.nodes[1]["params"]["classes"].as<int>()==80,"Inferred class channels");
        test(expanded.root["graph"]["outputs"].size()==5,"Seg preset preserves consumed prediction");
        test(expanded.nodes[2]["params"]["score_threshold"].as<float>()==.125f,"FP32 gate/NMS threshold split");
        test(expanded.root["validation"]["inputs"]["images"].as<std::string>()=="frame.bin","Input data normalization");
        auto genericDefaults=YAML::Clone(simple);genericDefaults["preset"]="onnx";
        writeYaml(file,genericDefaults);auto genericExpanded=loadConfig(file,false);
        test(!genericExpanded.root["validation"]["detection_match"],"Generic ONNX defaults must not require detector-only outputs");
        test(genericExpanded.root["graph"]["outputs"][0]["name"].as<std::string>()=="output_0","Generic ONNX preserves tensor output comparison");
        auto genericOptIn=YAML::Clone(genericDefaults);genericOptIn["validation"]["detection_match"]["iou_min"]=.8;
        writeYaml(file,genericOptIn);auto genericOverride=loadConfig(file,false);
        test(genericOverride.root["validation"]["detection_match"]["iou_min"].as<double>()==.8,"Explicit generic detection matching is preserved");
        test(expanded.root["validation"]["detection_match"]["iou_min"].as<double>()==.99,"Segmentation keeps default detection matching");
        auto segMatchOverride=YAML::Clone(simple);segMatchOverride["validation"]["detection_match"]["iou_min"]=.9;
        writeYaml(file,segMatchOverride);auto segOverridden=loadConfig(file,false);
        test(segOverridden.root["validation"]["detection_match"]["iou_min"].as<double>()==.9,"User detection threshold overrides preset default");
        auto sameSeg=YAML::Clone(simple);sameSeg["outputs"]["dtypes"]=YAML::Load("{prediction: float32, prototype: float32, indices: int32, count: int32}");
        writeYaml(file,sameSeg);auto sameSegGraph=loadConfig(file,false);
        test(sameSegGraph.nodes.size()==3 && sameSegGraph.root["graph"]["outputs"][0]["source"].as<std::string>()=="segmenter.prediction" &&
             sameSegGraph.root["graph"]["outputs"][1]["source"].as<std::string>()=="segmenter.prototype" &&
             sameSegGraph.root["graph"]["outputs"][2]["source"].as<std::string>()=="prenms.boxes",
             "Known same-dtype ONNX and NMS outputs preserve the original producer graph");
        auto explicitSimple=YAML::Clone(simple);explicitSimple["postprocess"]["score_threshold"]=.4f;
        explicitSimple["runtime"]["device"]=2;writeYaml(file,explicitSimple);auto overridden=loadConfig(file,false);
        test(overridden.nodes[1]["params"]["score_threshold"].as<float>()==.4f&&overridden.nodes[2]["params"]["score_threshold"].as<float>()==.2f,"Threshold override propagation");
        test(overridden.root["runtime"]["device"].as<int>()==2,"User option beats default");
        auto rejectedSimple=YAML::Clone(simple);rejectedSimple["graph"]=config["graph"];invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(simple);rejectedSimple["postprocess"]["score_threshold"]=0;invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(simple);rejectedSimple["outputs"]["rgb"]["enabled"]=true;invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(simple);rejectedSimple["input"]["width"]=1920;invalid(rejectedSimple);
        auto imageFile=source/"assets/test.jpeg";
        auto decoded=readImage(imageFile);
        auto imageSimple=YAML::Clone(simple);imageSimple["input"]["file"]=imageFile.string();
        imageSimple["pre_process"]=YAML::Load(R"(flag: true
yuv2rgb: {flag: false}
resize: {flag: true, output_dims: model, resize_mode: kLINEAR, keep_aspect_ratio: true}
identify: {flag: true, type: 5}
pad: {flag: true, output_dims: model, alignment: center, value: 114}
normalization: {flag: true, min: 0, max: 255}
standardization: {flag: false}
)");
        writeYaml(file,imageSimple);auto imageGraph=loadConfig(file,false);
        test(imageGraph.root["graph"]["inputs"][0]["shape"].as<std::vector<int>>()==std::vector<int>({3,decoded.height,decoded.width}),"Decoded image dimensions");
        test(imageGraph.root["graph"]["inputs"][0]["encoding"].as<std::string>()=="image","Image encoding survives resolve");
        test(imageGraph.nodes.size()==7 && imageGraph.nodes[0]["op"].as<std::string>()=="Resize" && imageGraph.nodes[1]["op"].as<std::string>()=="Identity" && imageGraph.nodes[2]["op"].as<std::string>()=="Pad" && imageGraph.nodes[3]["op"].as<std::string>()=="Normalize","Named flags generate the expected image graph");
        test(imageGraph.nodes[1]["params"]["dtype"].as<std::string>()=="bf16","OpenStream identify.type=5 maps to BF16");
        test(imageGraph.partitions.size()==4 && imageGraph.partitions[0].size()==4,"Image baseline groups configured preprocessing");
        auto stretchSimple=YAML::Clone(imageSimple);
        stretchSimple["pre_process"]["resize"]=YAML::Load("{flag: true, output_dims: model, resize_mode: kNEAREST}");
        stretchSimple["pre_process"]["pad"]["flag"]=false;
        writeYaml(file,stretchSimple);auto stretchGraph=loadConfig(file,false);
        test(stretchGraph.nodes.size()==6 && stretchGraph.nodes[0]["params"]["shape"].as<std::vector<int>>()==std::vector<int>({3,640,640}) && stretchGraph.nodes[0]["params"]["mode"].as<std::string>()=="nearest","Resize enum and disabled Pad control stretch");
        auto switched=YAML::Clone(imageSimple);switched["pre_process"]["normalization"]["flag"]=false;
        writeYaml(file,switched);auto noNormalize=loadConfig(file,false);
        test(noNormalize.nodes.size()==6 && noNormalize.nodes[3]["inputs"]["images"].as<std::string>()=="letterbox.output","Disabled normalization is not reinserted");
        auto aliased=YAML::Clone(imageSimple);aliased["preprocess"]=YAML::Clone(aliased["pre_process"]);aliased.remove("pre_process");
        writeYaml(file,aliased);test(loadConfig(file,false).nodes.size()==7,"preprocess alias accepts the same named flags");
        auto passthrough=YAML::Clone(simple);passthrough["pre_process"]=YAML::Load("{flag: false, resize: {flag: true}, identify: {flag: true, type: 5}}");
        writeYaml(file,passthrough);test(loadConfig(file,false).nodes.size()==3,"Global false disables the complete preprocessing chain");
        auto rawPre=YAML::Clone(simple);rawPre["input"]["shape"]=std::vector<int>{3,320,320};
        rawPre["pre_process"]=YAML::Load("{flag: true, resize: {flag: true}, identify: {flag: true, type: 5}, normalization: {flag: true}}");
        writeYaml(file,rawPre);auto rawGraph=loadConfig(file,false);
        test(rawGraph.root["graph"]["inputs"][0]["shape"].as<std::vector<int>>()==std::vector<int>({3,320,320}) && rawGraph.root["graph"]["inputs"][0]["dtype"].as<std::string>()=="uint8" && rawGraph.nodes[0]["params"]["shape"].as<std::vector<int>>()==std::vector<int>({3,640,640}),"Raw input dimensions and default UINT8 are separate from model shape");
        auto named=YAML::Clone(imageSimple);auto pre=named["pre_process"];
        pre["batch_size"]=1;pre["input_width"]=decoded.width;pre["input_height"]=decoded.height;pre["input_channel"]=3;
        pre["input_name"]="input0";pre["output_Name"]="output0";
        writeYaml(file,named);auto namedGraph=loadConfig(file,false);
        test(namedGraph.root["graph"]["inputs"][0]["name"].as<std::string>()=="input0" && namedGraph.nodes[0]["inputs"]["input"].as<std::string>()=="$input.input0" && namedGraph.nodes[4]["inputs"]["images"].as<std::string>()=="feature.output0" && namedGraph.nodes[3]["outputs"]["output0"].as<int>()==0,"OpenStream input_name/output_Name participate in graph wiring");
        auto standardized=YAML::Clone(imageSimple);
        standardized["pre_process"]["standardization"]=YAML::Load("{flag: true, mean: [0.485,0.456,0.406], std: [0.229,0.224,0.225]}");
        writeYaml(file,standardized);auto standardGraph=loadConfig(file,false);
        test(standardGraph.nodes.size()==8 && standardGraph.nodes[4]["op"].as<std::string>()=="Standardize" && standardGraph.nodes[4]["inputs"]["input"].as<std::string>()=="feature.output" && standardGraph.nodes[5]["inputs"]["images"].as<std::string>()=="standardization.output","Standardization follows normalization and feeds the model");
        auto reordered=YAML::Clone(standardized);
        reordered["pre_process"]=YAML::Load("{standardization: {flag: true, mean: [0,0,0], std: [1,1,1]}, normalization: {flag: true}, identify: {flag: true, type: kBF}, resize: {flag: true}, flag: true}");
        writeYaml(file,reordered);auto orderedGraph=loadConfig(file,false);
        test(orderedGraph.nodes[0]["op"].as<std::string>()=="Resize" && orderedGraph.nodes[1]["op"].as<std::string>()=="Identity" && orderedGraph.nodes[2]["op"].as<std::string>()=="Normalize" && orderedGraph.nodes[3]["op"].as<std::string>()=="Standardize","Named-block order is stable regardless of YAML key order");
        auto custom=YAML::Clone(simple);custom["plugins"]=YAML::Load("[{library: libcustom_pre.so}]");
        custom["pre_process"]=YAML::Load("{flag: true, plugin: {flag: true, creator: CustomPre, outputs: {pixels: 0}, output: pixels}}");
        writeYaml(file,custom);auto customGraph=loadConfig(file,false);
        test(customGraph.nodes[0]["creator"].as<std::string>()=="CustomPre" && customGraph.nodes[1]["inputs"]["images"].as<std::string>()=="custom_pre.pixels","Selected custom plugin output connects to model");
        test(customGraph.root["plugins"][0]["library"].as<std::string>()=="libcustom_pre.so","Plugin library declaration preserved");
        auto generic=YAML::Clone(custom);generic["preset"]="onnx";
        writeYaml(file,generic);auto genericGraph=loadConfig(file,false);
        test(!genericGraph.root["validation"]["detection_match"],"Generic ONNX defaults must not require detector-only outputs");
        test(bool(customGraph.root["validation"]["detection_match"]),"Segmentation must retain detection matching by default");
        auto renamedPlugin=YAML::Clone(custom);
        renamedPlugin["pre_process"]["plugin"]["outputs"]["pixels"]=1;
        renamedPlugin["pre_process"]["output_Name"]="output0";
        writeYaml(file,renamedPlugin);auto renamedGraph=loadConfig(file,false);
        test(renamedGraph.nodes[0]["outputs"]["output0"].as<int>()==1 &&
             renamedGraph.nodes[1]["inputs"]["images"].as<std::string>()=="custom_pre.output0",
             "Renaming a selected plugin output preserves its nonzero index");
        renamedPlugin["pre_process"]["plugin"]["creator"]="SegNMSPrepare";
        invalid(renamedPlugin); // FP32 plugin data cannot feed internal ONNX arithmetic directly.
        renamedPlugin["pre_process"]["identify"]=YAML::Load("{flag: true, type: 5}");
        writeYaml(file,renamedPlugin);auto builtinRenamedGraph=loadConfig(file,false);
        test(builtinRenamedGraph.nodes[0]["outputs"]["pixels"].as<int>()==1 &&
             builtinRenamedGraph.nodes[1]["params"]["dtype"].as<std::string>()=="bf16" &&
             builtinRenamedGraph.nodes[2]["inputs"]["images"].as<std::string>()=="identity.output0",
             "Nonzero plugin output flows through an explicit BF16 conversion before ONNX");
        for(int type=0;type<=8;++type) {
            auto typed=YAML::Clone(rawPre);typed["pre_process"]["identify"]["type"]=type;
            if(type==5) {writeYaml(file,typed);loadConfig(file,false);}
            else invalid(typed); // The model and floating normalization reject incompatible final types.
        }
        rejectedSimple=YAML::Clone(imageSimple);rejectedSimple["preprocess"]=YAML::Clone(rejectedSimple["pre_process"]);invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(imageSimple);rejectedSimple["pre_process"]["steps"]=YAML::Load("[]");invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(imageSimple);rejectedSimple["pre_process"]["reszie"]["flag"]=true;invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(imageSimple);rejectedSimple["pre_process"]["batch_size"]=2;invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(imageSimple);rejectedSimple["pre_process"]["resize"]["resize_mode"]="bad";invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(imageSimple);rejectedSimple["pre_process"]["identify"]["type"]=9;invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(imageSimple);rejectedSimple["pre_process"]["identify"]["flag"]=false;invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(imageSimple);rejectedSimple["pre_process"]["identify"]["type"]=1;invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(imageSimple);rejectedSimple["pre_process"]["input_width"]=decoded.width+1;invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(imageSimple);rejectedSimple["pre_process"]["input_channel"]=4;invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(imageSimple);rejectedSimple["pre_process"]["yuv2rgb"]["flag"]=true;invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(imageSimple);rejectedSimple["pre_process"]["output_Name"]="bad.name";invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(standardized);rejectedSimple["pre_process"]["standardization"]["std"][0]=0;invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(standardized);rejectedSimple["pre_process"]["standardization"]["std"][0]=-1;invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(standardized);rejectedSimple["pre_process"]["standardization"]["mean"]=YAML::Load("[0,0]");invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(standardized);rejectedSimple["pre_process"]["standardization"]["mean"][0]=std::numeric_limits<float>::infinity();invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(imageSimple);rejectedSimple["input"]["height"]=decoded.height+1;invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(imageSimple);rejectedSimple["input"]["stride"]=100;invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(imageSimple);rejectedSimple["input"]["file"]=fakeModel.string();rejectedSimple["input"]["format"]="image";invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(imageSimple);rejectedSimple.remove("pre_process");invalid(rejectedSimple);
        for(bool classic:{true,false}) {
            setModelInspector([classic](const fs::path&,const std::map<std::string,std::vector<int>>&) {
                auto dims=classic?std::vector<int>{1,25200,85}:std::vector<int>{84,8400};
                return ModelInfo{{{"images","float32",{3,640,640}}},{{"output0","float32",dims}}};
            });
            auto yolo5=YAML::Clone(stretchSimple);
            yolo5["preset"]="yolo_detect";
            writeYaml(file,yolo5);
            auto result=loadConfig(file,false);
            test(result.nodes[4]["params"]["transpose"].as<bool>()==!classic,"Detection layout");
            test(result.nodes[5]["params"]["has_box_confidence"].as<bool>()==classic,"Detection objectness");
            test(!result.nodes[5]["params"]["agnostic"].as<bool>(),"Class-aware detection NMS");
            test(result.nodes[3]["output_types"]["prediction"].as<std::string>()=="float32","Detector FP32 output");
            test(result.root["graph"]["outputs"].size()==4,"Detection outputs exclude prototype");
            test(result.root["build"]["infer_flags"].size()==1,"No YOLOv8 swish approximation for YOLOv5");
        }
        setModelInspector([](const fs::path&,const std::map<std::string,std::vector<int>>&) {
            return ModelInfo{{{"images","float32",{3,640,640}}},{{"output0","float32",{84,8400}}}};
        });
        auto detect=YAML::Load(R"(model: model.onnx
preset: yolo_detect
input: {format: i420, width: 1920, height: 1080, file: frame.i420}
pre_process:
  flag: true
  yuv2rgb: {flag: true}
  resize: {flag: true, output_dims: model, resize_mode: kNEAREST}
  identify: {flag: true, type: 5}
  normalization: {flag: true, min: 0, max: 255}
outputs: {rgb: {enabled: true, d2h: early}}
)");
        writeYaml(file,detect);auto full=loadConfig(file,false);
        test(full.nodes.size()==7,"Detection named-block expansion");
        test(full.root["validation"]["detection_match"]["iou_min"].as<double>()==.99,"Detection keeps default detection matching");
        test(full.root["graph"]["inputs"][0]["shape"].as<std::vector<int>>()==std::vector<int>({1088,960,3}),"I420 storage/visible distinction");
        test(full.root["graph"]["outputs"][3]["sram"]["release_after"].as<std::string>()=="feature.output","RGB SRAM release dependency");
        test(full.root["graph"]["outputs"][3]["transfer"]["d2h"].as<std::string>()=="early","RGB early D2H policy");
        auto namedYuv=YAML::Clone(detect);namedYuv["input"].remove("width");namedYuv["input"].remove("height");namedYuv["input"].remove("format");
        namedYuv["pre_process"]["input_width"]=1920;namedYuv["pre_process"]["input_height"]=1080;namedYuv["pre_process"]["input_channel"]=3;
        namedYuv["pre_process"]["input_name"]="input0";namedYuv["pre_process"]["output_Name"]="output0";
        writeYaml(file,namedYuv);auto namedYuvGraph=loadConfig(file,false);
        test(namedYuvGraph.root["graph"]["inputs"][0]["name"].as<std::string>()=="input0" && namedYuvGraph.root["graph"]["outputs"][3]["sram"]["release_after"].as<std::string>()=="feature.output0","I420 metadata and final output alias drive the graph");
        rejectedSimple=YAML::Clone(detect);rejectedSimple["pre_process"]["yuv2rgb"]["flag"]=false;invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(detect);rejectedSimple["input"]["storage_height"]=1080;invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(detect);rejectedSimple["input"]["stride"]=2048;invalid(rejectedSimple);
        rejectedSimple=YAML::Clone(detect);rejectedSimple["pre_process"]["preset"]="obsolete";invalid(rejectedSimple);
        setModelInspector([](const fs::path&,const std::map<std::string,std::vector<int>>&) {
            return ModelInfo{{{"images","float32",{1,3,-1,-1}}},{{"output0","float32",{1,84,8400}}}};
        });
        invalid(simple);
        setModelInspector({});
        auto invalidSeg=YAML::LoadFile((source/"tests/fixtures/yolov8_seg_nms.yaml").string());
        invalidSeg["graph"]["nodes"][1]["params"]["classes"]=-1;
        invalid(invalidSeg); // Invalid adapter dimensions must fail before construction.
        auto bad=YAML::Clone(config);
        bad["graph"]["nodes"][1]["inputs"]["input"]="b.output";
        invalid(bad);
        bad=YAML::Clone(config);
        bad["graph"]["nodes"][0]["inputs"]["input"]="a.missing";
        invalid(bad);
        bad=YAML::Clone(config);
        bad["build"]["baseline"]["partitions"]=YAML::Load("[[a]]");
        invalid(bad);
        bad=YAML::Clone(config);
        bad["build"]["baseline"]["partitions"]=YAML::Load("[[b],[a]]");
        invalid(bad);
        bad=YAML::Clone(config);
        bad["graph"]["inputs"][0]["shape"][0]=-1;
        invalid(bad);
        test(json(YAML::Load("{flags: 4, path: 'dir/a.bin'}")).find("\"flags\":4")!=std::string::npos,"JSON numeric flags");
        auto bytes=[](float x) {
            std::vector<unsigned char>b(4);
            memcpy(b.data(),&x,4);
            return b;
        };
        test(compareTensor(bytes(1),bytes(1.0001f),"float32",.001,0,false)["pass"].as<bool>(),"Float tolerance");
        test(!compareTensor(bytes(1),bytes(1.0001f),"float32",0,0,true)["pass"].as<bool>(),"Strict comparison");
        auto mse=compareTensor(bytes(1),bytes(3),"float32",0,0,false);
        test(mse["mse"].as<double>()==4&&mse["rmse"].as<double>()==2,"FP32 MSE/RMSE");
        auto pixelMse=compareTensor({0,2},{2,0},"uint8",0,0,true);
        test(pixelMse["mse"].as<double>()==4&&pixelMse["rmse"].as<double>()==2,"UINT8 MSE/RMSE");
        test(!compareTensor(bytes(std::numeric_limits<float>::quiet_NaN()),bytes(std::numeric_limits<float>::quiet_NaN()),"float32",1,1,false)["pass"].as<bool>(),"NaN accepted");
        test(!compareTensor( {
            1
        }, {
            1,2
        },"uint8",0,0,true)["pass"].as<bool>(),"Size mismatch accepted");
        uint16_t one=0x3f80;
        std::vector<unsigned char>b(2);
        memcpy(b.data(),&one,2);
        test(compareTensor(b,b,"bf16",0,0,true)["pass"].as<bool>(),"BF16 compare");
        uint16_t three=0x4040;
        std::vector<unsigned char> b3(2);
        memcpy(b3.data(),&three,2);
        test(compareTensor(b,b3,"bf16",0,0,false)["mse"].as<double>()==4,"BF16 MSE");
        auto raw=[](const auto&values) {
            std::vector<unsigned char> result(values.size()*sizeof(values[0]));
            if(!result.empty())memcpy(result.data(),values.data(),result.size());
            return result;
        };
        Outputs first {
            {
                "boxes",raw(std::vector<float> {
                    0,0,2,2,10,10,2,2
                })
            }, {
                "indices",raw(std::vector<int32_t> {
                    1,0,2,1
                })
            }, {
                "count",raw(std::vector<int32_t> {
                    2
                })
            }
        };
        Outputs swapped=first;
        swapped["indices"]=raw(std::vector<int32_t> {
            2,1,1,0
        });
        test(compareDetections(first,swapped,.99)["pass"].as<bool>(),"NMS permutation comparison");
        swapped["indices"]=raw(std::vector<int32_t> {
            1,0,1,0
        });
        test(!compareDetections(first,swapped,.99)["pass"].as<bool>(),"Duplicate NMS matches accepted");
        first["count"]=raw(std::vector<int32_t> {
            0
        });
        swapped["count"]=first["count"];
        test(compareDetections(first,swapped,.99)["pass"].as<bool>(),"Zero-box comparison");
        auto artifact=dir/"payload.bin";
        writeBytes(artifact, {
            1,2,3
        });
        YAML::Node manifest;
        manifest["complete"]=true;
        YAML::Node entry;
        entry["path"]="payload.bin";
        entry["bytes"]=3;
        entry["fnv1a64"]=hashFile(artifact);
        manifest["files"].push_back(entry);
        writeYaml(dir/"manifest.yaml",manifest);
        inspectPackage(dir);
        writeBytes(artifact, {
            1,2,4
        });
        bool checksumRejected=false;
        try {
            inspectPackage(dir);
        }
        catch(...) {
            checksumRejected=true;
        }
        test(checksumRejected,"Corrupt package accepted");
        bad=YAML::Clone(config);
        bad["graph"]["nodes"][0]["op"]="Unknown";
        invalid(bad);
        bad=YAML::Clone(config);
        bad["graph"]["outputs"][0]["transfer"]["d2g"]="early";
        invalid(bad);
        std::cout<<"Schema/DAG/partition/JSON/tensor host regressions passed\n";
        fs::remove_all(dir);
        return 0;
    }
    catch(const std::exception&e) {
        std::cerr<<e.what()<<'\n';
        fs::remove_all(dir);
        return 1;
    }
}
