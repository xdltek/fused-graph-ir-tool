#include "seg_nms_prepare_plugin.h"
#include <stdexcept>
static void check(bool ok) { if (!ok) throw std::runtime_error("SegNMSPrepare format check failed"); }
int main() {
    using namespace infer1;
    SegNMSPreparePlugin p;
    Dims in{2,{116,8400}};
    Dims out[2]={{2,{8400,4}},{2,{8400,80}}};
    p.configureWithFormat(&in,1,out,2,DataType::kBF,PluginFormat::kLINEAR,1);
    check(p.initialize()!=0);
    p.configureWithFormat(&in,1,out,2,DataType::kFLOAT,PluginFormat::kNHWC32,1);
    check(p.initialize()!=0);
    p.configureWithFormat(&in,1,out,2,DataType::kFLOAT,PluginFormat::kLINEAR,1);
    check(p.initialize()==0);
}
