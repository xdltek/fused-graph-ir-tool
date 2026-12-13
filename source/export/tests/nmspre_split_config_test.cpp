#include "nmspre_plugin.h"
#include <cstdio>
#include <stdexcept>
static void check(bool value) { if (!value) throw std::runtime_error("PreNMS split contract check failed"); }
int main() {
    using namespace infer1;
    NMSPREPlugin p; p.setParams(.25f,.45f,200,true); p.setInputType(DataType::kBF);
    Dims in{}; in.nbDims=2; in.d[0]=84; in.d[1]=26880;
    Dims out[2]={p.getOutputDimensions(0,&in,1),p.getOutputDimensions(1,&in,1)};
    check(p.supportsSplitAxis(PluginSplitAxis::kHEIGHT));
    check(!p.supportsSplitAxis(PluginSplitAxis::kWIDTH));
    check(p.getInputSplitAxis(0,PluginSplitAxis::kHEIGHT)==PluginSplitAxis::kWIDTH);
    check(p.validateSplitFactor(PluginSplitAxis::kHEIGHT,4,&in,1,out,2));
    check(!p.validateSplitFactor(PluginSplitAxis::kWIDTH,4,&in,1,out,2));
    check(!p.validateSplitFactor(PluginSplitAxis::kHEIGHT,0,&in,1,out,2));
    out[1].d[1]=17;
    check(!p.validateSplitFactor(PluginSplitAxis::kHEIGHT,4,&in,1,out,2));
    in.d[1]=8400; out[0].d[0]=out[1].d[0]=8400; out[1].d[1]=80;
    check(!p.validateSplitFactor(PluginSplitAxis::kHEIGHT,4,&in,1,out,2)); // 2100 is not divisible by 24.
    check(p.validateSplitFactor(PluginSplitAxis::kHEIGHT,2,&in,1,out,2));
    auto* copy=p.clone();
    auto* axis=dynamic_cast<IPluginV2SplitInputAxisExt*>(copy);
    check(axis && axis->getInputSplitAxis(0,PluginSplitAxis::kHEIGHT)==PluginSplitAxis::kWIDTH);
    delete static_cast<NMSPREPlugin*>(copy);
    p.setParams(.25f,.45f,200,false); in.d[0]=26880; in.d[1]=84;
    out[0].d[0]=out[1].d[0]=26880;
    check(p.getInputSplitAxis(0,PluginSplitAxis::kHEIGHT)==PluginSplitAxis::kHEIGHT);
    check(p.validateSplitFactor(PluginSplitAxis::kHEIGHT,4,&in,1,out,2));
    std::puts("PASS: PreNMS axis mapping, both outputs, clone and split alignment");
}
