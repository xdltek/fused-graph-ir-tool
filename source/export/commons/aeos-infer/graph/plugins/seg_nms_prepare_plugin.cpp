#include "seg_nms_prepare_plugin.h"
#include <cstring>
infer1::Dims SegNMSPreparePlugin::getOutputDimensions(int index,const infer1::Dims* in,int count) {
    infer1::Dims out{};
    if(count!=1 || index<0 || index>1)return out;
    int offset=in[0].nbDims==3&&in[0].d[0]==1?1:0;
    if(in[0].nbDims-offset!=2 || in[0].d[offset]!=4+classes_+masks_ || in[0].d[offset+1]!=anchors_)return out;
    out.nbDims=2;out.d[0]=anchors_;out.d[1]=index==0?4:classes_;return out;
}
bool SegNMSPreparePlugin::supportsFormat(infer1::DataType t,infer1::PluginFormat f) const {
    return t==infer1::DataType::kFLOAT && f==infer1::PluginFormat::kLINEAR;
}
void SegNMSPreparePlugin::configureWithFormat(const infer1::Dims* input,int nbInput,const infer1::Dims*,int nbOutput,
                                             infer1::DataType type,infer1::PluginFormat format,int maxBatch) {
    configured_=nbInput==1&&nbOutput==2&&maxBatch==1&&
                supportsFormat(type,format);
    if(configured_)configured_=getOutputDimensions(0,input,nbInput).nbDims==2;
}
int SegNMSPreparePlugin::enqueue(int batch,const void* const* input,void* const* output,void*,rtStream_t stream) {
    if(batch!=1||!configured_||anchors_<=0||classes_<=0||masks_<=0)return 1;
    launch_seg_nms_prepare(stream,input[0],output[0],output[1],anchors_,classes_,threshold_);return 0;
}
void SegNMSPreparePlugin::serialize(void* data) const { auto* p=static_cast<unsigned char*>(data);
    for(int v:{anchors_,classes_,masks_}) {std::memcpy(p,&v,sizeof(v));p+=sizeof(v);}
    std::memcpy(p,&threshold_,sizeof(threshold_)); }
infer1::IPluginV2* SegNMSPreparePlugin::clone() const {
    auto* result=new SegNMSPreparePlugin(anchors_,classes_,masks_,threshold_);result->configured_=configured_;result->namespace_=namespace_;return result;
}
