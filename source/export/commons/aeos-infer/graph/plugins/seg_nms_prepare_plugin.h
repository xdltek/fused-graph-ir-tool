#pragma once
#include <Infer.h>
#include <string>

class SegNMSPreparePlugin final : public infer1::IPluginV2, public infer1::IPluginV2IODomain {
public:
    explicit SegNMSPreparePlugin(int anchors=8400,int classes=80,int masks=32,float threshold=.25f)
        :anchors_(anchors),classes_(classes),masks_(masks),threshold_(threshold){}
    const char* getPluginType() const override { return "SegNMSPreparePlugin"; }
    const char* getPluginVersion() const override { return "2"; }
    int getNbOutputs() const override { return 2; }
    infer1::Dims getOutputDimensions(int index,const infer1::Dims* inputs,int count) override;
    bool supportsFormat(infer1::DataType type,infer1::PluginFormat format) const override;
    void configureWithFormat(const infer1::Dims* input,int nbInput,const infer1::Dims* output,int nbOutput,
                             infer1::DataType type,infer1::PluginFormat format,int maxBatch) override;
    int initialize() override { return configured_?0:1; }
    void terminate() override {}
    size_t getWorkspaceSize(int) const override { return 0; }
    int enqueue(int batch,const void* const* input,void* const* output,void*,rtStream_t stream) override;
    size_t getSerializationSize() const override { return sizeof(int)*3+sizeof(float); }
    void serialize(void* data) const override;
    void destroy() override { delete this; }
    infer1::IPluginV2* clone() const override;
    void setPluginNamespace(const char* value) override { namespace_=value?value:""; }
    const char* getPluginNamespace() const override { return namespace_.c_str(); }
    infer1::PluginIODomain getPluginIODomain() const override { return infer1::PluginIODomain::kSRAM; }
private:
    int anchors_,classes_,masks_;
    float threshold_;
    bool configured_=true;
    std::string namespace_;
};
void launch_seg_nms_prepare(rtStream_t stream,const void* prediction,void* boxes,void* scores,int anchors,int classes,float threshold);
