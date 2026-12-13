#include "yuv2rgb_plugin.h"
//#include "core/util/logger.hpp"
#include "yuv2rgb_kernel.cuh"
#include <cassert>

const char *YUV2RGBPlugin::getPluginType() const {
    return "YUV2RGBPlugin";
}

const char *YUV2RGBPlugin::getPluginVersion() const {
    return "1";
}

int YUV2RGBPlugin::getNbOutputs() const {
    return 1;
}

infer1::Dims YUV2RGBPlugin::getOutputDimensions(int index, const infer1::Dims *inputs, int nbInputDims) {
    infer1::Dims dims{};

    if (nbInputDims != 1 || index < 0 || index >= nbInputDims || inputs[index].nbDims < 3 || inputs[index].d[2] != 3)
    {
        dims.nbDims = 0;
        dims.d[0] = 0;
        //infer1::log_error("Invalid params for %s.", "getOutputDimensions()");
    }
    else
    {
        dims.nbDims = 3;
        dims.d[0] = 3;
        dims.d[1] = inputs[0].d[0];  //height

        if(inputs[0].d[0] == 1088)  //1080
        {
            dims.d[1] = 1080;
            rgb_height_ = 1080;
        }

        dims.d[2] = inputs[0].d[1]*2;
        rgb_width_ = dims.d[2];
    }

    return dims;
}

bool YUV2RGBPlugin::supportsFormat(infer1::DataType type, infer1::PluginFormat format) const {
    return (type == infer1::DataType::kUINT8 && format == infer1::PluginFormat::kLINEAR);
}

void YUV2RGBPlugin::configureWithFormat(const infer1::Dims *inputDims, int nbInputs, const infer1::Dims *outputDims,
                                        int nbOutputs, infer1::DataType type, infer1::PluginFormat format, int maxBatchSize) {
    assert(nbInputs == 1 && inputDims[0].nbDims == 3);
    const infer1::Dims& input_dims = inputDims[0];
    height_ = input_dims.d[0];
    width_ = input_dims.d[1]*2;

    //rgb info
    rgb_width_ = width_;
    rgb_height_  = height_;
    if(height_ == 1088)
        rgb_height_ = 1080;

    if (height_*width_*3 + input_dims.d[0]*input_dims.d[1]*input_dims.d[2] > SRAM_SIZE)
    {
        //infer1::log_error("%s: You must do input split first.", "configureWithFormat()");
        assert(false);
    }
    if (width_ % 64 != 0)
    {
        //infer1::log_warning("%s: You may suffer data overlap caused by STORECONT.", "configureWithFormat()");
    }
    if ((width_*2) % 4 != 0)
    {
        //infer1::log_error("%s: Invalid width.", "configureWithFormat()");
        assert(false);
    }
}

int YUV2RGBPlugin::initialize() {
    return 0;
}

void YUV2RGBPlugin::terminate() {

}

size_t YUV2RGBPlugin::getWorkspaceSize(int maxBatchSize) const {
    return 0;
}

int YUV2RGBPlugin::enqueue(int32_t batchSize, const void *const *inputs, void *const *outputs, void *workspace,
                           rtStream_t stream) {
    //RPPYUVI420ToRGB(stream, inputs[0], width_, height_, outputs[0]);

    RPPYUVI420ToRGB(stream, inputs[0], width_, height_, outputs[0], rgb_width_, rgb_height_);

    return 0;
}

size_t YUV2RGBPlugin::getSerializationSize() const {
    return 0;
}

void YUV2RGBPlugin::serialize(void *buffer) const {

}

void YUV2RGBPlugin::destroy() {

}

infer1::IPluginV2 *YUV2RGBPlugin::clone() const {
    auto* plugin = new YUV2RGBPlugin();
    plugin->setHeight(height_);
    plugin->setWidth(width_);
    plugin->setPluginNamespace(namespace_.c_str());
    return plugin;
}

void YUV2RGBPlugin::setPluginNamespace(const char *pluginNamespace) {
    namespace_ = pluginNamespace;
}

const char *YUV2RGBPlugin::getPluginNamespace() const {
    return namespace_.c_str();
}


void YUV2RGBPlugin::setHeight(int height)
{
    height_ = height;
    rgb_height_ = height;
    if(height == 1088)
        rgb_height_ = 1080;
}

void YUV2RGBPlugin::setWidth(int width)
{
    width_ = width;
    rgb_width_ = width;
}

int YUV2RGBPlugin::getHeight()
{
   return height_;
}

int YUV2RGBPlugin::getWidth()
{
    return width_;
}




const char *YUV2RGBPluginCreator::getPluginName() const {
    return plugin_name_.c_str();
}

const char *YUV2RGBPluginCreator::getPluginVersion() const {
    return "1";
}

const infer1::PluginFieldCollection *YUV2RGBPluginCreator::getFieldNames() {
    return &field_collection_;
}

infer1::IPluginV2 *YUV2RGBPluginCreator::createPlugin(const char *name, const infer1::PluginFieldCollection *fc) {
    auto* plugin = new YUV2RGBPlugin();
    field_collection_ = *fc;
    plugin_name_ = name;
    return plugin;
}

infer1::IPluginV2 *
YUV2RGBPluginCreator::deserializePlugin(const char *name, const void *serialData, size_t serialLength) {
    auto plugin = new YUV2RGBPlugin();
    plugin_name_ = name;
    return plugin;
}

void YUV2RGBPluginCreator::setPluginNamespace(const char *pluginNamespace) {
    namespace_ = pluginNamespace;
}

const char *YUV2RGBPluginCreator::getPluginNamespace() const {
    return namespace_.c_str();
}
