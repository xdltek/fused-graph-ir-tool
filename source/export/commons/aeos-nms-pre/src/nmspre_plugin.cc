#include "nmspre_plugin.h"
//#include "core/util/logger.hpp"
#include "nmspre_kernel.cuh"
#ifdef AEOS_GRAPH_STANDALONE
#define AEOS_LOG_DEBUG(...) ((void)0)
#else
#include "aeos_spdlog_interface.h"
#endif
#include <cassert>

const char *NMSPREPlugin::getPluginType() const {
    return "NMSPREPlugin";
}

const char *NMSPREPlugin::getPluginVersion() const {
    return "1";
}

int NMSPREPlugin::getNbOutputs() const {
    return 2;
}

infer1::Dims NMSPREPlugin::getOutputDimensions(int index, const infer1::Dims *inputs, int nbInputDims) {
    infer1::Dims dims{};
    AEOS_LOG_DEBUG("NMSPREPlugin::getOutputDimensions start");
    if (nbInputDims != 1 || index < 0)
    {
        dims.nbDims = 0;
        dims.d[0] = 0;
        AEOS_LOG_DEBUG("NMSPREPlugin::getOutputDimensions start Invalid params nbInputDims: {}, index: {}, nbInputDims: {}, inputs[index].nbDims: {}", nbInputDims, index, nbInputDims, inputs[index].nbDims);
        //infer1::log_error("Invalid params for %s.", "getOutputDimensions()");
    }
    else
    {
        const int dim_offset = inputs[0].nbDims == 3 && inputs[0].d[0] == 1 ? 1 : 0;
        int box_num = inputs[0].d[dim_offset];
        int class_num = inputs[0].d[dim_offset + 1] - 4;
        if(is_tanspose_)
        {
            box_num = inputs[0].d[dim_offset + 1];
            class_num = inputs[0].d[dim_offset] - 4;
        }
        switch (index)
        {
        case 0:
            AEOS_LOG_DEBUG("NMSPREPlugin::getOutputDimensions0, out[0].d[0]: {}", box_num);
            dims.nbDims = 2;
            dims.d[0] = box_num;
            dims.d[1] = 4;
            break;
        case 1:
            AEOS_LOG_DEBUG("NMSPREPlugin::getOutputDimensions1, outputs[1].d[0]: {}, outputs[1]..d[1]: {}", box_num, class_num);
            dims.nbDims = 2;
            dims.d[0] = box_num;
            dims.d[1] = class_num;
            break;
        // case 2:
        //     AEOS_LOG_ERROR("NMSPREPlugin::getOutputDimensions2, outputs[2].d[0]: {}, outputs[2].d[1]: {}", 1, 1);
        //     dims.nbDims = 1;
        //     dims.d[0] = 1;
        //     break;
        // case 4:
        //     dims.nbDims = 1;
        //     dims.d[0] = 1;
        //     break;
        // case 5:
        //     dims.nbDims = 1;
        //     dims.d[0] = 1;
        //     break;

        default:
            break;
        }
    }

    return dims;
}

bool NMSPREPlugin::supportsFormat(infer1::DataType type, infer1::PluginFormat format) const {
    AEOS_LOG_DEBUG("NMSPREPlugin::supportsFormat start");
    return type == input_type_ && format == infer1::PluginFormat::kLINEAR;
}

void NMSPREPlugin::configureWithFormat(const infer1::Dims *inputDims, int nbInputs, const infer1::Dims *outputDims,
                                        int nbOutputs, infer1::DataType type, infer1::PluginFormat format, int maxBatchSize) {
    //assert(nbInputs == 1 && inputDims[0].nbDims == 3);
    const infer1::Dims& input_dims = inputDims[0];
    const int dim_offset = input_dims.nbDims == 3 && input_dims.d[0] == 1 ? 1 : 0;
    height_ = input_dims.d[dim_offset];
    width_ = input_dims.d[dim_offset + 1];
    AEOS_LOG_DEBUG("NMSPREPlugin::configureWithFormat h: {}, w: {}", height_, width_);
    if (input_dims.d[0]*input_dims.d[1] > SRAM_SIZE)
    {
        //infer1::log_error("%s: You must do input split first.", "configureWithFormat()");
        assert(false);
    }
    // if (width_ % 64 != 0)
    // {
    //     //infer1::log_warning("%s: You may suffer data overlap caused by STORECONT.", "configureWithFormat()");
    // }
    // if ((width_*2) % 4 != 0)
    // {
    //     //infer1::log_error("%s: Invalid width.", "configureWithFormat()");
    //     assert(false);
    // }
}

int NMSPREPlugin::initialize() {
    return 0;
}

void NMSPREPlugin::terminate() {

}

size_t NMSPREPlugin::getWorkspaceSize(int maxBatchSize) const {
    return 0;
}

int NMSPREPlugin::enqueue(int32_t batchSize, const void *const *inputs, void *const *outputs, void *workspace,
                           rtStream_t stream) {
    AEOS_LOG_DEBUG("NMSPREPlugin::enqueue obj_threshold: {}, nms_threshold: {}, max_class: {}, tanspose: {}", obj_threshold_, nms_threshold_, max_class_, is_tanspose_);
    if (input_type_ == infer1::DataType::kBF)
    {
        RearrangeMatrixBF16(stream, inputs[0], width_, height_, is_tanspose_, outputs[0], outputs[1]);
    }
    else
    {
        RearrangeMatrix(stream, inputs[0], width_, height_, is_tanspose_, type_size_,
                        obj_threshold_, nms_threshold_, max_class_ = 200, outputs[0], outputs[1]);
    }
    return 0;
}

void NMSPREPlugin::setParams(float obj_threshold, float nms_threshold, int max_class, bool transpose, int type_size) {
    AEOS_LOG_DEBUG("NMSPREPlugin::setParams obj_threshold: {}, nms_threshold: {}, max_class: {}, tanspose: {}", obj_threshold, nms_threshold, max_class, transpose);
    obj_threshold_ = obj_threshold;
    nms_threshold_ = nms_threshold;
    max_class_ = max_class;
    is_tanspose_ = transpose;
    type_size_ = type_size;
    AEOS_LOG_DEBUG("NMSPREPlugin::setParams obj_threshold: {}, nms_threshold: {}, max_class: {}, tanspose: {} type_size_: {}", obj_threshold_, nms_threshold_, max_class_, is_tanspose_, type_size_);
}

size_t NMSPREPlugin::getSerializationSize() const {
    return 0;
}

void NMSPREPlugin::serialize(void *buffer) const {

}

void NMSPREPlugin::destroy() {
}

infer1::IPluginV2 *NMSPREPlugin::clone() const {
    auto* plugin = new NMSPREPlugin();
    plugin->setHeight(height_);
    plugin->setWidth(width_);
    plugin->setParams(obj_threshold_, nms_threshold_, max_class_, is_tanspose_, type_size_);
    plugin->setInputType(input_type_);
    plugin->setPluginNamespace(namespace_.c_str());
    return plugin;
}

void NMSPREPlugin::setPluginNamespace(const char *pluginNamespace) {
    namespace_ = pluginNamespace;
}

const char *NMSPREPlugin::getPluginNamespace() const {
    return namespace_.c_str();
}

const char *NMSPREPluginCreator::getPluginName() const {
    return plugin_name_.c_str();
}

const char *NMSPREPluginCreator::getPluginVersion() const {
    return "1";
}

const infer1::PluginFieldCollection *NMSPREPluginCreator::getFieldNames() {
    return &field_collection_;
}

infer1::IPluginV2 *NMSPREPluginCreator::createPlugin(const char *name, const infer1::PluginFieldCollection *fc) {
    auto* plugin = new NMSPREPlugin();
    field_collection_ = *fc;
    plugin_name_ = name;
    return plugin;
}

infer1::IPluginV2 *
NMSPREPluginCreator::deserializePlugin(const char *name, const void *serialData, size_t serialLength) {
    auto plugin = new NMSPREPlugin();
    plugin_name_ = name;
    return plugin;
}

void NMSPREPluginCreator::setPluginNamespace(const char *pluginNamespace) {
    namespace_ = pluginNamespace;
}

const char *NMSPREPluginCreator::getPluginNamespace() const {
    return namespace_.c_str();
}

// Output rows are candidate boxes, even when the input is [4+classes, N].
bool NMSPREPlugin::supportsSplitAxis(infer1::PluginSplitAxis axis) const ORTNOEXCEPT {
    return axis == infer1::PluginSplitAxis::kHEIGHT;
}
infer1::PluginInputSplitRule NMSPREPlugin::getInputSplitRule(int) const ORTNOEXCEPT {
    return {};
}
infer1::PluginSplitAxis NMSPREPlugin::getInputSplitAxis(int, infer1::PluginSplitAxis outputAxis) const ORTNOEXCEPT {
    return is_tanspose_ && outputAxis == infer1::PluginSplitAxis::kHEIGHT
        ? infer1::PluginSplitAxis::kWIDTH : outputAxis;
}
int NMSPREPlugin::getSplitAlignment(infer1::PluginSplitAxis axis) const ORTNOEXCEPT {
    return supportsSplitAxis(axis) ? (is_tanspose_ ? 24 : 4) : 0;
}
bool NMSPREPlugin::validateSplitFactor(infer1::PluginSplitAxis axis, int factor,
    const infer1::Dims* inputs, int nbInputs, const infer1::Dims* outputs, int nbOutputs) const ORTNOEXCEPT {
    if (!supportsSplitAxis(axis) || factor < 1 || nbInputs != 1 || nbOutputs != 2 || !inputs || !outputs)
        return false;
    const auto& input = inputs[0];
    const int offset = input.nbDims == 3 && input.d[0] == 1 ? 1 : 0;
    if (input.nbDims - offset != 2) return false;
    const int n = input.d[offset + (is_tanspose_ ? 1 : 0)];
    const int columns = input.d[offset + (is_tanspose_ ? 0 : 1)];
    if (n <= 0 || columns <= 4 || outputs[0].nbDims != 2 || outputs[1].nbDims != 2 ||
        outputs[0].d[0] != n || outputs[1].d[0] != n || outputs[0].d[1] != 4 || outputs[1].d[1] != columns - 4)
        return false;
    const int alignment = getSplitAlignment(axis);
    for (int i = 0; i < factor; ++i) {
        const int start = static_cast<int>(static_cast<int64_t>(n) * i / factor);
        const int end = static_cast<int>(static_cast<int64_t>(n) * (i + 1) / factor);
        if (start % alignment != 0 || (end - start) % alignment != 0 ||
            end <= start || (end - start) / alignment > 8191) return false;
    }
    return true;
}
