/*
 * This file is part of the Azurengine OpenStream software.
 *
 * Copyright (c) 2024-present,  Azurengine, Inc.
 * All rights reserved.
 *
 * This source code is licensed under both the BSD-style license (found in the
 * LICENSE file in the root directory of this source tree) and the GPLv2 (found
 * in the COPYING file in the root directory of this source tree).
 * You may select, at your option, one of the above-listed licenses.
 */

#pragma once
#include <string>
#include "InferRuntimeCommon.h"


class NMSPREPlugin : public infer1::IPluginV2, public infer1::IPluginV2IODomain, public infer1::IPluginV2SplitExt, public infer1::IPluginV2SplitInputAxisExt
{
public:
    //~NMSPREPlugin();
    const char *getPluginType() const ORTNOEXCEPT override;

    const char *getPluginVersion() const ORTNOEXCEPT override;

    int getNbOutputs() const ORTNOEXCEPT override;

    infer1::Dims getOutputDimensions(int index, const infer1::Dims *inputs, int nbInputDims) ORTNOEXCEPT override;

    bool supportsFormat(infer1::DataType type, infer1::PluginFormat format) const ORTNOEXCEPT override;

    void configureWithFormat(const infer1::Dims *inputDims, int nbInputs, const infer1::Dims *outputDims, int nbOutputs,
                             infer1::DataType type, infer1::PluginFormat format, int maxBatchSize) ORTNOEXCEPT override;

    int initialize() ORTNOEXCEPT override;

    void terminate() ORTNOEXCEPT override;

    size_t getWorkspaceSize(int maxBatchSize) const ORTNOEXCEPT override;

    int enqueue(int32_t batchSize, const void *const *inputs, void *const *outputs, void *workspace,
                rtStream_t stream) ORTNOEXCEPT override;

    size_t getSerializationSize() const ORTNOEXCEPT override;

    void serialize(void *buffer) const ORTNOEXCEPT override;

    void destroy() ORTNOEXCEPT override;

    IPluginV2 *clone() const ORTNOEXCEPT override;

    void setPluginNamespace(const char *pluginNamespace) ORTNOEXCEPT override;

    const char *getPluginNamespace() const ORTNOEXCEPT override;
    infer1::PluginIODomain getPluginIODomain() const ORTNOEXCEPT override
    {
        return infer1::PluginIODomain::kSRAM;
    }
public:
    void setHeight(int height) { height_ = height; }
    void setWidth(int width) { width_ = width; }
    int getHeight() const { return height_; }
    int getWidth() const { return width_; }
    void setParams(float obj_threshold, float nms_threshold, int max_class, bool transpose, int type_size = 4);
    bool supportsSplitAxis(infer1::PluginSplitAxis axis) const ORTNOEXCEPT override;
    infer1::PluginInputSplitRule getInputSplitRule(int inputIndex) const ORTNOEXCEPT override;
    infer1::PluginSplitAxis getInputSplitAxis(int inputIndex, infer1::PluginSplitAxis outputAxis) const ORTNOEXCEPT override;
    int getSplitAlignment(infer1::PluginSplitAxis axis) const ORTNOEXCEPT override;
    bool validateSplitFactor(infer1::PluginSplitAxis axis, int splitFactor,
        const infer1::Dims* inputDims, int nbInputs, const infer1::Dims* outputDims, int nbOutputs) const ORTNOEXCEPT override;
    void setInputType(infer1::DataType type) { input_type_ = type; }

private:
    const int SRAM_SIZE = 24 * 1024 *1024;
    int height_ = 0;
    int width_ = 0;
    std::string namespace_;
    float obj_threshold_ = 0.25;
    float nms_threshold_ = 0.45;
    int max_class_ = 200;
    bool is_tanspose_ = false;
    int type_size_ = 4;
    infer1::DataType input_type_ = infer1::DataType::kFLOAT;
};

class NMSPREPluginCreator : public infer1::IPluginCreator
{
public:
    const char *getPluginName() const ORTNOEXCEPT override;

    const char *getPluginVersion() const ORTNOEXCEPT override;

    const infer1::PluginFieldCollection *getFieldNames() ORTNOEXCEPT override;

    infer1::IPluginV2 *createPlugin(const char *name, const infer1::PluginFieldCollection *fc) ORTNOEXCEPT override;

    infer1::IPluginV2 *deserializePlugin(const char *name, const void *serialData, size_t serialLength) ORTNOEXCEPT override;

    void setPluginNamespace(const char *pluginNamespace) ORTNOEXCEPT override;

    const char *getPluginNamespace() const ORTNOEXCEPT override;

private:
    std::string namespace_;
    std::string plugin_name_ = "NMSPREPlugin";
    infer1::PluginFieldCollection field_collection_{ 0, nullptr };
};
