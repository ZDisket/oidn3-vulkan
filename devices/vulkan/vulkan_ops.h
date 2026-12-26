// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "vulkan_engine.h"
#include "core/conv_block.h"
#include "core/input_embed.h"
#include "core/input_pyramid.h"
#include "core/output_filter.h"
#include "core/disocclusion.h"
#include "core/autoexposure.h"
#include "core/image_copy.h"

OIDN_NAMESPACE_BEGIN

  class VulkanConvBlock final : public ConvBlock
  {
  public:
    VulkanConvBlock(VulkanEngine* engine, const ConvBlockDesc& desc);

    Engine* getEngine() const override { return engine; }
    void finalize() override;
    void submitKernels(const Ref<CancellationToken>& ct) override;

  private:
    friend class VulkanInputPyramid;
    void submitBlock(const VulkanPipeline* pipeline, VulkanPtr pyramidParams, const Image* color);

    // Appends the constants of a convolution, and the rearranged weights
    void appendConv(std::vector<uint32_t>& consts, std::vector<int8_t>& weights, const ConvParams& conv,
                    const ConvDesc& desc, float maxOutput, float maxResidual = 0.f);

    VulkanEngine* engine;
    const VulkanPipeline* pipeline = nullptr;
    int tileH = 0, tileW = 0;
    bool isCoopMat = false;
    bool isDirect = false; // whether the kernel accesses the elements of the matrices (see coopmat_direct.glsl)
    bool fastMode = false;
    bool hasFloatSums = false; // whether the weights allow the faster conversion of the sums (see appendConv())
    bool fusedWithPyramid = false;
    bool fitsPyramid = false;
    bool isCompact = false; // see VulkanDevice::hasCompactTiles()
    VulkanPipelineDesc pipelineDesc;
    Ref<Buffer> constsBuffer;  // scales, biases and corrections of the convolutions
    Ref<Buffer> weightsBuffer; // rearranged weights of the convolutions
  };

  class VulkanInputEmbed final : public InputEmbed
  {
  public:
    VulkanInputEmbed(VulkanEngine* engine, const InputEmbedDesc& desc);

    Engine* getEngine() const override { return engine; }
    void finalize() override;
    void submitKernels(const Ref<CancellationToken>& ct) override;

  private:
    VulkanPipelineDesc getPipelineDesc() const;

    VulkanEngine* engine;
    bool fastMode;
    bool isFloat16;            // whether the convolutions use FP16 cooperative matrices
    int tileH, tileW;          // pixels which a workgroup computes
    Ref<Buffer> uniformBuffer; // the parameters, followed by the weights and biases in FP32
    Ref<Buffer> matrixBuffer;  // the weights for the cooperative matrices
  };

  class VulkanInputPyramid final : public InputPyramid
  {
  public:
    VulkanInputPyramid(VulkanEngine* engine, const InputPyramidDesc& desc);

    Engine* getEngine() const override { return engine; }
    bool tryFuse(const Ref<Op>& producer) override;
    void finalize() override;
    void submitKernels(const Ref<CancellationToken>& ct) override;

  private:
    VulkanPipelineDesc getPipelineDesc() const;

    VulkanPipelineDesc getCoarsePipelineDesc() const;

    VulkanEngine* engine;
    Ref<VulkanConvBlock> decoder;
    Ref<Buffer> paramsBuffer;
    const VulkanPipeline* coarsePipeline = nullptr;
  };

  class VulkanOutputFilter final : public OutputFilter
  {
  public:
    VulkanOutputFilter(VulkanEngine* engine, const OutputFilterDesc& desc);

    Engine* getEngine() const override { return engine; }
    void finalize() override;
    void submitKernels(const Ref<CancellationToken>& ct) override;

  private:
    VulkanPipelineDesc getPipelineDesc(bool historyOnly = false) const;

    const VulkanPipeline* historyPipeline = nullptr;

    VulkanEngine* engine;
  };

  class VulkanDisocclusion final : public Disocclusion
  {
  public:
    VulkanDisocclusion(VulkanEngine* engine, const DisocclusionDesc& desc);

    Engine* getEngine() const override { return engine; }
    void finalize() override;
    void submitKernels(const Ref<CancellationToken>& ct) override;

  private:
    VulkanPipelineDesc getPipelineDesc() const;

    VulkanEngine* engine;
  };

  class VulkanAutoexposure final : public Autoexposure
  {
  public:
    VulkanAutoexposure(VulkanEngine* engine, const ImageDesc& srcDesc);

    Engine* getEngine() const override { return engine; }
    size_t getScratchByteSize() override;
    void setScratch(const Ref<Buffer>& scratch) override;
    void submitKernels(const Ref<CancellationToken>& ct) override;

  private:
    VulkanPipelineDesc getBinsPipelineDesc() const;
    VulkanPipelineDesc getReducePipelineDesc(bool isFinal) const;

    static constexpr int groupSize = 128; // of the reductions

    VulkanEngine* engine;
    int groupCount; // of the first reduction
    Ref<Buffer> scratch;
  };

  class VulkanImageCopy final : public ImageCopy
  {
  public:
    explicit VulkanImageCopy(VulkanEngine* engine) : engine(engine) {}

    Engine* getEngine() const override { return engine; }
    void finalize() override;
    void submitKernels(const Ref<CancellationToken>& ct) override;

  private:
    VulkanPipelineDesc getPipelineDesc() const;

    VulkanEngine* engine;
  };

OIDN_NAMESPACE_END
