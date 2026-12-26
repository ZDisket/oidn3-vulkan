// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common/common.h"

OIDN_NAMESPACE_BEGIN

  // SPIR-V module of a kernel
  struct VulkanShader
  {
    const char* name;
    const uint32_t* code;
    size_t codeByteSize;
  };

  // Variant for cooperative matrices of MxK pixels x input channels and KxN input x output channels
  struct VulkanCoopMatShader
  {
    int M, K, N;
    int tileH;
    const VulkanShader* shader;
  };

  // Variant which accesses the elements of the matrices directly (see coopmat_direct.glsl), of 16x32 and 32x16
  struct VulkanCoopMatDirectShader
  {
    int tileH;
    int parts; // of a block of 32 output channels, computed by different subgroups
    const VulkanShader* shader;
  };

  // Kernels compiled from shaders/ by compile_shaders.py. The ones accessing images have a variant for
  // textures.
  namespace vkshaders
  {
    extern const VulkanShader autoexposureBins, autoexposureBinsTexture;
    extern const VulkanShader autoexposureReduce;
    extern const VulkanShader convBlock, convBlockDot;
    extern const VulkanCoopMatShader convBlockCoopMat[]; // from the tallest to the lowest tile per matrix size
    extern const int numConvBlockCoopMat;
    extern const VulkanCoopMatDirectShader convBlockCoopMatDirect[]; // in the order of preference
    extern const int numConvBlockCoopMatDirect;
    extern const VulkanShader convBlockCoopMatDirectH10P2Short;
    extern const VulkanShader convBlockCoopMatDirectH4P2Compact, convBlockCoopMatDirectH4P2CompactStagger;
    extern const VulkanShader convBlockCoopMatDirectH4P2Pyr, convBlockCoopMatDirectH4P2PyrTexture;
    extern const VulkanShader convBlockCoopMatDirectH6P2Pyr, convBlockCoopMatDirectH6P2PyrTexture;
    extern const VulkanShader coopmatProbe, coopmatProbeFloat16;
    extern const VulkanShader disocclusion, disocclusionTexture;
    extern const VulkanShader imageCopy;
    extern const VulkanShader inputEmbed, inputEmbedTexture;
    extern const VulkanShader inputEmbedFloat16, inputEmbedFloat16Texture;
    extern const VulkanShader inputPyramid, inputPyramidTexture, inputPyramidCoarse;
    extern const VulkanShader outputFilter, outputFilterTexture;
  }

OIDN_NAMESPACE_END
