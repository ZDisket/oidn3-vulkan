// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0

#include "vulkan_ops.h"
#include "vulkan_buffer.h"
#include "vulkan_texture.h"
#include "vulkan_coopmat.h"
#include "core/kpunet_model.h"
#include <algorithm>
#include <cstring>

OIDN_NAMESPACE_BEGIN

  // The parameter structures must match those of the kernels in shaders/

  namespace
  {
    template<typename T>
    VulkanPtr toVulkanPtr(const Ref<T>& memory)
    {
      return memory ? reinterpret_cast<uintptr_t>(memory->getPtr()) : 0;
    }

    uint32_t packSize(int H, int W)
    {
      return uint32_t(W) | (uint32_t(H) << 16);
    }
  }

  // -----------------------------------------------------------------------------------------------
  // VulkanConvBlock
  // -----------------------------------------------------------------------------------------------

  namespace
  {
    struct ConvBlockParams
    {
      VulkanPtr src;
      VulkanPtr upSrc;
      VulkanPtr dst;
      VulkanPtr featA, featB;
      VulkanPtr spatWeight, expdWeight, projWeight, featWeight;
      VulkanPtr consts;
      int32_t H, W;
      float resScale;
    };

    // The kernel stores whole words
    TensorDesc padFeatDesc(const TensorDesc& desc)
    {
      const TensorDims paddedDims{round_up(desc.getC(), 16), desc.getH(), desc.getW()};
      return TensorDesc(desc.dims, paddedDims, desc.layout, desc.dataType);
    }
  }

  VulkanConvBlock::VulkanConvBlock(VulkanEngine* engine, const ConvBlockDesc& desc)
    : ConvBlock(desc),
      engine(engine)
  {
    const TensorLayout weightLayout = engine->getDevice()->getTensorTraits(DataType::Int8).weightLayout;

    if (spatConvDesc.srcDesc.layout != TensorLayout::Chw32c || spatConvDesc.srcDesc.dataType != DataType::UInt8)
      throw std::invalid_argument("unsupported convolution block source layout/data type");
    if (spatConvDesc.weightDesc.getH() != 3 || spatConvDesc.weightDesc.getW() != 3)
      throw std::invalid_argument("unsupported spat_conv kernel size");
    for (const ConvDesc* conv : {&spatConvDesc, &expdConvDesc, &projConvDesc, &feConvDesc})
    {
      if (!*conv)
        continue;
      if (conv->weightDesc.layout != weightLayout || conv->weightDesc.dataType != DataType::Int8)
        throw std::invalid_argument("unsupported convolution block weight layout/data type");
      if (conv->scaleDesc.layout != TensorLayout::x || conv->scaleDesc.dataType != DataType::Float32 ||
          conv->biasDesc.layout  != TensorLayout::x || conv->biasDesc.dataType  != DataType::Float32)
        throw std::invalid_argument("unsupported convolution block scale/bias layout/data type");
    }

    if (hasFeConv())
    {
      feConvDstDesc = padFeatDesc(feConvDstDesc);
      if (hasFeConvSplit())
        feConvDstBDesc = padFeatDesc(feConvDstBDesc);
    }

    // Choose the kernel and the tile
    const VulkanDevice* device = engine->getVulkanDevice();
    const VkPhysicalDeviceLimits& limits = device->getLimits();
    const VulkanConvPath path = device->getConvPath();
    const int maxGroupSize = int(min(limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0]));
    const int IC = spatConvDesc.weightDesc.getPaddedI();
    const int OC = spatConvDesc.weightDesc.getPaddedO();
    const int EC = hasExpdConv() ? expdConvDesc.weightDesc.getPaddedO() : 0;
    const int FC = hasFeConv() ? feConvDesc.weightDesc.getPaddedO() : 0;
    isCoopMat = path == VulkanConvPath::CoopMat;
    tileH = 4;
    tileW = isCoopMat ? 16 : 8;

    // Size of the source with its halo and of the outputs of the convolutions of a tile (see the shaders)
    const auto getSharedByteSize = [&](int h, bool direct = false, bool fused = false)
    {
      // Direct kernels pad each pixel by 16 bytes to spread the matrix rows across memory banks.
      // The ten-row variant keeps the spatial result unpadded to fit in 48 KiB.
      const size_t pixels = h * tileW;
      const size_t padA = direct ? 16 : 0;
      const size_t padB = direct && h != 10 ? 16 : 0;
      const size_t input = (h + 2) * (tileW + 2) * (IC + padA);
      const size_t a = max(max(input, pixels * (EC + padA)), pixels * FC);
      const size_t b = pixels * max(OC + padB, size_t(FC));
      // The color cache and levels 0 and 1 reuse localA. Match PYR_U2 in conv_block_coopmat_direct.comp.
      const int colorCache = round_up(2 * 35 * (2 * h + 3), 16);
      const size_t pyramid = fused ? size_t(colorCache + (64 + 16) * h) * 8 : 0;
      return max(a, pyramid) + b;
    };

    pipelineDesc.paramsByteSize = sizeof(ConvBlockParams);
    pipelineDesc.constants =
    {
      64,
      uint32_t(IC),
      uint32_t(OC),
      uint32_t(EC),
      uint32_t(hasFeConv() ? feConvDesc.weightDesc.getO() : 0),
      uint32_t(hasUpSrc()),
      uint32_t(hasProjConv()),
      uint32_t(pool),
      uint32_t(feConvSplitA),
      uint32_t(hasFeConv() ? feConvDstDesc.getPaddedC() / 4 : 4),
      uint32_t(hasFeConvSplit() ? feConvDstBDesc.getPaddedC() / 4 : 4),
      uint32_t(tileW),
      uint32_t(tileH)
    };

    if (isCoopMat)
    {
      // Each subgroup computes some of the blocks of 32 output channels
      const VulkanCoopMatConfig& config = device->getCoopMatConfig();
      const int maxSubgroups = min(maxGroupSize / config.subgroupSize, 4);
      int numSubgroups = 1; // the blocks of the spatial convolution should be distributed evenly
      for (int n = 2; n <= maxSubgroups; ++n)
        if (OC / 32 % n == 0)
          numSubgroups = n;

      // The taller the tile, the better the matrices are reused, but the more shared memory is needed. Images
      // with few tiles are faster with more but lower ones, as they do not occupy the device.
      const TensorDesc& srcDesc = spatConvDesc.srcDesc;
      const auto hasEnoughTiles = [&]()
      {
        return ceil_div(srcDesc.getH(), tileH) * ceil_div(srcDesc.getW(), tileW) >= 480;
      };

      // Direct kernels store four pixels with independently padded feature groups.
      const int features = hasFeConv() ? feConvDstDesc.getPaddedC() : 0;
      const int featuresB = hasFeConvSplit() ? feConvDstBDesc.getPaddedC() : 0;
      isDirect = engine->isCoopMatDirect() && features + featuresB <= FC / feConvShuffleC;
      // A contracting pointwise layer leaves subgroups idle in the expansion and feature convolutions.
      // Use fewer subgroups per tile there. Narrow decoders need both halves of each channel block
      // in separate subgroups even on small images.
      const bool contracting = hasProjConv() && EC < OC;
      const bool narrow = hasUpSrc() && OC == 64 && !hasFeConvSplit();
      int numParts = 1;
      // Compact tiles have one subgroup for each half of a block of 32 output channels
      const int compactSubgroups = OC / 32 * 2;
      isCompact = isDirect && device->hasCompactTiles() && compactSubgroups * config.subgroupSize <= maxGroupSize &&
                  getSharedByteSize(4, true) <= limits.maxComputeSharedMemorySize;
      for (int i = 0; i < vkshaders::numConvBlockCoopMatDirect && isDirect && !isCompact; ++i)
      {
        // Keep the tallest tiles for pooling. Eight rows amortize the contracting decoder's loads.
        const VulkanCoopMatDirectShader& variant = vkshaders::convBlockCoopMatDirect[i];
        if (getSharedByteSize(variant.tileH, true) > limits.maxComputeSharedMemorySize ||
            numSubgroups * variant.parts * config.subgroupSize > maxGroupSize ||
            (variant.tileH == 8 && !contracting) ||
            (variant.tileH == 10 && !pool) ||
            (narrow && variant.parts == 1))
          continue;
        if (pipelineDesc.shader && hasEnoughTiles())
          break;
        pipelineDesc.shader = variant.shader;
        tileH = variant.tileH;
        numParts = variant.parts;
      }
      if (isCompact)
      {
        pipelineDesc.shader = &vkshaders::convBlockCoopMatDirectH4P2Compact;
        tileH = 4;
      }
      isDirect = pipelineDesc.shader != nullptr;
      numSubgroups = isCompact ? compactSubgroups : numSubgroups * numParts;
      if (isDirect && !isCompact && !hasEnoughTiles())
      {
        // The time of a tile matters instead of the throughput: a subgroup for each part
        numSubgroups = max(numSubgroups, min(OC / 32 * numParts, maxGroupSize / config.subgroupSize));
      }

      if (isDirect && contracting && tileH >= 6)
        numSubgroups = min(numSubgroups, 4);

      // A subgroup requantizes two matrices of accumulators at a time
      const size_t accumByteSize = numSubgroups * 2 * config.M * config.N * sizeof(int32_t);
      for (int i = 0; i < vkshaders::numConvBlockCoopMat && !isDirect; ++i)
      {
        const VulkanCoopMatShader& variant = vkshaders::convBlockCoopMat[i];
        if (variant.M != config.M || variant.K != config.K || variant.N != config.N ||
            getSharedByteSize(variant.tileH) + accumByteSize > limits.maxComputeSharedMemorySize)
          continue;
        if (pipelineDesc.shader && hasEnoughTiles())
          break;
        pipelineDesc.shader = variant.shader;
        tileH = variant.tileH;
      }
      if (!pipelineDesc.shader)
        throw std::logic_error("no suitable cooperative matrix kernel");

      pipelineDesc.constants[0]  = uint32_t(numSubgroups * config.subgroupSize);
      pipelineDesc.constants[12] = uint32_t(tileH);
      pipelineDesc.constants.push_back(uint32_t(numSubgroups));
      if (isDirect)
      {
        fastMode = engine->isFastModeEnabled();
        pipelineDesc.constants.push_back(uint32_t(fastMode));
        pipelineDesc.constants.resize(18); // the last three depend on the weights, see finalize()
      }
      pipelineDesc.requireFullSubgroups = true;
      if (config.requireSubgroupSize)
        pipelineDesc.requiredSubgroupSize = config.subgroupSize;
    }
    else
    {
      pipelineDesc.shader = path == VulkanConvPath::Dot ? &vkshaders::convBlockDot : &vkshaders::convBlock;

      // The pixels which an invocation computes at a time
      int windowH = 4, windowW = 2;
      if (getSharedByteSize(tileH) > limits.maxComputeSharedMemorySize)
      {
        tileH = windowH = 2;
        windowW = 4;
        if (getSharedByteSize(tileH) > limits.maxComputeSharedMemorySize)
          throw std::runtime_error("the convolution block needs too much shared memory");
      }

      // Distribute the output channels evenly
      pipelineDesc.constants[0]  = uint32_t(min(OC % 96 == 0 ? 96 : 128, maxGroupSize));
      pipelineDesc.constants[12] = uint32_t(tileH);
      pipelineDesc.constants.push_back(uint32_t(windowW));
      pipelineDesc.constants.push_back(uint32_t(windowH));
    }

    fitsPyramid = isDirect && (tileH == 6 || isCompact) && tileW == 16 &&
                  pipelineDesc.constants[0] >= uint32_t(tileH * tileW) &&
                  getSharedByteSize(tileH, true, true) <= limits.maxComputeSharedMemorySize;
  }

  void VulkanConvBlock::appendConv(std::vector<uint32_t>& consts, std::vector<int8_t>& weights,
                                   const ConvParams& conv, const ConvDesc& desc,
                                   float maxOutput, float maxResidual)
  {
    const int O = desc.weightDesc.getPaddedO();
    const size_t blockSize = 32 * 32;
    const size_t blockCount = desc.weightDesc.getByteSize() / blockSize; // for all O blocks
    const size_t blockCountPerO = blockCount / (O / 32);

    std::vector<int8_t> weight(desc.weightDesc.getByteSize());
    std::vector<float> scale(desc.scaleDesc.getByteSize() / sizeof(float));
    std::vector<float> bias(desc.biasDesc.getByteSize() / sizeof(float));
    engine->submitUSMCopy(weight.data(), conv.weight->getPtr(), weight.size());
    engine->submitUSMCopy(scale.data(), conv.scale->getPtr(), scale.size() * sizeof(float));
    engine->submitUSMCopy(bias.data(), conv.bias->getPtr(), bias.size() * sizeof(float));
    engine->wait();

    if (isDirect && &desc == &feConvDesc)
    {
      // Keep the 16 features of a pixel together. Each group starts on a 16-channel boundary.
      std::vector<int8_t> packed(weight.size());
      std::vector<float> packedScale(O), packedBias(O);
      for (int o = 0; o < desc.weightDesc.getO(); ++o)
      {
        int f = o / feConvShuffleC;
        if (hasFeConvSplit() && f >= feConvSplitA)
          f += feConvDstDesc.getPaddedC() - feConvSplitA;
        const int p = (f / 16 * feConvShuffleC + o % feConvShuffleC) * 16 + f % 16;
        packedScale[p] = scale[o];
        packedBias[p] = bias[o];
        for (size_t i = 0; i < blockCountPerO * 32; ++i)
          packed[(p / 32 * blockCountPerO * 32 + i) * 32 + p % 32] =
            weight[(o / 32 * blockCountPerO * 32 + i) * 32 + o % 32];
      }
      packed.swap(weight);
      packedScale.swap(scale);
      packedBias.swap(bias);
    }

    // The stored activations are less by 128 than their values
    std::vector<int32_t> corr(O);
    std::vector<int64_t> minSum(O), maxSum(O); // for activations of 0 .. 255
    for (size_t b = 0; b < blockCount; ++b)
    {
      const size_t oBegin = b / blockCountPerO * 32;
      for (size_t i = 0; i < blockSize; ++i)
      {
        const size_t o = isCoopMat ? i % 32               // 32i32o
                                   : i / 256 * 8 + i / 4 % 8; // 4o8i8o4i
        const int w = weight[b * blockSize + i];
        corr[oBegin + o] += 128 * w;
        (w < 0 ? minSum : maxSum)[oBegin + o] += 255 * w;
      }
    }

    // The direct kernel can convert the sums to floating point faster if they are within +-2^22, or if the output is
    // saturated beyond (see requantize() in conv_block_coopmat_direct.comp). The margins are for the rounding.
    for (int o = 0; o < O && isDirect; ++o)
    {
      const int64_t limit = int64_t(1) << 22;
      const float s = size_t(o) < scale.size() ? scale[o] : 0.f;
      const float b = size_t(o) < bias.size()  ? bias[o]  : 0.f;
      const float minOutput = maxOutput == 255.f ? 0.f : -maxOutput; // the features have a sign
      const auto isSaturated = [&](float sum) // also for all sums beyond, as the scaling is monotonic
      {
        const float output = sum * s + b;
        return (sum < 0.f) == (s < 0.f) ? output > maxOutput + 1.f : output + maxResidual < minOutput - 1.f;
      };
      const int64_t maxValid = int64_t(1) << 29; // the bits remain those of a positive number
      const bool isMinSafe = minSum[o] >= -limit || (minSum[o] > -maxValid && isSaturated(float(-limit)));
      const bool isMaxSafe = maxSum[o] <   limit || (maxSum[o] <  maxValid && isSaturated(float(limit)));
      hasFloatSums = hasFloatSums && isMinSafe && isMaxSafe;
    }

    const size_t begin = weights.size();
    weights.resize(begin + weight.size());
    if (isCoopMat)
    {
      // OIhw32i32o -> OIhw2o32i16o, so that a matrix is contiguous
      for (size_t i = 0; i < weight.size(); ++i)
      {
        const size_t o = i % 32;
        if (isDirect)
        {
          weights[begin + i / blockSize * blockSize + (o / 16) * 512 +
                  getMatrixWeightIndex(int(i % blockSize / 32), int(o % 16))] = weight[i];
          continue;
        }
        weights[begin + i / blockSize * blockSize + (o / 16) * 512 + (i % blockSize / 32) * 16 + o % 16] = weight[i];
      }
    }
    else
    {
      // OIhw4o8i8o4i -> [I / 4][h * w][O][4 input channels]
      const int I = desc.weightDesc.getPaddedI();
      const int K = desc.weightDesc.getH() * desc.weightDesc.getW();
      for (int o = 0; o < O; ++o)
        for (int i = 0; i < I; ++i)
          for (int k = 0; k < K; ++k)
            weights[begin + ((size_t(i / 4) * K + k) * O + o) * 4 + i % 4] =
              weight[(size_t(o / 32 * (I / 32) + i / 32) * K + k) * blockSize +
                     (o % 32 / 8) * 256 + (i % 32 / 4) * 32 + (o % 8) * 4 + i % 4];
    }

    // Scale, bias and correction of each 4 output channels
    const auto toBits = [](const std::vector<float>& values, int i)
    {
      uint32_t bits = 0;
      if (size_t(i) < values.size())
        std::memcpy(&bits, &values[i], sizeof(bits));
      return bits;
    };
    for (int o = 0; o < O; o += 4)
    {
      for (int i = 0; i < 4; ++i) consts.push_back(toBits(scale, o + i));
      for (int i = 0; i < 4; ++i) consts.push_back(toBits(bias,  o + i));
      for (int i = 0; i < 4; ++i) consts.push_back(uint32_t(corr[o + i]));
    }
  }

  void VulkanConvBlock::finalize()
  {
    if (!spatConv.weight || (hasExpdConv() && !expdConv.weight) || (hasProjConv() && !projConv.weight) ||
        (hasFeConv() && !feConv.weight))
      throw std::logic_error("convolution block argument not set");

    std::vector<uint32_t> consts;
    std::vector<int8_t> weights;
    hasFloatSums = isDirect;
    appendConv(consts, weights, spatConv, spatConvDesc, 255.f);
    if (isDirect)
    {
      // Classify the spatial weights in blocks of 32 input channels. After the last nonzero
      // corner we need at most a cross. After the last nonzero side tap only the middle column remains.
      constexpr size_t matrixSize = 32 * 32;
      const size_t blocks = spatConvDesc.weightDesc.getPaddedI() / 32;
      size_t full = 0, sides = 0;
      for (size_t b = 0; b < weights.size() / matrixSize && full < blocks; ++b)
      {
        const size_t ib = b / 9 % blocks;
        if (ib < full || b % 3 == 1)
          continue;
        const int8_t* w = weights.data() + b * matrixSize;
        if (std::any_of(w, w + matrixSize, [](int8_t x) { return x != 0; }))
        {
          sides = std::max(sides, ib + 1);
          if (b / 3 % 3 != 1)
            full = ib + 1;
        }
      }
      pipelineDesc.constants[15] = uint32_t(blocks - full);
      pipelineDesc.constants[17] = uint32_t(sides - full);

      // Unroll a short spatial loop only when the accumulators fit alongside the prefetched rows.
      if (tileH == 10 && full == 0 && blocks == 4 && spatConvDesc.weightDesc.getPaddedO() == 64)
        pipelineDesc.shader = &vkshaders::convBlockCoopMatDirectH10P2Short;

      // The tiles of a large level compete for the weights, so they should start at different ones
      if (isCompact && full == 0 && blocks == 4)
        pipelineDesc.shader = &vkshaders::convBlockCoopMatDirectH4P2CompactStagger;
    }
    if (hasExpdConv())
      appendConv(consts, weights, expdConv, expdConvDesc, 255.f);
    if (hasProjConv())
      appendConv(consts, weights, projConv, projConvDesc, 255.f, 255.f * projConvResScale);
    if (isDirect)
    {
      // Normalize activations for UNORM packing in fast mode. The exact path divides by a power
      // of two to preserve rounding. Each group has four scales, four biases and four corrections.
      for (size_t i = 0; i < consts.size(); ++i)
      {
        if (i % 12 >= 8)
          continue;
        float value;
        std::memcpy(&value, &consts[i], sizeof(value));
        value /= fastMode ? 255.f : 256.f;
        std::memcpy(&consts[i], &value, sizeof(value));
      }
    }
    if (hasFeConv())
      appendConv(consts, weights, feConv, feConvDesc, 1984.f);
    if (hasFloatSums)
    {
      for (size_t i = 0; i < consts.size(); i += 12)
      {
        for (size_t k = i; k < i + 4; ++k)
        {
          consts[k + 8] += 0x4b400000u; // 1.5 * 2^23
          if (fastMode)
          {
            // Cancel the offset in the bias so the kernel can scale each sum with one FMA.
            float scale, bias;
            std::memcpy(&scale, &consts[k], sizeof(scale));
            std::memcpy(&bias, &consts[k + 4], sizeof(bias));
            bias = float(double(bias) - 12582912.0 * double(scale));
            std::memcpy(&consts[k + 4], &bias, sizeof(bias));
          }
        }
      }
    }
    if (isDirect)
      pipelineDesc.constants[16] = uint32_t(hasFloatSums);
    if (!fusedWithPyramid)
      pipeline = engine->getPipeline(pipelineDesc);

    const size_t byteSize = consts.size() * sizeof(uint32_t);
    constsBuffer = engine->newBuffer(byteSize, Storage::Device);
    constsBuffer->write(0, byteSize, consts.data());
    weightsBuffer = engine->newBuffer(weights.size(), Storage::Device);
    weightsBuffer->write(0, weights.size(), weights.data());
  }

  void VulkanConvBlock::submitKernels(const Ref<CancellationToken>& ct)
  {
    if (!fusedWithPyramid)
      submitBlock(pipeline, 0, nullptr);
  }

  void VulkanConvBlock::submitBlock(const VulkanPipeline* pipeline, VulkanPtr pyramidParams,
                                     const Image* color)
  {
    if (!src || !constsBuffer || (hasUpSrc() && !upSrc) || (hasDst() && !dst) ||
        (hasFeConv() && !feConvDst) || (hasFeConvSplit() && !fusedWithPyramid && !feConvDstB))
      throw std::logic_error("convolution block argument not set");

    ConvBlockParams params{};
    params.src        = toVulkanPtr(src);
    params.upSrc      = toVulkanPtr(upSrc);
    params.dst        = toVulkanPtr(dst);
    params.featA      = toVulkanPtr(feConvDst);
    params.featB      = fusedWithPyramid ? pyramidParams : toVulkanPtr(feConvDstB);
    // In the order of finalize()
    params.spatWeight = toVulkanPtr(weightsBuffer);
    params.expdWeight = params.spatWeight + spatConvDesc.weightDesc.getByteSize();
    params.projWeight = params.expdWeight + (hasExpdConv() ? expdConvDesc.weightDesc.getByteSize() : 0);
    params.featWeight = params.projWeight + (hasProjConv() ? projConvDesc.weightDesc.getByteSize() : 0);
    params.consts     = toVulkanPtr(constsBuffer);
    params.H          = spatConvDesc.srcDesc.getH();
    params.W          = spatConvDesc.srcDesc.getW();
    params.resScale   = isDirect && !fastMode ? projConvResScale / 256.f : projConvResScale;

    engine->submitKernel(pipeline, &params, ceil_div(params.W, tileW), ceil_div(params.H, tileH), {color});
  }

  // -----------------------------------------------------------------------------------------------
  // VulkanInputEmbed
  // -----------------------------------------------------------------------------------------------

  namespace
  {
    struct InputEmbedParams
    {
      VulkanImage color, albedo, normal, specularAlbedo, roughness, motionBack;
      VulkanImage exposure;

      VulkanPtr exposurePtr;
      VulkanPtr dst;

      VulkanPtr motion;
      VulkanPtr historyOutput;
      VulkanPtr historyHidden;
      VulkanPtr warpedPrevOutput;
      VulkanPtr warpedPrevHidden;

      int32_t dstH, dstW;
      int32_t srcH, srcW;
      int32_t hSrcBegin, wSrcBegin, hDstBegin, wDstBegin, tileH, tileW;
      int32_t motionPitch, historyPitch;
      int32_t warpedH, warpedPitch;
      float jitter[2], invScale[2], upscale[2], motionScale[2];
      float exposureValue;
      uint32_t transferFunc;
      float normScale;
      uint32_t flags;
      VulkanPtr matWeights;
    };
    static_assert(sizeof(InputEmbedParams) == 336, "unexpected size of kernel parameters");

    // The parameters are followed by the weights in the uniform buffer
    constexpr size_t inputEmbedWeightsOffset = 336;
  }

  VulkanInputEmbed::VulkanInputEmbed(VulkanEngine* engine, const InputEmbedDesc& desc)
    : InputEmbed(engine, desc),
      engine(engine)
  {
    for (const TensorDesc* w : {&weightADesc, &weightBDesc})
      if (w->layout != TensorLayout::oihw || w->dataType != DataType::Float16)
        throw std::invalid_argument("unsupported input embedding conv_a/conv_b weight layout/data type");
    for (const TensorDesc* b : {&biasADesc, &biasBDesc})
      if (b->layout != TensorLayout::x || b->dataType != DataType::Float32)
        throw std::invalid_argument("unsupported input embedding conv_a/conv_b bias layout/data type");
    if (weightADesc.getPaddedI() > 28 || weightADesc.getPaddedI() % 4 != 0 || weightADesc.getO() % 4 != 0 ||
        weightBDesc.getPaddedI() != weightADesc.getO() || weightBDesc.getO() % 4 != 0)
      throw std::invalid_argument("unsupported number of input embedding channels");
    if (dstDesc.layout != TensorLayout::Chw32c || dstDesc.dataType != DataType::UInt8)
      throw std::invalid_argument("unsupported input embedding destination layout/data type");
    if (temporal && (mainC < 1 || mainC > 4))
      throw std::invalid_argument("unsupported number of denoised image channels");

    const VulkanDevice* device = engine->getVulkanDevice();
    const int MC = weightADesc.getO();
    isFloat16 = device->isFloat16InputEnabled() && device->getCoopMatConfig().hasFloat16 &&
                (MC == 32 || MC == 48 || MC == 64) && weightBDesc.getO() == 32 &&
                engine->isCoopMatDirect(true);

    fastMode = isFloat16 && engine->isFastModeEnabled();
    if (temporal && fastMode)
      warpedPrevHiddenDesc.dataType = DataType::UInt8;

    // The code of the kernel is long. On NVIDIA it is 6 to 19 % faster if more invocations run it together, probably
    // because the instructions are fetched less often. With FP16 matrices this gains only 2 %, and more than 128 are
    // slower. This is not measured on other devices.
    const VkPhysicalDeviceLimits& limits = device->getLimits();
    tileH = 8;
    tileW = 8;
    if (device->isNVIDIA() && min(limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0]) >= 256)
      tileW = isFloat16 ? 16 : 32;
    if (isFloat16 && device->hasCompactTiles())
      tileH = 4;
  }

  void VulkanInputEmbed::finalize()
  {
    engine->getPipeline(getPipelineDesc());

    if (!weightA || !weightB || !biasA || !biasB)
      throw std::logic_error("input embedding argument not set");

    std::vector<half> halves[2];
    std::vector<float> floats[2];
    for (int i = 0; i < 2; ++i)
    {
      const Ref<Tensor>& weight = i == 0 ? weightA : weightB;
      const Ref<Tensor>& bias   = i == 0 ? biasA   : biasB;
      halves[i].resize(weight->getByteSize() / sizeof(half));
      floats[i].resize(bias->getByteSize() / sizeof(float));
      engine->submitUSMCopy(halves[i].data(), weight->getPtr(), weight->getByteSize());
      engine->submitUSMCopy(floats[i].data(), bias->getPtr(), bias->getByteSize());
    }
    engine->wait();

    // See the uniform block of the kernel
    std::vector<float> weights;
    for (int k = 0; k < 2; ++k)
    {
      const TensorDesc& desc = k == 0 ? weightADesc : weightBDesc;
      const int I = desc.getPaddedI();
      for (int o = 0; o < desc.getO(); o += 4)
        for (int i = 0; i < I; ++i)
          for (int j = 0; j < 4; ++j)
            weights.push_back(halves[k][(o + j) * I + i]);
    }
    weights.insert(weights.end(), floats[0].begin(), floats[0].begin() + weightADesc.getO());
    weights.insert(weights.end(), floats[1].begin(), floats[1].begin() + weightBDesc.getO());
    if (weights.size() != size_t((weightADesc.getPaddedI() + weightBDesc.getO() + 1) * weightADesc.getO() +
                                 weightBDesc.getO()))
      throw std::logic_error("unexpected size of the input embedding weights");

    if (isFloat16)
    {
      // [conv][output matrix][input matrix][weights], see LOAD_HALF_WEIGHTS. The input channels of conv_b are in the
      // order in which conv_a stores them.
      std::vector<half> matrices;
      for (int k = 0; k < 2; ++k)
      {
        const TensorDesc& desc = k == 0 ? weightADesc : weightBDesc;
        const int I = desc.getPaddedI(), IM = ceil_div(I, 16), O = desc.getO();
        const size_t begin = matrices.size();
        matrices.resize(begin + size_t(O) * IM * 16, half(0.f));
        for (int o = 0; o < O; ++o)
          for (int i = 0; i < I; ++i)
            matrices[begin + (o / 16 * IM + i / 16) * 256 +
                     getMatrixHalfWeightIndex(k == 0 ? i % 16 : getMatrixColumn(i % 16), getMatrixColumn(o % 16))] =
              halves[k][o * I + i];
      }
      matrixBuffer = engine->newBuffer(matrices.size() * sizeof(half), Storage::Device);
      matrixBuffer->write(0, matrices.size() * sizeof(half), matrices.data());
    }

    const size_t byteSize = weights.size() * sizeof(float);
    uniformBuffer = engine->newBuffer(inputEmbedWeightsOffset + byteSize, Storage::Device);
    uniformBuffer->write(inputEmbedWeightsOffset, byteSize, weights.data());
  }

  namespace
  {
    uint32_t getBufferImageMisalign(const Image* img)
    {
      const VulkanImage vi = VulkanEngine::toVulkanImage(img);
      return (vi.ptr[0] | vi.byteOffset | vi.hByteStride | vi.wByteStride) & 15u;
    }

    // Matches the specializations of input_embed and the fused pyramid. A Float3 image
    // can end immediately after the third word, even with a 16-byte pixel stride.
    enum ColorFormat : uint32_t { Generic, HalfAligned, Float3, Float4Aligned };

    ColorFormat getColorFormat(const Image* image)
    {
      if (!image || !*image || image->isTexture() || image->getC() < 3)
        return Generic;

      const uint32_t misalign = getBufferImageMisalign(image);
      if (image->getDataType() == DataType::Float16 && (misalign & 7u) == 0)
        return HalfAligned;
      if (image->getDataType() == DataType::Float32)
      {
        if (image->getC() == 3)
          return Float3;
        if (misalign == 0)
          return Float4Aligned;
      }
      return Generic;
    }
  }

  VulkanPipelineDesc VulkanInputEmbed::getPipelineDesc() const
  {
    const Image* mainSrc = getMainSrc();
    ColorFormat format = getColorFormat(mainSrc);
    if (format != Generic)
    {
      // The embedding reads only RGB, so Float3 loads work for both float formats here.
      const Image* inputs[] = {(temporal || color) ? albedo.get() : nullptr,
                               (temporal || color) ? normal.get() : nullptr,
                               temporal ? specularAlbedo.get() : nullptr,
                               temporal ? motionBack.get() : nullptr};
      for (const Image* image : inputs)
      {
        if (!image || !*image)
          continue;
        const ColorFormat other = getColorFormat(image);
        if (format == other)
          continue;
        if ((format == Float3 && other == Float4Aligned) || (format == Float4Aligned && other == Float3))
          format = Float3;
        else
        {
          format = Generic;
          break;
        }
      }
      if (temporal && roughness && roughness->getDataType() != mainSrc->getDataType())
        format = Generic;
    }

    VulkanPipelineDesc pipelineDesc;
    if (isFloat16)
    {
      const VulkanCoopMatConfig& config = engine->getVulkanDevice()->getCoopMatConfig();
      pipelineDesc.shader = mainSrc->isTexture() ? &vkshaders::inputEmbedFloat16Texture
                                                 : &vkshaders::inputEmbedFloat16;
      pipelineDesc.requireFullSubgroups = true;
      if (config.requireSubgroupSize)
        pipelineDesc.requiredSubgroupSize = config.subgroupSize;
    }
    else
      pipelineDesc.shader       = mainSrc->isTexture() ? &vkshaders::inputEmbedTexture : &vkshaders::inputEmbed;
    pipelineDesc.numTextures    = mainSrc->isTexture() ? 7 : 0;
    pipelineDesc.hasUniformBuffer = true;

    const uint32_t flags = uint32_t((hdr ? 1 : 0) | (snorm ? 2 : 0));
    const uint32_t hasExp = exposure && *exposure ? 1u : 0u;
    pipelineDesc.constants =
    {
      uint32_t(weightADesc.getPaddedI()), uint32_t(weightADesc.getO()),
      uint32_t(weightBDesc.getO()), uint32_t(temporal ? mainC : 3),
      uint32_t(temporal), uint32_t(tileW), uint32_t(tileH), uint32_t(tileW * tileH),
      uint32_t(transferFunc->getType()), flags, hasExp, uint32_t(engine->hasFastPackHalf()),
      uint32_t(format), uint32_t(weightADesc.getI()), uint32_t(fastMode)
    };
    return pipelineDesc;
  }

  void VulkanInputEmbed::submitKernels(const Ref<CancellationToken>& ct)
  {
    check();

    const Image* mainSrc = getMainSrc();
    // The spatial variant uses the AOVs only with the color, otherwise the AOV is the main image
    const Image* albedoSrc = (temporal || color) ? albedo.get() : nullptr;
    const Image* normalSrc = (temporal || color) ? normal.get() : nullptr;

    InputEmbedParams params{};
    params.color          = VulkanEngine::toVulkanImage(mainSrc);
    params.albedo         = VulkanEngine::toVulkanImage(albedoSrc);
    params.normal         = VulkanEngine::toVulkanImage(normalSrc);
    params.exposure       = VulkanEngine::toVulkanImage(exposure.get());
    params.exposurePtr    = reinterpret_cast<uintptr_t>(transferFunc->exposurePtr);
    params.exposureValue  = transferFunc->exposure;
    if (!params.exposurePtr) // always valid, because some drivers load it speculatively
      params.exposurePtr  = toVulkanPtr(uniformBuffer) + offsetof(InputEmbedParams, exposureValue);
    params.transferFunc   = uint32_t(transferFunc->getType());
    params.normScale      = transferFunc->normScale;
    params.flags          = (hdr ? 1 : 0) | (snorm ? 2 : 0);

    params.matWeights     = toVulkanPtr(matrixBuffer);
    params.dst            = toVulkanPtr(dst);
    params.dstH           = dst->getH();
    params.dstW           = dst->getW();

    params.srcH           = mainSrc->getH();
    params.srcW           = mainSrc->getW();
    params.hSrcBegin      = tile.hSrcBegin;
    params.wSrcBegin      = tile.wSrcBegin;
    params.hDstBegin      = tile.hDstBegin;
    params.wDstBegin      = tile.wDstBegin;
    params.tileH          = tile.H;
    params.tileW          = tile.W;

    if (temporal)
    {
      params.specularAlbedo   = VulkanEngine::toVulkanImage(specularAlbedo.get());
      params.roughness        = VulkanEngine::toVulkanImage(roughness.get());
      params.motionBack       = VulkanEngine::toVulkanImage(motionBack.get());
      params.motion           = toVulkanPtr(dilatedMotionDisoccSlope);
      params.historyOutput    = toVulkanPtr(historyOutput);
      params.historyHidden    = toVulkanPtr(historyHidden);
      params.warpedPrevOutput = toVulkanPtr(warpedPrevOutput);
      params.warpedPrevHidden = toVulkanPtr(warpedPrevHidden);
      params.motionPitch      = dilatedMotionDisoccSlope->getDesc().getPaddedW();
      params.historyPitch     = historyOutput->getDesc().getPaddedW();
      params.warpedH          = warpedPrevOutput->getDesc().getPaddedH();
      params.warpedPitch      = warpedPrevOutput->getDesc().getPaddedW();
      params.jitter[0]        = jitterX;
      params.jitter[1]        = jitterY;
      params.invScale[0]      = invScaleX;
      params.invScale[1]      = invScaleY;
      params.upscale[0]       = 1.f / invScaleX;
      params.upscale[1]       = 1.f / invScaleY;
      params.motionScale[0]   = motionScaleX;
      params.motionScale[1]   = motionScaleY;
    }

    const VulkanBuffer* buffer = static_cast<const VulkanBuffer*>(uniformBuffer.get());
    engine->submitUpdate(buffer->getHandle(), buffer->getHandleByteOffset(), &params, sizeof(params));

    engine->submitKernel(engine->getPipeline(getPipelineDesc()), nullptr,
                         ceil_div(params.dstW, tileW / 2), ceil_div(params.dstH, tileH / 2),
                         {mainSrc, albedoSrc, normalSrc,
                          temporal ? specularAlbedo.get() : nullptr,
                          temporal ? roughness.get()      : nullptr,
                          temporal ? motionBack.get()     : nullptr,
                          exposure.get()},
                         uniformBuffer.get());
  }

  // -----------------------------------------------------------------------------------------------
  // VulkanInputPyramid
  // -----------------------------------------------------------------------------------------------

  namespace
  {
    struct InputPyramidParams
    {
      VulkanImage color;
      VulkanPtr pyramid[5];
      VulkanPtr features;
      VulkanPtr warpedPrevOutput;
      VulkanPtr warpedPrevHidden;
      VulkanPtr historyHidden;
      float jitter[2];
      float invScale[2];
      float accumScale;
      uint32_t imageSize;
      uint32_t colorSize;
      uint32_t tileSize;
    };
    static_assert(sizeof(InputPyramidParams) == 128, "unexpected size of kernel parameters");

    struct CoarsePyrParams
    {
      VulkanPtr pyramid[5];
      uint32_t imageSize;
      uint32_t tileSize;
    };
    static_assert(sizeof(CoarsePyrParams) == 48, "unexpected size of CoarsePyrParams");
  }

  VulkanInputPyramid::VulkanInputPyramid(VulkanEngine* engine, const InputPyramidDesc& desc)
    : InputPyramid(desc),
      engine(engine)
  {
    const int H = pyramidDesc[0].getH(), W = pyramidDesc[0].getW();
    if (H % 32 != 0 || W % 32 != 0)
      throw std::invalid_argument("input pyramid level 0 is not a whole number of blocks");
    for (int i = 1; i < 5; ++i)
    {
      if (pyramidDesc[i].getH() != H >> i || pyramidDesc[i].getW() != W >> i)
        throw std::invalid_argument("input pyramid levels do not halve level 0");
    }
    for (int i = 0; i < 5; ++i)
    {
      if (pyramidDesc[i].getPaddedW() != round_up(W >> i, 32) || pyramidDesc[i].getPaddedH() != H >> i)
        throw std::invalid_argument("unsupported padding of the input pyramid levels");
    }
    if (temporal && (featuresDesc.getPaddedC() != 16 || featuresDesc.getH() != H || featuresDesc.getPaddedW() != W))
      throw std::invalid_argument("unsupported input pyramid features");
  }

  bool VulkanInputPyramid::tryFuse(const Ref<Op>& producer)
  {
    using Features = KPUNetFeatures<true, 3>;
    auto block = dynamicRefCast<VulkanConvBlock>(producer);
    if (!temporal || !block || !block->fitsPyramid || !block->hasFeConvSplit() ||
        !block->hasExpdConv() || block->hasProjConv() ||
        block->feConvSplitA != Features::A || block->feConvSplitB != Features::B ||
        block->getFeConvDstBDesc() != featuresDesc)
      return false;

    decoder = block;
    decoder->fusedWithPyramid = true;
    return true;
  }

  void VulkanInputPyramid::finalize()
  {
    if (decoder)
    {
      paramsBuffer = engine->newBuffer(sizeof(InputPyramidParams), Storage::Device);
      coarsePipeline = engine->getPipeline(getCoarsePipelineDesc());
    }
    engine->getPipeline(getPipelineDesc());
  }

  VulkanPipelineDesc VulkanInputPyramid::getPipelineDesc() const
  {
    const bool texture = color->isTexture();
    const uint32_t channels = uint32_t(pyramidDesc[0].getC());
    const uint32_t fastPack = uint32_t(engine->hasFastPackHalf());
    VulkanPipelineDesc desc;
    if (decoder)
    {
      desc = decoder->pipelineDesc;
      if (decoder->isCompact)
        desc.shader = texture ? &vkshaders::convBlockCoopMatDirectH4P2PyrTexture
                              : &vkshaders::convBlockCoopMatDirectH4P2Pyr;
      else
        desc.shader = texture ? &vkshaders::convBlockCoopMatDirectH6P2PyrTexture
                              : &vkshaders::convBlockCoopMatDirectH6P2Pyr;
      desc.constants.push_back(channels);
      desc.constants.push_back(fastPack);
      desc.constants.push_back(getColorFormat(color.get()));
    }
    else
    {
      desc.shader         = texture ? &vkshaders::inputPyramidTexture : &vkshaders::inputPyramid;
      desc.paramsByteSize = sizeof(InputPyramidParams);
      desc.constants      = {channels, uint32_t(temporal), fastPack};
    }
    desc.constants.push_back(uint32_t(hiddenDesc.dataType == DataType::UInt8));
    desc.numTextures = texture ? 1 : 0;
    return desc;
  }

  VulkanPipelineDesc VulkanInputPyramid::getCoarsePipelineDesc() const
  {
    VulkanPipelineDesc desc;
    desc.shader         = &vkshaders::inputPyramidCoarse;
    desc.paramsByteSize = sizeof(CoarsePyrParams);
    desc.constants      = {uint32_t(pyramidDesc[0].getC()), uint32_t(engine->hasFastPackHalf())};
    return desc;
  }

  void VulkanInputPyramid::submitKernels(const Ref<CancellationToken>& ct)
  {
    check(bool(decoder));

    const int H = pyramidDesc[0].getH(), W = pyramidDesc[0].getW();
    InputPyramidParams params{};
    params.color = VulkanEngine::toVulkanImage(color.get());
    for (int i = 0; i < 5; ++i)
      params.pyramid[i] = toVulkanPtr(pyramid[i]);
    params.imageSize = packSize(imageH - 1, imageW - 1);
    params.colorSize = packSize(color->getH() - 1, color->getW() - 1);
    params.tileSize  = packSize(H / 32, W / 32);
    if (temporal)
    {
      params.features         = toVulkanPtr(features);
      params.warpedPrevOutput = toVulkanPtr(warpedPrevOutput);
      params.warpedPrevHidden = toVulkanPtr(warpedPrevHidden);
      params.historyHidden    = toVulkanPtr(historyHidden);
      params.jitter[0]        = jitterX;
      params.jitter[1]        = jitterY;
      params.invScale[0]      = invScaleX;
      params.invScale[1]      = invScaleY;
      params.accumScale       = accumScale;
    }

    const VulkanPipeline* pipeline = engine->getPipeline(getPipelineDesc());
    if (decoder)
    {
      const auto* buffer = static_cast<const VulkanBuffer*>(paramsBuffer.get());
      engine->submitUpdate(buffer->getHandle(), buffer->getHandleByteOffset(), &params, sizeof(params));
      decoder->submitBlock(pipeline, toVulkanPtr(paramsBuffer), color.get());

      CoarsePyrParams coarse{};
      for (int i = 0; i < 5; ++i)
        coarse.pyramid[i] = params.pyramid[i];
      coarse.imageSize = params.imageSize;
      coarse.tileSize  = params.tileSize;
      engine->submitKernel(coarsePipeline, &coarse, W / 32, H / 16);
    }
    else
      engine->submitKernel(pipeline, &params, W / 32, H / 16, {color.get()});
  }

  // -----------------------------------------------------------------------------------------------
  // VulkanOutputFilter
  // -----------------------------------------------------------------------------------------------

  namespace
  {
    struct OutputFilterParams
    {
      VulkanPtr fine;
      VulkanPtr features;
      VulkanPtr coarse;
      VulkanPtr dst;
      VulkanPtr history;
      VulkanImage dstImage;
      int32_t H, W;
      int32_t finePitch, coarsePitch, dstPitch;
      int32_t featH, featPitch;
      int32_t outH, outW;
    };
  }

  VulkanOutputFilter::VulkanOutputFilter(VulkanEngine* engine, const OutputFilterDesc& desc)
    : OutputFilter(desc),
      engine(engine)
  {
    if (filterK != 3 && filterK != 5)
      throw std::invalid_argument("unsupported kernel-prediction filter size: " + std::to_string(filterK));
    if (featuresDesc.getPaddedC() != 16 && featuresDesc.getPaddedC() != 32)
      throw std::invalid_argument("unsupported number of output filter feature channels");
    if (storeHistory && variant != OutputFilterVariant::Finest)
      throw std::invalid_argument("only the finest output filter can store the history");
  }

  void VulkanOutputFilter::finalize()
  {
    if (storeHistory && (imageW != dstImageDesc.getW() || imageH != dstImageDesc.getH()))
      historyPipeline = engine->getPipeline(getPipelineDesc(true));
    engine->getPipeline(getPipelineDesc());

    // This is the last operation, by now the compilation of all kernels has been started
    if (variant == OutputFilterVariant::Finest)
      engine->waitPipelines();
  }

  VulkanPipelineDesc VulkanOutputFilter::getPipelineDesc(bool historyOnly) const
  {
    const bool blend     = variant != OutputFilterVariant::Coarsest;
    const bool toImage   = variant == OutputFilterVariant::Finest;
    const bool toTexture = toImage && !historyOnly && dstImage->isTexture();

    uint32_t dstFormat = 0;
    if (toImage && !historyOnly && !toTexture)
    {
      const uint32_t mis = getBufferImageMisalign(dstImage.get());
      const int ch = dstImage->getC();
      if (dstImage->getDataType() == DataType::Float16)
      {
        if (ch == 4 && (mis & 7u) == 0u)
          dstFormat = 1u;
        else if (ch == 3 && (mis & 3u) == 0u && dstImage->getDesc().wByteStride >= 8u)
          dstFormat = 2u;
      }
      else if (dstImage->getDataType() == DataType::Float32)
      {
        if (ch == 4 && (mis & 15u) == 0u)
          dstFormat = 3u;
        else if (ch == 3 && (mis & 3u) == 0u)
          dstFormat = 4u;
      }
    }

    VulkanPipelineDesc pipelineDesc;
    pipelineDesc.shader         = toTexture ? &vkshaders::outputFilterTexture : &vkshaders::outputFilter;
    pipelineDesc.numTextures    = toTexture ? 1 : 0;
    pipelineDesc.paramsByteSize = sizeof(OutputFilterParams);
    pipelineDesc.constants      = {uint32_t(filterK), uint32_t(fineDesc.getC()), uint32_t(blend),
                                   uint32_t(toImage), uint32_t(storeHistory),
                                   uint32_t(featuresDesc.getPaddedC() / 4),
                                   uint32_t(engine->hasFastPackHalf()), dstFormat,
                                   uint32_t(historyOnly), uint32_t(!historyOnly && historyPipeline)};
    if (toTexture)
      pipelineDesc.storageFormat = static_cast<const VulkanTexture*>(dstImage->getTexture())->getFormat();
    return pipelineDesc;
  }

  void VulkanOutputFilter::submitKernels(const Ref<CancellationToken>& ct)
  {
    check();

    const bool blend   = variant != OutputFilterVariant::Coarsest;
    const bool toImage = variant == OutputFilterVariant::Finest;

    OutputFilterParams params{};
    params.fine      = toVulkanPtr(fine);
    params.features  = toVulkanPtr(features);
    params.H         = fineDesc.getH();
    params.W         = fineDesc.getW();
    params.finePitch = fineDesc.getPaddedW();
    params.featH     = featuresDesc.getH();
    params.featPitch = featuresDesc.getPaddedW();
    if (blend)
    {
      params.coarse      = toVulkanPtr(coarse);
      params.coarsePitch = coarseDesc.getPaddedW();
    }
    if (toImage)
    {
      params.dstImage = VulkanEngine::toVulkanImage(dstImage.get());
      params.outH     = dstImageDesc.getH();
      params.outW     = dstImageDesc.getW();
      if (storeHistory)
      {
        params.history  = toVulkanPtr(history);
        params.dstPitch = historyDesc.getPaddedW();
      }
    }
    else
    {
      params.dst      = toVulkanPtr(dst);
      params.dstPitch = dstDesc.getPaddedW();
      params.outH     = params.H;
      params.outW     = params.W;
    }

    if (historyPipeline)
    {
      // First filter at the logical network size. The final dispatch reads the existing
      // history directly, so resizing needs no extra image and never feeds back into history.
      params.outH = imageH;
      params.outW = imageW;
      engine->submitKernel(historyPipeline, &params, ceil_div(imageW, 16), ceil_div(imageH, 8));
      params.H = imageH;
      params.W = imageW;
      params.outH = dstImageDesc.getH();
      params.outW = dstImageDesc.getW();
    }

    engine->submitKernel(engine->getPipeline(getPipelineDesc()), &params,
                         ceil_div(params.outW, 16), ceil_div(params.outH, 8), {dstImage.get()});
  }

  // -----------------------------------------------------------------------------------------------
  // VulkanDisocclusion
  // -----------------------------------------------------------------------------------------------

  namespace
  {
    struct DisocclusionParams
    {
      VulkanImage motionBack;
      VulkanImage depth;
      VulkanPtr dilatedDepthRead;
      VulkanPtr dilatedMotionDisoccSlope;
      VulkanPtr dilatedDepthWrite;
      float deltaJitter[2];
      float motionScale[2];
      float disoccThreshold;
      float depthM22, depthM32;
      int32_t H, W;
      int32_t pitch;
    };
  }

  VulkanDisocclusion::VulkanDisocclusion(VulkanEngine* engine, const DisocclusionDesc& desc)
    : Disocclusion(desc),
      engine(engine)
  {
    if (dilatedMotionDisoccSlopeDesc.getPaddedW() != dilatedDepthDesc.getPaddedW())
      throw std::invalid_argument("disocclusion outputs have different paddings");
  }

  void VulkanDisocclusion::finalize()
  {
    engine->getPipeline(getPipelineDesc());
  }

  VulkanPipelineDesc VulkanDisocclusion::getPipelineDesc() const
  {
    VulkanPipelineDesc pipelineDesc;
    pipelineDesc.shader         = depth->isTexture() ? &vkshaders::disocclusionTexture : &vkshaders::disocclusion;
    pipelineDesc.numTextures    = depth->isTexture() ? 2 : 0;
    pipelineDesc.paramsByteSize = sizeof(DisocclusionParams);
    pipelineDesc.constants      = {uint32_t(hwDepth), uint32_t(engine->hasFastPackHalf())};
    return pipelineDesc;
  }

  void VulkanDisocclusion::submitKernels(const Ref<CancellationToken>& ct)
  {
    check();

    DisocclusionParams params{};
    params.motionBack               = VulkanEngine::toVulkanImage(motionBack.get());
    params.depth                    = VulkanEngine::toVulkanImage(depth.get());
    params.dilatedDepthRead         = toVulkanPtr(dilatedDepthRead);
    params.dilatedMotionDisoccSlope = toVulkanPtr(dilatedMotionDisoccSlope);
    params.dilatedDepthWrite        = toVulkanPtr(dilatedDepthWrite);
    params.deltaJitter[0]           = prevJitterX - jitterX;
    params.deltaJitter[1]           = prevJitterY - jitterY;
    params.motionScale[0]           = motionScaleX;
    params.motionScale[1]           = motionScaleY;
    params.disoccThreshold          = disoccThreshold;
    params.H                        = dilatedMotionDisoccSlope->getH();
    params.W                        = dilatedMotionDisoccSlope->getW();
    params.pitch                    = dilatedMotionDisoccSlope->getDesc().getPaddedW();

    // Non-inverted hardware depth is 1 - reverse-Z hardware depth (see ReverseZProjection)
    if (hwDepth)
    {
      const ReverseZProjection projection(nearZ, farZ);
      params.depthM22 = invertedDepth ? projection.m22 : 1.f - projection.m22;
      params.depthM32 = invertedDepth ? projection.m32 : -projection.m32;
    }

    engine->submitKernel(engine->getPipeline(getPipelineDesc()), &params,
                         ceil_div(params.W, 8), ceil_div(params.H, 8), {motionBack.get(), depth.get()});
  }

  // -----------------------------------------------------------------------------------------------
  // VulkanAutoexposure
  // -----------------------------------------------------------------------------------------------

  namespace
  {
    struct AutoexposureBinsParams
    {
      VulkanImage src;
      VulkanPtr bins;
      int32_t H, W;
      int32_t numBinsH, numBinsW;
    };

    struct AutoexposureReduceParams
    {
      VulkanPtr bins;
      VulkanPtr sums;
      VulkanPtr result;
      int32_t size;
      int32_t groupCount;
      float smoothingWeight;
    };
  }

  VulkanAutoexposure::VulkanAutoexposure(VulkanEngine* engine, const ImageDesc& srcDesc)
    : Autoexposure(srcDesc),
      engine(engine),
      groupCount(min(ceil_div(numBins, 1024), groupSize)) {}

  size_t VulkanAutoexposure::getScratchByteSize()
  {
    return (size_t(numBins) + 2 * groupCount) * sizeof(float);
  }

  void VulkanAutoexposure::setScratch(const Ref<Buffer>& scratch)
  {
    if (scratch->getByteSize() < getScratchByteSize())
      throw std::invalid_argument("autoexposure scratch buffer too small");
    this->scratch = scratch;

    // Start compiling the kernels before the graph is finalized, which waits for all of them
    if (src)
      engine->getPipeline(getBinsPipelineDesc());
    engine->getPipeline(getReducePipelineDesc(false));
    engine->getPipeline(getReducePipelineDesc(true));
  }

  VulkanPipelineDesc VulkanAutoexposure::getBinsPipelineDesc() const
  {
    VulkanPipelineDesc pipelineDesc;
    pipelineDesc.shader         = src->isTexture() ? &vkshaders::autoexposureBinsTexture : &vkshaders::autoexposureBins;
    pipelineDesc.numTextures    = src->isTexture() ? 1 : 0;
    pipelineDesc.paramsByteSize = sizeof(AutoexposureBinsParams);
    return pipelineDesc;
  }

  VulkanPipelineDesc VulkanAutoexposure::getReducePipelineDesc(bool isFinal) const
  {
    VulkanPipelineDesc pipelineDesc;
    pipelineDesc.shader         = &vkshaders::autoexposureReduce;
    pipelineDesc.paramsByteSize = sizeof(AutoexposureReduceParams);
    pipelineDesc.constants      = {uint32_t(isFinal)};
    return pipelineDesc;
  }

  void VulkanAutoexposure::submitKernels(const Ref<CancellationToken>& ct)
  {
    if (!src || !dst || !scratch)
      throw std::logic_error("autoexposure argument not set");

    const VulkanPtr bins = toVulkanPtr(scratch);
    const VulkanPtr sums = bins + numBins * sizeof(float);

    // 1. Average the luminance of each bin
    {
      AutoexposureBinsParams params{};
      params.src      = VulkanEngine::toVulkanImage(src.get());
      params.bins     = bins;
      params.H        = src->getH();
      params.W        = src->getW();
      params.numBinsH = numBinsH;
      params.numBinsW = numBinsW;

      engine->submitKernel(engine->getPipeline(getBinsPipelineDesc()), &params,
                           ceil_div(numBinsW, 4), ceil_div(numBinsH, 2), {src.get()});
    }

    // 2. Sum the logarithms of the bins in each workgroup, then those of the workgroups
    for (int pass = 0; pass < 2; ++pass)
    {
      const bool isFinal = pass == 1;
      AutoexposureReduceParams params{};
      params.bins            = bins;
      params.sums            = sums;
      params.result          = isFinal ? reinterpret_cast<uintptr_t>(getDstPtr()) : 0;
      params.size            = isFinal ? groupCount : numBins;
      params.groupCount      = isFinal ? 1 : groupCount;
      params.smoothingWeight = smoothingWeight;

      engine->submitKernel(engine->getPipeline(getReducePipelineDesc(isFinal)), &params, params.groupCount);
    }
  }

  // -----------------------------------------------------------------------------------------------
  // VulkanImageCopy
  // -----------------------------------------------------------------------------------------------

  namespace
  {
    struct ImageCopyParams
    {
      VulkanImage src;
      VulkanImage dst;
      int32_t H, W;
    };
  }

  void VulkanImageCopy::finalize()
  {
    engine->waitPipeline(engine->getPipeline(getPipelineDesc()));
  }

  VulkanPipelineDesc VulkanImageCopy::getPipelineDesc() const
  {
    VulkanPipelineDesc pipelineDesc;
    pipelineDesc.shader         = &vkshaders::imageCopy;
    pipelineDesc.paramsByteSize = sizeof(ImageCopyParams);
    return pipelineDesc;
  }

  void VulkanImageCopy::submitKernels(const Ref<CancellationToken>& ct)
  {
    check();
    if (src->getC() != dst->getC())
      throw std::invalid_argument("image copy source and destination channel counts do not match");
    if (src->isTexture() || dst->isTexture())
      throw std::invalid_argument("image copy supports only buffers");

    ImageCopyParams params{};
    params.src = VulkanEngine::toVulkanImage(src.get());
    params.dst = VulkanEngine::toVulkanImage(dst.get());
    params.H   = dst->getH();
    params.W   = dst->getW();

    engine->submitKernel(engine->getPipeline(getPipelineDesc()), &params, ceil_div(params.W, 8), ceil_div(params.H, 8));
  }

OIDN_NAMESPACE_END
