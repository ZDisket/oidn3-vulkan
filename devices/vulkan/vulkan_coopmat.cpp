// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0

#include "vulkan_coopmat.h"
#include "vulkan_device.h"

OIDN_NAMESPACE_BEGIN

  bool probeCoopMatDirect(VulkanEngine* engine, bool isFloat16, bool* fastPackHalf)
  {
    const VulkanDevice* device = engine->getVulkanDevice();
    const int M = 16, N = 16, K = isFloat16 ? 16 : 32; // pixels, output and input channels

    // Different sums for all pixels, and all permutations of the elements
    std::vector<int8_t> weights(K * N), act(M * 32);
    std::vector<int8_t> orderedWeights(K * N);
    uint32_t seed = 1;
    const auto random = [&]()
    {
      seed = seed * 1664525 + 1013904223;
      return int8_t(seed >> 24);
    };
    for (int8_t& v : orderedWeights) v = random();
    for (int8_t& v : act) v = random();

    std::vector<half> halfWeights(K * N);
    for (int i = 0; i < K; ++i)
      for (int o = 0; o < N; ++o)
      {
        const int8_t v = orderedWeights[i * N + o];
        if (isFloat16) // the inputs are the output of another layer, so they are in the order of the columns
          halfWeights[getMatrixHalfWeightIndex(getMatrixColumn(i), getMatrixColumn(o))] = half(float(v));
        else
          weights[getMatrixWeightIndex(i, o)] = v;
      }

    Ref<Buffer> weightsBuffer = engine->newBuffer(isFloat16 ? halfWeights.size() * sizeof(half) : weights.size(),
                                                  Storage::Device);
    if (isFloat16)
      weightsBuffer->write(0, halfWeights.size() * sizeof(half), halfWeights.data());
    else
      weightsBuffer->write(0, weights.size(), weights.data());
    Ref<Buffer> actBuffer = engine->newBuffer(act.size(), Storage::Device);
    actBuffer->write(0, act.size(), act.data());
    std::vector<int32_t> dst(M * N + (isFloat16 ? 0 : 1));
    Ref<Buffer> dstBuffer = engine->newBuffer(dst.size() * sizeof(int32_t), Storage::Device);

    struct
    {
      VulkanPtr weights, act, dst;
    } params;
    params.weights = reinterpret_cast<uintptr_t>(weightsBuffer->getPtr());
    params.act     = reinterpret_cast<uintptr_t>(actBuffer->getPtr());
    params.dst     = reinterpret_cast<uintptr_t>(dstBuffer->getPtr());

    VulkanPipelineDesc pipelineDesc;
    pipelineDesc.shader = isFloat16 ? &vkshaders::coopmatProbeFloat16 : &vkshaders::coopmatProbe;
    pipelineDesc.paramsByteSize = sizeof(params);
    pipelineDesc.requireFullSubgroups = true;
    if (device->getCoopMatConfig().requireSubgroupSize)
      pipelineDesc.requiredSubgroupSize = device->getCoopMatConfig().subgroupSize;
    engine->submitKernel(engine->getPipeline(pipelineDesc), &params, 1);
    dstBuffer->read(0, dst.size() * sizeof(int32_t), dst.data());

    if (!isFloat16 && fastPackHalf)
      *fastPackHalf = (dst[M * N] == 1);

    for (int m = 0; m < M; ++m)
      for (int o = 0; o < N; ++o)
      {
        int32_t sum = 0;
        for (int i = 0; i < K; ++i)
          sum += int32_t(act[m * 32 + i]) * orderedWeights[i * N + o];
        if (dst[m * N + o] != sum)
          return false;
      }
    return true;
  }

OIDN_NAMESPACE_END
