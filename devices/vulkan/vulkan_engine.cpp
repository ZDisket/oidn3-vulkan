// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0

#include "vulkan_engine.h"
#include "vulkan_buffer.h"
#include "vulkan_texture.h"
#include "vulkan_semaphore.h"
#include "vulkan_ops.h"
#include "vulkan_coopmat.h"
#include <algorithm>
#include <cstring>
#include <iomanip>
#include <iostream>

OIDN_NAMESPACE_BEGIN

  VulkanEngine::VulkanEngine(VulkanDevice* device, VkQueue queue, uint32_t queueFamilyIndex)
    : device(device),
      vk(device->getFunctions()),
      vkDevice(device->getHandle()),
      queue(queue)
  {
    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = queueFamilyIndex;
    checkVkResult(vk.vkCreateCommandPool(vkDevice, &poolInfo, nullptr, &commandPool),
                  "failed to create a Vulkan command pool");

    VkPipelineCacheCreateInfo cacheInfo{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    vk.vkCreatePipelineCache(vkDevice, &cacheInfo, nullptr, &pipelineCache); // optional

    profiling = getEnvVarOrDefault("OIDN_VULKAN_PROFILE", 0) != 0;
  }

  VulkanEngine::~VulkanEngine()
  {
    try
    {
      wait();
    }
    catch (...) {}

    if (profiling)
      printProfile();

    for (const auto& submission : available)
    {
      vk.vkDestroyFence(vkDevice, submission->fence, nullptr);
      if (submission->queryPool)
        vk.vkDestroyQueryPool(vkDevice, submission->queryPool, nullptr);
    }
    for (const VulkanMemory& memory : availableStaging)
      destroyMemory(memory);

    for (VkDescriptorPool pool : descriptorPools)
      vk.vkDestroyDescriptorPool(vkDevice, pool, nullptr);
    for (const auto& item : pipelines)
    {
      try
      {
        waitPipeline(item.second.get());
      }
      catch (...) {}
      vk.vkDestroyPipeline(vkDevice, item.second->pipeline, nullptr);
      vk.vkDestroyPipelineLayout(vkDevice, item.second->layout, nullptr);
      if (item.second->setLayout)
        vk.vkDestroyDescriptorSetLayout(vkDevice, item.second->setLayout, nullptr);
    }
    if (pipelineCache)
      vk.vkDestroyPipelineCache(vkDevice, pipelineCache, nullptr);
    if (commandPool)
      vk.vkDestroyCommandPool(vkDevice, commandPool, nullptr);
  }

  // -----------------------------------------------------------------------------------------------
  // Submission
  // -----------------------------------------------------------------------------------------------

  VulkanEngine::Submission& VulkanEngine::getSubmission()
  {
    if (current)
      return *current;

    // Reuse a completed submission
    while (!submitted.empty() &&
           vk.vkWaitForFences(vkDevice, 1, &submitted.front()->fence, VK_TRUE, 0) == VK_SUCCESS)
    {
      auto submission = std::move(submitted.front());
      submitted.erase(submitted.begin());
      complete(*submission);
      available.push_back(std::move(submission));
    }

    std::unique_ptr<Submission> submission;
    if (!available.empty())
    {
      submission = std::move(available.back());
      available.pop_back();
    }
    else
    {
      submission.reset(new Submission);

      VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
      checkVkResult(vk.vkCreateFence(vkDevice, &fenceInfo, nullptr, &submission->fence),
                    "failed to create a Vulkan fence");

      VkCommandBufferAllocateInfo allocInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
      allocInfo.commandPool        = commandPool;
      allocInfo.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      allocInfo.commandBufferCount = 1;
      const VkResult result = vk.vkAllocateCommandBuffers(vkDevice, &allocInfo, &submission->commandBuffer);
      if (result != VK_SUCCESS)
      {
        vk.vkDestroyFence(vkDevice, submission->fence, nullptr);
        checkVkResult(result, "failed to allocate a Vulkan command buffer");
      }
    }

    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    checkVkResult(vk.vkBeginCommandBuffer(submission->commandBuffer, &beginInfo),
                  "failed to begin a Vulkan command buffer");
    if (profiling)
    {
      if (!submission->queryPool)
      {
        VkQueryPoolCreateInfo queryInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        queryInfo.queryType  = VK_QUERY_TYPE_TIMESTAMP;
        queryInfo.queryCount = maxQueries;
        checkVkResult(vk.vkCreateQueryPool(vkDevice, &queryInfo, nullptr, &submission->queryPool),
                      "failed to create a Vulkan query pool");
      }
      vk.vkCmdResetQueryPool(submission->commandBuffer, submission->queryPool, 0, maxQueries);
      vk.vkCmdWriteTimestamp(submission->commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             submission->queryPool, 0);
    }
    current = std::move(submission);
    return *current;
  }

  VkCommandBuffer VulkanEngine::getCommandBuffer()
  {
    return appCommandBuffer ? appCommandBuffer : getSubmission().commandBuffer;
  }

  // Every command waits for all previous ones, including those of the earlier submissions
  void VulkanEngine::submitBarrier(VkCommandBuffer commandBuffer)
  {
    constexpr VkPipelineStageFlags stages =
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;

    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT |
                            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vk.vkCmdPipelineBarrier(commandBuffer, stages, stages, 0, 1, &barrier, 0, nullptr, 0, nullptr);
  }

  void VulkanEngine::submit(const std::vector<VkSemaphore>& signalSemaphores,
                            const std::vector<uint64_t>& signalValues)
  {
    if (!current && waitSemaphores.empty() && signalSemaphores.empty())
      return;
    Submission& submission = getSubmission();

    // Make the results of the commands visible to the host
    if (!submission.callbacks.empty())
    {
      VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
      vk.vkCmdPipelineBarrier(submission.commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                              VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    }
    checkVkResult(vk.vkEndCommandBuffer(submission.commandBuffer), "failed to end a Vulkan command buffer");

    const std::vector<VkPipelineStageFlags> waitStages(waitSemaphores.size(),
                                                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);

    // The values are ignored for binary semaphores
    VkTimelineSemaphoreSubmitInfo timelineInfo{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    timelineInfo.waitSemaphoreValueCount   = uint32_t(waitValues.size());
    timelineInfo.pWaitSemaphoreValues      = waitValues.data();
    timelineInfo.signalSemaphoreValueCount = uint32_t(signalValues.size());
    timelineInfo.pSignalSemaphoreValues    = signalValues.data();

    VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    if (!waitSemaphores.empty() || !signalSemaphores.empty())
      submitInfo.pNext = &timelineInfo;
    submitInfo.waitSemaphoreCount   = uint32_t(waitSemaphores.size());
    submitInfo.pWaitSemaphores      = waitSemaphores.data();
    submitInfo.pWaitDstStageMask    = waitStages.data();
    submitInfo.commandBufferCount   = 1;
    submitInfo.pCommandBuffers      = &submission.commandBuffer;
    submitInfo.signalSemaphoreCount = uint32_t(signalSemaphores.size());
    submitInfo.pSignalSemaphores    = signalSemaphores.data();

    const VkResult result = vk.vkQueueSubmit(queue, 1, &submitInfo, submission.fence);
    waitSemaphores.clear();
    waitValues.clear();
    if (result != VK_SUCCESS)
    {
      complete(submission);
      available.push_back(std::move(current));
      checkVkResult(result, "failed to submit a Vulkan command buffer");
    }
    submitted.push_back(std::move(current));
  }

  void VulkanEngine::collectProfile(Submission& submission)
  {
    if (submission.kernels.empty())
      return;
    std::vector<uint64_t> times(submission.kernels.size() + 1);
    if (vk.vkGetQueryPoolResults(vkDevice, submission.queryPool, 0, uint32_t(times.size()),
                                 times.size() * sizeof(uint64_t), times.data(), sizeof(uint64_t),
                                 VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
    {
      for (size_t i = 0; i < submission.kernels.size(); ++i)
      {
        std::vector<double>& samples = profile[submission.kernels[i]];
        if (samples.empty())
          profileOrder.push_back(submission.kernels[i]);
        samples.push_back(double(times[i + 1] - times[i]) * device->getLimits().timestampPeriod * 1e-6);
      }
    }
    submission.kernels.clear();
  }

  void VulkanEngine::printProfile() const
  {
    std::cout << "GPU times of the Vulkan kernels (median ms, count):" << std::endl;
    double total = 0;
    for (const std::string& name : profileOrder)
    {
      std::vector<double> samples = profile.at(name);
      std::nth_element(samples.begin(), samples.begin() + samples.size() / 2, samples.end());
      const double median = samples[samples.size() / 2];
      total += median;
      std::cout << "  " << std::fixed << std::setprecision(4) << median << "  " << std::setw(5) << samples.size()
                << "  " << name << std::endl;
    }
    std::cout << "  " << total << "  total" << std::endl;
  }

  // Releases the resources of a submission, whose commands are completed
  void VulkanEngine::complete(Submission& submission)
  {
    vk.vkResetFences(vkDevice, 1, &submission.fence);
    if (profiling)
      collectProfile(submission);

    std::vector<std::function<void()>> callbacks = std::move(submission.callbacks);
    submission.callbacks.clear();
    for (auto& callback : callbacks)
      callback();

    for (const VulkanMemory& memory : submission.staging)
    {
      if (memory.byteSize == stagingBlockByteSize && availableStaging.size() < 4)
        availableStaging.push_back(memory);
      else
        destroyMemory(memory);
    }
    submission.staging.clear();
    submission.stagingByteOffset = 0;
  }

  void VulkanEngine::flush()
  {
    submit();
  }

  void VulkanEngine::wait()
  {
    submit();

    while (!submitted.empty())
    {
      auto submission = std::move(submitted.front());
      submitted.erase(submitted.begin());
      const VkResult result = vk.vkWaitForFences(vkDevice, 1, &submission->fence, VK_TRUE, UINT64_MAX);
      complete(*submission);
      available.push_back(std::move(submission));
      checkVkResult(result, "failed to wait for the Vulkan commands");
    }
  }

  void VulkanEngine::beginRecord(VkCommandBuffer commandBuffer)
  {
    // The command buffer may be executed on another queue, so everything it may depend on (e.g. the
    // uploads of the weights) must be completed
    wait();
    appCommandBuffer = commandBuffer;
  }

  void VulkanEngine::endRecord()
  {
    appCommandBuffer = VK_NULL_HANDLE;
    wait(); // for the uploads done during the recording, if any
  }

  void VulkanEngine::defer(std::function<void()>&& f)
  {
    if (current)
      current->callbacks.push_back(std::move(f));
    else if (!submitted.empty())
      submitted.back()->callbacks.push_back(std::move(f));
    else
      f();
  }

  void VulkanEngine::submitHostFunc(std::function<void()>&& f, const Ref<CancellationToken>& ct)
  {
    // Not reachable by the filters, as progress monitoring is not supported by the device
    if (appCommandBuffer)
      throw Exception(Error::InvalidOperation, "host functions cannot be recorded into a command buffer");
    wait();
    f();
  }

  // -----------------------------------------------------------------------------------------------
  // Memory
  // -----------------------------------------------------------------------------------------------

  VulkanMemory VulkanEngine::allocMemory(size_t byteSize)
  {
    const size_t allocByteSize = round_up(max(byteSize, size_t(1)), memoryAlignment);
    if (byteSize > device->getMaxAllocationSize())
      throw Exception(Error::OutOfMemory, "the buffer is larger than the maximum allocation size of the device");

    VulkanMemory result;
    result.byteSize = byteSize;

    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size  = allocByteSize;
    bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                       VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    checkVkResult(vk.vkCreateBuffer(vkDevice, &bufferInfo, nullptr, &result.buffer),
                  "failed to create a Vulkan buffer");
    try
    {
      VkMemoryRequirements reqs;
      vk.vkGetBufferMemoryRequirements(vkDevice, result.buffer, &reqs);

      VkMemoryAllocateFlagsInfo flagsInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
      flagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
      VkMemoryAllocateInfo allocInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flagsInfo};
      allocInfo.allocationSize = reqs.size;
      const int type = device->findMemoryType(reqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
                                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
      if (type < 0)
        throw Exception(Error::OutOfMemory, "no suitable Vulkan memory type");
      allocInfo.memoryTypeIndex = uint32_t(type);
      checkVkResult(vk.vkAllocateMemory(vkDevice, &allocInfo, nullptr, &result.memory),
                    "failed to allocate Vulkan memory");
      checkVkResult(vk.vkBindBufferMemory(vkDevice, result.buffer, result.memory, 0),
                    "failed to bind Vulkan memory");

      VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
      addressInfo.buffer = result.buffer;
      result.address = vk.vkGetBufferDeviceAddress(vkDevice, &addressInfo);
      registerBuffer(result.buffer, result.address, allocByteSize);
    }
    catch (...)
    {
      destroyMemory(result);
      throw;
    }
    return result;
  }

  VulkanMemory VulkanEngine::importMemory(size_t byteSize, VkExternalMemoryHandleTypeFlagBits handleType,
                                          bool dedicated, const void* importInfo, uint32_t typeBits)
  {
    VulkanMemory result;
    result.byteSize = byteSize;

    VkExternalMemoryBufferCreateInfo externalInfo{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    externalInfo.handleTypes = handleType;
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &externalInfo};
    bufferInfo.size  = byteSize;
    bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    checkVkResult(vk.vkCreateBuffer(vkDevice, &bufferInfo, nullptr, &result.buffer),
                  "failed to create a Vulkan buffer");
    try
    {
      VkMemoryRequirements reqs;
      vk.vkGetBufferMemoryRequirements(vkDevice, result.buffer, &reqs);

      VkMemoryDedicatedAllocateInfo dedicatedInfo{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, importInfo};
      dedicatedInfo.buffer = result.buffer;
      VkMemoryAllocateFlagsInfo flagsInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
                                          dedicated ? &dedicatedInfo : importInfo};
      flagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
      VkMemoryAllocateInfo allocInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flagsInfo};
      allocInfo.allocationSize = reqs.size;
      const int type = device->findMemoryType(reqs.memoryTypeBits & typeBits, 0,
                                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      if (type < 0)
        throw Exception(Error::InvalidArgument, "the external memory is not supported by the device");
      allocInfo.memoryTypeIndex = uint32_t(type);
      if (vk.vkAllocateMemory(vkDevice, &allocInfo, nullptr, &result.memory) != VK_SUCCESS)
        throw Exception(Error::InvalidOperation, "failed to import external memory");
      if (vk.vkBindBufferMemory(vkDevice, result.buffer, result.memory, 0) != VK_SUCCESS)
        throw Exception(Error::InvalidOperation, "failed to bind external memory");

      VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
      addressInfo.buffer = result.buffer;
      result.address = vk.vkGetBufferDeviceAddress(vkDevice, &addressInfo);
      registerBuffer(result.buffer, result.address, byteSize);
    }
    catch (...)
    {
      destroyMemory(result);
      throw;
    }
    return result;
  }

  void VulkanEngine::destroyMemory(const VulkanMemory& memory)
  {
    if (memory.address)
      unregisterBuffer(memory.address);
    if (memory.buffer)
      vk.vkDestroyBuffer(vkDevice, memory.buffer, nullptr);
    if (memory.memory)
      vk.vkFreeMemory(vkDevice, memory.memory, nullptr);
  }

  void VulkanEngine::freeMemory(const VulkanMemory& memory)
  {
    // The handle of the buffer may be reused
    releaseDescriptorSets([&](const DescriptorSetKey& key)
                          { return memory.buffer && std::get<2>(key) == memory.buffer; });
    if (memory.buffer)
      defer([this, memory]() { destroyMemory(memory); });
  }

  void VulkanEngine::registerBuffer(VkBuffer buffer, VkDeviceAddress address, size_t byteSize)
  {
    auto it = buffers.emplace(address, RegisteredBuffer{buffer, 0, 0}).first;
    it->second.byteSize = max(it->second.byteSize, byteSize);
    it->second.count++;
  }

  void VulkanEngine::unregisterBuffer(VkDeviceAddress address)
  {
    auto it = buffers.find(address);
    if (it != buffers.end() && --it->second.count == 0)
      buffers.erase(it);
  }

  std::pair<VkBuffer, size_t> VulkanEngine::findBuffer(const void* ptr, size_t byteSize) const
  {
    const VkDeviceAddress address = reinterpret_cast<uintptr_t>(ptr);
    auto it = buffers.upper_bound(address);
    if (it == buffers.begin())
      return {VK_NULL_HANDLE, 0};
    --it;
    const size_t byteOffset = size_t(address - it->first);
    if (!isRangeValid(byteOffset, byteSize, it->second.byteSize))
      return {VK_NULL_HANDLE, 0};
    return {it->second.buffer, byteOffset};
  }

  VulkanMemory VulkanEngine::allocStagingBlock(size_t byteSize)
  {
    VulkanMemory result;
    result.byteSize = byteSize;

    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size  = byteSize;
    bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    checkVkResult(vk.vkCreateBuffer(vkDevice, &bufferInfo, nullptr, &result.buffer),
                  "failed to create a Vulkan buffer");
    try
    {
      VkMemoryRequirements reqs;
      vk.vkGetBufferMemoryRequirements(vkDevice, result.buffer, &reqs);

      // Cached memory is much faster to read, and system memory is preferred to video memory
      VkMemoryAllocateInfo allocInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
      allocInfo.allocationSize = reqs.size;
      const int type = device->findMemoryType(reqs.memoryTypeBits,
                                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                              VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      if (type < 0)
        throw Exception(Error::OutOfMemory, "no suitable Vulkan memory type");
      allocInfo.memoryTypeIndex = uint32_t(type);
      checkVkResult(vk.vkAllocateMemory(vkDevice, &allocInfo, nullptr, &result.memory),
                    "failed to allocate Vulkan staging memory");
      checkVkResult(vk.vkBindBufferMemory(vkDevice, result.buffer, result.memory, 0),
                    "failed to bind Vulkan memory");
      checkVkResult(vk.vkMapMemory(vkDevice, result.memory, 0, VK_WHOLE_SIZE, 0, &result.hostPtr),
                    "failed to map Vulkan memory");
    }
    catch (...)
    {
      destroyMemory(result);
      throw;
    }
    return result;
  }

  // Allocates staging memory for the open submission
  void* VulkanEngine::allocStaging(size_t byteSize, VkBuffer& buffer, size_t& byteOffset)
  {
    Submission& submission = getSubmission();
    submission.stagingByteOffset = round_up(submission.stagingByteOffset, size_t(16));

    if (submission.staging.empty() ||
        !isRangeValid(submission.stagingByteOffset, byteSize, submission.staging.back().byteSize))
    {
      if (byteSize <= stagingBlockByteSize && !availableStaging.empty())
      {
        submission.staging.push_back(availableStaging.back());
        availableStaging.pop_back();
      }
      else
        submission.staging.push_back(allocStagingBlock(max(byteSize, size_t(stagingBlockByteSize))));
      submission.stagingByteOffset = 0;
    }

    const VulkanMemory& memory = submission.staging.back();
    buffer     = memory.buffer;
    byteOffset = submission.stagingByteOffset;
    submission.stagingByteOffset += byteSize;
    return static_cast<char*>(memory.hostPtr) + byteOffset;
  }

  void VulkanEngine::submitWrite(VkBuffer dst, size_t dstByteOffset, const void* srcHostPtr, size_t byteSize)
  {
    if (byteSize == 0)
      return;

    VkBuffer staging;
    VkBufferCopy region{};
    size_t stagingByteOffset;
    std::memcpy(allocStaging(byteSize, staging, stagingByteOffset), srcHostPtr, byteSize);
    region.srcOffset = stagingByteOffset;
    region.dstOffset = dstByteOffset;
    region.size      = byteSize;
    submitBarrier(getSubmission().commandBuffer);
    vk.vkCmdCopyBuffer(getSubmission().commandBuffer, staging, dst, 1, &region);
  }

  void VulkanEngine::submitRead(void* dstHostPtr, VkBuffer src, size_t srcByteOffset, size_t byteSize)
  {
    if (byteSize == 0)
      return;

    VkBuffer staging;
    VkBufferCopy region{};
    size_t stagingByteOffset;
    const void* stagingPtr = allocStaging(byteSize, staging, stagingByteOffset);
    region.srcOffset = srcByteOffset;
    region.dstOffset = stagingByteOffset;
    region.size      = byteSize;
    submitBarrier(getSubmission().commandBuffer);
    vk.vkCmdCopyBuffer(getSubmission().commandBuffer, src, staging, 1, &region);
    getSubmission().callbacks.push_back([=]() { std::memcpy(dstHostPtr, stagingPtr, byteSize); });
  }

  void VulkanEngine::submitUpdate(VkBuffer dst, size_t dstByteOffset, const void* src, size_t byteSize)
  {
    VkCommandBuffer commandBuffer = getCommandBuffer();
    submitBarrier(commandBuffer);
    vk.vkCmdUpdateBuffer(commandBuffer, dst, dstByteOffset, byteSize, src);
  }

  void VulkanEngine::submitImageAcquire(VkImage image)
  {
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.dstAccessMask       = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    barrier.oldLayout           = VK_IMAGE_LAYOUT_GENERAL;
    barrier.newLayout           = VK_IMAGE_LAYOUT_GENERAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
    barrier.dstQueueFamilyIndex = device->getQueueFamilyIndex();
    barrier.image               = image;
    barrier.subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vk.vkCmdPipelineBarrier(getSubmission().commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
  }

  void VulkanEngine::submitUSMCopy(void* dstPtr, const void* srcPtr, size_t byteSize)
  {
    const auto src = findBuffer(srcPtr, byteSize);
    const auto dst = findBuffer(dstPtr, byteSize);
    if (src.first && !dst.first)
      submitRead(dstPtr, src.first, src.second, byteSize);
    else if (dst.first && !src.first)
      submitWrite(dst.first, dst.second, srcPtr, byteSize);
    else
      throw std::invalid_argument("unsupported memory copy");
  }

  void VulkanEngine::usmCopy(void* dstPtr, const void* srcPtr, size_t byteSize)
  {
    submitUSMCopy(dstPtr, srcPtr, byteSize);
    wait();
  }

  void VulkanEngine::submitMemset(void* ptr, int value, size_t byteSize)
  {
    if (byteSize == 0)
      return;
    const auto dst = findBuffer(ptr, byteSize);
    if (!dst.first || dst.second % 4 != 0 || byteSize % 4 != 0)
      throw std::invalid_argument("invalid device memory region");

    VkCommandBuffer commandBuffer = getCommandBuffer();
    submitBarrier(commandBuffer);
    vk.vkCmdFillBuffer(commandBuffer, dst.first, dst.second, byteSize, uint32_t(value & 0xff) * 0x01010101u);
  }

  // -----------------------------------------------------------------------------------------------
  // Kernels
  // -----------------------------------------------------------------------------------------------

  const VulkanPipeline* VulkanEngine::getPipeline(const VulkanPipelineDesc& desc)
  {
    auto& entry = pipelines[std::make_tuple(desc.shader, desc.constants, desc.storageFormat)];
    if (entry)
      return entry.get();

    auto result = std::unique_ptr<VulkanPipeline>(new VulkanPipeline);
    result->numTextures    = desc.numTextures;
    result->hasUniformBuffer = desc.hasUniformBuffer;
    result->paramsByteSize = uint32_t(desc.paramsByteSize);
    result->textureType    = desc.storageFormat != VK_FORMAT_UNDEFINED ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                                       : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;

    try
    {
      if (desc.numTextures > int(uniformBinding))
        throw std::logic_error("too many kernel textures");
      if (desc.paramsByteSize > 128 || desc.paramsByteSize % 4 != 0)
        throw std::logic_error("invalid size of kernel parameters");

      if (desc.numTextures > 0 || desc.hasUniformBuffer)
      {
        std::vector<VkDescriptorSetLayoutBinding> bindings(desc.numTextures);
        for (int i = 0; i < desc.numTextures; ++i)
        {
          bindings[i].binding         = uint32_t(i);
          bindings[i].descriptorType  = result->textureType;
          bindings[i].descriptorCount = 1;
          bindings[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        if (desc.hasUniformBuffer)
          bindings.push_back({uniformBinding, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                              VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        VkDescriptorSetLayoutCreateInfo setLayoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        setLayoutInfo.bindingCount = uint32_t(bindings.size());
        setLayoutInfo.pBindings    = bindings.data();
        checkVkResult(vk.vkCreateDescriptorSetLayout(vkDevice, &setLayoutInfo, nullptr, &result->setLayout),
                      "failed to create a Vulkan descriptor set layout");
      }

      VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, result->paramsByteSize};
      VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
      layoutInfo.setLayoutCount         = result->setLayout ? 1 : 0;
      layoutInfo.pSetLayouts            = &result->setLayout;
      layoutInfo.pushConstantRangeCount = desc.paramsByteSize > 0 ? 1 : 0;
      layoutInfo.pPushConstantRanges    = &range;
      checkVkResult(vk.vkCreatePipelineLayout(vkDevice, &layoutInfo, nullptr, &result->layout),
                    "failed to create a Vulkan pipeline layout");

      std::vector<uint32_t> code;
      if (desc.storageFormat != VK_FORMAT_UNDEFINED)
        code = VulkanTexture::patchStorageFormat(*desc.shader, desc.storageFormat);

      // Only this may take long, and the pipeline cache is synchronized
      const VkPipelineLayout layout = result->layout;
      result->pendingPipeline = std::async(std::launch::async, [this, desc, code, layout]()
                                           { return createPipeline(desc, code, layout); });
    }
    catch (...)
    {
      if (result->layout)
        vk.vkDestroyPipelineLayout(vkDevice, result->layout, nullptr);
      if (result->setLayout)
        vk.vkDestroyDescriptorSetLayout(vkDevice, result->setLayout, nullptr);
      pipelines.erase(std::make_tuple(desc.shader, desc.constants, desc.storageFormat));
      throw;
    }

    if (profiling)
    {
      result->name = desc.shader->name;
      for (uint32_t c : desc.constants)
        result->name += " " + std::to_string(c);
    }
    entry = std::move(result);
    return entry.get();
  }

  VkPipeline VulkanEngine::createPipeline(const VulkanPipelineDesc& desc, const std::vector<uint32_t>& code,
                                          VkPipelineLayout layout) const
  {
    VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    moduleInfo.codeSize = code.empty() ? desc.shader->codeByteSize : code.size() * sizeof(uint32_t);
    moduleInfo.pCode    = code.empty() ? desc.shader->code : code.data();
    VkShaderModule module = VK_NULL_HANDLE;
    checkVkResult(vk.vkCreateShaderModule(vkDevice, &moduleInfo, nullptr, &module),
                  "failed to create a Vulkan shader module");

    std::vector<VkSpecializationMapEntry> entries(desc.constants.size());
    for (size_t i = 0; i < entries.size(); ++i)
      entries[i] = {uint32_t(i), uint32_t(i * sizeof(uint32_t)), sizeof(uint32_t)};
    VkSpecializationInfo specInfo{};
    specInfo.mapEntryCount = uint32_t(entries.size());
    specInfo.pMapEntries   = entries.data();
    specInfo.dataSize      = desc.constants.size() * sizeof(uint32_t);
    specInfo.pData         = desc.constants.data();

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroupInfo{
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    subgroupInfo.requiredSubgroupSize = uint32_t(desc.requiredSubgroupSize);

    VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipelineInfo.stage.sType               = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipelineInfo.stage.stage               = VK_SHADER_STAGE_COMPUTE_BIT;
    pipelineInfo.stage.module              = module;
    pipelineInfo.stage.pName               = "main";
    pipelineInfo.stage.pSpecializationInfo = &specInfo;
    if (desc.requiredSubgroupSize > 0)
      pipelineInfo.stage.pNext = &subgroupInfo;
    if (desc.requireFullSubgroups)
      pipelineInfo.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    pipelineInfo.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult result = vk.vkCreateComputePipelines(vkDevice, pipelineCache, 1, &pipelineInfo, nullptr,
                                                        &pipeline);
    vk.vkDestroyShaderModule(vkDevice, module, nullptr);
    checkVkResult(result, "failed to create a Vulkan compute pipeline");
    return pipeline;
  }

  bool VulkanEngine::isCoopMatDirect(bool isFloat16)
  {
    if (!device->getCoopMatConfig().probeDirect || device->getConvPath() != VulkanConvPath::CoopMat)
      return false;
    int& result = coopMatDirect[isFloat16];
    if (result < 0)
      result = probeCoopMatDirect(this, isFloat16, isFloat16 ? nullptr : &fastPackHalf);
    return result != 0;
  }

  bool VulkanEngine::isFastModeEnabled()
  {
    return device->isFastModeAllowed() && device->isFloat16InputEnabled() &&
           device->getCoopMatConfig().hasFloat16 && isCoopMatDirect() && isCoopMatDirect(true);
  }

  void VulkanEngine::waitPipelines()
  {
    // Those which failed before do not matter, unless they are used again
    for (const auto& item : pipelines)
      if (item.second->pendingPipeline.valid())
        waitPipeline(item.second.get());
  }

  void VulkanEngine::waitPipeline(const VulkanPipeline* pipeline)
  {
    if (pipeline->pendingPipeline.valid())
      pipeline->pipeline = pipeline->pendingPipeline.get();
    if (!pipeline->pipeline)
      throw std::logic_error("the Vulkan pipeline could not be created");
  }

  VkDescriptorSet VulkanEngine::getDescriptorSet(const VulkanPipeline* pipeline,
                                                 const std::vector<const VulkanTexture*>& textures,
                                                 const VkDescriptorBufferInfo& uniformBuffer)
  {
    const DescriptorSetKey key{pipeline->setLayout, textures, uniformBuffer.buffer, uniformBuffer.offset};
    auto it = descriptorSets.find(key);
    if (it != descriptorSets.end())
      return it->second.set;

    // Allocate from the last pool, or a new one if it is full
    DescriptorSet result{};
    VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts        = &pipeline->setLayout;
    for (auto pool = descriptorPools.rbegin(); pool != descriptorPools.rend() && !result.set; ++pool)
    {
      allocInfo.descriptorPool = result.pool = *pool;
      if (vk.vkAllocateDescriptorSets(vkDevice, &allocInfo, &result.set) != VK_SUCCESS)
        result.set = VK_NULL_HANDLE;
    }
    if (!result.set)
    {
      constexpr uint32_t maxSets = 64;
      const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, maxSets * 4},
                                            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, maxSets},
                                            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, maxSets}};
      VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
      poolInfo.flags         = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
      poolInfo.maxSets       = maxSets;
      poolInfo.poolSizeCount = 3;
      poolInfo.pPoolSizes    = sizes;
      checkVkResult(vk.vkCreateDescriptorPool(vkDevice, &poolInfo, nullptr, &result.pool),
                    "failed to create a Vulkan descriptor pool");
      descriptorPools.push_back(result.pool);
      allocInfo.descriptorPool = result.pool;
      checkVkResult(vk.vkAllocateDescriptorSets(vkDevice, &allocInfo, &result.set),
                    "failed to allocate a Vulkan descriptor set");
    }

    std::vector<VkDescriptorImageInfo> infos(textures.size());
    std::vector<VkWriteDescriptorSet> writes(textures.size(), {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET});
    for (size_t i = 0; i < textures.size(); ++i)
    {
      infos[i].imageView   = textures[i]->getView();
      infos[i].imageLayout = pipeline->textureType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                               ? VK_IMAGE_LAYOUT_GENERAL : textures[i]->getReadLayout();
      writes[i].dstSet          = result.set;
      writes[i].dstBinding      = uint32_t(i);
      writes[i].descriptorCount = 1;
      writes[i].descriptorType  = pipeline->textureType;
      writes[i].pImageInfo      = &infos[i];
    }
    if (pipeline->hasUniformBuffer)
    {
      VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      write.dstSet          = result.set;
      write.dstBinding      = uniformBinding;
      write.descriptorCount = 1;
      write.descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
      write.pBufferInfo     = &uniformBuffer;
      writes.push_back(write);
    }
    vk.vkUpdateDescriptorSets(vkDevice, uint32_t(writes.size()), writes.data(), 0, nullptr);

    descriptorSets[key] = result;
    return result.set;
  }

  template<typename F>
  void VulkanEngine::releaseDescriptorSets(const F& isUsed)
  {
    for (auto it = descriptorSets.begin(); it != descriptorSets.end();)
    {
      if (isUsed(it->first))
      {
        const DescriptorSet set = it->second;
        defer([this, set]() { vk.vkFreeDescriptorSets(vkDevice, set.pool, 1, &set.set); });
        it = descriptorSets.erase(it);
      }
      else
        ++it;
    }
  }

  void VulkanEngine::releaseTexture(const VulkanTexture* texture)
  {
    releaseDescriptorSets([&](const DescriptorSetKey& key)
    {
      const auto& textures = std::get<1>(key);
      return std::find(textures.begin(), textures.end(), texture) != textures.end();
    });
  }

  void VulkanEngine::submitKernel(const VulkanPipeline* pipeline, const void* params,
                                  int groupCountW, int groupCountH,
                                  std::initializer_list<const Image*> images,
                                  const Buffer* uniformBuffer)
  {
    if (groupCountW <= 0 || groupCountH <= 0)
      return;

    waitPipeline(pipeline);
    VkCommandBuffer commandBuffer = getCommandBuffer();
    submitBarrier(commandBuffer);
    vk.vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->pipeline);

    if (pipeline->setLayout)
    {
      std::vector<const VulkanTexture*> textures;
      if (pipeline->numTextures > 0)
      {
        if (int(images.size()) != pipeline->numTextures)
          throw std::logic_error("invalid number of kernel textures");
        for (const Image* image : images)
        {
          const Image* bound = image ? image : *images.begin();
          if (!bound || !bound->isTexture())
            throw std::logic_error("invalid kernel texture");
          textures.push_back(static_cast<const VulkanTexture*>(bound->getTexture()));
        }
      }

      VkDescriptorBufferInfo uniformInfo{};
      if (pipeline->hasUniformBuffer)
      {
        if (!uniformBuffer || uniformBuffer->getByteSize() > maxUniformByteSize)
          throw std::logic_error("invalid kernel uniform buffer");
        const VulkanBuffer* buffer = static_cast<const VulkanBuffer*>(uniformBuffer);
        uniformInfo = {buffer->getHandle(), buffer->getHandleByteOffset(), buffer->getByteSize()};
      }

      const VkDescriptorSet set = getDescriptorSet(pipeline, textures, uniformInfo);
      vk.vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->layout,
                                 0, 1, &set, 0, nullptr);
    }

    if (pipeline->paramsByteSize > 0)
      vk.vkCmdPushConstants(commandBuffer, pipeline->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                            pipeline->paramsByteSize, params);
    vk.vkCmdDispatch(commandBuffer, uint32_t(groupCountW), uint32_t(groupCountH), 1);

    if (profiling && !appCommandBuffer && current->kernels.size() + 1 < maxQueries)
    {
      current->kernels.push_back(pipeline->name + " [" + std::to_string(groupCountW) + "x" +
                                 std::to_string(groupCountH) + "]");
      vk.vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, current->queryPool,
                             uint32_t(current->kernels.size()));
    }
  }

  VulkanImage VulkanEngine::toVulkanImage(const Image* image)
  {
    VulkanImage result{};
    if (!image || !*image)
      return result;

    result.flags = uint32_t(image->getC());
    if (image->isTexture())
    {
      const TextureAccessor<ImageAccess::Read> acc = *image;
      result.ptr[0] = uint32_t(acc.wBegin);
      result.ptr[1] = uint32_t(acc.hBegin);
    }
    else
    {
      const uint64_t ptr = reinterpret_cast<uintptr_t>(image->getPtr());
      result.ptr[0]      = uint32_t(ptr) & ~3u;
      result.ptr[1]      = uint32_t(ptr >> 32);
      result.byteOffset  = uint32_t(ptr & 3);
      result.hByteStride = uint32_t(image->getDesc().hByteStride);
      result.wByteStride = uint32_t(image->getDesc().wByteStride);
      if (image->getDataType() == DataType::Float16)
        result.flags |= 8; // IMAGE_HALF
    }
    return result;
  }

  // -----------------------------------------------------------------------------------------------
  // Objects
  // -----------------------------------------------------------------------------------------------

  Ref<Heap> VulkanEngine::newHeap(size_t byteSize, Storage storage)
  {
    return makeRef<VulkanHeap>(this, byteSize, storage);
  }

  Ref<Buffer> VulkanEngine::newBuffer(size_t byteSize, Storage storage)
  {
    return makeRef<VulkanBuffer>(this, byteSize, storage);
  }

  Ref<Buffer> VulkanEngine::newBuffer(void* ptr, size_t byteSize)
  {
    // Only the memory of the existing buffers has pointers
    const auto found = findBuffer(ptr, byteSize);
    if (!found.first)
      throw Exception(Error::InvalidArgument, "the pointer is not in the memory of a buffer of the device");
    return makeRef<VulkanBuffer>(this, found.first, found.second, byteSize);
  }

  Ref<Buffer> VulkanEngine::newBuffer(const Ref<Arena>& arena, size_t byteSize, size_t byteOffset)
  {
    return makeRef<VulkanBuffer>(arena, byteSize, byteOffset);
  }

  Ref<Buffer> VulkanEngine::newNativeBuffer(void* handle)
  {
    throw Exception(Error::InvalidArgument, "creating a shared buffer from a Vulkan buffer needs its size");
  }

  Ref<Buffer> VulkanEngine::newNativeBuffer(void* handle, size_t byteSize)
  {
  #if VK_USE_64_BIT_PTR_DEFINES
    return makeRef<VulkanBuffer>(this, static_cast<VkBuffer>(handle), 0, byteSize);
  #else
    #error "Vulkan handles must be pointers"
  #endif
  }

  Ref<Buffer> VulkanEngine::newExternalBuffer(ExternalMemoryTypeFlags fdType, int fd, size_t byteSize)
  {
    return makeRef<VulkanBuffer>(this, fdType, fd, byteSize);
  }

  Ref<Buffer> VulkanEngine::newExternalBuffer(ExternalMemoryTypeFlags handleType,
                                              void* handle, const void* name, size_t byteSize)
  {
    return makeRef<VulkanBuffer>(this, handleType, handle, name, byteSize);
  }

  Ref<Texture> VulkanEngine::newNativeTexture(void* viewHandle, void* imageHandle, int format,
                                              size_t W, size_t H, int C)
  {
    return makeRef<VulkanTexture>(this, static_cast<VkImageView>(viewHandle),
                                  static_cast<VkImage>(imageHandle), VkFormat(format), W, H, C);
  }

  Ref<Texture> VulkanEngine::newExternalTexture(ExternalMemoryTypeFlags handleType, void* handle, const void* name,
                                                TextureFormat format, size_t W, size_t H, int C)
  {
    return makeRef<VulkanTexture>(this, handleType, handle, name, format, W, H, C);
  }

  Ref<Semaphore> VulkanEngine::newExternalSemaphore(ExternalSemaphoreTypeFlags fdType, int fd)
  {
    return makeRef<VulkanSemaphore>(this, fdType, fd);
  }

  Ref<Semaphore> VulkanEngine::newExternalSemaphore(ExternalSemaphoreTypeFlags handleType,
                                                    void* handle, const void* name)
  {
    return makeRef<VulkanSemaphore>(this, handleType, handle, name);
  }

  void VulkanEngine::submitSignalSemaphores(Semaphore* const* semaphores, const uint64_t* values,
                                            int numSemaphores)
  {
    if (numSemaphores == 0)
      return;
    std::vector<VkSemaphore> signalSemaphores;
    std::vector<uint64_t> signalValues;
    for (int i = 0; i < numSemaphores; ++i)
    {
      signalSemaphores.push_back(static_cast<const VulkanSemaphore*>(semaphores[i])->getHandle());
      signalValues.push_back(values ? values[i] : 0);
    }
    submit(signalSemaphores, signalValues);
  }

  void VulkanEngine::submitWaitSemaphores(Semaphore* const* semaphores, const uint64_t* values,
                                          const uint32_t* timeoutsMs, int numSemaphores)
  {
    // The previous commands do not wait for the semaphores. Waits on the device have no timeout.
    if (numSemaphores == 0)
      return;
    submit();
    for (int i = 0; i < numSemaphores; ++i)
    {
      waitSemaphores.push_back(static_cast<const VulkanSemaphore*>(semaphores[i])->getHandle());
      waitValues.push_back(values ? values[i] : 0);
    }
  }

  Ref<ConvBlock> VulkanEngine::newConvBlock(const ConvBlockDesc& desc)
  {
    return makeRef<VulkanConvBlock>(this, desc);
  }

  Ref<Autoexposure> VulkanEngine::newAutoexposure(const ImageDesc& srcDesc)
  {
    return makeRef<VulkanAutoexposure>(this, srcDesc);
  }

  Ref<InputEmbed> VulkanEngine::newInputEmbed(const InputEmbedDesc& desc)
  {
    return makeRef<VulkanInputEmbed>(this, desc);
  }

  Ref<InputPyramid> VulkanEngine::newInputPyramid(const InputPyramidDesc& desc)
  {
    return makeRef<VulkanInputPyramid>(this, desc);
  }

  Ref<OutputFilter> VulkanEngine::newOutputFilter(const OutputFilterDesc& desc)
  {
    return makeRef<VulkanOutputFilter>(this, desc);
  }

  Ref<Disocclusion> VulkanEngine::newDisocclusion(const DisocclusionDesc& desc)
  {
    return makeRef<VulkanDisocclusion>(this, desc);
  }

  Ref<ImageCopy> VulkanEngine::newImageCopy()
  {
    return makeRef<VulkanImageCopy>(this);
  }

OIDN_NAMESPACE_END
