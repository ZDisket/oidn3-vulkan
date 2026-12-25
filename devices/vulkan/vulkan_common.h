// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0 AND MIT

#pragma once

#include "core/device.h"

// The Vulkan loader is loaded at runtime, so the library neither links to it nor needs it to exist
#define VK_NO_PROTOTYPES
#if defined(_WIN32)
  #if !defined(WIN32_LEAN_AND_MEAN)
    #define WIN32_LEAN_AND_MEAN
  #endif
  #define VK_USE_PLATFORM_WIN32_KHR
#endif
#include <vulkan/vulkan.h>

OIDN_NAMESPACE_BEGIN

  #define OIDN_VK_GLOBAL_FUNCTIONS(X) \
    X(vkEnumerateInstanceVersion) \
    X(vkEnumerateInstanceExtensionProperties) \
    X(vkCreateInstance)

  #define OIDN_VK_INSTANCE_FUNCTIONS(X) \
    X(vkEnumeratePhysicalDevices) \
    X(vkGetPhysicalDeviceProperties) \
    X(vkGetPhysicalDeviceProperties2) \
    X(vkGetPhysicalDeviceFeatures2) \
    X(vkGetPhysicalDeviceMemoryProperties) \
    X(vkGetPhysicalDeviceQueueFamilyProperties) \
    X(vkGetPhysicalDeviceFormatProperties) \
    X(vkEnumerateDeviceExtensionProperties) \
    X(vkCreateDevice) \
    X(vkGetDeviceProcAddr)

  #define OIDN_VK_DEVICE_FUNCTIONS(X) \
    X(vkDestroyDevice) \
    X(vkGetDeviceQueue) \
    X(vkQueueSubmit) \
    X(vkAllocateMemory) \
    X(vkFreeMemory) \
    X(vkMapMemory) \
    X(vkUnmapMemory) \
    X(vkInvalidateMappedMemoryRanges) \
    X(vkCreateBuffer) \
    X(vkDestroyBuffer) \
    X(vkBindBufferMemory) \
    X(vkGetBufferMemoryRequirements) \
    X(vkGetBufferDeviceAddress) \
    X(vkCreateImage) \
    X(vkDestroyImage) \
    X(vkBindImageMemory) \
    X(vkGetImageMemoryRequirements) \
    X(vkCreateImageView) \
    X(vkDestroyImageView) \
    X(vkCreateFence) \
    X(vkDestroyFence) \
    X(vkResetFences) \
    X(vkWaitForFences) \
    X(vkCreateSemaphore) \
    X(vkDestroySemaphore) \
    X(vkCreateCommandPool) \
    X(vkDestroyCommandPool) \
    X(vkAllocateCommandBuffers) \
    X(vkResetCommandBuffer) \
    X(vkBeginCommandBuffer) \
    X(vkEndCommandBuffer) \
    X(vkCreateShaderModule) \
    X(vkDestroyShaderModule) \
    X(vkCreatePipelineCache) \
    X(vkDestroyPipelineCache) \
    X(vkCreatePipelineLayout) \
    X(vkDestroyPipelineLayout) \
    X(vkCreateComputePipelines) \
    X(vkDestroyPipeline) \
    X(vkCreateDescriptorSetLayout) \
    X(vkDestroyDescriptorSetLayout) \
    X(vkCreateDescriptorPool) \
    X(vkDestroyDescriptorPool) \
    X(vkAllocateDescriptorSets) \
    X(vkFreeDescriptorSets) \
    X(vkUpdateDescriptorSets) \
    X(vkCmdPipelineBarrier) \
    X(vkCmdBindPipeline) \
    X(vkCmdBindDescriptorSets) \
    X(vkCmdPushConstants) \
    X(vkCmdDispatch) \
    X(vkCmdCopyBuffer) \
    X(vkCmdUpdateBuffer) \
    X(vkCmdFillBuffer) \
    X(vkCreateQueryPool) \
    X(vkDestroyQueryPool) \
    X(vkCmdResetQueryPool) \
    X(vkCmdWriteTimestamp) \
    X(vkGetQueryPoolResults)

  // Functions of extensions, null if unavailable
  #if defined(_WIN32)
    #define OIDN_VK_DEVICE_EXTENSION_FUNCTIONS(X) \
      X(vkGetMemoryWin32HandleKHR) \
      X(vkImportSemaphoreWin32HandleKHR)
  #else
    #define OIDN_VK_DEVICE_EXTENSION_FUNCTIONS(X) \
      X(vkGetMemoryFdKHR) \
      X(vkGetMemoryFdPropertiesKHR) \
      X(vkImportSemaphoreFdKHR)
  #endif

  #define OIDN_VK_DECLARE_FUNCTION(name) PFN_##name name = nullptr;

  // Vulkan loader library
  class VulkanLoader
  {
  public:
    // Throws if there is no loader
    static const VulkanLoader& get();

    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
    OIDN_VK_GLOBAL_FUNCTIONS(OIDN_VK_DECLARE_FUNCTION)

  private:
    VulkanLoader();
  };

  // Functions of an instance, which may belong to the application
  struct VulkanInstance
  {
    VkInstance handle = VK_NULL_HANDLE;
    OIDN_VK_INSTANCE_FUNCTIONS(OIDN_VK_DECLARE_FUNCTION)
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR
      vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR = nullptr; // may be null

    VulkanInstance() = default;
    explicit VulkanInstance(VkInstance handle);

    // Returns the instance of the library, which is created once and never destroyed: it is used by
    // static objects, and unloading drivers at process exit is not safe
    static const VulkanInstance& get();
  };

  // Functions of a device, which may belong to the application
  struct VulkanDeviceFunctions
  {
    OIDN_VK_DEVICE_FUNCTIONS(OIDN_VK_DECLARE_FUNCTION)
    OIDN_VK_DEVICE_EXTENSION_FUNCTIONS(OIDN_VK_DECLARE_FUNCTION)

    void init(const VulkanInstance& instance, VkDevice device);
  };

  // Throws an exception if the result is an error
  void checkVkResult(VkResult result, const char* message);

OIDN_NAMESPACE_END
