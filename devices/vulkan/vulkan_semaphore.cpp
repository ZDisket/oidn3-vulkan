// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0 AND MIT

#include "vulkan_semaphore.h"

OIDN_NAMESPACE_BEGIN

  VulkanSemaphore::VulkanSemaphore(VulkanEngine* engine, ExternalSemaphoreTypeFlags fdType, int fd)
    : Semaphore(engine->getDevice()),
      engine(engine)
  {
  #if !defined(_WIN32)
    const bool timeline = fdType == ExternalSemaphoreTypeFlag::TimelineSemaphoreFD;
    if (fdType != ExternalSemaphoreTypeFlag::OpaqueFD && !timeline)
      throw Exception(Error::InvalidArgument, "external semaphore type not supported by the device");

    const VulkanDeviceFunctions& vk = engine->getFunctions();
    const VkDevice vkDevice = engine->getVulkanDevice()->getHandle();
    if (!vk.vkImportSemaphoreFdKHR)
      throw Exception(Error::InvalidOperation, "VK_KHR_external_semaphore_fd is not enabled on the Vulkan device");

    init(timeline);

    VkImportSemaphoreFdInfoKHR importInfo{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
    importInfo.semaphore  = semaphore;
    importInfo.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    importInfo.fd         = fd;
    if (vk.vkImportSemaphoreFdKHR(vkDevice, &importInfo) != VK_SUCCESS)
    {
      vk.vkDestroySemaphore(vkDevice, semaphore, nullptr);
      throw Exception(Error::InvalidOperation, "failed to import external semaphore");
    }
  #else
    throw Exception(Error::InvalidArgument, "external semaphore type not supported by the device");
  #endif
  }

  VulkanSemaphore::VulkanSemaphore(VulkanEngine* engine, ExternalSemaphoreTypeFlags handleType,
                                   void* handle, const void* name)
    : Semaphore(engine->getDevice()),
      engine(engine)
  {
  #if defined(_WIN32)
    VkExternalSemaphoreHandleTypeFlagBits vkType;
    bool timeline = false;
    if (handleType == ExternalSemaphoreTypeFlag::OpaqueWin32)
      vkType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    else if (handleType == ExternalSemaphoreTypeFlag::OpaqueWin32KMT)
      vkType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT;
    else if (handleType == ExternalSemaphoreTypeFlag::D3D12Fence)
    {
      vkType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
      timeline = true;
    }
    else if (handleType == ExternalSemaphoreTypeFlag::TimelineSemaphoreWin32)
    {
      vkType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
      timeline = true;
    }
    else
      throw Exception(Error::InvalidArgument, "external semaphore type not supported by the device");

    const VulkanDeviceFunctions& vk = engine->getFunctions();
    const VkDevice vkDevice = engine->getVulkanDevice()->getHandle();
    if (!vk.vkImportSemaphoreWin32HandleKHR)
      throw Exception(Error::InvalidOperation, "VK_KHR_external_semaphore_win32 is not enabled on the Vulkan device");

    init(timeline);

    VkImportSemaphoreWin32HandleInfoKHR importInfo{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR};
    importInfo.semaphore  = semaphore;
    importInfo.handleType = vkType;
    importInfo.handle     = handle;
    importInfo.name       = static_cast<LPCWSTR>(name);
    if (vk.vkImportSemaphoreWin32HandleKHR(vkDevice, &importInfo) != VK_SUCCESS)
    {
      vk.vkDestroySemaphore(vkDevice, semaphore, nullptr);
      throw Exception(Error::InvalidOperation, "failed to import external semaphore");
    }
  #else
    throw Exception(Error::InvalidArgument, "external semaphore type not supported by the device");
  #endif
  }

  void VulkanSemaphore::init(bool timeline)
  {
    VkSemaphoreTypeCreateInfo typeInfo{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    typeInfo.semaphoreType = timeline ? VK_SEMAPHORE_TYPE_TIMELINE : VK_SEMAPHORE_TYPE_BINARY;
    VkSemaphoreCreateInfo createInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, timeline ? &typeInfo : nullptr};
    checkVkResult(engine->getFunctions().vkCreateSemaphore(engine->getVulkanDevice()->getHandle(), &createInfo,
                                                           nullptr, &semaphore),
                  "failed to create a Vulkan semaphore");
  }

  VulkanSemaphore::~VulkanSemaphore()
  {
    const VulkanDeviceFunctions& vk = engine->getFunctions();
    const VkDevice vkDevice = engine->getVulkanDevice()->getHandle();
    const VkSemaphore handle = semaphore;
    try
    {
      engine->flush(); // a pending wait may use the semaphore
      engine->defer([&vk, vkDevice, handle]() { vk.vkDestroySemaphore(vkDevice, handle, nullptr); });
    }
    catch (...) {}
  }

OIDN_NAMESPACE_END
