// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0 AND MIT

#pragma once

#include "vulkan_engine.h"
#include "core/semaphore.h"

OIDN_NAMESPACE_BEGIN

  class VulkanSemaphore final : public Semaphore
  {
  public:
    VulkanSemaphore(VulkanEngine* engine, ExternalSemaphoreTypeFlags fdType, int fd);
    VulkanSemaphore(VulkanEngine* engine, ExternalSemaphoreTypeFlags handleType, void* handle, const void* name);
    ~VulkanSemaphore();

    VkSemaphore getHandle() const { return semaphore; }

  private:
    void init(bool timeline);

    VulkanEngine* engine;
    VkSemaphore semaphore = VK_NULL_HANDLE;
  };

OIDN_NAMESPACE_END
