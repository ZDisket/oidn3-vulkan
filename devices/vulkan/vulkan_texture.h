// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0 AND MIT

#pragma once

#include "vulkan_engine.h"
#include "core/texture.h"

OIDN_NAMESPACE_BEGIN

  // Image read as a sampled image without a sampler, and written as a storage image
  class VulkanTexture final : public Texture
  {
  public:
    // Image of the application
    VulkanTexture(VulkanEngine* engine, VkImageView view, VkImage image, VkFormat format,
                  size_t W, size_t H, int C);
    // Imported from external memory
    VulkanTexture(VulkanEngine* engine, ExternalMemoryTypeFlags handleType, void* handle, const void* name,
                  TextureFormat format, size_t W, size_t H, int C);
    ~VulkanTexture();

    bool isSameResource(const Texture& other) const override
    {
      return static_cast<const VulkanTexture&>(other).image == image;
    }

    VkImageView getView() const { return view; }
    VkFormat getFormat() const { return format; }
    VkImageLayout getReadLayout() const
    {
      return owned ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    // Returns the code of a kernel with the format of its storage image changed
    static std::vector<uint32_t> patchStorageFormat(const VulkanShader& shader, VkFormat format);

  private:
    void init(size_t W, size_t H, int C);
    void destroy();

    VulkanEngine* engine;
    VkFormat format;
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    bool owned = false; // whether the objects above are owned by the texture
  };

OIDN_NAMESPACE_END
