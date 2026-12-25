// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0 AND MIT

#include "vulkan_texture.h"

OIDN_NAMESPACE_BEGIN

  namespace
  {
    // Values of the SPIR-V specification
    enum : uint32_t
    {
      SpvOpCapability = 17,
      SpvOpTypeImage  = 25,

      SpvCapabilityStorageImageExtendedFormats    = 49,
      SpvCapabilityStorageImageWriteWithoutFormat = 56,

      SpvImageFormatUnknown = 0,
      SpvImageFormatRgba8Snorm = 5, // the last one of the core formats
    };

    struct FormatInfo
    {
      int C = 0;                // 0 if the format is not supported
      uint32_t spvFormat = 0;   // SpvImageFormatUnknown if there is no equivalent
    };

    FormatInfo getFormatInfo(VkFormat format)
    {
      switch (format)
      {
      case VK_FORMAT_R32G32B32A32_SFLOAT:       return {4, 1};
      case VK_FORMAT_R16G16B16A16_SFLOAT:       return {4, 2};
      case VK_FORMAT_R32_SFLOAT:                return {1, 3};
      case VK_FORMAT_R8G8B8A8_UNORM:            return {4, 4};
      case VK_FORMAT_A8B8G8R8_UNORM_PACK32:     return {4, 4};
      case VK_FORMAT_R8G8B8A8_SNORM:            return {4, 5};
      case VK_FORMAT_A8B8G8R8_SNORM_PACK32:     return {4, 5};
      case VK_FORMAT_R32G32_SFLOAT:             return {2, 6};
      case VK_FORMAT_R16G16_SFLOAT:             return {2, 7};
      case VK_FORMAT_B10G11R11_UFLOAT_PACK32:   return {3, 8};
      case VK_FORMAT_R16_SFLOAT:                return {1, 9};
      case VK_FORMAT_R16G16B16A16_UNORM:        return {4, 10};
      case VK_FORMAT_A2B10G10R10_UNORM_PACK32:  return {4, 11};
      case VK_FORMAT_R16G16_UNORM:              return {2, 12};
      case VK_FORMAT_R8G8_UNORM:                return {2, 13};
      case VK_FORMAT_R16_UNORM:                 return {1, 14};
      case VK_FORMAT_R8_UNORM:                  return {1, 15};
      case VK_FORMAT_R16G16B16A16_SNORM:        return {4, 16};
      case VK_FORMAT_R16G16_SNORM:              return {2, 17};
      case VK_FORMAT_R8G8_SNORM:                return {2, 18};
      case VK_FORMAT_R16_SNORM:                 return {1, 19};
      case VK_FORMAT_R8_SNORM:                  return {1, 20};

      case VK_FORMAT_R64G64B64A64_SFLOAT:
      case VK_FORMAT_R64G64B64_SFLOAT:
      case VK_FORMAT_R64G64_SFLOAT:
      case VK_FORMAT_R64_SFLOAT:                return {}; // cannot be accessed with 32-bit types

      case VK_FORMAT_B8G8R8A8_UNORM:
      case VK_FORMAT_B8G8R8A8_SNORM:
      case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
      case VK_FORMAT_A2R10G10B10_SNORM_PACK32:
      case VK_FORMAT_A2B10G10R10_SNORM_PACK32:
      case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
      case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
      case VK_FORMAT_A4R4G4B4_UNORM_PACK16:
      case VK_FORMAT_A4B4G4R4_UNORM_PACK16:
      case VK_FORMAT_R5G5B5A1_UNORM_PACK16:
      case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
      case VK_FORMAT_A1R5G5B5_UNORM_PACK16:     return {4, SpvImageFormatUnknown};

      case VK_FORMAT_R32G32B32_SFLOAT:
      case VK_FORMAT_R16G16B16_SFLOAT:
      case VK_FORMAT_R16G16B16_UNORM:
      case VK_FORMAT_R16G16B16_SNORM:
      case VK_FORMAT_R8G8B8_UNORM:
      case VK_FORMAT_R8G8B8_SNORM:
      case VK_FORMAT_B8G8R8_UNORM:
      case VK_FORMAT_B8G8R8_SNORM:
      case VK_FORMAT_R5G6B5_UNORM_PACK16:
      case VK_FORMAT_B5G6R5_UNORM_PACK16:
      case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:    return {3, SpvImageFormatUnknown};

      default:                                  return {};
      }
    }

  #if defined(_WIN32)
    VkFormat toVkFormat(TextureFormat format)
    {
      switch (format)
      {
      case TextureFormat::R32Float:     return VK_FORMAT_R32_SFLOAT;
      case TextureFormat::RG32Float:    return VK_FORMAT_R32G32_SFLOAT;
      case TextureFormat::RGBA32Float:  return VK_FORMAT_R32G32B32A32_SFLOAT;
      case TextureFormat::R16Float:     return VK_FORMAT_R16_SFLOAT;
      case TextureFormat::RG16Float:    return VK_FORMAT_R16G16_SFLOAT;
      case TextureFormat::RGBA16Float:  return VK_FORMAT_R16G16B16A16_SFLOAT;
      case TextureFormat::R16UNorm:     return VK_FORMAT_R16_UNORM;
      case TextureFormat::RG16UNorm:    return VK_FORMAT_R16G16_UNORM;
      case TextureFormat::RGBA16UNorm:  return VK_FORMAT_R16G16B16A16_UNORM;
      case TextureFormat::R16SNorm:     return VK_FORMAT_R16_SNORM;
      case TextureFormat::RG16SNorm:    return VK_FORMAT_R16G16_SNORM;
      case TextureFormat::RGBA16SNorm:  return VK_FORMAT_R16G16B16A16_SNORM;
      case TextureFormat::R8UNorm:      return VK_FORMAT_R8_UNORM;
      case TextureFormat::RG8UNorm:     return VK_FORMAT_R8G8_UNORM;
      case TextureFormat::RGBA8UNorm:   return VK_FORMAT_R8G8B8A8_UNORM;
      case TextureFormat::R8SNorm:      return VK_FORMAT_R8_SNORM;
      case TextureFormat::RG8SNorm:     return VK_FORMAT_R8G8_SNORM;
      case TextureFormat::RGBA8SNorm:   return VK_FORMAT_R8G8B8A8_SNORM;
      case TextureFormat::RGB10A2UNorm: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
      default:
        throw Exception(Error::InvalidArgument, "invalid texture format");
      }
    }
  #endif
  }

  void VulkanTexture::init(size_t W, size_t H, int C)
  {
    const FormatInfo info = getFormatInfo(format);
    if (info.C == 0)
      throw Exception(Error::InvalidArgument, "texture format not supported by the device");
    if (C < 0 || C > info.C)
      throw Exception(Error::InvalidArgument, "invalid number of texture channels");

    const VulkanDevice* device = engine->getVulkanDevice();
    const size_t maxSize = device->getLimits().maxImageDimension2D;
    if (W == 0 || H == 0 || W > maxSize || H > maxSize)
      throw Exception(Error::InvalidArgument, "invalid texture size");

    VkFormatProperties props{};
    device->getInstance().vkGetPhysicalDeviceFormatProperties(device->getPhysicalDevice(), format, &props);
    readable = props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    writable = (props.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) &&
               (info.spvFormat != SpvImageFormatUnknown || device->isStorageImageWriteWithoutFormatEnabled());
    if (!readable && !writable)
      throw Exception(Error::InvalidArgument, "texture format not supported by the device");

    this->C = C > 0 ? C : info.C;
    this->H = int(H);
    this->W = int(W);
  }

  VulkanTexture::VulkanTexture(VulkanEngine* engine, VkImageView view, VkImage image, VkFormat format,
                               size_t W, size_t H, int C)
    : Texture(engine->getDevice()),
      engine(engine),
      format(format),
      image(image),
      view(view)
  {
    init(W, H, C);
  }

  VulkanTexture::VulkanTexture(VulkanEngine* engine, ExternalMemoryTypeFlags handleType,
                               void* handle, const void* name,
                               TextureFormat textureFormat, size_t W, size_t H, int C)
    : Texture(engine->getDevice()),
      engine(engine),
      format(VK_FORMAT_UNDEFINED),
      owned(true)
  {
  #if defined(_WIN32)
    if (handleType & ExternalMemoryTypeFlag::Dedicated)
      handleType ^= ExternalMemoryTypeFlag::Dedicated; // the memory is always dedicated to the texture

    VkExternalMemoryHandleTypeFlagBits vkType;
    if (handleType == ExternalMemoryTypeFlag::OpaqueWin32)
      vkType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    else if (handleType == ExternalMemoryTypeFlag::OpaqueWin32KMT)
      vkType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT;
    else if (handleType == ExternalMemoryTypeFlag::D3D11Texture)
      vkType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT;
    else if (handleType == ExternalMemoryTypeFlag::D3D11TextureKMT)
      vkType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_KMT_BIT;
    else if (handleType == ExternalMemoryTypeFlag::D3D12Resource)
      vkType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
    else
      throw Exception(Error::InvalidArgument, "external memory type not supported for textures by the device");

    const VulkanDeviceFunctions& vk = engine->getFunctions();
    const VulkanDevice* device = engine->getVulkanDevice();
    const VkDevice vkDevice = device->getHandle();
    if (!vk.vkGetMemoryWin32HandleKHR)
      throw Exception(Error::InvalidOperation, "VK_KHR_external_memory_win32 is not enabled on the Vulkan device");

    format = toVkFormat(textureFormat);
    init(W, H, C);

    try
    {
      VkExternalMemoryImageCreateInfo externalInfo{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
      externalInfo.handleTypes = vkType;
      VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &externalInfo};
      imageInfo.imageType     = VK_IMAGE_TYPE_2D;
      imageInfo.format        = format;
      imageInfo.extent        = {uint32_t(W), uint32_t(H), 1};
      imageInfo.mipLevels     = 1;
      imageInfo.arrayLayers   = 1;
      imageInfo.samples       = VK_SAMPLE_COUNT_1_BIT;
      imageInfo.tiling        = VK_IMAGE_TILING_OPTIMAL;
      imageInfo.usage         = (readable ? VK_IMAGE_USAGE_SAMPLED_BIT : 0) |
                                (writable ? VK_IMAGE_USAGE_STORAGE_BIT : 0);
      imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      if (vk.vkCreateImage(vkDevice, &imageInfo, nullptr, &image) != VK_SUCCESS)
        throw Exception(Error::InvalidOperation, "failed to create an image for the external memory");

      VkMemoryRequirements reqs;
      vk.vkGetImageMemoryRequirements(vkDevice, image, &reqs);

      VkImportMemoryWin32HandleInfoKHR importInfo{VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR};
      importInfo.handleType = vkType;
      importInfo.handle     = handle;
      importInfo.name       = static_cast<LPCWSTR>(name);
      VkMemoryDedicatedAllocateInfo dedicatedInfo{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &importInfo};
      dedicatedInfo.image = image;
      VkMemoryAllocateInfo allocInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &dedicatedInfo};
      allocInfo.allocationSize = reqs.size;
      const int type = device->findMemoryType(reqs.memoryTypeBits, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      if (type < 0)
        throw Exception(Error::InvalidArgument, "the external memory is not supported by the device");
      allocInfo.memoryTypeIndex = uint32_t(type);
      if (vk.vkAllocateMemory(vkDevice, &allocInfo, nullptr, &memory) != VK_SUCCESS)
        throw Exception(Error::InvalidOperation, "failed to import external memory");
      if (vk.vkBindImageMemory(vkDevice, image, memory, 0) != VK_SUCCESS)
        throw Exception(Error::InvalidOperation, "failed to bind external memory");

      VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
      viewInfo.image            = image;
      viewInfo.viewType         = VK_IMAGE_VIEW_TYPE_2D;
      viewInfo.format           = format;
      viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      checkVkResult(vk.vkCreateImageView(vkDevice, &viewInfo, nullptr, &view),
                    "failed to create a Vulkan image view");

      engine->submitImageAcquire(image);
    }
    catch (...)
    {
      destroy();
      throw;
    }
  #else
    throw Exception(Error::InvalidArgument, "external memory type not supported for textures by the device");
  #endif
  }

  VulkanTexture::~VulkanTexture()
  {
    engine->releaseTexture(this);
    if (owned)
    {
      try
      {
        engine->wait();
      }
      catch (...) {}
      destroy();
    }
  }

  void VulkanTexture::destroy()
  {
    const VulkanDeviceFunctions& vk = engine->getFunctions();
    const VkDevice vkDevice = engine->getVulkanDevice()->getHandle();
    if (view)
      vk.vkDestroyImageView(vkDevice, view, nullptr);
    if (image)
      vk.vkDestroyImage(vkDevice, image, nullptr);
    if (memory)
      vk.vkFreeMemory(vkDevice, memory, nullptr);
  }

  std::vector<uint32_t> VulkanTexture::patchStorageFormat(const VulkanShader& shader, VkFormat format)
  {
    const uint32_t spvFormat = getFormatInfo(format).spvFormat;
    const size_t size = shader.codeByteSize / sizeof(uint32_t);

    uint32_t capability = 0;
    if (spvFormat == SpvImageFormatUnknown)
      capability = SpvCapabilityStorageImageWriteWithoutFormat;
    else if (spvFormat > SpvImageFormatRgba8Snorm)
      capability = SpvCapabilityStorageImageExtendedFormats;

    std::vector<uint32_t> code(shader.code, shader.code + min(size, size_t(5))); // header
    if (capability)
      code.insert(code.end(), {(2u << 16) | SpvOpCapability, capability});

    for (size_t i = 5; i < size;)
    {
      const uint32_t wordCount = shader.code[i] >> 16;
      const uint32_t op = shader.code[i] & 0xffff;
      if (wordCount == 0 || i + wordCount > size)
        throw std::logic_error("invalid SPIR-V module");
      const size_t begin = code.size();
      code.insert(code.end(), shader.code + i, shader.code + i + wordCount);
      if (op == SpvOpTypeImage && shader.code[i + 7] == 2) // storage image
        code[begin + 8] = spvFormat;
      i += wordCount;
    }
    return code;
  }

OIDN_NAMESPACE_END
