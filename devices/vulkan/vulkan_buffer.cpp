// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0 AND MIT

#include "vulkan_buffer.h"
#include "core/arena.h"

OIDN_NAMESPACE_BEGIN

  static_assert(sizeof(void*) == sizeof(VkDeviceAddress), "only 64-bit platforms are supported");

  namespace
  {
    void checkStorage(Storage storage)
    {
      if (storage != Storage::Undefined && storage != Storage::Device)
        throw Exception(Error::InvalidArgument, "the device supports only device storage");
    }
  }

  // -----------------------------------------------------------------------------------------------
  // VulkanHeap
  // -----------------------------------------------------------------------------------------------

  VulkanHeap::VulkanHeap(VulkanEngine* engine, size_t byteSize, Storage storage)
    : engine(engine),
      byteSize(byteSize)
  {
    checkStorage(storage);
    memory = engine->allocMemory(byteSize);
  }

  VulkanHeap::~VulkanHeap()
  {
    engine->freeMemory(memory);
  }

  void VulkanHeap::realloc(size_t newByteSize)
  {
    if (newByteSize == byteSize)
      return;

    preRealloc();

    // The old memory is freed first to avoid having to hold both at the same time
    engine->wait();
    engine->freeMemory(memory);
    memory = {};
    byteSize = 0;

    try
    {
      memory = engine->allocMemory(newByteSize);
      byteSize = newByteSize;
    }
    catch (...)
    {
      postRealloc(); // the heap is left empty, see USMHeap
      throw;
    }

    postRealloc();
  }

  // -----------------------------------------------------------------------------------------------
  // VulkanBuffer
  // -----------------------------------------------------------------------------------------------

  VulkanBuffer::VulkanBuffer(VulkanEngine* engine, size_t byteSize, Storage storage)
    : engine(engine),
      byteSize(byteSize)
  {
    checkStorage(storage);
    memory  = engine->allocMemory(byteSize);
    buffer  = memory.buffer;
    address = memory.address;
  }

  VulkanBuffer::VulkanBuffer(const Ref<Arena>& arena, size_t byteSize, size_t byteOffset)
    : Buffer(arena, byteOffset),
      engine(static_cast<VulkanEngine*>(arena->getEngine())),
      byteSize(byteSize)
  {
    if (!isRangeValid(byteOffset, byteSize, arena->getByteSize()))
      throw Exception(Error::InvalidArgument, "arena range is out of bounds");
    initFromHeap();
  }

  VulkanBuffer::VulkanBuffer(VulkanEngine* engine, VkBuffer buffer, size_t handleByteOffset, size_t byteSize)
    : engine(engine),
      buffer(buffer),
      handleByteOffset(handleByteOffset),
      byteSize(byteSize),
      shared(true)
  {
    const VulkanDeviceFunctions& vk = engine->getFunctions();
    const VkDevice device = engine->getVulkanDevice()->getHandle();

    // The size of a Vulkan buffer cannot be queried, but it is not larger than its memory
    VkMemoryRequirements reqs;
    vk.vkGetBufferMemoryRequirements(device, buffer, &reqs);
    if (!isRangeValid(handleByteOffset, byteSize, size_t(reqs.size)))
      throw Exception(Error::InvalidArgument, "the size exceeds the size of the Vulkan buffer");

    VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    addressInfo.buffer = buffer;
    address = vk.vkGetBufferDeviceAddress(device, &addressInfo);
    if (address == 0)
      throw Exception(Error::InvalidArgument, "the Vulkan buffer has no device address");
    engine->registerBuffer(buffer, address, handleByteOffset + byteSize);
    registered = true;
    address += handleByteOffset;
  }

  VulkanBuffer::VulkanBuffer(VulkanEngine* engine, ExternalMemoryTypeFlags fdType, int fd, size_t byteSize)
    : engine(engine),
      byteSize(byteSize),
      shared(true)
  {
  #if !defined(_WIN32)
    const VulkanDeviceFunctions& vk = engine->getFunctions();

    const bool dedicated = bool(fdType & ExternalMemoryTypeFlag::Dedicated);
    if (dedicated)
      fdType ^= ExternalMemoryTypeFlag::Dedicated;

    VkExternalMemoryHandleTypeFlagBits vkType;
    if (fdType == ExternalMemoryTypeFlag::OpaqueFD)
      vkType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    else if (fdType == ExternalMemoryTypeFlag::DMABuf)
      vkType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    else
      throw Exception(Error::InvalidArgument, "external memory type not supported by the device");
    if (byteSize == 0)
      throw Exception(Error::InvalidArgument, "invalid external memory size");
    if (!vk.vkGetMemoryFdKHR)
      throw Exception(Error::InvalidOperation, "VK_KHR_external_memory_fd is not enabled on the Vulkan device");

    uint32_t typeBits = ~0u;
    if (vkType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT && vk.vkGetMemoryFdPropertiesKHR)
    {
      VkMemoryFdPropertiesKHR fdProps{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
      if (vk.vkGetMemoryFdPropertiesKHR(engine->getVulkanDevice()->getHandle(), vkType, fd, &fdProps) != VK_SUCCESS)
        throw Exception(Error::InvalidOperation, "failed to import external memory");
      typeBits = fdProps.memoryTypeBits;
    }

    VkImportMemoryFdInfoKHR importInfo{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
    importInfo.handleType = vkType;
    importInfo.fd         = fd;
    memory  = engine->importMemory(byteSize, vkType, dedicated, &importInfo, typeBits);
    buffer  = memory.buffer;
    address = memory.address;
  #else
    throw Exception(Error::InvalidArgument, "external memory type not supported by the device");
  #endif
  }

  VulkanBuffer::VulkanBuffer(VulkanEngine* engine, ExternalMemoryTypeFlags handleType,
                             void* handle, const void* name, size_t byteSize)
    : engine(engine),
      byteSize(byteSize),
      shared(true)
  {
  #if defined(_WIN32)
    bool dedicated = bool(handleType & ExternalMemoryTypeFlag::Dedicated);
    if (dedicated)
      handleType ^= ExternalMemoryTypeFlag::Dedicated;

    VkExternalMemoryHandleTypeFlagBits vkType;
    if (handleType == ExternalMemoryTypeFlag::OpaqueWin32)
      vkType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    else if (handleType == ExternalMemoryTypeFlag::OpaqueWin32KMT)
      vkType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT;
    else if (handleType == ExternalMemoryTypeFlag::D3D12Heap)
      vkType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_HEAP_BIT;
    else if (handleType == ExternalMemoryTypeFlag::D3D12Resource)
    {
      vkType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
      dedicated = true; // committed resources
    }
    else
      throw Exception(Error::InvalidArgument, "external memory type not supported by the device");
    if (byteSize == 0)
      throw Exception(Error::InvalidArgument, "invalid external memory size");
    if (!engine->getFunctions().vkGetMemoryWin32HandleKHR)
      throw Exception(Error::InvalidOperation, "VK_KHR_external_memory_win32 is not enabled on the Vulkan device");

    VkImportMemoryWin32HandleInfoKHR importInfo{VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR};
    importInfo.handleType = vkType;
    importInfo.handle     = handle;
    importInfo.name       = static_cast<LPCWSTR>(name);
    memory  = engine->importMemory(byteSize, vkType, dedicated, &importInfo, ~0u);
    buffer  = memory.buffer;
    address = memory.address;
  #else
    throw Exception(Error::InvalidArgument, "external memory type not supported by the device");
  #endif
  }

  VulkanBuffer::~VulkanBuffer()
  {
    if (registered)
      engine->unregisterBuffer(address - handleByteOffset);
    engine->freeMemory(memory);
  }

  void VulkanBuffer::initFromHeap()
  {
    const VulkanMemory& heapMemory = static_cast<VulkanHeap*>(arena->getHeap())->getMemory();
    buffer           = heapMemory.buffer;
    handleByteOffset = byteOffset;
    address          = heapMemory.address ? heapMemory.address + byteOffset : 0;
  }

  void VulkanBuffer::postRealloc()
  {
    if (arena)
      initFromHeap();
    Buffer::postRealloc();
  }

  void VulkanBuffer::read(size_t byteOffset, size_t byteSize, void* dstHostPtr, SyncMode sync)
  {
    if (!isRangeValid(byteOffset, byteSize, this->byteSize))
      throw Exception(Error::InvalidArgument, "buffer region is out of bounds");
    if (dstHostPtr == nullptr && byteSize > 0)
      throw Exception(Error::InvalidArgument, "destination host pointer is null");

    engine->submitRead(dstHostPtr, buffer, handleByteOffset + byteOffset, byteSize);
    if (sync == SyncMode::Blocking)
      engine->wait();
  }

  void VulkanBuffer::write(size_t byteOffset, size_t byteSize, const void* srcHostPtr, SyncMode sync)
  {
    if (!isRangeValid(byteOffset, byteSize, this->byteSize))
      throw Exception(Error::InvalidArgument, "buffer region is out of bounds");
    if (srcHostPtr == nullptr && byteSize > 0)
      throw Exception(Error::InvalidArgument, "source host pointer is null");

    engine->submitWrite(buffer, handleByteOffset + byteOffset, srcHostPtr, byteSize);
    if (sync == SyncMode::Blocking)
      engine->wait();
  }

OIDN_NAMESPACE_END
