// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0 AND MIT

#pragma once

#include "vulkan_engine.h"
#include "core/buffer.h"
#include "core/heap.h"

OIDN_NAMESPACE_BEGIN

  class VulkanHeap final : public Heap
  {
  public:
    VulkanHeap(VulkanEngine* engine, size_t byteSize, Storage storage);
    ~VulkanHeap();

    Engine* getEngine() const override { return engine; }
    size_t getByteSize() const override { return byteSize; }
    Storage getStorage() const override { return Storage::Device; }

    void realloc(size_t newByteSize) override;

    const VulkanMemory& getMemory() const { return memory; }

  private:
    VulkanEngine* engine;
    VulkanMemory memory;
    size_t byteSize;
  };

  // The pointer of a buffer is its device address, which is not accessible by the host
  class VulkanBuffer final : public Buffer
  {
  public:
    VulkanBuffer(VulkanEngine* engine, size_t byteSize, Storage storage);
    VulkanBuffer(const Ref<Arena>& arena, size_t byteSize, size_t byteOffset);
    // Region of a Vulkan buffer which is not owned
    VulkanBuffer(VulkanEngine* engine, VkBuffer buffer, size_t handleByteOffset, size_t byteSize);
    VulkanBuffer(VulkanEngine* engine, ExternalMemoryTypeFlags fdType, int fd, size_t byteSize);
    VulkanBuffer(VulkanEngine* engine, ExternalMemoryTypeFlags handleType,
                 void* handle, const void* name, size_t byteSize);
    ~VulkanBuffer();

    Engine* getEngine() const override { return engine; }
    void* getPtr() const override { return reinterpret_cast<void*>(uintptr_t(address)); }
    void* getHostPtr() const override { return nullptr; }
    size_t getByteSize() const override { return byteSize; }
    bool isShared() const override { return shared; }
    Storage getStorage() const override { return Storage::Device; }

    VkBuffer getHandle() const { return buffer; }
    size_t getHandleByteOffset() const { return handleByteOffset; }

    void read(size_t byteOffset, size_t byteSize, void* dstHostPtr, SyncMode sync) override;
    void write(size_t byteOffset, size_t byteSize, const void* srcHostPtr, SyncMode sync) override;

  private:
    void postRealloc() override;
    void initFromHeap();

    VulkanEngine* engine;
    VulkanMemory memory; // owned by the buffer, if any
    VkBuffer buffer = VK_NULL_HANDLE;
    size_t handleByteOffset = 0; // of this buffer in the Vulkan buffer
    VkDeviceAddress address = 0;
    size_t byteSize;
    bool shared = false;
    bool registered = false; // whether the address must be unregistered
  };

OIDN_NAMESPACE_END
