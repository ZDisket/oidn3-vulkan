// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/engine.h"
#include "core/image.h"
#include "vulkan_device.h"
#include "vulkan_shaders.h"
#include <future>
#include <map>
#include <memory>

OIDN_NAMESPACE_BEGIN

  class VulkanTexture;

  // Image as accessed by the kernels, see shaders/common.glsl
  struct VulkanImage
  {
    uint32_t ptr[2];
    uint32_t hByteStride;
    uint32_t wByteStride;
    uint32_t flags;
    uint32_t byteOffset;
  };

  // Address of a tensor or record in the parameters of a kernel
  using VulkanPtr = uint64_t;

  // Buffer with its own memory
  struct VulkanMemory
  {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
    size_t byteSize = 0;
    void* hostPtr = nullptr; // staging memory only
    bool hostCoherent = true;
  };

  // Compute pipeline, owned by the engine
  struct VulkanPipeline
  {
    mutable VkPipeline pipeline = VK_NULL_HANDLE;
    mutable std::future<VkPipeline> pendingPipeline; // valid until the first use, see waitPipeline()
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE; // null if the kernel has no descriptors
    VkDescriptorType textureType = VK_DESCRIPTOR_TYPE_MAX_ENUM;
    int numTextures = 0;
    bool hasUniformBuffer = false;
    uint32_t paramsByteSize = 0;
    std::string name; // with the specialization constants, only for profiling
  };

  struct VulkanPipelineDesc
  {
    const VulkanShader* shader = nullptr;
    std::vector<uint32_t> constants;  // specialization constants with the IDs 0, 1, ...
    size_t paramsByteSize = 0;        // push constants
    int numTextures = 0;              // bindings 0, 1, ... of set 0
    bool hasUniformBuffer = false;    // binding uniformBinding of set 0
    VkFormat storageFormat = VK_FORMAT_UNDEFINED; // the textures are storage images of this format
    bool requireFullSubgroups = false;
    int requiredSubgroupSize = 0;     // 0 if there is no requirement
  };

  class VulkanEngine : public Engine
  {
  public:
    VulkanEngine(VulkanDevice* device, VkQueue queue, uint32_t queueFamilyIndex);
    ~VulkanEngine();

    Device* getDevice() const override { return device; }
    VulkanDevice* getVulkanDevice() const { return device; }
    const VulkanDeviceFunctions& getFunctions() const { return vk; }

    // Heap
    Ref<Heap> newHeap(size_t byteSize, Storage storage) override;

    // Buffer
    Ref<Buffer> newBuffer(size_t byteSize, Storage storage) override;
    Ref<Buffer> newBuffer(void* ptr, size_t byteSize) override;
    Ref<Buffer> newBuffer(const Ref<Arena>& arena, size_t byteSize, size_t byteOffset) override;
    Ref<Buffer> newNativeBuffer(void* handle) override;
    Ref<Buffer> newNativeBuffer(void* handle, size_t byteSize) override;
    Ref<Buffer> newExternalBuffer(ExternalMemoryTypeFlags fdType, int fd, size_t byteSize) override;
    Ref<Buffer> newExternalBuffer(ExternalMemoryTypeFlags handleType,
                                  void* handle, const void* name, size_t byteSize) override;

    // Texture
    Ref<Texture> newNativeTexture(void* viewHandle, void* imageHandle, int format,
                                  size_t W, size_t H, int C) override;
    Ref<Texture> newExternalTexture(ExternalMemoryTypeFlags handleType, void* handle, const void* name,
                                    TextureFormat format, size_t W, size_t H, int C) override;

    // Semaphore
    Ref<Semaphore> newExternalSemaphore(ExternalSemaphoreTypeFlags fdType, int fd) override;
    Ref<Semaphore> newExternalSemaphore(ExternalSemaphoreTypeFlags handleType,
                                        void* handle, const void* name) override;
    void submitSignalSemaphores(Semaphore* const* semaphores, const uint64_t* values,
                                int numSemaphores) override;
    void submitWaitSemaphores(Semaphore* const* semaphores, const uint64_t* values,
                              const uint32_t* timeoutsMs, int numSemaphores) override;

    // Ops
    Ref<ConvBlock> newConvBlock(const ConvBlockDesc& desc) override;
    Ref<Autoexposure> newAutoexposure(const ImageDesc& srcDesc) override;
    Ref<InputEmbed> newInputEmbed(const InputEmbedDesc& desc) override;
    Ref<InputPyramid> newInputPyramid(const InputPyramidDesc& desc) override;
    Ref<OutputFilter> newOutputFilter(const OutputFilterDesc& desc) override;
    Ref<Disocclusion> newDisocclusion(const DisocclusionDesc& desc) override;
    Ref<ImageCopy> newImageCopy() override;

    // Memory: one of the pointers is a device address inside a buffer of the engine
    void usmCopy(void* dstPtr, const void* srcPtr, size_t byteSize) override;
    void submitUSMCopy(void* dstPtr, const void* srcPtr, size_t byteSize) override;
    void submitMemset(void* ptr, int value, size_t byteSize) override;

    void submitHostFunc(std::function<void()>&& f, const Ref<CancellationToken>& ct) override;

    void flush() override;
    void wait() override;

    // Between these calls, the kernels are recorded into a command buffer of the application
    void beginRecord(VkCommandBuffer commandBuffer);
    void endRecord();

    // Memory management, also for the buffers
    VulkanMemory allocMemory(size_t byteSize);
    VulkanMemory importMemory(size_t byteSize, VkExternalMemoryHandleTypeFlagBits handleType,
                              bool dedicated, const void* importInfo, uint32_t typeBits);
    void freeMemory(const VulkanMemory& memory); // deferred until the submitted commands are completed
    // The buffers are registered to find them by address, and may be registered more than once
    void registerBuffer(VkBuffer buffer, VkDeviceAddress address, size_t byteSize);
    void unregisterBuffer(VkDeviceAddress address);
    // Returns the buffer containing a memory region and the offset in it, null if there is none
    std::pair<VkBuffer, size_t> findBuffer(const void* ptr, size_t byteSize) const;

    void submitWrite(VkBuffer dst, size_t dstByteOffset, const void* srcHostPtr, size_t byteSize);
    // The data is available on the host after wait()
    void submitRead(void* dstHostPtr, VkBuffer src, size_t srcByteOffset, size_t byteSize);

    // Calls a function when the commands submitted so far are completed
    void defer(std::function<void()>&& f);

    // Kernels
    const VulkanPipeline* getPipeline(const VulkanPipelineDesc& desc);
    // The pipelines are compiled in parallel in the background. This waits for one, and throws if it failed.
    void waitPipeline(const VulkanPipeline* pipeline);
    void waitPipelines(); // for all which are still being compiled
    // Submits a memory barrier and a kernel. The textures of the images which are not set are bound to
    // the first one, as all descriptors must be valid.
    void submitKernel(const VulkanPipeline* pipeline, const void* params,
                      int groupCountW, int groupCountH = 1,
                      std::initializer_list<const Image*> images = {},
                      const Buffer* uniformBuffer = nullptr);
    // Returns whether the elements of the cooperative matrices are where the faster kernels expect them (see
    // coopmat_direct.glsl). The first call submits a kernel to find this out, and waits for it.
    bool isCoopMatDirect(bool isFloat16 = false);
    bool isFastModeEnabled();
    bool hasFastPackHalf() const { return fastPackHalf; }

    // Updates a buffer (up to 64 KB, a multiple of 4 bytes) in the order of the kernels
    void submitUpdate(VkBuffer dst, size_t dstByteOffset, const void* src, size_t byteSize);

    // Acquires an image from an external API in the general layout
    void submitImageAcquire(VkImage image);

    static constexpr uint32_t uniformBinding = 7; // of the uniform buffer, after those of the textures
    static constexpr size_t maxUniformByteSize = 16384; // all devices support this size

    static VulkanImage toVulkanImage(const Image* image); // may be null

    void releaseTexture(const VulkanTexture* texture);

  private:
    static constexpr VkDeviceSize stagingBlockByteSize = 4 * 1024 * 1024;

    // Command buffer with the resources it uses
    struct Submission
    {
      VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
      VkFence fence = VK_NULL_HANDLE;
      std::vector<VulkanMemory> staging;
      size_t stagingByteOffset = 0; // in the last block
      std::vector<std::function<void()>> callbacks;

      // Profiling: a timestamp at the beginning and one after each kernel
      VkQueryPool queryPool = VK_NULL_HANDLE;
      std::vector<std::string> kernels;
    };

    Submission& getSubmission();  // returns the open submission
    VkCommandBuffer getCommandBuffer();
    void submitBarrier(VkCommandBuffer commandBuffer);
    void submit(const std::vector<VkSemaphore>& signalSemaphores = {},
                const std::vector<uint64_t>& signalValues = {});
    void complete(Submission& submission);
    void collectProfile(Submission& submission);
    void printProfile() const;
    void* allocStaging(size_t byteSize, VkBuffer& buffer, size_t& byteOffset);
    VulkanMemory allocStagingBlock(size_t byteSize);
    void destroyMemory(const VulkanMemory& memory);
    VkPipeline createPipeline(const VulkanPipelineDesc& desc, const std::vector<uint32_t>& code,
                              VkPipelineLayout layout) const; // may be called from another thread
    VkDescriptorSet getDescriptorSet(const VulkanPipeline* pipeline,
                                     const std::vector<const VulkanTexture*>& textures,
                                     const VkDescriptorBufferInfo& uniformBuffer);
    template<typename F>
    void releaseDescriptorSets(const F& isUsed); // frees the sets whose key fulfills the condition

    VulkanDevice* device;
    const VulkanDeviceFunctions& vk;
    VkDevice vkDevice;
    VkQueue queue;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;

    std::unique_ptr<Submission> current;                // being recorded
    std::vector<std::unique_ptr<Submission>> submitted; // in order
    std::vector<std::unique_ptr<Submission>> available;
    std::vector<VulkanMemory> availableStaging;
    VkCommandBuffer appCommandBuffer = VK_NULL_HANDLE;  // between beginRecord() and endRecord()

    // GPU times of the kernels in ms, printed at the end if the environment variable OIDN_VULKAN_PROFILE
    // is set. Not of those recorded into the command buffers of the application.
    static constexpr uint32_t maxQueries = 1024;
    bool profiling = false;
    std::map<std::string, std::vector<double>> profile;
    std::vector<std::string> profileOrder;

    // Semaphores the next submission waits for
    std::vector<VkSemaphore> waitSemaphores;
    std::vector<uint64_t> waitValues;

    struct RegisteredBuffer
    {
      VkBuffer buffer;
      size_t byteSize;
      int count;
    };
    std::map<VkDeviceAddress, RegisteredBuffer> buffers;

    std::map<std::tuple<const VulkanShader*, std::vector<uint32_t>, VkFormat>,
             std::unique_ptr<VulkanPipeline>> pipelines;

    bool fastPackHalf = false; // verified by the Int8 probe
    int coopMatDirect[2] = {-1, -1}; // for Int8 and FP16, -1 if unknown

    // Descriptor sets are never updated, so they may be in use by the command buffers of the application
    struct DescriptorSet
    {
      VkDescriptorSet set;
      VkDescriptorPool pool;
    };
    std::vector<VkDescriptorPool> descriptorPools;
    using DescriptorSetKey = std::tuple<VkDescriptorSetLayout, std::vector<const VulkanTexture*>,
                                        VkBuffer, VkDeviceSize>; // the last two are the uniform buffer
    std::map<DescriptorSetKey, DescriptorSet> descriptorSets;
  };

OIDN_NAMESPACE_END
