// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "vulkan_common.h"

OIDN_NAMESPACE_BEGIN

  class VulkanEngine;

  class VulkanPhysicalDevice : public PhysicalDevice
  {
  public:
    VkPhysicalDevice handle; // of VulkanInstance::get()

    VulkanPhysicalDevice(VkPhysicalDevice handle, int score);
  };

  // Implementations of the convolutions, whose results are identical
  enum class VulkanConvPath
  {
    Integer, // 32-bit integer arithmetic, needs no device feature
    Dot,     // integer dot product instructions
    CoopMat, // cooperative matrices
  };

  // Dimensions of the Int8 cooperative matrices: MxK pixels x input channels, KxN input x output channels
  struct VulkanCoopMatConfig
  {
    int M = 0, K = 0, N = 0;
    int subgroupSize = 0;
    bool requireSubgroupSize = false; // the size varies, so it must be requested for a pipeline
    bool hasFloat16 = false;          // whether there are also FP16 ones of 16 x 16 with FP32 sums
    bool probeDirect = false;         // whether the driver may have the layout of coopmat_direct.glsl

    explicit operator bool() const { return M > 0; }
  };

  class VulkanDevice : public VulkanDeviceBase
  {
  public:
    static std::vector<Ref<PhysicalDevice>> getPhysicalDevices();
    static bool isSupported(const VulkanInstance& instance, VkPhysicalDevice physicalDevice);

    // Uses the device and a queue of the application
    VulkanDevice(VkInstance instance, VkPhysicalDevice physicalDevice, VkDevice device,
                 VkQueue queue, uint32_t queueFamilyIndex);
    explicit VulkanDevice(const Ref<VulkanPhysicalDevice>& physicalDevice);
    ~VulkanDevice();

    DeviceType getType() const override { return DeviceType::Vulkan; }

    int getInt(const std::string& name) override;
    void setInt(const std::string& name, int value) override;

    // Pointers are device addresses, valid only if they are in the memory of a buffer of the device
    Storage getPtrStorage(const void* ptr) override;

    void flush() override;
    void wait() override;

    void beginRecord(VkCommandBuffer_T* commandBuffer) override;
    void endRecord() override;

    const VulkanInstance& getInstance() const { return instance; }
    const VulkanDeviceFunctions& getFunctions() const { return vk; }
    VkPhysicalDevice getPhysicalDevice() const { return physicalDevice; }
    VkDevice getHandle() const { return device; }
    const VkPhysicalDeviceLimits& getLimits() const { return props.limits; }
    bool isNVIDIA() const { return props.vendorID == 0x10DE; }
    size_t getMaxAllocationSize() const { return maxAllocationSize; }
    uint32_t getQueueFamilyIndex() const { return queueFamilyIndex; }
    bool isFloat16InputEnabled() const { return (float16Input || fastMode) && float16Enabled; }
    bool isFastModeAllowed() const { return fastMode; }
    bool isStorageImageWriteWithoutFormatEnabled() const { return writeWithoutFormatEnabled; }

    VulkanConvPath getConvPath() const { return convPath; }
    const VulkanCoopMatConfig& getCoopMatConfig() const { return coopMat; }

    // Whether low tiles with little shared memory are faster in the direct matrix kernels
    bool hasCompactTiles() const { return compactTiles; }

    // Returns the index of a memory type with all required and as many preferred properties as possible,
    // -1 if there is none
    int findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred,
                       VkMemoryPropertyFlags avoided = 0) const;
    VkMemoryPropertyFlags getMemoryTypeFlags(int type) const
    {
      return memoryProps.memoryTypes[type].propertyFlags;
    }

  private:
    void init() override;
    void createDevice();
    void initConvPath();
    void initCompactTiles();
    bool isCoopMatFast(const VkPhysicalDeviceDriverProperties& driverProps,
                       const VkPhysicalDeviceShaderIntegerDotProductProperties& dotProps,
                       const VkPhysicalDeviceSubgroupSizeControlProperties& sizeProps) const;
    VulkanEngine* getVulkanEngine() const;
    bool* findFeature(const std::string& name); // null if it is not the name of a feature

    VulkanInstance instance;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamilyIndex = 0;
    bool ownsDevice = false;
    VulkanDeviceFunctions vk;

    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties memoryProps{};
    size_t maxAllocationSize = SIZE_MAX;

    // Features enabled on the device: those of a device of the application cannot be queried, so they
    // are set as device parameters
    bool dotEnabled = false;
    bool coopMatEnabled = false; // together with the other features needed by the kernel
    bool writeWithoutFormatEnabled = false;
    bool float16Enabled = false;

    bool fastMode = false; // allow approximate arithmetic in direct matrix kernels
    bool float16Input = false; // whether the application allows FP16 for the inputs of the network

    VulkanConvPath convPath = VulkanConvPath::Integer;
    VulkanCoopMatConfig coopMat;
    bool compactTiles = false;
  };

OIDN_NAMESPACE_END
