// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0 AND MIT

#include "core/context.h"
#include "vulkan_device.h"

OIDN_NAMESPACE_BEGIN

  class VulkanDeviceFactory : public VulkanDeviceFactoryBase
  {
  public:
    bool isDeviceSupported(VkInstance_T* instance, VkPhysicalDevice_T* physicalDevice) override
    {
      check(instance, physicalDevice);
      return VulkanDevice::isSupported(VulkanInstance(instance), physicalDevice);
    }

    Ref<Device> newDevice(VkInstance_T* instance, VkPhysicalDevice_T* physicalDevice, VkDevice_T* device,
                          VkQueue_T* internalQueue, uint32_t internalQueueFamilyIndex) override
    {
      check(instance, physicalDevice);
      if (device == nullptr)
        throw Exception(Error::InvalidArgument, "Vulkan device is null");
      if (internalQueue == nullptr)
        throw Exception(Error::InvalidArgument, "Vulkan queue is null");
      return makeRef<VulkanDevice>(instance, physicalDevice, device, internalQueue, internalQueueFamilyIndex);
    }

    Ref<Device> newDevice(const Ref<PhysicalDevice>& physicalDevice) override
    {
      assert(physicalDevice->type == DeviceType::Vulkan);
      return makeRef<VulkanDevice>(staticRefCast<VulkanPhysicalDevice>(physicalDevice));
    }

  private:
    static void check(VkInstance_T* instance, VkPhysicalDevice_T* physicalDevice)
    {
      if (instance == nullptr)
        throw Exception(Error::InvalidArgument, "Vulkan instance is null");
      if (physicalDevice == nullptr)
        throw Exception(Error::InvalidArgument, "Vulkan physical device is null");
    }
  };

  OIDN_DECLARE_INIT_MODULE(device_vulkan)
  {
    std::vector<Ref<PhysicalDevice>> physicalDevices;
    try
    {
      physicalDevices = VulkanDevice::getPhysicalDevices();
    }
    catch (const std::exception& e)
    {
      Context::get().printWarning(std::string("Vulkan devices are not available: ") + e.what());
    }
    Context::registerDeviceType<VulkanDeviceFactory>(DeviceType::Vulkan, physicalDevices);
  }

OIDN_NAMESPACE_END
