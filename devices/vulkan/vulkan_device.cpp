// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0

#include "vulkan_device.h"
#include "vulkan_engine.h"
#include "vulkan_shaders.h"
#include "core/subdevice.h"
#include <charconv>
#include <cstring>
#include <iomanip>

OIDN_NAMESPACE_BEGIN

  namespace
  {
    // Adds a structure to a pNext chain
    template<typename Head, typename T>
    void chain(Head& head, T& next)
    {
      next.pNext = const_cast<void*>(static_cast<const void*>(head.pNext));
      head.pNext = &next;
    }

    std::vector<std::string> getDeviceExtensions(const VulkanInstance& instance, VkPhysicalDevice physicalDevice)
    {
      uint32_t count = 0;
      instance.vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, nullptr);
      std::vector<VkExtensionProperties> props(count);
      instance.vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, props.data());
      std::vector<std::string> names;
      for (const auto& prop : props)
        names.push_back(prop.extensionName);
      return names;
    }

    bool contains(const std::vector<std::string>& names, const std::string& name)
    {
      return std::find(names.begin(), names.end(), name) != names.end();
    }

    int getComputeQueueFamily(const VulkanInstance& instance, VkPhysicalDevice physicalDevice)
    {
      uint32_t count = 0;
      instance.vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &count, nullptr);
      std::vector<VkQueueFamilyProperties> families(count);
      instance.vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &count, families.data());

      // Prefer a family without graphics
      int family = -1;
      for (uint32_t i = 0; i < count; ++i)
      {
        const VkQueueFlags flags = families[i].queueFlags;
        if (families[i].queueCount == 0 || !(flags & VK_QUEUE_COMPUTE_BIT))
          continue;
        if (!(flags & VK_QUEUE_GRAPHICS_BIT))
          return int(i);
        if (family < 0)
          family = int(i);
      }
      return family;
    }

    std::string getVersionString(uint32_t version)
    {
      return std::to_string(VK_API_VERSION_MAJOR(version)) + "." +
             std::to_string(VK_API_VERSION_MINOR(version)) + "." +
             std::to_string(VK_API_VERSION_PATCH(version));
    }
  }

  // -----------------------------------------------------------------------------------------------
  // VulkanPhysicalDevice
  // -----------------------------------------------------------------------------------------------

  VulkanPhysicalDevice::VulkanPhysicalDevice(VkPhysicalDevice handle, int score)
    : PhysicalDevice(DeviceType::Vulkan, score),
      handle(handle)
  {
    const VulkanInstance& instance = VulkanInstance::get();

    VkPhysicalDeviceIDProperties idProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDevicePCIBusInfoPropertiesEXT pciProps{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    chain(props, idProps);
    pciAddressSupported = contains(getDeviceExtensions(instance, handle), VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
    if (pciAddressSupported)
      chain(props, pciProps);
    instance.vkGetPhysicalDeviceProperties2(handle, &props);

    name = props.properties.deviceName;

    static_assert(sizeof(uuid.bytes) == VK_UUID_SIZE, "unexpected UUID size");
    std::memcpy(uuid.bytes, idProps.deviceUUID, sizeof(uuid.bytes));
    uuidSupported = true;

    if (idProps.deviceLUIDValid)
    {
      static_assert(sizeof(luid.bytes) == VK_LUID_SIZE, "unexpected LUID size");
      std::memcpy(luid.bytes, idProps.deviceLUID, sizeof(luid.bytes));
      nodeMask = idProps.deviceNodeMask;
      luidSupported = true;
    }

    if (pciAddressSupported)
    {
      pciDomain   = int(pciProps.pciDomain);
      pciBus      = int(pciProps.pciBus);
      pciDevice   = int(pciProps.pciDevice);
      pciFunction = int(pciProps.pciFunction);
    }
  }

  // -----------------------------------------------------------------------------------------------
  // VulkanDevice
  // -----------------------------------------------------------------------------------------------

  std::vector<Ref<PhysicalDevice>> VulkanDevice::getPhysicalDevices()
  {
    const VulkanInstance& instance = VulkanInstance::get();

    uint32_t count = 0;
    checkVkResult(instance.vkEnumeratePhysicalDevices(instance.handle, &count, nullptr),
                  "failed to enumerate the Vulkan devices");
    std::vector<VkPhysicalDevice> handles(count);
    checkVkResult(instance.vkEnumeratePhysicalDevices(instance.handle, &count, handles.data()),
                  "failed to enumerate the Vulkan devices");
    handles.resize(count);

    std::vector<Ref<PhysicalDevice>> devices;
    for (VkPhysicalDevice handle : handles)
    {
      if (!isSupported(instance, handle))
        continue;

      // The devices of the native SYCL backend score at least 10
      VkPhysicalDeviceProperties props{};
      instance.vkGetPhysicalDeviceProperties(handle, &props);
      int score;
      switch (props.deviceType)
      {
      case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   score = 9; break;
      case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: score = 6; break;
      case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    score = 4; break;
      case VK_PHYSICAL_DEVICE_TYPE_CPU:            score = 1; break;
      default:                                     score = 2; break;
      }
      devices.push_back(makeRef<VulkanPhysicalDevice>(handle, score));
    }
    return devices;
  }

  bool VulkanDevice::isSupported(const VulkanInstance& instance, VkPhysicalDevice physicalDevice)
  {
    VkPhysicalDeviceProperties props{};
    instance.vkGetPhysicalDeviceProperties(physicalDevice, &props);
    if (props.apiVersion < VK_API_VERSION_1_2)
      return false;

    VkPhysicalDeviceBufferDeviceAddressFeatures bdaFeatures{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    chain(features, bdaFeatures);
    instance.vkGetPhysicalDeviceFeatures2(physicalDevice, &features);

    // The limits are the minimums required by Vulkan, so this only excludes broken drivers
    return bdaFeatures.bufferDeviceAddress &&
           getComputeQueueFamily(instance, physicalDevice) >= 0 &&
           props.limits.maxComputeWorkGroupInvocations >= 128 &&
           props.limits.maxComputeWorkGroupSize[0] >= 128 &&
           props.limits.maxComputeSharedMemorySize >= 16384 &&
           props.limits.maxPushConstantsSize >= 128;
  }

  VulkanDevice::VulkanDevice(VkInstance instance, VkPhysicalDevice physicalDevice, VkDevice device,
                             VkQueue queue, uint32_t queueFamilyIndex)
    : instance(instance),
      physicalDevice(physicalDevice),
      device(device),
      queue(queue),
      queueFamilyIndex(queueFamilyIndex)
  {}

  VulkanDevice::VulkanDevice(const Ref<VulkanPhysicalDevice>& physicalDevice)
    : instance(VulkanInstance::get()),
      physicalDevice(physicalDevice->handle),
      ownsDevice(true)
  {}

  VulkanDevice::~VulkanDevice()
  {
    subdevices.clear(); // destroys the engine, which waits for its commands
    if (ownsDevice && device)
      vk.vkDestroyDevice(device, nullptr);
  }

  void VulkanDevice::createDevice()
  {
    const std::vector<std::string> supportedExtensions = getDeviceExtensions(instance, physicalDevice);
    std::vector<const char*> extensions;
    const auto enableExtension = [&](const char* name)
    {
      if (!contains(supportedExtensions, name))
        return false;
      extensions.push_back(name);
      return true;
    };

    // Must be enabled if supported
    enableExtension("VK_KHR_portability_subset");

    // External memory and semaphores
  #if defined(_WIN32)
    enableExtension(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
    enableExtension(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME);
  #else
    if (enableExtension(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME))
      enableExtension(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    enableExtension(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
  #endif

    // Features: query everything that may be used, then enable only that
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan12Features features12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceShaderIntegerDotProductFeatures dotFeatures{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
    VkPhysicalDeviceSubgroupSizeControlFeatures subgroupFeatures{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopMatFeatures{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};

    chain(features, features12);
    const bool hasDot = props.apiVersion >= VK_API_VERSION_1_3 ||
                        enableExtension(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
    if (hasDot)
      chain(features, dotFeatures);
    const bool hasSubgroupSizeControl = props.apiVersion >= VK_API_VERSION_1_3 ||
                                        enableExtension(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
    if (hasSubgroupSizeControl)
      chain(features, subgroupFeatures);
    const bool hasCoopMat = enableExtension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    if (hasCoopMat)
      chain(features, coopMatFeatures);
    instance.vkGetPhysicalDeviceFeatures2(physicalDevice, &features);

    dotEnabled = dotFeatures.shaderIntegerDotProduct;
    coopMatEnabled = coopMatFeatures.cooperativeMatrix &&
                     subgroupFeatures.subgroupSizeControl && subgroupFeatures.computeFullSubgroups &&
                     features12.shaderInt8 && features12.vulkanMemoryModel &&
                     features12.vulkanMemoryModelDeviceScope;

    const VkPhysicalDeviceFeatures supportedFeatures = features.features;
    features.features = {};
    features.features.shaderStorageImageExtendedFormats = supportedFeatures.shaderStorageImageExtendedFormats;
    features.features.shaderStorageImageWriteWithoutFormat = supportedFeatures.shaderStorageImageWriteWithoutFormat;
    writeWithoutFormatEnabled = supportedFeatures.shaderStorageImageWriteWithoutFormat;
    const VkPhysicalDeviceVulkan12Features supportedFeatures12 = features12;
    features12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, supportedFeatures12.pNext};
    features12.bufferDeviceAddress = VK_TRUE;
    features12.timelineSemaphore   = supportedFeatures12.timelineSemaphore;
    features12.shaderInt8          = coopMatEnabled;
    float16Enabled = coopMatEnabled && supportedFeatures12.shaderFloat16;
    features12.shaderFloat16       = float16Enabled;
    features12.vulkanMemoryModel   = coopMatEnabled;
    features12.vulkanMemoryModelDeviceScope = coopMatEnabled; // the other kernels use atomics
    coopMatFeatures.cooperativeMatrixRobustBufferAccess = VK_FALSE;

    queueFamilyIndex = uint32_t(getComputeQueueFamily(instance, physicalDevice));
    const float priority = 1.f;
    VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queueInfo.queueFamilyIndex = queueFamilyIndex;
    queueInfo.queueCount       = 1;
    queueInfo.pQueuePriorities = &priority;

    VkDeviceCreateInfo createInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &features};
    createInfo.queueCreateInfoCount    = 1;
    createInfo.pQueueCreateInfos       = &queueInfo;
    createInfo.enabledExtensionCount   = uint32_t(extensions.size());
    createInfo.ppEnabledExtensionNames = extensions.data();
    checkVkResult(instance.vkCreateDevice(physicalDevice, &createInfo, nullptr, &device),
                  "failed to create a Vulkan device");
  }

  // Returns whether the cooperative matrices are known to be faster than the integer dot products. The
  // drivers do not tell this, and some support them on devices without the hardware, where they are very slow.
  bool VulkanDevice::isCoopMatFast(const VkPhysicalDeviceDriverProperties& driverProps,
                                   const VkPhysicalDeviceShaderIntegerDotProductProperties& dotProps,
                                   const VkPhysicalDeviceSubgroupSizeControlProperties& sizeProps) const
  {
    switch (props.vendorID)
    {
    case 0x10DE: // NVIDIA
      return true;
    case 0x1002: // AMD: the drivers other than RADV support them on all devices. RDNA3 introduced both the
                 // hardware for the matrices and that for dot products with mixed signedness.
      return driverProps.driverID == VK_DRIVER_ID_MESA_RADV ||
             dotProps.integerDotProduct4x8BitPackedMixedSignednessAccelerated;
    case 0x8086: // Intel: since Xe2, the first one with this minimum. The Windows driver has known hangs.
      return driverProps.driverID == VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA && sizeProps.minSubgroupSize >= 16;
    default:
      return false;
    }
  }

  void VulkanDevice::initConvPath()
  {
    // OIDN_VULKAN_CONV overrides the selection for testing
    std::string path;
    getEnvVar("OIDN_VULKAN_CONV", path);
    getEnvVar("OIDN_VULKAN_FAST_MODE", fastMode);
    std::string scale;
    if (getEnvVar("OIDN_VULKAN_TEMPORAL_SCALE", scale))
    {
      int value;
      const char* end = scale.data() + scale.size();
      auto result = std::from_chars(scale.data(), end, value);
      if (result.ec != std::errc() || result.ptr != end)
        throw Exception(Error::InvalidArgument, "OIDN_VULKAN_TEMPORAL_SCALE must be an integer");
      setInt("vulkanTemporalScale", value);
    }
    getEnvVar("OIDN_VULKAN_FLOAT16_INPUT", float16Input); // overrides vulkanFloat16Input

    VkPhysicalDeviceDriverProperties driverProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceSubgroupProperties subgroupProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceShaderIntegerDotProductProperties dotProps{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES};
    VkPhysicalDeviceSubgroupSizeControlProperties sizeProps{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
    VkPhysicalDeviceCooperativeMatrixPropertiesKHR coopMatProps{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    chain(props2, driverProps);
    chain(props2, subgroupProps);
    if (dotEnabled || coopMatEnabled) // needs Vulkan 1.3 or the extensions
      chain(props2, dotProps);
    if (coopMatEnabled)
    {
      chain(props2, sizeProps);
      chain(props2, coopMatProps);
    }
    instance.vkGetPhysicalDeviceProperties2(physicalDevice, &props2);

    // Select the size of the cooperative matrices, the largest one there is a kernel for
    if (coopMatEnabled && instance.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR &&
        (coopMatProps.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
        props.limits.maxComputeSharedMemorySize >= 32768)
    {
      uint32_t count = 0;
      instance.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(physicalDevice, &count, nullptr);
      std::vector<VkCooperativeMatrixPropertiesKHR> configs(
        count, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
      instance.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(physicalDevice, &count, configs.data());
      configs.resize(count);

      const auto hasKernel = [](const VkCooperativeMatrixPropertiesKHR& c)
      {
        for (int i = 0; i < vkshaders::numConvBlockCoopMat; ++i)
        {
          const VulkanCoopMatShader& variant = vkshaders::convBlockCoopMat[i];
          if (c.MSize == uint32_t(variant.M) && c.KSize == uint32_t(variant.K) && c.NSize == uint32_t(variant.N))
            return true;
        }
        return false;
      };

      for (const auto& c : configs)
      {
        if (c.AType == VK_COMPONENT_TYPE_SINT8_KHR && c.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
            c.CType == VK_COMPONENT_TYPE_SINT32_KHR && c.ResultType == VK_COMPONENT_TYPE_SINT32_KHR &&
            c.scope == VK_SCOPE_SUBGROUP_KHR && !c.saturatingAccumulation && hasKernel(c) &&
            c.MSize * c.KSize * c.NSize > uint32_t(coopMat.M * coopMat.K * coopMat.N))
        {
          coopMat.M = int(c.MSize);
          coopMat.K = int(c.KSize);
          coopMat.N = int(c.NSize);
        }

        if (c.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
            c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && c.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
            c.scope == VK_SCOPE_SUBGROUP_KHR && c.MSize == 16 && c.KSize == 16 && c.NSize == 16)
          coopMat.hasFloat16 = true;
      }

      // The workgroups must consist of full subgroups, so their size must be known
      coopMat.subgroupSize = int(subgroupProps.subgroupSize);
      if (sizeProps.minSubgroupSize != sizeProps.maxSubgroupSize)
      {
        if (sizeProps.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT)
          coopMat.requireSubgroupSize = true;
        else
          coopMat = {};
        if (props.vendorID == 0x8086 && sizeProps.minSubgroupSize <= 16)
          coopMat.subgroupSize = 16; // the native one of the matrix units
      }
      if (coopMat.subgroupSize % 8 != 0) // an invocation requantizes 4 of 32 channels
        coopMat = {};
    }

    // The layout of the elements was found only on NVIDIA, and is checked before it is used
    coopMat.probeDirect = coopMat.M == 16 && coopMat.K == 32 && coopMat.N == 16 && coopMat.subgroupSize == 32 &&
                          isNVIDIA() && path != "coopmat-generic";

    // Select the fastest path
    const bool dotFast = dotProps.integerDotProduct4x8BitPackedSignedAccelerated &&
                         !(driverProps.driverID == VK_DRIVER_ID_MESA_TURNIP && (props.deviceID >> 24) == 6);
    if (coopMat && (path.empty() ? isCoopMatFast(driverProps, dotProps, sizeProps)
                                 : path == "coopmat" || path == "coopmat-generic"))
      convPath = VulkanConvPath::CoopMat;
    else if (dotEnabled && (path.empty() ? dotFast : path == "dot"))
      convPath = VulkanConvPath::Dot;
    else
      convPath = VulkanConvPath::Integer;

    if (convPath == VulkanConvPath::CoopMat && coopMat.probeDirect)
      initCompactTiles();
  }

  // Four-row tiles reduce shared memory and register pressure on the RTX 3060. Restrict
  // automatic selection to small GA10x devices with a known SM count.
  void VulkanDevice::initCompactTiles()
  {
    const bool isAmpere = props.deviceID >= 0x2200 && props.deviceID < 0x2600;
    if (isAmpere && contains(getDeviceExtensions(instance, physicalDevice), VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME))
    {
      VkPhysicalDeviceShaderSMBuiltinsPropertiesNV smProps{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV};
      VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
      chain(props2, smProps);
      instance.vkGetPhysicalDeviceProperties2(physicalDevice, &props2);
      compactTiles = smProps.shaderSMCount > 0 && smProps.shaderSMCount <= 32;
    }
    getEnvVar("OIDN_VULKAN_COMPACT", compactTiles); // for testing
  }

  void VulkanDevice::init()
  {
    if (!physicalDevice)
      throw Exception(Error::InvalidArgument, "Vulkan physical device is null");
    if (!isSupported(instance, physicalDevice))
      throw Exception(Error::UnsupportedHardware, "unsupported Vulkan device");

    VkPhysicalDeviceMaintenance3Properties maintenance3{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    chain(props2, maintenance3);
    instance.vkGetPhysicalDeviceProperties2(physicalDevice, &props2);
    props = props2.properties;
    maxAllocationSize = size_t(maintenance3.maxMemoryAllocationSize);
    instance.vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memoryProps);

    if (ownsDevice)
      createDevice();
    vk.init(instance, device);
    if (ownsDevice)
      vk.vkGetDeviceQueue(device, queueFamilyIndex, 0, &queue);
    initConvPath();

    if (isVerbose())
    {
      std::cout << "  Device    : " << props.deviceName << std::endl;
      std::cout << "    Type    : Vulkan" << std::endl;
      std::cout << "    Version : " << getVersionString(props.apiVersion) << std::endl;
      std::cout << "    Conv    : ";
      switch (convPath)
      {
      case VulkanConvPath::CoopMat:
        std::cout << "cooperative matrix " << coopMat.M << "x" << coopMat.K << "x" << coopMat.N
                  << ", subgroup size " << coopMat.subgroupSize
                  << (compactTiles ? ", compact tiles requested" : "");
        break;
      case VulkanConvPath::Dot:     std::cout << "integer dot product"; break;
      case VulkanConvPath::Integer: std::cout << "integer"; break;
      }
      std::cout << std::endl;
      std::cout << "  Backend   : " << (ownsDevice ? "own device" : "application device")
                << ", queue family " << queueFamilyIndex << std::endl;
    }

    subdevices.emplace_back(new Subdevice(std::unique_ptr<Engine>(
      new VulkanEngine(this, queue, queueFamilyIndex))));

    // Set device properties
    floatTensorTraits.actDataType    = DataType::Float16;
    floatTensorTraits.weightDataType = DataType::Float16;
    floatTensorTraits.biasDataType   = DataType::Float32;
    floatTensorTraits.actLayout      = TensorLayout::chw;
    floatTensorTraits.weightLayout   = TensorLayout::oihw;
    floatTensorTraits.BC             = 4;

    int8TensorTraits.actDataType    = DataType::UInt8;
    int8TensorTraits.weightDataType = DataType::Int8;
    int8TensorTraits.biasDataType   = DataType::Float32;
    int8TensorTraits.actLayout      = TensorLayout::Chw32c;
    int8TensorTraits.weightLayout   = convPath == VulkanConvPath::CoopMat ? TensorLayout::OIhw32i32o
                                                                          : TensorLayout::OIhw4o8i8o4i;
    int8TensorTraits.BC             = 32;

  #if defined(_WIN32)
    if (vk.vkGetMemoryWin32HandleKHR)
      externalMemoryTypes = ExternalMemoryTypeFlag::OpaqueWin32 | ExternalMemoryTypeFlag::OpaqueWin32KMT |
                            ExternalMemoryTypeFlag::D3D11Texture | ExternalMemoryTypeFlag::D3D11TextureKMT |
                            ExternalMemoryTypeFlag::D3D12Heap | ExternalMemoryTypeFlag::D3D12Resource |
                            ExternalMemoryTypeFlag::Dedicated;
    if (vk.vkImportSemaphoreWin32HandleKHR)
      externalSemaphoreTypes = ExternalSemaphoreTypeFlag::OpaqueWin32 |
                               ExternalSemaphoreTypeFlag::OpaqueWin32KMT |
                               ExternalSemaphoreTypeFlag::D3D12Fence |
                               ExternalSemaphoreTypeFlag::TimelineSemaphoreWin32;
  #else
    if (vk.vkGetMemoryFdKHR)
    {
      externalMemoryTypes = ExternalMemoryTypeFlag::OpaqueFD | ExternalMemoryTypeFlag::Dedicated;
      if (contains(getDeviceExtensions(instance, physicalDevice), VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME))
        externalMemoryTypes |= ExternalMemoryTypeFlag::DMABuf;
    }
    if (vk.vkImportSemaphoreFdKHR)
      externalSemaphoreTypes = ExternalSemaphoreTypeFlag::OpaqueFD |
                               ExternalSemaphoreTypeFlag::TimelineSemaphoreFD;
  #endif

  #if defined(OIDN_TEXTURE)
    textureSupported = true;
  #endif

    // The filter may be recorded into command buffers, where the host cannot be called back
    progressMonitorSupported = false;
  }

  // The parameters tell which features are enabled on the device of the application
  bool* VulkanDevice::findFeature(const std::string& name)
  {
    if (name == "vulkanCooperativeMatrix")
      return &coopMatEnabled;
    else if (name == "vulkanIntegerDotProduct")
      return &dotEnabled;
    else if (name == "vulkanStorageImageWriteWithoutFormat")
      return &writeWithoutFormatEnabled;
    else if (name == "vulkanShaderFloat16")
      return &float16Enabled;
    else
      return nullptr;
  }

  int VulkanDevice::getInt(const std::string& name)
  {
    if (const bool* enabled = findFeature(name))
      return *enabled;
    if (name == "vulkanTemporalScale")
      return temporalScalePercent;
    if (name == "vulkanFastMode")
      return fastMode;
    if (name == "vulkanFloat16Input")
      return float16Input;
    return Device::getInt(name);
  }

  void VulkanDevice::setInt(const std::string& name, int value)
  {
    if (bool* enabled = findFeature(name))
    {
      if (ownsDevice)
        throw Exception(Error::InvalidOperation, "'" + name + "' can be set only if the device was created "
                                                 "from a Vulkan device of the application");
      *enabled = (value != 0);
      dirty = true;
    }
    else if (name == "vulkanTemporalScale")
    {
      if (value < 50 || value > 100)
        throw Exception(Error::InvalidArgument, "vulkanTemporalScale must be between 50 and 100");
      temporalScalePercent = value;
      dirty = true;
    }
    else if (name == "vulkanFastMode")
    {
      fastMode = (value != 0);
      dirty = true;
    }
    else if (name == "vulkanFloat16Input")
    {
      float16Input = (value != 0);
      dirty = true;
    }
    else
      Device::setInt(name, value);
  }

  int VulkanDevice::findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags required,
                                   VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags avoided) const
  {
    int best = -1, bestScore = -1;
    for (uint32_t i = 0; i < memoryProps.memoryTypeCount; ++i)
    {
      const VkMemoryPropertyFlags flags = memoryProps.memoryTypes[i].propertyFlags;
      if (!(typeBits & (1u << i)) || (flags & required) != required ||
          (flags & (VK_MEMORY_PROPERTY_PROTECTED_BIT | VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD)))
        continue;
      const int score = ((flags & preferred) == preferred ? 2 : 0) + ((flags & avoided) ? 0 : 1);
      if (score > bestScore)
      {
        best = int(i);
        bestScore = score;
      }
    }
    return best;
  }

  VulkanEngine* VulkanDevice::getVulkanEngine() const
  {
    return static_cast<VulkanEngine*>(getEngine());
  }

  Storage VulkanDevice::getPtrStorage(const void* ptr)
  {
    return getVulkanEngine()->findBuffer(ptr, 0).first ? Storage::Device : Storage::Undefined;
  }

  void VulkanDevice::flush()
  {
    if (!subdevices.empty()) // the device may be not committed
      getVulkanEngine()->flush();
  }

  void VulkanDevice::wait()
  {
    if (!subdevices.empty())
      getVulkanEngine()->wait();
  }

  void VulkanDevice::beginRecord(VkCommandBuffer_T* commandBuffer)
  {
    if (!commandBuffer)
      throw Exception(Error::InvalidArgument, "Vulkan command buffer is null");
    getVulkanEngine()->beginRecord(commandBuffer);
  }

  void VulkanDevice::endRecord()
  {
    getVulkanEngine()->endRecord();
  }

OIDN_NAMESPACE_END
