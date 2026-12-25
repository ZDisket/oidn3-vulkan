// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0 AND MIT

#include "vulkan_common.h"
#if !defined(_WIN32)
  #include <dlfcn.h>
#endif

OIDN_NAMESPACE_BEGIN

  namespace
  {
    template<typename F>
    F loadFunction(const std::vector<std::string>& libraries, const char* name)
    {
      for (const std::string& library : libraries)
      {
      #if defined(_WIN32)
        if (HMODULE module = LoadLibraryA(library.c_str()))
          if (auto f = reinterpret_cast<F>(reinterpret_cast<void*>(GetProcAddress(module, name))))
            return f;
      #else
        if (void* module = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL))
          if (auto f = reinterpret_cast<F>(dlsym(module, name)))
            return f;
      #endif
      }
      return nullptr;
    }

    std::string getErrorName(VkResult result)
    {
      switch (result)
      {
      case VK_ERROR_OUT_OF_HOST_MEMORY:          return "VK_ERROR_OUT_OF_HOST_MEMORY";
      case VK_ERROR_OUT_OF_DEVICE_MEMORY:        return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
      case VK_ERROR_INITIALIZATION_FAILED:       return "VK_ERROR_INITIALIZATION_FAILED";
      case VK_ERROR_DEVICE_LOST:                 return "VK_ERROR_DEVICE_LOST";
      case VK_ERROR_MEMORY_MAP_FAILED:           return "VK_ERROR_MEMORY_MAP_FAILED";
      case VK_ERROR_LAYER_NOT_PRESENT:           return "VK_ERROR_LAYER_NOT_PRESENT";
      case VK_ERROR_EXTENSION_NOT_PRESENT:       return "VK_ERROR_EXTENSION_NOT_PRESENT";
      case VK_ERROR_FEATURE_NOT_PRESENT:         return "VK_ERROR_FEATURE_NOT_PRESENT";
      case VK_ERROR_INCOMPATIBLE_DRIVER:         return "VK_ERROR_INCOMPATIBLE_DRIVER";
      case VK_ERROR_TOO_MANY_OBJECTS:            return "VK_ERROR_TOO_MANY_OBJECTS";
      case VK_ERROR_INVALID_EXTERNAL_HANDLE:     return "VK_ERROR_INVALID_EXTERNAL_HANDLE";
      default:                                   return "VkResult " + std::to_string(int(result));
      }
    }
  }

  void checkVkResult(VkResult result, const char* message)
  {
    if (result >= VK_SUCCESS)
      return;

    Error error;
    switch (result)
    {
    case VK_ERROR_OUT_OF_HOST_MEMORY:
    case VK_ERROR_OUT_OF_DEVICE_MEMORY:
    case VK_ERROR_TOO_MANY_OBJECTS:
      error = Error::OutOfMemory;
      break;
    case VK_ERROR_INCOMPATIBLE_DRIVER:
    case VK_ERROR_EXTENSION_NOT_PRESENT:
    case VK_ERROR_FEATURE_NOT_PRESENT:
      error = Error::UnsupportedHardware;
      break;
    default:
      error = Error::Unknown;
    }
    throw Exception(error, std::string(message) + " (" + getErrorName(result) + ")");
  }

  // -----------------------------------------------------------------------------------------------
  // VulkanLoader
  // -----------------------------------------------------------------------------------------------

  VulkanLoader::VulkanLoader()
  {
    // Loading the library the application uses returns the same module, so the handles of the
    // application are valid for our functions
    std::vector<std::string> libraries;
    std::string path;
    if (getEnvVar("OIDN_VULKAN_LIBRARY", path))
      libraries.push_back(path);
  #if defined(_WIN32)
    libraries.push_back("vulkan-1.dll");
  #elif defined(__APPLE__)
    libraries.insert(libraries.end(), {"libvulkan.1.dylib", "libvulkan.dylib", "libMoltenVK.dylib",
                                       "/usr/local/lib/libvulkan.1.dylib",
                                       "/opt/homebrew/lib/libvulkan.1.dylib"});
  #else
    libraries.insert(libraries.end(), {"libvulkan.so.1", "libvulkan.so"});
  #endif

    vkGetInstanceProcAddr = loadFunction<PFN_vkGetInstanceProcAddr>(libraries, "vkGetInstanceProcAddr");
    if (!vkGetInstanceProcAddr)
      return;

  #define OIDN_VK_LOAD(name) name = reinterpret_cast<PFN_##name>(vkGetInstanceProcAddr(nullptr, #name));
    OIDN_VK_GLOBAL_FUNCTIONS(OIDN_VK_LOAD)
  #undef OIDN_VK_LOAD
  }

  const VulkanLoader& VulkanLoader::get()
  {
    static const VulkanLoader loader;
    if (!loader.vkGetInstanceProcAddr || !loader.vkCreateInstance)
      throw Exception(Error::UnsupportedHardware, "the Vulkan loader library was not found");
    return loader;
  }

  // -----------------------------------------------------------------------------------------------
  // VulkanInstance
  // -----------------------------------------------------------------------------------------------

  VulkanInstance::VulkanInstance(VkInstance handle)
    : handle(handle)
  {
    const VulkanLoader& loader = VulkanLoader::get();

  #define OIDN_VK_LOAD(name) \
    name = reinterpret_cast<PFN_##name>(loader.vkGetInstanceProcAddr(handle, #name)); \
    if (!name) \
      throw Exception(Error::UnsupportedHardware, "missing Vulkan function: " #name);
    OIDN_VK_INSTANCE_FUNCTIONS(OIDN_VK_LOAD)
  #undef OIDN_VK_LOAD

    vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR =
      reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
        loader.vkGetInstanceProcAddr(handle, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
  }

  const VulkanInstance& VulkanInstance::get()
  {
    static const VulkanInstance instance = []()
    {
      const VulkanLoader& loader = VulkanLoader::get();

      uint32_t version = VK_API_VERSION_1_0;
      if (loader.vkEnumerateInstanceVersion)
        loader.vkEnumerateInstanceVersion(&version);
      if (version < VK_API_VERSION_1_2)
        throw Exception(Error::UnsupportedHardware, "Vulkan 1.2 is not supported");

      VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
      appInfo.pApplicationName   = "Open Image Denoise";
      appInfo.applicationVersion = OIDN_VERSION;
      appInfo.apiVersion         = version < VK_API_VERSION_1_3 ? VK_API_VERSION_1_2 : VK_API_VERSION_1_3;

      VkInstanceCreateInfo createInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
      createInfo.pApplicationInfo = &appInfo;

      // List the drivers which implement Vulkan on top of another API as well (e.g. MoltenVK)
      uint32_t count = 0;
      loader.vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
      std::vector<VkExtensionProperties> props(count);
      loader.vkEnumerateInstanceExtensionProperties(nullptr, &count, props.data());
      const char* extension = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
      for (const auto& prop : props)
      {
        if (std::string(prop.extensionName) == extension)
        {
          createInfo.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
          createInfo.enabledExtensionCount   = 1;
          createInfo.ppEnabledExtensionNames = &extension;
        }
      }

      VkInstance handle = VK_NULL_HANDLE;
      checkVkResult(loader.vkCreateInstance(&createInfo, nullptr, &handle),
                    "failed to create a Vulkan instance");
      return VulkanInstance(handle);
    }();

    return instance;
  }

  // -----------------------------------------------------------------------------------------------
  // VulkanDeviceFunctions
  // -----------------------------------------------------------------------------------------------

  void VulkanDeviceFunctions::init(const VulkanInstance& instance, VkDevice device)
  {
  #define OIDN_VK_LOAD(name) \
    name = reinterpret_cast<PFN_##name>(instance.vkGetDeviceProcAddr(device, #name));
  #define OIDN_VK_LOAD_REQUIRED(name) \
    OIDN_VK_LOAD(name) \
    if (!name) \
      throw Exception(Error::UnsupportedHardware, "missing Vulkan function: " #name);
    OIDN_VK_DEVICE_FUNCTIONS(OIDN_VK_LOAD_REQUIRED)
    OIDN_VK_DEVICE_EXTENSION_FUNCTIONS(OIDN_VK_LOAD)
  #undef OIDN_VK_LOAD_REQUIRED
  #undef OIDN_VK_LOAD
  }

OIDN_NAMESPACE_END
