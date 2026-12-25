// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0 AND MIT

// Optional helper for applications which create the VkDevice they pass to oidnNewVulkanDevice.
//
// The library works on any device with Vulkan 1.2 and bufferDeviceAddress, but it is several times faster
// with some optional features. It cannot tell which ones the application has enabled on its device, so it
// does not use them unless it is told to:
//
//   OIDNVulkanFeatures f;
//   oidnGetVulkanFeatures(vkGetInstanceProcAddr, instance, physicalDevice, &f);    // what is supported
//   oidnEnableVulkanFeatures(&f, &features2, &features12, &features13, &coopMat);  // adds to the features
//   if (f.cooperativeMatrix)
//     extensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
//   ... vkCreateDevice ...
//   OIDNDevice device = oidnNewVulkanDevice(instance, physicalDevice, vkDevice, queue, queueFamilyIndex);
//   oidnSetVulkanDeviceFeatures(device, &f);
//   oidnCommitDevice(device);
//
// Header only, for C99 and C++. Include vulkan.h (or volk.h) with version 1.3.255 or newer before it.
// The two functions which access Vulkan do it through vkGetInstanceProcAddr, so nothing is linked. The last
// one is a macro calling the API of the library, which may be replaced if that is loaded at run time.

#pragma once

#include <stddef.h>
#include <string.h>
#include <stdlib.h>

#if !defined(VK_KHR_cooperative_matrix)
  #error "include Vulkan headers with VK_KHR_cooperative_matrix (1.3.255 or newer) before oidn_vulkan.h"
#endif

typedef struct OIDNVulkanFeatures
{
  // Vulkan 1.3 shaderIntegerDotProduct
  VkBool32 integerDotProduct;

  // VK_KHR_cooperative_matrix, and shaderInt8, vulkanMemoryModel, vulkanMemoryModelDeviceScope,
  // subgroupSizeControl, computeFullSubgroups
  VkBool32 cooperativeMatrix;

  // shaderStorageImageWriteWithoutFormat: only for textures with a format that has no equivalent in GLSL,
  // like BGRA
  VkBool32 storageImageWriteWithoutFormat;
} OIDNVulkanFeatures;

// Queries which of the optional features are supported. All of them are false below Vulkan 1.3. The instance
// must have been created with an apiVersion of 1.3 or newer too.
static inline void oidnGetVulkanFeatures(PFN_vkGetInstanceProcAddr getInstanceProcAddr, VkInstance instance,
                                         VkPhysicalDevice physicalDevice, OIDNVulkanFeatures* result)
{
  PFN_vkGetPhysicalDeviceProperties getProperties =
    (PFN_vkGetPhysicalDeviceProperties)getInstanceProcAddr(instance, "vkGetPhysicalDeviceProperties");
  PFN_vkGetPhysicalDeviceFeatures2 getFeatures2 =
    (PFN_vkGetPhysicalDeviceFeatures2)getInstanceProcAddr(instance, "vkGetPhysicalDeviceFeatures2");
  PFN_vkEnumerateDeviceExtensionProperties enumerateExtensions =
    (PFN_vkEnumerateDeviceExtensionProperties)getInstanceProcAddr(instance, "vkEnumerateDeviceExtensionProperties");

  VkPhysicalDeviceProperties props;
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopMat;
  VkPhysicalDeviceVulkan13Features features13;
  VkPhysicalDeviceVulkan12Features features12;
  VkPhysicalDeviceFeatures2 features2;
  VkExtensionProperties* extensions;
  uint32_t i, count = 0;
  VkBool32 hasCoopMat = VK_FALSE;

  memset(result, 0, sizeof(*result));
  if (!getProperties || !getFeatures2 || !enumerateExtensions)
    return;
  getProperties(physicalDevice, &props);
  if (props.apiVersion < VK_API_VERSION_1_3)
    return;

  enumerateExtensions(physicalDevice, NULL, &count, NULL);
  extensions = (VkExtensionProperties*)malloc((count + 1) * sizeof(VkExtensionProperties));
  if (extensions && enumerateExtensions(physicalDevice, NULL, &count, extensions) >= 0)
  {
    for (i = 0; i < count; ++i)
      if (strcmp(extensions[i].extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0)
        hasCoopMat = VK_TRUE;
  }
  free(extensions);

  memset(&coopMat, 0, sizeof(coopMat));
  memset(&features13, 0, sizeof(features13));
  memset(&features12, 0, sizeof(features12));
  memset(&features2, 0, sizeof(features2));
  coopMat.sType    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
  features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
  features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  features2.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  features2.pNext  = &features12;
  features12.pNext = &features13;
  features13.pNext = hasCoopMat ? &coopMat : NULL;
  getFeatures2(physicalDevice, &features2);

  result->integerDotProduct = features13.shaderIntegerDotProduct;
  result->cooperativeMatrix = coopMat.cooperativeMatrix &&
                              features12.shaderInt8 && features12.vulkanMemoryModel &&
                              features12.vulkanMemoryModelDeviceScope &&
                              features13.subgroupSizeControl && features13.computeFullSubgroups;
  result->storageImageWriteWithoutFormat = features2.features.shaderStorageImageWriteWithoutFormat;
}

// Adds the required feature and the optional ones to the structures that the application chains to its
// VkDeviceCreateInfo, without disabling anything. The coopMat structure is initialized and chained behind
// features13 if cooperative matrices are supported. If the application enables them itself, pass NULL, and
// set cooperativeMatrix in its own structure.
static inline void oidnEnableVulkanFeatures(const OIDNVulkanFeatures* f,
                                            VkPhysicalDeviceFeatures2* features2,
                                            VkPhysicalDeviceVulkan12Features* features12,
                                            VkPhysicalDeviceVulkan13Features* features13,
                                            VkPhysicalDeviceCooperativeMatrixFeaturesKHR* coopMat)
{
  features12->bufferDeviceAddress = VK_TRUE;
  if (f->storageImageWriteWithoutFormat)
    features2->features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
  if (f->integerDotProduct)
    features13->shaderIntegerDotProduct = VK_TRUE;
  if (f->cooperativeMatrix)
  {
    features12->shaderInt8                   = VK_TRUE;
    features12->vulkanMemoryModel            = VK_TRUE;
    features12->vulkanMemoryModelDeviceScope = VK_TRUE;
    features13->subgroupSizeControl          = VK_TRUE;
    features13->computeFullSubgroups         = VK_TRUE;
    if (coopMat)
    {
      memset(coopMat, 0, sizeof(*coopMat));
      coopMat->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
      coopMat->cooperativeMatrix = VK_TRUE;
      coopMat->pNext = features13->pNext;
      features13->pNext = coopMat;
    }
  }
}

// Tells the library which of the features are enabled. Must be called before committing the device. Setting
// one that is not enabled is an error which only the validation layers report.
#if !defined(OIDN_VULKAN_SET_DEVICE_BOOL)
  #define OIDN_VULKAN_SET_DEVICE_BOOL oidnSetDeviceBool
#endif
#define oidnSetVulkanDeviceFeatures(device, f) \
  do { \
    OIDN_VULKAN_SET_DEVICE_BOOL((device), "vulkanIntegerDotProduct", (f)->integerDotProduct != 0); \
    OIDN_VULKAN_SET_DEVICE_BOOL((device), "vulkanCooperativeMatrix", (f)->cooperativeMatrix != 0); \
    OIDN_VULKAN_SET_DEVICE_BOOL((device), "vulkanStorageImageWriteWithoutFormat", \
                                (f)->storageImageWriteWithoutFormat != 0); \
  } while (0)
