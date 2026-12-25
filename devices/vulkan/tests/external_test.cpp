// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0 AND MIT

// Tests the import of external memory and timeline semaphores (POSIX file descriptors), and oidn_vulkan.h.
//
//   g++ -std=c++11 external_test.cpp -I<build>/include/OpenImageDenoise -I../../../include -I../../../external/vulkan/include
//       -L<build> -lOpenImageDenoise -lvulkan -o external_test
//
// The application writes the images into memory of its own device and signals; OIDN waits, filters and
// signals; the application waits and reads. The result must equal that of ordinary OIDN buffers. Runs once
// with a device created by OIDN, and once with the device of the application.

#include <vulkan/vulkan.h>
#include <OpenImageDenoise/oidn_vulkan.h>
#include <OpenImageDenoise/oidn.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) \
  do { if (!(x)) { printf("FAILED at line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
#define VK(x) CHECK((x) == VK_SUCCESS)

static int numMessages = 0;

static VKAPI_ATTR VkBool32 VKAPI_CALL onMessage(VkDebugUtilsMessageSeverityFlagBitsEXT,
                                                VkDebugUtilsMessageTypeFlagsEXT,
                                                const VkDebugUtilsMessengerCallbackDataEXT* data, void*)
{
  printf("validation: %s\n", data->pMessage);
  numMessages++;
  return VK_FALSE;
}

struct App
{
  VkInstance instance;
  VkPhysicalDevice physicalDevice;
  VkDevice device;
  VkQueue queue;
  uint32_t family = 0;
  VkCommandPool pool;
  OIDNVulkanFeatures features;

  explicit App(bool validate)
  {
    VkApplicationInfo appInfo = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.apiVersion = VK_API_VERSION_1_3;
    const char* layer = "VK_LAYER_KHRONOS_validation";
    const char* debug = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
    VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ii.pApplicationInfo = &appInfo;
    ii.enabledLayerCount = ii.enabledExtensionCount = validate ? 1 : 0;
    ii.ppEnabledLayerNames = &layer;
    ii.ppEnabledExtensionNames = &debug;
    VK(vkCreateInstance(&ii, nullptr, &instance));

    if (validate)
    {
      VkDebugUtilsMessengerCreateInfoEXT mi = {VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
      mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
      mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
      mi.pfnUserCallback = onMessage;
      VkDebugUtilsMessengerEXT messenger;
      VK(((PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"))
           (instance, &mi, nullptr, &messenger));
    }

    uint32_t count = 1;
    CHECK(vkEnumeratePhysicalDevices(instance, &count, &physicalDevice) >= 0 && count == 1);
    count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &count, families.data());
    while (!(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT))
      family++;

    VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopMat;
    f2.pNext = &f12;
    f12.pNext = &f13;
    f12.timelineSemaphore = VK_TRUE;
    oidnGetVulkanFeatures(vkGetInstanceProcAddr, instance, physicalDevice, &features);
    oidnEnableVulkanFeatures(&features, &f2, &f12, &f13, &coopMat);

    std::vector<const char*> extensions = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
                                           VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME};
    if (features.cooperativeMatrix)
      extensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    const float priority = 1;
    VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = family;
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    di.pNext = &f2;
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    di.enabledExtensionCount = (uint32_t)extensions.size();
    di.ppEnabledExtensionNames = extensions.data();
    VK(vkCreateDevice(physicalDevice, &di, nullptr, &device));
    vkGetDeviceQueue(device, family, 0, &queue);
    VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.queueFamilyIndex = family;
    VK(vkCreateCommandPool(device, &pi, nullptr, &pool));
  }
};

struct Buffer
{
  VkBuffer buffer;
  VkDeviceMemory memory;
  VkDeviceSize memorySize;
  float* ptr = nullptr;

  Buffer(App& app, VkDeviceSize size, bool shared)
  {
    VkExternalMemoryBufferCreateInfo eb = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    eb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.pNext = shared ? &eb : nullptr;
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               (shared ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT : 0);
    VK(vkCreateBuffer(app.device, &bi, nullptr, &buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(app.device, buffer, &req);
    VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(app.physicalDevice, &props);
    const VkMemoryPropertyFlags flags = shared ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT :
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = 0;
    while (!(req.memoryTypeBits >> type & 1) || (props.memoryTypes[type].propertyFlags & flags) != flags)
      CHECK(++type < props.memoryTypeCount);
    VkExportMemoryAllocateInfo em = {VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    em.handleTypes = eb.handleTypes;
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = shared ? &em : nullptr;
    ai.allocationSize = memorySize = req.size;
    ai.memoryTypeIndex = type;
    VK(vkAllocateMemory(app.device, &ai, nullptr, &memory));
    VK(vkBindBufferMemory(app.device, buffer, memory, 0));
    if (!shared)
      VK(vkMapMemory(app.device, memory, 0, VK_WHOLE_SIZE, 0, (void**)&ptr));
  }
};

static VkSemaphore newSemaphore(App& app, int& fd)
{
  VkExportSemaphoreCreateInfo es = {VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
  es.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
  VkSemaphoreTypeCreateInfo ti = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
  ti.pNext = &es;
  ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  VkSemaphoreCreateInfo si = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  si.pNext = &ti;
  VkSemaphore semaphore;
  VK(vkCreateSemaphore(app.device, &si, nullptr, &semaphore));
  VkSemaphoreGetFdInfoKHR gi = {VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
  gi.semaphore = semaphore;
  gi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
  VK(((PFN_vkGetSemaphoreFdKHR)vkGetDeviceProcAddr(app.device, "vkGetSemaphoreFdKHR"))(app.device, &gi, &fd));
  return semaphore;
}

// Copies between a private and the shared buffer, which is acquired from or released to OIDN
static void submitCopy(App& app, VkBuffer src, VkBuffer dst, VkDeviceSize size, bool toOIDN,
                       VkSemaphore semaphore, uint64_t value)
{
  VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = app.pool;
  ai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  VK(vkAllocateCommandBuffers(app.device, &ai, &cmd));
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  VK(vkBeginCommandBuffer(cmd, &bi));
  VkBufferMemoryBarrier b = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  b.buffer = toOIDN ? dst : src;
  b.size = VK_WHOLE_SIZE;
  b.srcAccessMask = toOIDN ? VK_ACCESS_TRANSFER_WRITE_BIT : 0;
  b.dstAccessMask = toOIDN ? 0 : VK_ACCESS_TRANSFER_READ_BIT;
  b.srcQueueFamilyIndex = toOIDN ? app.family : VK_QUEUE_FAMILY_EXTERNAL;
  b.dstQueueFamilyIndex = toOIDN ? VK_QUEUE_FAMILY_EXTERNAL : app.family;
  const VkBufferCopy copy = {0, 0, size};
  if (!toOIDN)
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         0, nullptr, 1, &b, 0, nullptr);
  vkCmdCopyBuffer(cmd, src, dst, 1, &copy);
  if (toOIDN)
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0,
                         0, nullptr, 1, &b, 0, nullptr);
  VK(vkEndCommandBuffer(cmd));

  const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
  VkTimelineSemaphoreSubmitInfo ti = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
  VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.pNext = &ti;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd;
  if (toOIDN)
  {
    ti.signalSemaphoreValueCount = si.signalSemaphoreCount = 1;
    ti.pSignalSemaphoreValues = &value;
    si.pSignalSemaphores = &semaphore;
  }
  else
  {
    ti.waitSemaphoreValueCount = si.waitSemaphoreCount = 1;
    ti.pWaitSemaphoreValues = &value;
    si.pWaitSemaphores = &semaphore;
    si.pWaitDstStageMask = &stage;
  }
  VK(vkQueueSubmit(app.queue, 1, &si, VK_NULL_HANDLE));
}

static void checkDevice(OIDNDevice device)
{
  const char* message;
  if (oidnGetDeviceError(device, &message) != OIDN_ERROR_NONE)
  {
    printf("FAILED: %s\n", message);
    exit(1);
  }
}

static OIDNFilter newFilter(OIDNDevice device, OIDNBuffer buffer, size_t w, size_t h)
{
  const size_t image = w * h * 3 * sizeof(float);
  const char* names[] = {"color", "albedo", "normal", "output"};
  OIDNFilter filter = oidnNewFilter(device, "RTViewportSpatialDenoise");
  for (int i = 0; i < 4; ++i)
    oidnSetFilterImage(filter, names[i], buffer, OIDN_FORMAT_FLOAT3, w, h, i * image, 0, 0);
  oidnCommitFilter(filter);
  checkDevice(device);
  return filter;
}

static void test(App& app, bool ownDevice)
{
  const size_t w = 641, h = 359, numFloats = w * h * 3, image = numFloats * sizeof(float);
  std::vector<float> images(numFloats * 4), expected(numFloats);
  srand(1);
  for (size_t i = 0; i < numFloats * 3; ++i)
    images[i] = rand() / float(RAND_MAX) * (i < numFloats && rand() % 16 == 0 ? 20.f : 1.f);

  OIDNDevice device = ownDevice ? oidnNewDevice(OIDN_DEVICE_TYPE_VULKAN) :
    oidnNewVulkanDevice(app.instance, app.physicalDevice, app.device, app.queue, app.family);
  CHECK(device);
  if (!ownDevice)
    oidnSetVulkanDeviceFeatures(device, &app.features);
  oidnCommitDevice(device);
  checkDevice(device);
  CHECK(oidnGetDeviceInt(device, "externalMemoryTypes") & OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD);
  CHECK(oidnGetDeviceInt(device, "externalSemaphoreTypes") &
        OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_TIMELINE_SEMAPHORE_FD);

  // Expected result
  OIDNBuffer plain = oidnNewBufferWithStorage(device, 4 * image, OIDN_STORAGE_DEVICE);
  oidnWriteBuffer(plain, 0, 3 * image, images.data());
  OIDNFilter filter = newFilter(device, plain, w, h);
  oidnExecuteFilter(filter);
  oidnReadBuffer(plain, 3 * image, image, expected.data());
  checkDevice(device);
  oidnReleaseFilter(filter);
  oidnReleaseBuffer(plain);

  // The same through shared memory
  Buffer shared(app, 4 * image, true), upload(app, 3 * image, false), download(app, 4 * image, false);
  int memoryFD, inputFD, outputFD;
  VkMemoryGetFdInfoKHR gi = {VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
  gi.memory = shared.memory;
  gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  VK(((PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(app.device, "vkGetMemoryFdKHR"))(app.device, &gi, &memoryFD));
  VkSemaphore inputReady = newSemaphore(app, inputFD), outputReady = newSemaphore(app, outputFD);

  OIDNBuffer buffer = oidnNewSharedBufferFromFD(device, OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD,
                                                memoryFD, shared.memorySize);
  checkDevice(device);
  OIDNSemaphore input = oidnNewSharedSemaphoreFromFD(
    device, OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_TIMELINE_SEMAPHORE_FD, inputFD);
  OIDNSemaphore output = oidnNewSharedSemaphoreFromFD(
    device, OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_TIMELINE_SEMAPHORE_FD, outputFD);
  checkDevice(device);
  CHECK(buffer && input && output);
  filter = newFilter(device, buffer, w, h);

  float worst = 0;
  for (uint64_t value = 1; value <= 3; ++value)
  {
    memcpy(upload.ptr, images.data(), 3 * image);
    submitCopy(app, upload.buffer, shared.buffer, 3 * image, true, inputReady, value);
    oidnWaitSemaphoresAsync(device, &input, &value, nullptr, 1);
    oidnExecuteFilterAsync(filter);
    oidnSignalSemaphoresAsync(device, &output, &value, 1);
    checkDevice(device);
    submitCopy(app, shared.buffer, download.buffer, 4 * image, false, outputReady, value);
    VK(vkQueueWaitIdle(app.queue));
    for (size_t i = 0; i < numFloats; ++i)
      worst = std::fmax(worst, std::fabs(download.ptr[3 * numFloats + i] - expected[i]));
    memset(download.ptr, 0, 4 * image);
  }
  float sum = 0;
  for (float v : expected)
    sum += v;
  printf("%s: largest difference %g, mean of the output %g\n",
         ownDevice ? "device of OIDN" : "device of the application", worst, sum / numFloats);
  CHECK(worst == 0 && sum > 0);

  oidnSyncDevice(device);
  oidnReleaseFilter(filter);
  oidnReleaseBuffer(buffer);
  oidnReleaseSemaphore(input);
  oidnReleaseSemaphore(output);
  checkDevice(device);
  oidnReleaseDevice(device);
}

int main(int argc, char* argv[])
{
  App app(argc > 1 && strcmp(argv[1], "--validate") == 0);
  test(app, true);
  test(app, false);
  CHECK(numMessages == 0);
  printf("passed\n");
}
