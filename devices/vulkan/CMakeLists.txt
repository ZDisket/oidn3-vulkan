## Copyright 2026 ZDisket
## Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
## SPDX-License-Identifier: Apache-2.0 AND MIT

# The kernels are compiled in advance (see shaders/), so building needs neither a Vulkan SDK nor a
# shader compiler. The Vulkan loader is loaded at runtime.

add_library(OpenImageDenoise_device_vulkan SHARED
  vulkan_buffer.h
  vulkan_buffer.cpp
  vulkan_common.h
  vulkan_common.cpp
  vulkan_coopmat.h
  vulkan_coopmat.cpp
  vulkan_device.h
  vulkan_device.cpp
  vulkan_engine.h
  vulkan_engine.cpp
  vulkan_module.cpp
  vulkan_ops.h
  vulkan_ops.cpp
  vulkan_semaphore.h
  vulkan_semaphore.cpp
  vulkan_shaders.h
  vulkan_shaders.cpp
  vulkan_texture.h
  vulkan_texture.cpp
  ${OIDN_RESOURCE_FILE}
)

set_target_properties(OpenImageDenoise_device_vulkan PROPERTIES
  OUTPUT_NAME ${OIDN_LIBRARY_NAME}_device_vulkan
)
if(OIDN_LIBRARY_VERSIONED)
  set_target_properties(OpenImageDenoise_device_vulkan PROPERTIES VERSION ${PROJECT_VERSION})
endif()

target_include_directories(OpenImageDenoise_device_vulkan BEFORE PRIVATE
  ${PROJECT_SOURCE_DIR}/external/vulkan/include
)
find_package(Threads REQUIRED)
target_link_libraries(OpenImageDenoise_device_vulkan PRIVATE OpenImageDenoise_core Threads::Threads ${CMAKE_DL_LIBS})

# Only the sType of the Vulkan structures is initialized explicitly
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
  target_compile_options(OpenImageDenoise_device_vulkan PRIVATE -Wno-missing-field-initializers)
endif()

oidn_strip_symbols(OpenImageDenoise_device_vulkan)
oidn_install_module(OpenImageDenoise_device_vulkan)
