## Copyright 2020 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

# The apps need the Vulkan loader library, unlike the Vulkan device, which loads it at run time
if(OIDN_DEVICE_VULKAN)
  find_package(Vulkan)
  if(NOT Vulkan_FOUND)
    message(WARNING "The Vulkan loader library was not found (e.g. in the Vulkan SDK): the example and test apps will not be built")
    return()
  endif()
endif()

add_subdirectory(utils)

macro(oidn_add_app APP_NAME)
  add_executable(${APP_NAME} ${ARGN} ${OIDN_RESOURCE_FILE})
  target_link_libraries(${APP_NAME} PRIVATE OpenImageDenoise_common OpenImageDenoise_utils OpenImageDenoise)
  install(TARGETS ${APP_NAME} DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT apps)
endmacro()

oidn_add_app(oidnDenoise oidnDenoise.cpp)
oidn_add_app(oidnBenchmark oidnBenchmark.cpp)

oidn_add_app(oidnTest oidnTest.cpp "${PROJECT_SOURCE_DIR}/external/catch.hpp")
if(OIDN_DEVICE_D3D12)
  target_link_libraries(oidnTest PRIVATE d3d12 dxgi)
endif()
if(OIDN_DEVICE_VULKAN)
  target_link_libraries(oidnTest PRIVATE Vulkan::Vulkan)
endif()
