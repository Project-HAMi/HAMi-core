cmake_minimum_required (VERSION 3.18)
project (libvgpu)


# set(CMAKE_VERBOSE_MAKEFILE ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
#set(CUDA_FILES libcuda_hook.c libcuda_context.c libcuda_device.c libcuda_stream.c libcuda_memory.c)

add_subdirectory(multiprocess)
add_subdirectory(allocator)
add_subdirectory(cuda)
add_subdirectory(nvml)
add_subdirectory(vulkan)

set(LIBVGPU vgpu)
# libvgpu.so: HAMi-core only. Vulkan layer code lives in libvgpu_vk.so.
add_library(${LIBVGPU} SHARED libvgpu.c dlsym_entry.S utils.c log_utils.c hostpid_broker.c hostpid_fallback_lock.c hami_core_export.c $<TARGET_OBJECTS:nvml_mod> $<TARGET_OBJECTS:cuda_mod> $<TARGET_OBJECTS:allocator_mod> $<TARGET_OBJECTS:multiprocess_mod>)
target_compile_options(${LIBVGPU} PUBLIC ${LIBRARY_COMPILE_FLAGS})
target_link_libraries(${LIBVGPU} PUBLIC -lcuda -lnvidia-ml -lpthread)

# libvgpu_vk.so: Vulkan implicit-layer code. Activated via
# /etc/vulkan/implicit_layer.d/hami.json (see etc/vulkan/implicit_layer.d/hami.json).
# DT_NEEDED links libvgpu.so so the loader resolves the hami_core_*
# wrappers when the Vulkan loader dlopen()s us.
set(LIBVGPU_VK vgpu_vk)
add_library(${LIBVGPU_VK} SHARED $<TARGET_OBJECTS:vulkan_mod>)
target_compile_options(${LIBVGPU_VK} PUBLIC ${LIBRARY_COMPILE_FLAGS})
target_link_libraries(${LIBVGPU_VK} PUBLIC ${LIBVGPU} -lpthread)
# The Vulkan loader dlopen()s libvgpu_vk.so by the manifest's path; resolve
# its libvgpu.so dependency from the same directory.
set_target_properties(${LIBVGPU_VK} PROPERTIES BUILD_RPATH "\$ORIGIN")

if (NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
set(LIBVGPU_VERSION_SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/libvgpu.map)
target_link_options(${LIBVGPU} PRIVATE -Wl,--version-script=${LIBVGPU_VERSION_SCRIPT})
set_property(TARGET ${LIBVGPU} APPEND PROPERTY LINK_DEPENDS ${LIBVGPU_VERSION_SCRIPT})
add_custom_target(strip_symbol ALL
    COMMAND strip -x ${CMAKE_BINARY_DIR}/lib${LIBVGPU}.so
    COMMAND strip -x ${CMAKE_BINARY_DIR}/lib${LIBVGPU_VK}.so
    DEPENDS ${LIBVGPU} ${LIBVGPU_VK})
endif()
