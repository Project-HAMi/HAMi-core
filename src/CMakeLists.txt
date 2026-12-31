cmake_minimum_required (VERSION 3.18)
project (libvgpu)


# set(CMAKE_VERBOSE_MAKEFILE ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
#set(CUDA_FILES libcuda_hook.c libcuda_context.c libcuda_device.c libcuda_stream.c libcuda_memory.c)

add_subdirectory(multiprocess)
add_subdirectory(vulkan)
add_subdirectory(allocator)
add_subdirectory(cuda)
add_subdirectory(nvml)

set(LIBVGPU vgpu)
add_library(${LIBVGPU} SHARED libvgpu.c dlsym_entry.S utils.c log_utils.c hostpid_broker.c hostpid_fallback_lock.c hami_core_export.c $<TARGET_OBJECTS:nvml_mod> $<TARGET_OBJECTS:cuda_mod> $<TARGET_OBJECTS:allocator_mod> $<TARGET_OBJECTS:multiprocess_mod>)
target_compile_options(${LIBVGPU} PUBLIC ${LIBRARY_COMPILE_FLAGS})
# NVML stays a load-time dependency: memory accounting needs it. libcuda does
# not, so a graphics-only container without it can still start.
target_link_libraries(${LIBVGPU} PUBLIC -lpthread ${CMAKE_DL_LIBS}
    "-Wl,--push-state,--no-as-needed" -lnvidia-ml "-Wl,--pop-state")
foreach(_cuda_placeholder_dir IN LISTS CUDA_PLACEHOLDER_DIRS)
    target_link_options(${LIBVGPU} PUBLIC "-L${_cuda_placeholder_dir}")
endforeach()

# libvgpu_vk.so: the Vulkan implicit layer. The loader opens it through
# etc/vulkan/implicit_layer.d/hami.json only when HAMI_VULKAN_ENABLE=1.
set(LIBVGPU_VK vgpu_vk)
add_library(${LIBVGPU_VK} SHARED $<TARGET_OBJECTS:vulkan_mod>)
target_compile_options(${LIBVGPU_VK} PUBLIC ${LIBRARY_COMPILE_FLAGS})
# Links libvgpu.so for the hami_core_* functions; the loader opens
# libvgpu_vk.so by the manifest path, so look for libvgpu.so next to it.
target_link_libraries(${LIBVGPU_VK} PUBLIC ${LIBVGPU} -lpthread -ldl)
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
