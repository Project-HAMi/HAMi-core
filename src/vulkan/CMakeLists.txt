include(FetchContent)

find_path(VULKAN_HEADERS vulkan/vulkan.h
          HINTS ENV VULKAN_SDK
          PATH_SUFFIXES include
          PATHS /usr/include /usr/local/include)
if(NOT VULKAN_HEADERS)
    # UBI base images ship no Vulkan headers package; fetch the header-only
    # Khronos repository at a pinned tag instead.
    message(STATUS "vulkan/vulkan.h not found, fetching Vulkan-Headers")
    FetchContent_Declare(vulkan_headers
        GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
        GIT_TAG        v1.3.280
        GIT_SHALLOW    TRUE)
    FetchContent_GetProperties(vulkan_headers)
    if(NOT vulkan_headers_POPULATED)
        FetchContent_Populate(vulkan_headers)
    endif()
    set(VULKAN_HEADERS ${vulkan_headers_SOURCE_DIR}/include)
endif()

add_library(vulkan_mod OBJECT
    layer.c
    dispatch.c
    hooks_memory.c
    hooks_alloc.c
    hooks_submit.c
    reclaim.c
    budget.c
    physdev_index.c
)

target_include_directories(vulkan_mod PRIVATE
    ${VULKAN_HEADERS}
    ${CMAKE_SOURCE_DIR}/src
)

target_compile_options(vulkan_mod PUBLIC ${LIBRARY_COMPILE_FLAGS})

# Lets tests outside this directory compile against the same headers.
add_library(vulkan_headers INTERFACE)
target_include_directories(vulkan_headers INTERFACE ${VULKAN_HEADERS})
