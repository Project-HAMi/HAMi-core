cmake_minimum_required (VERSION 3.18)

project(libvgpu)

enable_language(ASM)
enable_testing()

# The CUDA and NVML hook tables call through function pointers declared with
# an empty parameter list. C23, the default of GCC 15 and later, reads () as
# (void), so pin the dialect the sources are written in. Keep the GNU dialect
# (gnu11 rather than c11), which is what GCC built them with before.
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)

# Set CUDA_HOME if not defined
if (NOT DEFINED CUDA_HOME OR "${CUDA_HOME}" STREQUAL "")
    if (NOT DEFINED ENV{CUDA_HOME} OR "$ENV{CUDA_HOME}" STREQUAL "")
        set(CUDA_HOME /usr/local/cuda)
    else()
        set(CUDA_HOME $ENV{CUDA_HOME})
    endif()
endif()

# Include directories
include_directories("${CUDA_HOME}/include")

# Link-time search directories for CUDA runtime (lib64) and driver/NVML placeholder libraries.
# Pass these via target_link_options("-L...") instead of full .so paths or
# target_link_directories(), as we don't want to embed the placeholder directory
# into DT_RPATH/DT_RUNPATH of libvgpu.so or test binaries.
set(CUDA_LIB_DIRS "")
if (EXISTS "${CUDA_HOME}/lib64")
    list(APPEND CUDA_LIB_DIRS "${CUDA_HOME}/lib64")
elseif (EXISTS "${CUDA_HOME}/lib")
    list(APPEND CUDA_LIB_DIRS "${CUDA_HOME}/lib")
endif()

set(CUDA_PLACEHOLDER_DIRS "")
foreach(_cuda_placeholder_candidate "${CUDA_HOME}/lib64/stubs" "${CUDA_HOME}/lib/stubs")
    if (EXISTS "${_cuda_placeholder_candidate}")
        list(APPEND CUDA_PLACEHOLDER_DIRS "${_cuda_placeholder_candidate}")
        break()
    endif()
endforeach()
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src)
include_directories(${CMAKE_CURRENT_BINARY_DIR}/config)

# Compile flags
if (CMAKE_BUILD_TYPE STREQUAL Debug)
    set(LIBRARY_COMPILE_FLAGS -shared -fPIC -g -D_GNU_SOURCE -Wall)
    set(TEST_COMPILE_FLAGS -O1)
else()
    # src/libvgpu.map decides which symbols are exported. Do not compile with
    # -fvisibility=hidden: a hidden symbol cannot be exported by the version
    # script, and the cu* and nvml* hooks must be exported.
    set(LIBRARY_COMPILE_FLAGS -shared -fPIC -D_GNU_SOURCE -Wall)
    set(TEST_COMPILE_FLAGS -O1)
endif()

# Get the git hash
macro(get_git_hash _git_hash)
    find_package(Git QUIET)
    if(GIT_FOUND)
        execute_process(
            COMMAND ${GIT_EXECUTABLE} log -1 --pretty=format:%h
            OUTPUT_VARIABLE ${_git_hash}
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
            WORKING_DIRECTORY
              ${CMAKE_CURRENT_SOURCE_DIR}
        )
    endif()
endmacro()

# Get the git branch
macro(get_git_branch _git_branch)
    find_package(Git QUIET)
    if(GIT_FOUND)
        execute_process(
            COMMAND ${GIT_EXECUTABLE} symbolic-ref --short -q HEAD
            OUTPUT_VARIABLE ${_git_branch}
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
            WORKING_DIRECTORY
              ${CMAKE_CURRENT_SOURCE_DIR}
        )
    endif()
endmacro()

# Fetch the current Git hash and branch
set(GIT_HASH "")
get_git_hash(GIT_HASH)
message(STATUS "Git hash is ${GIT_HASH}")

if (NOT DEFINED ENV{CI_COMMIT_REF_NAME})
    set(GIT_BRANCH "")
    get_git_branch(GIT_BRANCH)
else()
    set(GIT_BRANCH $ENV{CI_COMMIT_REF_NAME})
endif()

message(STATUS "Git original branch is ${GIT_BRANCH}")
# The name becomes part of a C identifier, and both git and CI_COMMIT_REF_NAME
# allow characters that are not. Dependabot branches carry a dotted version.
if(GIT_BRANCH)
    string(REGEX REPLACE "[^A-Za-z0-9_]" "_" GIT_BRANCH "${GIT_BRANCH}")
else()
    set(GIT_BRANCH "unknown")
endif()
message(STATUS "Git formatted branch is ${GIT_BRANCH}")

# Generate the static config header file
configure_file(src/static_config.h.in ${CMAKE_CURRENT_BINARY_DIR}/config/static_config.h)

# Add subdirectories for building
add_subdirectory(src)
add_subdirectory(test)

if (BUILD_DOCKER STREQUAL true)
    add_subdirectory(dockerfiles)
endif()
