
find_package(CUDA REQUIRED)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/..)

set(TEST_CPP_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(TEST_TARGET_NAMES_LIST) 


file(GLOB_RECURSE TEST_SCRIPTS "${TEST_CPP_SOURCE_DIR}/*.c" "${TEST_CPP_SOURCE_DIR}/*.cu")
set(DLSYM_CALLER_SOURCE
    "${TEST_CPP_SOURCE_DIR}/dlsym_rtld_next_caller.c")
set(BROKER_NVML_FIXTURE_SOURCE
    "${TEST_CPP_SOURCE_DIR}/broker_nvml_fixture.c")
set(NVML_RETRY_FIXTURE_SOURCE
    "${TEST_CPP_SOURCE_DIR}/nvml_retry_fixture.c")
set(WSL_LOADER_FIXTURE_SOURCE
    "${TEST_CPP_SOURCE_DIR}/wsl_loader_fixture.c")
set(WSL_DRIVER_FIXTURE_SOURCE
    "${TEST_CPP_SOURCE_DIR}/wsl_driver_fixture.c")
set(LOADING_FIXTURE_SOURCE "${TEST_CPP_SOURCE_DIR}/loading_fixture.c")
set(LOADING_TEST_SOURCE "${TEST_CPP_SOURCE_DIR}/test_lookup_while_loading.c")
list(REMOVE_ITEM TEST_SCRIPTS ${LOADING_FIXTURE_SOURCE} ${LOADING_TEST_SOURCE} ${DLSYM_CALLER_SOURCE} ${BROKER_NVML_FIXTURE_SOURCE}
    ${NVML_RETRY_FIXTURE_SOURCE} ${WSL_LOADER_FIXTURE_SOURCE} ${WSL_DRIVER_FIXTURE_SOURCE})
# A WSL2-style libcuda.so.1 loader and the driver it opens (test_wsl_loader_init).
add_library(wsl_loader_fixture SHARED ${WSL_LOADER_FIXTURE_SOURCE})
target_link_libraries(wsl_loader_fixture -ldl)
set_target_properties(wsl_loader_fixture PROPERTIES
    OUTPUT_NAME "cuda" SOVERSION 1
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/wsl_loader_fixture")
add_library(wsl_driver_fixture SHARED ${WSL_DRIVER_FIXTURE_SOURCE})
add_library(dlsym_rtld_next_caller SHARED ${DLSYM_CALLER_SOURCE})
target_link_libraries(dlsym_rtld_next_caller -ldl)
add_library(broker_nvml_fixture SHARED ${BROKER_NVML_FIXTURE_SOURCE})
set_target_properties(broker_nvml_fixture PROPERTIES
    OUTPUT_NAME "nvidia-ml" SOVERSION 1
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/broker_nvml_fixture")
add_library(nvml_retry_fixture SHARED ${NVML_RETRY_FIXTURE_SOURCE})
set_target_properties(nvml_retry_fixture PROPERTIES
    OUTPUT_NAME "nvidia-ml" SOVERSION 1
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/nvml_retry_fixture")
foreach(TEST_SCRIPT ${TEST_SCRIPTS}) 
    file(RELATIVE_PATH RELATIVE_TEST_PATH ${TEST_CPP_SOURCE_DIR} ${TEST_SCRIPT})
    # Vulkan layer tests need neither CUDA nor a GPU; they are built below.
    if (RELATIVE_TEST_PATH MATCHES "^vulkan/")
        continue()
    endif()
    get_filename_component(TEST_TARGET_DIR ${RELATIVE_TEST_PATH} DIRECTORY)
    get_filename_component(TEST_TARGET_NAME ${RELATIVE_TEST_PATH} NAME_WE)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/${TEST_TARGET_DIR})

    if (TEST_SCRIPT MATCHES "test_shared_region_concurrency.c")
        add_executable(${TEST_TARGET_NAME} ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/multiprocess/multiprocess_memory_limit.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
            SHRREG_SEQUENCE_POINT_CALLBACK=shrreg_test_sequence_point)
        target_compile_options(${TEST_TARGET_NAME} PRIVATE
            -D_GNU_SOURCE -ffunction-sections -fdata-sections)
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections")
    elseif (TEST_TARGET_NAME STREQUAL "test_postinit_owner_death"
            OR TEST_TARGET_NAME STREQUAL "test_exit_handler_sem_lock"
            OR TEST_TARGET_NAME STREQUAL "test_watcher_util_refresh"
            OR TEST_TARGET_NAME STREQUAL "test_fork_child_exit_cleanup"
            OR TEST_TARGET_NAME STREQUAL "test_fork_reinit_leak"
            OR TEST_TARGET_NAME STREQUAL "test_umask_unchanged"
            OR TEST_TARGET_NAME STREQUAL "test_exited_slot_usage"
            OR TEST_TARGET_NAME STREQUAL "test_restored_slot_reattach"
            OR TEST_TARGET_NAME STREQUAL "test_reused_pid_slot"
            OR TEST_TARGET_NAME STREQUAL "test_last_kernel_time"
            OR TEST_TARGET_NAME STREQUAL "test_device_id_guard"
            OR TEST_TARGET_NAME STREQUAL "test_init_device_info_bounds"
            OR TEST_TARGET_NAME STREQUAL "test_app_signal_handlers"
            OR TEST_TARGET_NAME STREQUAL "test_shrreg_debug"
            OR TEST_TARGET_NAME STREQUAL "test_limit_env_parsing"
            OR TEST_TARGET_NAME STREQUAL "test_override_env"
            OR TEST_TARGET_NAME STREQUAL "test_slurm_job_cache"
            OR TEST_TARGET_NAME STREQUAL "test_pid_discovery"
            OR TEST_TARGET_NAME STREQUAL "test_hostpid_broker_lookup"
            OR TEST_TARGET_NAME STREQUAL "test_hostpid_broker_init"
            OR TEST_TARGET_NAME STREQUAL "test_hostpid_broker_concurrency"
            OR TEST_TARGET_NAME STREQUAL "test_hostpid_broker_mapping"
            OR TEST_TARGET_NAME STREQUAL "test_nvml_map_restore_retry"
            OR TEST_TARGET_NAME STREQUAL "test_core_nocuda")
        # Focused regression tests built against the production sources they
        # exercise; section GC drops unrelated GPU-facing production functions.
        # PID lookup lives in utils.c, init routing in libvgpu.c, and the
        # remaining tests use the shared-region accounting implementation.
        if (TEST_TARGET_NAME STREQUAL "test_pid_discovery"
                OR TEST_TARGET_NAME STREQUAL "test_hostpid_broker_lookup")
            add_executable(${TEST_TARGET_NAME}
                ${TEST_SCRIPT}
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/utils.c
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        elseif (TEST_TARGET_NAME STREQUAL "test_hostpid_broker_mapping")
            add_executable(${TEST_TARGET_NAME}
                ${TEST_SCRIPT}
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/utils.c
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/nvml/hook.c
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/multiprocess/multiprocess_utilization_watcher.c
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
            add_dependencies(${TEST_TARGET_NAME} broker_nvml_fixture)
        elseif (TEST_TARGET_NAME STREQUAL "test_nvml_map_restore_retry"
                OR TEST_TARGET_NAME STREQUAL "test_core_nocuda")
            add_executable(${TEST_TARGET_NAME}
                ${TEST_SCRIPT}
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/multiprocess/multiprocess_memory_limit.c
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/utils.c
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/nvml/hook.c
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/multiprocess/multiprocess_utilization_watcher.c
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
            add_dependencies(${TEST_TARGET_NAME} nvml_retry_fixture)
            # Re-collect on every lookup so the recover case needs no sleep.
            target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
                UUID_RECOLLECT_INTERVAL_MS=0)
            if (TEST_TARGET_NAME STREQUAL "test_core_nocuda")
                target_sources(${TEST_TARGET_NAME} PRIVATE
                    ${CMAKE_CURRENT_SOURCE_DIR}/../src/hami_core_export.c)
            endif()
        elseif (TEST_TARGET_NAME STREQUAL "test_hostpid_broker_concurrency")
            add_executable(${TEST_TARGET_NAME}
                ${TEST_SCRIPT}
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/libvgpu.c
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/utils.c
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/hostpid_broker.c
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/hostpid_fallback_lock.c
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
            target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
                HOSTPID_FALLBACK_LOCK_TESTING)
        elseif (TEST_TARGET_NAME STREQUAL "test_hostpid_broker_init")
            add_executable(${TEST_TARGET_NAME}
                ${TEST_SCRIPT}
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/libvgpu.c
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/hostpid_broker.c
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        elseif (TEST_TARGET_NAME STREQUAL "test_watcher_util_refresh")
            add_executable(${TEST_TARGET_NAME}
                ${TEST_SCRIPT}
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/multiprocess/multiprocess_memory_limit.c
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/multiprocess/multiprocess_utilization_watcher.c
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        else()
            add_executable(${TEST_TARGET_NAME}
                ${TEST_SCRIPT}
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/multiprocess/multiprocess_memory_limit.c
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        endif()
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
            _GNU_SOURCE)
        if (TEST_TARGET_NAME STREQUAL "test_override_env"
                OR TEST_TARGET_NAME STREQUAL "test_shrreg_debug")
            # Read a scratch file, never the production /overrideEnv.
            target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
                ENV_OVERRIDE_FILE=\"${CMAKE_CURRENT_BINARY_DIR}/override_env.test\")
        elseif (TEST_TARGET_NAME STREQUAL "test_fork_reinit_leak"
                OR TEST_TARGET_NAME STREQUAL "test_exit_handler_sem_lock"
                OR TEST_TARGET_NAME STREQUAL "test_watcher_util_refresh"
                OR TEST_TARGET_NAME STREQUAL "test_umask_unchanged"
                OR TEST_TARGET_NAME STREQUAL "test_exited_slot_usage"
                OR TEST_TARGET_NAME STREQUAL "test_restored_slot_reattach"
                OR TEST_TARGET_NAME STREQUAL "test_reused_pid_slot"
                OR TEST_TARGET_NAME STREQUAL "test_last_kernel_time"
                OR TEST_TARGET_NAME STREQUAL "test_init_device_info_bounds"
                OR TEST_TARGET_NAME STREQUAL "test_app_signal_handlers"
                OR TEST_TARGET_NAME STREQUAL "test_nvml_map_restore_retry"
                OR TEST_TARGET_NAME STREQUAL "test_slurm_job_cache"
                OR TEST_TARGET_NAME STREQUAL "test_core_nocuda")
            # A file nothing creates, so no override can move the cache path
            # this test inspects.
            target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
                ENV_OVERRIDE_FILE=\"${CMAKE_CURRENT_BINARY_DIR}/override_env.absent\")
        endif()
        target_compile_options(${TEST_TARGET_NAME} PRIVATE
            -ffunction-sections -fdata-sections)
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections")
        if (TEST_TARGET_NAME STREQUAL "test_hostpid_broker_concurrency")
            set_property(TARGET ${TEST_TARGET_NAME} APPEND_STRING PROPERTY
                LINK_FLAGS " -Wl,--wrap=hostpid_broker_query_trusted,--wrap=hostpid_fallback_lock_acquire_until,--wrap=hostpid_fallback_lock_acquire_shared_until")
        endif()
        if (TEST_TARGET_NAME STREQUAL "test_hostpid_broker_init")
            # A broker on the host must not answer the missing broker check.
            set_property(TARGET ${TEST_TARGET_NAME} APPEND_STRING PROPERTY
                LINK_FLAGS " -Wl,--wrap=hostpid_broker_acquire_driver_admission_trusted")
        endif()
    elseif (TEST_TARGET_NAME STREQUAL "test_driver_admission_cancel")
        # Links the production cuInit and primary context hooks and the
        # broker client with its own driver table, so it needs no GPU.
        add_executable(${TEST_TARGET_NAME}
            ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/libvgpu.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/context.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/hostpid_broker.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
            _GNU_SOURCE HOSTPID_ADMISSION_WAIT_MS=2000)
        target_compile_options(${TEST_TARGET_NAME} PRIVATE
            -ffunction-sections -fdata-sections)
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections,--wrap=hostpid_broker_acquire_driver_admission_trusted")
    elseif (TEST_TARGET_NAME STREQUAL "test_cuda_memory_compat"
            OR TEST_TARGET_NAME STREQUAL "test_vmm_locality_domain"
            OR TEST_TARGET_NAME STREQUAL "test_cuda_null_args"
            OR TEST_TARGET_NAME STREQUAL "test_cuda_ptsz_wrappers"
            OR TEST_TARGET_NAME STREQUAL "test_mem_create_device"
            OR TEST_TARGET_NAME STREQUAL "test_mem_alloc_pitch"
            OR TEST_TARGET_NAME STREQUAL "test_host_alloc_over_limit"
            OR TEST_TARGET_NAME STREQUAL "test_async_alloc_cleanup"
            OR TEST_TARGET_NAME STREQUAL "test_async_pool_limits")
        add_executable(${TEST_TARGET_NAME}
            ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/memory.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        if (TEST_TARGET_NAME STREQUAL "test_cuda_ptsz_wrappers")
            target_sources(${TEST_TARGET_NAME} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/graph.c
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/stream.c)
        elseif (TEST_TARGET_NAME STREQUAL "test_cuda_memory_compat"
                OR TEST_TARGET_NAME STREQUAL "test_vmm_locality_domain"
                OR TEST_TARGET_NAME STREQUAL "test_mem_create_device"
                OR TEST_TARGET_NAME STREQUAL "test_mem_alloc_pitch"
                OR TEST_TARGET_NAME STREQUAL "test_host_alloc_over_limit"
                OR TEST_TARGET_NAME STREQUAL "test_async_alloc_cleanup"
                OR TEST_TARGET_NAME STREQUAL "test_async_pool_limits")
            target_sources(${TEST_TARGET_NAME} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/allocator/allocator.c)
            if (TEST_TARGET_NAME STREQUAL "test_async_pool_limits")
                target_sources(${TEST_TARGET_NAME} PRIVATE
                    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/device.c)
            endif()
        endif()
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
            _GNU_SOURCE HOOK_MEMINFO_ENABLE)
        target_compile_options(${TEST_TARGET_NAME} PRIVATE
            -ffunction-sections -fdata-sections)
        # CMake may add -rdynamic; exported functions survive section GC and
        # pull in unrelated driver/accounting dependencies.
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections")
        if (TEST_TARGET_NAME STREQUAL "test_async_alloc_cleanup"
                OR TEST_TARGET_NAME STREQUAL "test_async_pool_limits")
            set_property(TARGET ${TEST_TARGET_NAME} APPEND_STRING PROPERTY
                LINK_FLAGS " -Wl,--wrap=malloc,--wrap=free")
        endif()
    elseif (TEST_TARGET_NAME STREQUAL "test_graph_capture_lifecycle"
            OR TEST_TARGET_NAME STREQUAL "test_graph_pool_lifetimes"
            OR TEST_TARGET_NAME STREQUAL "test_graph_submission_accounting"
            OR TEST_TARGET_NAME STREQUAL "test_graph_allocation_admission"
            OR TEST_TARGET_NAME STREQUAL "test_graph_launch_limit")
        add_executable(${TEST_TARGET_NAME} ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/allocator/allocator.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/graph.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/memory.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE _GNU_SOURCE)
        target_compile_options(${TEST_TARGET_NAME} PRIVATE -ffunction-sections -fdata-sections)
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections")
        if (TEST_TARGET_NAME STREQUAL "test_graph_pool_lifetimes"
            OR TEST_TARGET_NAME STREQUAL "test_graph_submission_accounting"
            OR TEST_TARGET_NAME STREQUAL "test_graph_launch_limit")
            target_sources(${TEST_TARGET_NAME} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/context.c)
        endif()
        if (TEST_TARGET_NAME STREQUAL "test_graph_submission_accounting")
            target_sources(${TEST_TARGET_NAME} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/stream.c)
        endif()
    elseif (TEST_TARGET_NAME STREQUAL "test_device_get_count_error"
            OR TEST_TARGET_NAME STREQUAL "test_device_total_mem"
            OR TEST_TARGET_NAME STREQUAL "test_primary_context_charge"
            OR TEST_TARGET_NAME STREQUAL "test_created_context_charge")
        if (TEST_TARGET_NAME STREQUAL "test_device_get_count_error"
                OR TEST_TARGET_NAME STREQUAL "test_device_total_mem")
            set(HOOK_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/device.c)
        else()
            set(HOOK_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/context.c)
        endif()
        add_executable(${TEST_TARGET_NAME}
            ${TEST_SCRIPT}
            ${HOOK_SOURCE}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE _GNU_SOURCE)
        target_compile_options(${TEST_TARGET_NAME} PRIVATE
            -ffunction-sections -fdata-sections)
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections")
    elseif (TEST_TARGET_NAME STREQUAL "test_array_memory_accounting")
        # Links the production array hooks and replaces their driver and
        # accounting dependencies, so it needs no NVIDIA driver or GPU.
        add_executable(${TEST_TARGET_NAME}
            ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/memory.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
            _GNU_SOURCE)
        target_compile_options(${TEST_TARGET_NAME} PRIVATE
            -ffunction-sections -fdata-sections)
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections")
    elseif (TEST_TARGET_NAME STREQUAL "test_memory_index_map"
            OR TEST_TARGET_NAME STREQUAL "test_memory_limit_refusals")
        # Links the production oom_check and shared region, stubs the driver
        # bits it needs, so it needs no driver and no GPU.
        add_executable(${TEST_TARGET_NAME}
            ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/allocator/allocator.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/multiprocess/multiprocess_memory_limit.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
            _GNU_SOURCE
            # A file nothing creates, so no override can move the cache path.
            ENV_OVERRIDE_FILE=\"${CMAKE_CURRENT_BINARY_DIR}/override_env.absent\")
        target_compile_options(${TEST_TARGET_NAME} PRIVATE
            -ffunction-sections -fdata-sections)
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections")
    elseif (TEST_TARGET_NAME STREQUAL "test_meminfo_null_out")
        # Links the production cuMemGetInfo_v2 and supplies its own entry
        # table, so it needs no driver and no GPU.
        add_executable(${TEST_TARGET_NAME}
            ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/memory.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/allocator/allocator.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/multiprocess/multiprocess_memory_limit.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        # memory.c only compiles cuMemGetInfo_v2 under this, and a bare
        # cmake .. leaves it unset.
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
            _GNU_SOURCE HOOK_MEMINFO_ENABLE)
        target_compile_options(${TEST_TARGET_NAME} PRIVATE
            -ffunction-sections -fdata-sections)
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections")
    elseif (TEST_TARGET_NAME STREQUAL "test_module_accounting")
        add_executable(${TEST_TARGET_NAME}
            ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/event.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/context.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/stream.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/graph.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/memory.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/allocator/allocator.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/multiprocess/multiprocess_memory_limit.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
            _GNU_SOURCE
            # A file nothing creates, so no override can move the cache path.
            ENV_OVERRIDE_FILE=\"${CMAKE_CURRENT_BINARY_DIR}/override_env.absent\")
        target_compile_options(${TEST_TARGET_NAME} PRIVATE
            -ffunction-sections -fdata-sections)
        # --wrap=malloc,calloc lets the test fail any allocation of the code under test.
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections,--wrap=malloc,--wrap=calloc")
    elseif (TEST_TARGET_NAME STREQUAL "test_vk_hostpid_probe")
        # Includes the production probe to reset its state and stubs CUDA,
        # NVML and the shared region, so it needs no GPU.
        add_executable(${TEST_TARGET_NAME}
            ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        target_compile_options(${TEST_TARGET_NAME} PRIVATE
            -ffunction-sections -fdata-sections)
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections")
    elseif (TEST_TARGET_NAME STREQUAL "test_sm_limiter_step"
            OR TEST_TARGET_NAME STREQUAL "test_sm_bucket_resize"
            OR TEST_TARGET_NAME STREQUAL "test_utilization_watcher_interval"
            OR TEST_TARGET_NAME STREQUAL "test_vk_submit_delay")
        # Includes the watcher source to reach its static helpers and stubs
        # the shared region, so it needs no GPU.
        add_executable(${TEST_TARGET_NAME}
            ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
            _GNU_SOURCE)
        target_compile_options(${TEST_TARGET_NAME} PRIVATE
            -ffunction-sections -fdata-sections)
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections")
    elseif (TEST_TARGET_NAME STREQUAL "test_nvml_v2_signatures")
        # Links the production NVML pass-through wrappers and supplies its own
        # entry table, so it needs no NVIDIA driver and no GPU at runtime.
        add_executable(${TEST_TARGET_NAME}
            ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/nvml/nvml_entry.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        target_compile_options(${TEST_TARGET_NAME} PRIVATE
            -ffunction-sections -fdata-sections)
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--gc-sections")
    elseif (TEST_TARGET_NAME STREQUAL "test_nvml_meminfo_null")
        add_executable(${TEST_TARGET_NAME}
            ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/nvml/hook.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
            _GNU_SOURCE)
        target_compile_options(${TEST_TARGET_NAME} PRIVATE
            -ffunction-sections -fdata-sections)
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections")
    elseif (TEST_TARGET_NAME STREQUAL "test_allocator_lock"
            OR TEST_TARGET_NAME STREQUAL "test_allocator_index"
            OR TEST_TARGET_NAME STREQUAL "test_context_memory_accounting")
        add_executable(${TEST_TARGET_NAME}
            ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/allocator/allocator.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
            _GNU_SOURCE)
        target_compile_options(${TEST_TARGET_NAME} PRIVATE
            -ffunction-sections -fdata-sections)
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections")
    elseif (TEST_TARGET_NAME STREQUAL "test_hostpid_fallback_lock")
        # GPU-free: builds the production lock into the test.
        add_executable(${TEST_TARGET_NAME} ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/hostpid_fallback_lock.c)
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
            _GNU_SOURCE HOSTPID_FALLBACK_LOCK_TESTING)
    elseif (TEST_TARGET_NAME STREQUAL "test_utilization_nvml_index")
        # Links the production utilization watcher and supplies its own NVML
        # entry points and shared-region helpers, so it needs no NVIDIA driver
        # and no GPU at runtime.  Section garbage collection drops the watcher
        # thread and rate limiter, which would otherwise pull in libcuda.
        add_executable(${TEST_TARGET_NAME}
            ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/multiprocess/multiprocess_utilization_watcher.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
            _GNU_SOURCE)
        target_compile_options(${TEST_TARGET_NAME} PRIVATE
            -ffunction-sections -fdata-sections)
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections")
    elseif (TEST_TARGET_NAME STREQUAL "test_hostpid_broker")
        # Links the production broker client and runs its own Unix socket
        # servers, so it needs no driver, no GPU and no device plugin.
        add_executable(${TEST_TARGET_NAME}
            ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/hostpid_broker.c)
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
            _GNU_SOURCE HOSTPID_TIMEOUT_MS=100 HOSTPID_ADMISSION_WAIT_MS=1000
            HOSTPID_BROKER_TESTING)
    elseif (TEST_TARGET_NAME STREQUAL "test_cuda_version_map")
        # Links the production resolver and stubs __dlsym_hook_section, so it
        # needs no driver and no GPU.
        add_executable(${TEST_TARGET_NAME}
            ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/hook.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
            _GNU_SOURCE)
        target_compile_options(${TEST_TARGET_NAME} PRIVATE
            -ffunction-sections -fdata-sections)
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--gc-sections,--wrap=dlopen,--wrap=dlclose")
    elseif (TEST_TARGET_NAME STREQUAL "test_library_loader_null")
        add_executable(${TEST_TARGET_NAME}
            ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/hook.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/nvml/hook.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
            _GNU_SOURCE)
        target_compile_options(${TEST_TARGET_NAME} PRIVATE
            -ffunction-sections -fdata-sections)
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections,--wrap=dlopen,--wrap=dlclose")
    elseif (TEST_TARGET_NAME STREQUAL "test_rate_limiter_recent_kernel")
        # Includes the watcher source to reach its static limit state and
        # stubs the driver and shared region, so it needs no GPU.
        add_executable(${TEST_TARGET_NAME}
            ${TEST_SCRIPT}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/allocator/allocator.c
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
            _GNU_SOURCE)
        target_compile_options(${TEST_TARGET_NAME} PRIVATE
            -ffunction-sections -fdata-sections)
        set_target_properties(${TEST_TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections")
    elseif (TEST_TARGET_NAME STREQUAL "test_dlsym_rtld_next"
            OR TEST_TARGET_NAME STREQUAL "bench_cuda_symbol_lookup")
        add_executable(${TEST_TARGET_NAME} ${TEST_SCRIPT})
    elseif (TEST_SCRIPT MATCHES ".*cu")
        cuda_add_executable(${TEST_TARGET_NAME}  ${TEST_SCRIPT})
    else()
        add_executable(${TEST_TARGET_NAME}  ${TEST_SCRIPT})
    endif()

    list(APPEND TEST_TARGET_NAMES_LIST ${TEST_TARGET_NAME})
    if (TEST_SCRIPT MATCHES "test_shared_region_concurrency.c"
            OR TEST_TARGET_NAME STREQUAL "test_postinit_owner_death"
            OR TEST_TARGET_NAME STREQUAL "test_exit_handler_sem_lock"
            OR TEST_TARGET_NAME STREQUAL "test_watcher_util_refresh"
            OR TEST_TARGET_NAME STREQUAL "test_fork_child_exit_cleanup"
            OR TEST_TARGET_NAME STREQUAL "test_fork_reinit_leak"
            OR TEST_TARGET_NAME STREQUAL "test_umask_unchanged"
            OR TEST_TARGET_NAME STREQUAL "test_exited_slot_usage"
            OR TEST_TARGET_NAME STREQUAL "test_restored_slot_reattach"
            OR TEST_TARGET_NAME STREQUAL "test_reused_pid_slot"
            OR TEST_TARGET_NAME STREQUAL "test_last_kernel_time"
            OR TEST_TARGET_NAME STREQUAL "test_hostpid_fallback_lock"
            OR TEST_TARGET_NAME STREQUAL "test_device_id_guard"
            OR TEST_TARGET_NAME STREQUAL "test_init_device_info_bounds"
            OR TEST_TARGET_NAME STREQUAL "test_app_signal_handlers"
            OR TEST_TARGET_NAME STREQUAL "test_shrreg_debug"
            OR TEST_TARGET_NAME STREQUAL "test_limit_env_parsing"
            OR TEST_TARGET_NAME STREQUAL "test_override_env"
            OR TEST_TARGET_NAME STREQUAL "test_slurm_job_cache"
            OR TEST_TARGET_NAME STREQUAL "test_pid_discovery"
            OR TEST_TARGET_NAME STREQUAL "test_hostpid_broker_lookup"
            OR TEST_TARGET_NAME STREQUAL "test_hostpid_broker_init"
            OR TEST_TARGET_NAME STREQUAL "test_hostpid_broker_concurrency"
            OR TEST_TARGET_NAME STREQUAL "test_hostpid_broker"
            OR TEST_TARGET_NAME STREQUAL "test_graph_allocation_admission"
            OR TEST_TARGET_NAME STREQUAL "test_cuda_ptsz_wrappers")
        target_link_libraries(${TEST_TARGET_NAME} -lrt -lpthread)
    elseif (TEST_TARGET_NAME STREQUAL "test_dlsym_rtld_next")
        target_link_libraries(${TEST_TARGET_NAME}
            -ldl dlsym_rtld_next_caller)
    elseif (TEST_TARGET_NAME STREQUAL "test_nvml_usage_helper"
            OR TEST_TARGET_NAME STREQUAL "test_nvml_v2_signatures"
            OR TEST_TARGET_NAME STREQUAL "test_nvml_meminfo_null"
            OR TEST_TARGET_NAME STREQUAL "test_allocator_lock"
            OR TEST_TARGET_NAME STREQUAL "test_allocator_index"
            OR TEST_TARGET_NAME STREQUAL "test_context_memory_accounting"
            OR TEST_TARGET_NAME STREQUAL "test_utilization_nvml_index"
            OR TEST_TARGET_NAME STREQUAL "test_rate_limiter_recent_kernel"
            OR TEST_TARGET_NAME STREQUAL "test_cuda_memory_compat"
            OR TEST_TARGET_NAME STREQUAL "test_vmm_locality_domain"
            OR TEST_TARGET_NAME STREQUAL "test_cuda_null_args"
            OR TEST_TARGET_NAME STREQUAL "test_mem_create_device"
            OR TEST_TARGET_NAME STREQUAL "test_mem_alloc_pitch"
            OR TEST_TARGET_NAME STREQUAL "test_host_alloc_over_limit"
            OR TEST_TARGET_NAME STREQUAL "test_async_alloc_cleanup"
            OR TEST_TARGET_NAME STREQUAL "test_async_pool_limits"
            OR TEST_TARGET_NAME STREQUAL "test_device_get_count_error"
            OR TEST_TARGET_NAME STREQUAL "test_device_total_mem"
            OR TEST_TARGET_NAME STREQUAL "test_primary_context_charge"
            OR TEST_TARGET_NAME STREQUAL "test_created_context_charge"
            OR TEST_TARGET_NAME STREQUAL "test_graph_capture_lifecycle"
            OR TEST_TARGET_NAME STREQUAL "test_graph_pool_lifetimes"
            OR TEST_TARGET_NAME STREQUAL "test_graph_submission_accounting"
            OR TEST_TARGET_NAME STREQUAL "test_graph_launch_limit"
            OR TEST_TARGET_NAME STREQUAL "test_array_memory_accounting")
        target_link_libraries(${TEST_TARGET_NAME} -lpthread)
    elseif (TEST_TARGET_NAME STREQUAL "test_sm_limiter_step"
            OR TEST_TARGET_NAME STREQUAL "test_sm_bucket_resize"
            OR TEST_TARGET_NAME STREQUAL "test_utilization_watcher_interval"
            OR TEST_TARGET_NAME STREQUAL "test_vk_submit_delay"
            OR TEST_TARGET_NAME STREQUAL "test_vk_hostpid_probe")
        target_link_libraries(${TEST_TARGET_NAME} -lpthread)
    elseif (TEST_TARGET_NAME STREQUAL "test_memory_index_map"
            OR TEST_TARGET_NAME STREQUAL "test_memory_limit_refusals"
            OR TEST_TARGET_NAME STREQUAL "test_meminfo_null_out"
            OR TEST_TARGET_NAME STREQUAL "test_module_accounting"
            OR TEST_TARGET_NAME STREQUAL "test_hostpid_broker_mapping"
            OR TEST_TARGET_NAME STREQUAL "test_nvml_map_restore_retry"
            OR TEST_TARGET_NAME STREQUAL "test_driver_admission_cancel"
            OR TEST_TARGET_NAME STREQUAL "test_core_nocuda")
        target_link_libraries(${TEST_TARGET_NAME} -lrt -lpthread -ldl)
    elseif (TEST_TARGET_NAME STREQUAL "test_cuda_version_map"
            OR TEST_TARGET_NAME STREQUAL "test_library_loader_null")
        target_link_libraries(${TEST_TARGET_NAME} -lpthread -ldl)
    elseif (TEST_TARGET_NAME STREQUAL "bench_cuda_symbol_lookup"
            OR TEST_TARGET_NAME STREQUAL "test_legacy_context_api"
            OR TEST_TARGET_NAME STREQUAL "test_wsl_loader_init")
        target_link_libraries(${TEST_TARGET_NAME} -lrt -ldl -lcuda)
    elseif (TEST_TARGET_NAME STREQUAL "test_lazy_hostpid"
            OR TEST_TARGET_NAME STREQUAL "test_restore_hook_threads")
        target_link_libraries(${TEST_TARGET_NAME} -lrt -lpthread -ldl
            -lnvidia-ml -lcuda -lcudart -L${CUDA_HOME}/lib64)
    else()
        target_link_libraries(${TEST_TARGET_NAME} -lrt -lpthread
            -lnvidia-ml -lcuda -lcudart -L${CUDA_HOME}/lib64)
    endif()
    target_compile_options(${TEST_TARGET_NAME} PUBLIC ${TEST_COMPILE_FLAGS})

    if (DEFINED TEST_DEVICE_ID)
    	target_compile_definitions(${TEST_TARGET_NAME} PUBLIC -DTEST_DEVICE_ID=${TEST_DEVICE_ID})
	endif()
endforeach()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

# The exited slot checks again without pidfds, as on kernels before 5.3 or
# under a seccomp profile that denies pidfd_open.
add_executable(test_exited_slot_usage_procfs
    ${TEST_CPP_SOURCE_DIR}/test_exited_slot_usage.c
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/multiprocess/multiprocess_memory_limit.c
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/log_utils.c)
target_compile_definitions(test_exited_slot_usage_procfs PRIVATE
    _GNU_SOURCE PROC_ALIVE_NO_PIDFD
    ENV_OVERRIDE_FILE=\"${CMAKE_CURRENT_BINARY_DIR}/override_env.absent\")
target_compile_options(test_exited_slot_usage_procfs PRIVATE
    -ffunction-sections -fdata-sections ${TEST_COMPILE_FLAGS})
set_target_properties(test_exited_slot_usage_procfs PROPERTIES
    LINK_FLAGS "-Wl,--no-export-dynamic,--gc-sections")
target_link_libraries(test_exited_slot_usage_procfs -lrt -lpthread)

foreach(scenario init lookup success)
    add_test(NAME nvml_usage_helper_${scenario} COMMAND test_nvml_usage_helper ${scenario})
endforeach()

add_test(NAME build_path_spaces
    COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/run_build_path_spaces.sh" "${CMAKE_SOURCE_DIR}/build.sh")

add_test(NAME makefile_path_spaces
    COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/run_makefile_path_spaces.sh" "${CMAKE_SOURCE_DIR}/Makefile")

add_test(NAME shared_region_concurrency
    COMMAND test_shared_region_concurrency)
# The test waits on the start barrier and on registration in sequence, each
# bounded by SHRREG_TEST_TIMEOUT_MS (20s default), so it can spend 40s before
# printing which stage stalled. Keep this above that budget or ctest kills it
# first and the diagnostic is lost.
set_tests_properties(shared_region_concurrency PROPERTIES TIMEOUT 90)
add_test(NAME postinit_owner_death
    COMMAND test_postinit_owner_death)
set_tests_properties(postinit_owner_death PROPERTIES TIMEOUT 20)

add_test(NAME exit_handler_sem_lock
    COMMAND test_exit_handler_sem_lock)
set_tests_properties(exit_handler_sem_lock PROPERTIES TIMEOUT 20)

add_test(NAME watcher_util_refresh
    COMMAND test_watcher_util_refresh)
set_tests_properties(watcher_util_refresh PROPERTIES TIMEOUT 20)

add_test(NAME device_id_guard
    COMMAND test_device_id_guard)
set_tests_properties(device_id_guard PROPERTIES TIMEOUT 20)

add_test(NAME init_device_info_bounds
    COMMAND test_init_device_info_bounds)
set_tests_properties(init_device_info_bounds PROPERTIES TIMEOUT 20)

add_test(NAME shrreg_debug COMMAND test_shrreg_debug)
set_tests_properties(shrreg_debug PROPERTIES TIMEOUT 20)

# oom_check must read back what it charged, on a non-identity map (issue #319).
add_test(NAME memory_index_map
    COMMAND test_memory_index_map)
set_tests_properties(memory_index_map PROPERTIES TIMEOUT 20)

# Refusals are counted once per refused call, per device (issue #477).
add_test(NAME memory_limit_refusals
    COMMAND test_memory_limit_refusals)
set_tests_properties(memory_limit_refusals PROPERTIES TIMEOUT 20)

# A refused limit is no limit, so the parser has to accept the usual spellings.
add_test(NAME limit_env_parsing
    COMMAND test_limit_env_parsing)
set_tests_properties(limit_env_parsing PROPERTIES TIMEOUT 20)

# A login session has no limit variables, so the override file has to be read
# before the shared region is created (issue #356).
add_test(NAME override_env
    COMMAND test_override_env)
set_tests_properties(override_env PROPERTIES TIMEOUT 20)

# A Slurm job whose cache cannot be opened must fail, not count its usage in
# another file (issue #636).
add_test(NAME slurm_job_cache
    COMMAND test_slurm_job_cache)
set_tests_properties(slurm_job_cache PROPERTIES TIMEOUT 20)

# Opening a directory for append fails even as root. Invalid overrides must
# still fall back to the global SM limit in FILEDEBUG builds.
add_executable(test_override_env_filedebug
    test_override_env.c
    ../src/multiprocess/multiprocess_memory_limit.c
    ../src/log_utils.c)
target_compile_definitions(test_override_env_filedebug PRIVATE
    _GNU_SOURCE FILEDEBUG
    HAMI_LOG_PATH=\"${CMAKE_CURRENT_BINARY_DIR}\"
    ENV_OVERRIDE_FILE=\"${CMAKE_CURRENT_BINARY_DIR}/override_env_filedebug.test\")
target_compile_options(test_override_env_filedebug PRIVATE
    -ffunction-sections -fdata-sections ${TEST_COMPILE_FLAGS})
target_link_options(test_override_env_filedebug PRIVATE -Wl,--no-export-dynamic,--gc-sections)
target_link_libraries(test_override_env_filedebug -lpthread)
add_test(NAME override_env_filedebug COMMAND test_override_env_filedebug)
set_tests_properties(override_env_filedebug PROPERTIES TIMEOUT 20)

# libnvoptix passes free=NULL and the hook used to dereference it (issue #333).
add_test(NAME meminfo_null_out
    COMMAND test_meminfo_null_out)
set_tests_properties(meminfo_null_out PROPERTIES TIMEOUT 20)

add_test(NAME fork_child_exit_cleanup
    COMMAND test_fork_child_exit_cleanup)
set_tests_properties(fork_child_exit_cleanup PROPERTIES TIMEOUT 20)

add_test(NAME fork_reinit_leak
    COMMAND test_fork_reinit_leak)
set_tests_properties(fork_reinit_leak PROPERTIES TIMEOUT 20)

# The cache must be writable by every user without changing the app's umask.
add_test(NAME umask_unchanged
    COMMAND test_umask_unchanged)
set_tests_properties(umask_unchanged PROPERTIES TIMEOUT 20)

# A process that exited must stop counting in NVML and cuMemGetInfo before a
# new process registers (issue #432).
add_test(NAME exited_slot_usage
    COMMAND test_exited_slot_usage)
add_test(NAME exited_slot_usage_procfs
    COMMAND test_exited_slot_usage_procfs)
set_tests_properties(exited_slot_usage exited_slot_usage_procfs
    PROPERTIES TIMEOUT 20)

# A process restored by CRIU finds its slot gone and registers again (issue #474).
add_test(NAME restored_slot_reattach
    COMMAND test_restored_slot_reattach)
set_tests_properties(restored_slot_reattach PROPERTIES TIMEOUT 20)

# A slot whose PID was reused after a container restart in the same Pod must
# no longer count against the memory limit (issue #592).
add_test(NAME reused_pid_slot
    COMMAND test_reused_pid_slot)
set_tests_properties(reused_pid_slot PROPERTIES TIMEOUT 20)

# Only region creation and kernel launches move the last kernel time, which
# vGPUmonitor reports; a process attaching to the region does not.
add_test(NAME last_kernel_time
    COMMAND test_last_kernel_time)
set_tests_properties(last_kernel_time PROPERTIES TIMEOUT 20)

add_test(NAME app_signal_handlers COMMAND test_app_signal_handlers)
set_tests_properties(app_signal_handlers PROPERTIES TIMEOUT 20)

add_test(NAME dlsym_rtld_next
    COMMAND test_dlsym_rtld_next)
set_tests_properties(dlsym_rtld_next PROPERTIES TIMEOUT 10)

# Debug level is required: below it the LOG_DEBUG branch in NVML_OVERRIDE_CALL
# is skipped, nothing clobbers the argument register, and a v1-arity wrapper
# can forward the dropped argument by accident.
add_test(NAME nvml_v2_signatures
    COMMAND test_nvml_v2_signatures)
set_tests_properties(nvml_v2_signatures PROPERTIES
    ENVIRONMENT "LIBCUDA_LOG_LEVEL=4"
    TIMEOUT 10)

add_test(NAME nvml_meminfo_null
    COMMAND test_nvml_meminfo_null)
set_tests_properties(nvml_meminfo_null PROPERTIES TIMEOUT 10)

add_test(NAME allocator_lock
    COMMAND test_allocator_lock)
set_tests_properties(allocator_lock PROPERTIES TIMEOUT 20)

# Frees find their entry through the address index in any order (#496).
add_test(NAME allocator_index
    COMMAND test_allocator_index)
set_tests_properties(allocator_index PROPERTIES TIMEOUT 20)

# Context teardown frees cuMemAlloc, pitch and managed memory without
# cuMemFree; its charge is refunded once, for that context generation only.
add_test(NAME context_memory_accounting
    COMMAND test_context_memory_accounting)
set_tests_properties(context_memory_accounting PROPERTIES TIMEOUT 10)

add_test(NAME pid_discovery
    COMMAND test_pid_discovery)
set_tests_properties(pid_discovery PROPERTIES TIMEOUT 10)

add_test(NAME hostpid_broker_lookup
    COMMAND test_hostpid_broker_lookup)
set_tests_properties(hostpid_broker_lookup PROPERTIES TIMEOUT 10)

add_test(NAME hostpid_broker_init
    COMMAND test_hostpid_broker_init)
set_tests_properties(hostpid_broker_init PROPERTIES TIMEOUT 10)

add_test(NAME hostpid_broker_concurrency
    COMMAND test_hostpid_broker_concurrency)
set_tests_properties(hostpid_broker_concurrency PROPERTIES TIMEOUT 15)

add_test(NAME hostpid_broker_mapping_cold COMMAND test_hostpid_broker_mapping cold)
add_test(NAME hostpid_broker_mapping_warm COMMAND test_hostpid_broker_mapping warm)
set_tests_properties(hostpid_broker_mapping_cold hostpid_broker_mapping_warm
    PROPERTIES TIMEOUT 10
    ENVIRONMENT "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:broker_nvml_fixture>")

# A failed first nvmlInit must not leave the CUDA->NVML map at identity, and a
# GPU whose UUID query recovers late must still be matched.
add_test(NAME nvml_map_restore_retry COMMAND test_nvml_map_restore_retry retry)
add_test(NAME nvml_map_restore_populated
    COMMAND test_nvml_map_restore_retry populated)
# An NVML-only process must honor LIBCUDA_LOG_LEVEL (issue #473).
add_test(NAME nvml_log_level COMMAND test_nvml_map_restore_retry log_level)
add_test(NAME nvml_uuid_table_recover COMMAND test_nvml_map_restore_retry recover)
add_test(NAME nvml_uuid_table_gpu0_fails
    COMMAND test_nvml_map_restore_retry gpu0_fails)
add_test(NAME nvml_uuid_table_count_fails
    COMMAND test_nvml_map_restore_retry count_fails)
add_test(NAME nvml_map_no_identity_window
    COMMAND test_nvml_map_restore_retry no_identity_window)
add_test(NAME nvml_uuid_table_legacy_slots
    COMMAND test_nvml_map_restore_retry legacy_slots)
add_test(NAME nvml_uuid_table_legacy_slots_gpu1_fails
    COMMAND test_nvml_map_restore_retry legacy_slots_gpu1_fails)
# GPU UUIDs in CUDA_VISIBLE_DEVICES must map to the GPU they name (issue #505).
add_test(NAME nvml_map_uuid_selectors
    COMMAND test_nvml_map_restore_retry uuid_selectors)
add_test(NAME nvml_map_uuid_shared_gpu
    COMMAND test_nvml_map_restore_retry uuid_shared_gpu)
add_test(NAME nvml_map_uuid_lookup_fails
    COMMAND test_nvml_map_restore_retry uuid_lookup_fails)
add_test(NAME nvml_map_uuid_nvml_down
    COMMAND test_nvml_map_restore_retry uuid_nvml_down)
add_test(NAME nvml_map_uuid_nvml_retry
    COMMAND test_nvml_map_restore_retry uuid_nvml_retry)
add_test(NAME nvml_map_mig_visible_devices
    COMMAND test_nvml_map_restore_retry mig_visible_devices)
add_test(NAME nvml_map_nvml_down_shared_table
    COMMAND test_nvml_map_restore_retry nvml_down_shared_table)
# Unset CUDA_VISIBLE_DEVICES: CUDA lists the GPUs fastest first, NVML by PCI.
add_test(NAME nvml_map_unset_visible_devices
    COMMAND test_nvml_map_restore_retry unset_visible_devices)
add_test(NAME nvml_map_unset_visible_devices_nvml_down
    COMMAND test_nvml_map_restore_retry unset_visible_devices_nvml_down)
add_test(NAME nvml_map_unset_shared_gpu_lookup_fails
    COMMAND test_nvml_map_restore_retry unset_shared_gpu_lookup_fails)
add_test(NAME nvml_uuid_table_replaced_gpu1
    COMMAND test_nvml_map_restore_retry replaced_gpu1)
add_test(NAME nvml_uuid_table_stale_count
    COMMAND test_nvml_map_restore_retry stale_count)
add_test(NAME nvml_uuid_table_miss_while_init_fails
    COMMAND test_nvml_map_restore_retry miss_while_init_fails)
add_test(NAME nvml_uuid_table_verified_slot_overwritten
    COMMAND test_nvml_map_restore_retry verified_slot_overwritten)
set_tests_properties(nvml_map_restore_retry nvml_map_restore_populated
    nvml_log_level
    nvml_uuid_table_recover nvml_uuid_table_gpu0_fails nvml_uuid_table_count_fails
    nvml_map_no_identity_window nvml_uuid_table_legacy_slots
    nvml_uuid_table_legacy_slots_gpu1_fails nvml_map_uuid_selectors
    nvml_map_uuid_shared_gpu nvml_map_uuid_lookup_fails nvml_map_uuid_nvml_down
    nvml_map_uuid_nvml_retry
    nvml_map_mig_visible_devices nvml_map_unset_visible_devices
    nvml_map_unset_visible_devices_nvml_down nvml_map_unset_shared_gpu_lookup_fails
    nvml_uuid_table_replaced_gpu1 nvml_uuid_table_stale_count
    nvml_uuid_table_miss_while_init_fails nvml_uuid_table_verified_slot_overwritten
    nvml_map_nvml_down_shared_table
    PROPERTIES TIMEOUT 10
    ENVIRONMENT "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:nvml_retry_fixture>")

# Without libcuda.so.1, HAMi-core works through NVML alone.
foreach(NOCUDA_MODE init reorder identity stop uuid mixed negative empty wide)
    add_test(NAME core_nocuda_${NOCUDA_MODE} COMMAND test_core_nocuda ${NOCUDA_MODE})
    set_tests_properties(core_nocuda_${NOCUDA_MODE} PROPERTIES
        TIMEOUT 10
        ENVIRONMENT "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:nvml_retry_fixture>")
endforeach()

add_test(NAME hostpid_broker
    COMMAND test_hostpid_broker)
set_tests_properties(hostpid_broker PROPERTIES TIMEOUT 20)

# A thread cancelled inside a driver call must still return its permit.
add_test(NAME driver_admission_cancel
    COMMAND test_driver_admission_cancel)
set_tests_properties(driver_admission_cancel PROPERTIES TIMEOUT 30)

add_test(NAME hostpid_fallback_lock
    COMMAND test_hostpid_fallback_lock)
set_tests_properties(hostpid_fallback_lock PROPERTIES TIMEOUT 30)

# The watcher must ask NVML for the NVML index it is walking, not the CUDA
# index it maps to; the two only coincide when CUDA_VISIBLE_DEVICES is the
# identity map (issue #318).
add_test(NAME utilization_nvml_index
    COMMAND test_utilization_nvml_index)
set_tests_properties(utilization_nvml_index PROPERTIES TIMEOUT 10)

# The _v3/_v2 probe order answers some base names with a mismatched wrapper.
add_test(NAME cuda_version_map
    COMMAND test_cuda_version_map)
set_tests_properties(cuda_version_map PROPERTIES TIMEOUT 10)
add_test(NAME library_loader_null
    COMMAND test_library_loader_null)
set_tests_properties(library_loader_null PROPERTIES TIMEOUT 10)
# rate_limiter must publish recent_kernel even with the utilization switch
# off, or vGPUmonitor can never switch it back on (issue #350).
add_test(NAME rate_limiter_recent_kernel
    COMMAND test_rate_limiter_recent_kernel)
set_tests_properties(rate_limiter_recent_kernel PROPERTIES TIMEOUT 20)
if (TARGET vgpu)
    # GPU-free: the driver is needed while it, or a plugin, is still loading.
    add_library(loading_driver SHARED ${LOADING_FIXTURE_SOURCE})
    set_target_properties(loading_driver PROPERTIES OUTPUT_NAME cuda SOVERSION 1
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/loading")
    add_library(loading_plugin SHARED ${LOADING_FIXTURE_SOURCE})
    target_compile_definitions(loading_plugin PRIVATE PLUGIN)
    add_executable(test_lookup_while_loading ${LOADING_TEST_SOURCE})
    set_target_properties(test_lookup_while_loading PROPERTIES ENABLE_EXPORTS ON)
    target_link_libraries(test_lookup_while_loading PRIVATE vgpu pthread dl)
    add_dependencies(test_lookup_while_loading loading_driver loading_plugin wsl_driver_fixture)
    add_test(NAME lookup_while_loading COMMAND test_lookup_while_loading $<TARGET_FILE:loading_plugin>)
    set_tests_properties(lookup_while_loading PROPERTIES TIMEOUT 10
        ENVIRONMENT "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:loading_driver>;WSL_FIXTURE_DRIVER=$<TARGET_FILE:wsl_driver_fixture>")
    add_test(NAME legacy_context_api COMMAND test_legacy_context_api)
    set_tests_properties(legacy_context_api PROPERTIES
        ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:vgpu>"
        TIMEOUT 60 SKIP_RETURN_CODE 77)
    add_dependencies(test_legacy_context_api vgpu)
    add_test(NAME vgpu_needed
        COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/vgpu_needed.sh $<TARGET_FILE:vgpu>)
    set_tests_properties(vgpu_needed PROPERTIES TIMEOUT 10)
    add_test(NAME dlsym_rtld_next_preloaded
        COMMAND test_dlsym_rtld_next)
    add_test(NAME dlsym_hook_exports COMMAND test_dlsym_rtld_next hooks)
    set_tests_properties(dlsym_rtld_next_preloaded dlsym_hook_exports PROPERTIES
        ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:vgpu>"
        TIMEOUT 10)
    # GPU-free: cuInit through a WSL2-style loader must not re-enter itself.
    add_test(NAME wsl_loader_init COMMAND test_wsl_loader_init)
    add_test(NAME wsl_loader_version_first COMMAND test_wsl_loader_init version)
    add_test(NAME wsl_loader_export_table_first COMMAND test_wsl_loader_init export_table)
    add_test(NAME wsl_loader_export_table_dlsym_first COMMAND test_wsl_loader_init export_table_dlsym)
    set_tests_properties(wsl_loader_init wsl_loader_version_first wsl_loader_export_table_first
        wsl_loader_export_table_dlsym_first PROPERTIES
        ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:vgpu>;LD_LIBRARY_PATH=$<TARGET_FILE_DIR:wsl_loader_fixture>;WSL_FIXTURE_DRIVER=$<TARGET_FILE:wsl_driver_fixture>"
        TIMEOUT 10)
    add_dependencies(test_wsl_loader_init vgpu wsl_loader_fixture wsl_driver_fixture)
    # Needs a GPU: skips (77) when cuInit fails.
    foreach(LAZY_MODE primary v2 v3 v4 green)
        add_test(NAME lazy_hostpid_${LAZY_MODE} COMMAND test_lazy_hostpid ${LAZY_MODE})
        set_tests_properties(lazy_hostpid_${LAZY_MODE} PROPERTIES
            ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:vgpu>;CUDA_DEVICE_MEMORY_LIMIT=4g"
            SKIP_RETURN_CODE 77
            TIMEOUT 30)
    endforeach()
    # Needs a GPU: skips (77) when cuInit fails.
    add_test(NAME restore_hook_threads COMMAND test_restore_hook_threads)
    set_tests_properties(restore_hook_threads PROPERTIES
        ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:vgpu>;CUDA_DEVICE_MEMORY_LIMIT=4g;LIBCUDA_LOG_LEVEL=4;CUDA_DEVICE_MEMORY_SHARED_CACHE=${CMAKE_CURRENT_BINARY_DIR}/restore_hook_threads.cache"
        SKIP_RETURN_CODE 77
        TIMEOUT 120)
endif()

# GPU + LD_PRELOAD regression for cross-process cuMemAlloc TOCTOU (#273).
# Uses the wrapper so --expect-fixed and limit/cache env are set.
# Wrapper exits 77 when no NVIDIA GPU is present (skip, not fail).
add_test(NAME concurrent_oom_race
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_concurrent_oom_race.sh --expect-fixed)
set_tests_properties(concurrent_oom_race PROPERTIES
    TIMEOUT 180
    SKIP_RETURN_CODE 77
    ENVIRONMENT "LIBVGPU=${CMAKE_BINARY_DIR}/libvgpu.so;TEST_BIN=${CMAKE_CURRENT_BINARY_DIR}/test_concurrent_oom_race")


# GPU + LD_PRELOAD regression for host PID discovery taking a process that
# starts on the device at the same time for our own (set_task_pid).
# Wrapper exits 77 without a GPU or inside a PID namespace (skip, not fail).
add_test(NAME hostpid_race
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/run_hostpid_race.sh)
set_tests_properties(hostpid_race PROPERTIES
    TIMEOUT 300
    SKIP_RETURN_CODE 77
    ENVIRONMENT "LIBVGPU=${CMAKE_BINARY_DIR}/libvgpu.so;TEST_BIN=${CMAKE_CURRENT_BINARY_DIR}/test_hostpid_race")


add_custom_target(python_test ALL
    COMMAND cp -r ${CMAKE_CURRENT_SOURCE_DIR}/python ${CMAKE_CURRENT_BINARY_DIR})

add_test(NAME device_get_count_error COMMAND test_device_get_count_error)
add_test(NAME device_total_mem COMMAND test_device_total_mem)
add_test(NAME primary_context_charge COMMAND test_primary_context_charge)
add_test(NAME created_context_charge COMMAND test_created_context_charge)
add_test(NAME cuda_memory_compat COMMAND test_cuda_memory_compat)
set_tests_properties(cuda_memory_compat PROPERTIES
    ENVIRONMENT "LIBCUDA_LOG_LEVEL=4"
    TIMEOUT 10)
add_test(NAME vmm_locality_domain COMMAND test_vmm_locality_domain)
set_tests_properties(vmm_locality_domain PROPERTIES
    ENVIRONMENT "LIBCUDA_LOG_LEVEL=4"
    TIMEOUT 10)

add_test(NAME array_memory_accounting COMMAND test_array_memory_accounting)
set_tests_properties(array_memory_accounting PROPERTIES TIMEOUT 10)
if (TARGET vgpu)
    # Needs a GPU: skips (77) when cuInit or a video format fails.
    add_test(NAME video_array_limit COMMAND test_video_array_limit)
    set_tests_properties(video_array_limit PROPERTIES
        ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:vgpu>;CUDA_DEVICE_MEMORY_LIMIT=1g;CUDA_DEVICE_MEMORY_SHARED_CACHE=${CMAKE_CURRENT_BINARY_DIR}/video_array_limit.cache"
        SKIP_RETURN_CODE 77
        TIMEOUT 60)
endif()

# The SM limiter refill step must be the same fraction of the bucket on every
# device (issue #348).
add_test(NAME sm_limiter_step
    COMMAND test_sm_limiter_step)
set_tests_properties(sm_limiter_step PROPERTIES TIMEOUT 10)

# One launch larger than the token bucket must not grow it, and a grown bucket
# shrinks back (issue #421).
add_test(NAME sm_bucket_resize
    COMMAND test_sm_bucket_resize)
set_tests_properties(sm_bucket_resize PROPERTIES TIMEOUT 10)

# The watcher polls every 120 ms only when a device has a core limit from 1
# to 99, and every second otherwise.
add_test(NAME utilization_watcher_interval
    COMMAND test_utilization_watcher_interval)
set_tests_properties(utilization_watcher_interval PROPERTIES TIMEOUT 10)

# The Vulkan submit delay follows the SM limit (#461).
add_test(NAME vk_submit_delay COMMAND test_vk_submit_delay)
set_tests_properties(vk_submit_delay PROPERTIES TIMEOUT 10)

# A Vulkan-only process finds its host PID across vkCreateDevice (#461).
add_test(NAME vk_hostpid_probe COMMAND test_vk_hostpid_probe)
set_tests_properties(vk_hostpid_probe PROPERTIES TIMEOUT 10)

add_test(NAME graph_capture_lifecycle COMMAND test_graph_capture_lifecycle)
set_tests_properties(graph_capture_lifecycle PROPERTIES TIMEOUT 15)

add_test(NAME graph_pool_lifetimes COMMAND test_graph_pool_lifetimes)
set_tests_properties(graph_pool_lifetimes PROPERTIES TIMEOUT 15)

add_test(NAME graph_submission_accounting COMMAND test_graph_submission_accounting)
set_tests_properties(graph_submission_accounting PROPERTIES TIMEOUT 20)
add_test(NAME graph_launch_limit COMMAND test_graph_launch_limit)
set_tests_properties(graph_launch_limit PROPERTIES TIMEOUT 10)
add_test(NAME graph_allocation_admission COMMAND test_graph_allocation_admission)
set_tests_properties(graph_allocation_admission PROPERTIES TIMEOUT 15)
target_link_options(test_graph_allocation_admission PRIVATE "-Wl,--wrap=calloc")

add_test(NAME cuda_ptsz_wrappers COMMAND test_cuda_ptsz_wrappers)
set_tests_properties(cuda_ptsz_wrappers PROPERTIES TIMEOUT 10)

add_test(NAME cuda_null_args COMMAND test_cuda_null_args)
set_tests_properties(cuda_null_args PROPERTIES TIMEOUT 10
    FAIL_REGULAR_EXPRESSION "cuMemAddressReserve:1000 12345678|cuMemPoolGetAttribute .*9876543210")

target_link_options(test_mem_create_device PRIVATE "-Wl,--wrap=epoll_create1,--wrap=calloc,--wrap=malloc")
add_test(NAME mem_create_device COMMAND test_mem_create_device)
set_tests_properties(mem_create_device PROPERTIES TIMEOUT 10)

add_test(NAME mem_alloc_pitch COMMAND test_mem_alloc_pitch)
set_tests_properties(mem_alloc_pitch PROPERTIES TIMEOUT 10)

add_test(NAME host_alloc_over_limit COMMAND test_host_alloc_over_limit)
set_tests_properties(host_alloc_over_limit PROPERTIES TIMEOUT 10)

add_test(NAME async_alloc_cleanup COMMAND test_async_alloc_cleanup)
set_tests_properties(async_alloc_cleanup PROPERTIES TIMEOUT 10)

add_test(NAME async_pool_limits COMMAND test_async_pool_limits)
set_tests_properties(async_pool_limits PROPERTIES TIMEOUT 10)

add_test(NAME module_accounting COMMAND test_module_accounting)
set_tests_properties(module_accounting PROPERTIES TIMEOUT 10)

if (TARGET vgpu)
    target_link_libraries(test_graph_persistent_gpu -ldl)
    target_compile_definitions(test_graph_persistent_gpu PRIVATE _GNU_SOURCE)
    set(GRAPH_OUTPUT_MODES launch upload instantiate-upload retired-root context-free)
    if (CMAKE_BUILD_TYPE STREQUAL "Debug")
        foreach(ORDER late-free launch-first auto-free-first auto-launch-first)
            list(APPEND GRAPH_OUTPUT_MODES replay-${ORDER}-sync replay-${ORDER}-async)
        endforeach()
    endif()
    foreach(GRAPH_OUTPUT_MODE IN LISTS GRAPH_OUTPUT_MODES)
        add_test(NAME graph_persistent_gpu_${GRAPH_OUTPUT_MODE}
            COMMAND test_graph_persistent_gpu ${GRAPH_OUTPUT_MODE})
        set_tests_properties(graph_persistent_gpu_${GRAPH_OUTPUT_MODE} PROPERTIES
            ENVIRONMENT "LIBVGPU=$<TARGET_FILE:vgpu>"
            SKIP_RETURN_CODE 77
            TIMEOUT 90)
    endforeach()
endif()

add_test(NAME vulkan_parent_path
    COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/run_vulkan_parent_path.sh"
        "${CMAKE_SOURCE_DIR}" "${CMAKE_COMMAND}" "$<TARGET_PROPERTY:vulkan_headers,INTERFACE_INCLUDE_DIRECTORIES>")

add_executable(test_vulkan_layer ${TEST_CPP_SOURCE_DIR}/vulkan/test_layer.c)
target_link_libraries(test_vulkan_layer vulkan_headers -ldl)
add_test(NAME vulkan_layer
    COMMAND test_vulkan_layer $<TARGET_FILE:vgpu_vk>)
set_tests_properties(vulkan_layer PROPERTIES TIMEOUT 10 SKIP_RETURN_CODE 77)

# Links the production vkCreateInstance hook and registry and fails one
# malloc through --wrap, so it needs no GPU.
add_executable(test_vulkan_instance
    ${TEST_CPP_SOURCE_DIR}/vulkan/test_instance.c
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/vulkan/layer.c
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/vulkan/dispatch.c)
target_include_directories(test_vulkan_instance PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
# layer.c uses RTLD_DEFAULT, which needs _GNU_SOURCE as in the library build.
target_compile_definitions(test_vulkan_instance PRIVATE
    _GNU_SOURCE HAMI_VK_DISPATCH_TESTING)
target_link_libraries(test_vulkan_instance vulkan_headers -lpthread -ldl)
target_link_options(test_vulkan_instance PRIVATE -Wl,--wrap=malloc)
add_test(NAME vulkan_instance COMMAND test_vulkan_instance)
set_tests_properties(vulkan_instance PROPERTIES TIMEOUT 10)

# Links the production memory-properties hook and registry; budget and
# device lookup are stubbed in the test, so it needs no GPU.
add_executable(test_vulkan_memprops
    ${TEST_CPP_SOURCE_DIR}/vulkan/test_memprops.c
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/vulkan/hooks_memory.c
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/vulkan/dispatch.c)
target_include_directories(test_vulkan_memprops PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_vulkan_memprops vulkan_headers -lpthread)
add_test(NAME vulkan_memprops COMMAND test_vulkan_memprops)
set_tests_properties(vulkan_memprops PROPERTIES TIMEOUT 30)

# Links the production allocation hook and registry; budget and device
# lookup are stubbed in the test, so it needs no GPU.
add_executable(test_vulkan_alloc
    ${TEST_CPP_SOURCE_DIR}/vulkan/test_alloc.c
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/vulkan/hooks_alloc.c
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/vulkan/dispatch.c)
target_include_directories(test_vulkan_alloc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_vulkan_alloc vulkan_headers -lpthread -ldl)
add_test(NAME vulkan_alloc COMMAND test_vulkan_alloc)
set_tests_properties(vulkan_alloc PROPERTIES TIMEOUT 30)

add_executable(test_vulkan_submit
    ${TEST_CPP_SOURCE_DIR}/vulkan/test_submit.c
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/vulkan/hooks_submit.c
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/vulkan/dispatch.c)
target_include_directories(test_vulkan_submit PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_vulkan_submit vulkan_headers -lpthread)
add_test(NAME vulkan_submit COMMAND test_vulkan_submit)
set_tests_properties(vulkan_submit PROPERTIES TIMEOUT 10)
