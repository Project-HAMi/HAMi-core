#ifndef __LIBVGPU_H__
#define __LIBVGPU_H__

#include <dlfcn.h>
#include <cuda.h>
#include "include/nvml_prefix.h"
#include <nvml.h>
#include <pthread.h>
#include <unistd.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <signal.h>

#include "include/log_utils.h"
#include "include/hostpid_broker.h"
#include "static_config.h"

#define ENSURE_INITIALIZED() ensure_initialized();        \

extern void load_cuda_libraries();

#if defined(__GNUC__) && defined(__GLIBC__)

#define FUNC_ATTR_VISIBLE  __attribute__((visibility("default")))

static inline uint32_t cuda_symbol_hash(const char *name, size_t length) {
    uint64_t first = 0, last = 0;
    if (length >= sizeof first) {
        memcpy(&first, name, sizeof first);
        memcpy(&last, name + length - sizeof last, sizeof last);
    } else {
        memcpy(&first, name, length);
    }
    return ((first * 31 + last + length) * UINT64_C(0x9e3779b97f4a7c15)) >> 48;
}

void* __dlsym_hook_section(void* handle, const char* symbol);
void* __dlsym_hook_section_exported(const char* symbol);
void* __dlsym_hook_section_nvml(void* handle, const char* symbol);

typedef void* (*fp_dlsym)(void*, const char*);

#else
#error error, neither __GLIBC__ nor __GNUC__ defined

#endif

nvmlReturn_t set_task_pid();
nvmlReturn_t set_task_pid_by_growth(void);
// UNKNOWN means the broker query failed; NOT_FOUND means no shared PID slot.
nvmlReturn_t set_task_pid_from_broker(void);
void size_primary_context_lazily(int cudadev);
void reset_lazy_context_sizing(void);
void reset_primary_context_retains(void);
/* Whether this process holds a context from cuCtxCreate on `dev`. */
int created_context_on(int dev);
/* Wraps the driver's legacy cuDevicePrimaryCtxReset with HAMi's reset cleanup. */
void *primary_context_reset_legacy(void *native);
int map_cuda_visible_devices();
void ensure_post_init();
void ensure_hostpid();
// True when the CUDA driver library provided cuInit.
int cuda_driver_loaded(void);
// True after cuInit succeeded in this process.
int cuda_driver_initialized(void);
int driver_admission_enabled(void);
// Returns a lease fd, or -1 when admission is off or no permit was granted.
int driver_admission_acquire(hostpid_driver_admission_operation_t operation);
void driver_admission_release(int *lease_fd);
// pthread_cleanup handler, so a cancelled driver call still returns its permit.
void driver_admission_cleanup(void *lease_fd);

#endif  // SRC_INCLUDE_LIBVGPU_H_
