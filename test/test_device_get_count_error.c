// Copyright 2026 The HAMi Authors.
/* A failed CUDA device count query must preserve the driver error without
 * reading the caller's output pointer. */
#include <stdio.h>
#include <sys/mman.h>

#include "include/libcuda_hook.h"

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];

static CUresult driver_count(int *count) {
    (void)count;
    return CUDA_ERROR_NOT_INITIALIZED;
}

int main(void) {
    log_utils_init();
    g_log_level = 4; /* Evaluate debug log arguments, where the bug lived. */
    cuda_library_entry[OVERRIDE_cuDeviceGetCount].fn_ptr = driver_count;

    /* No-CUDA mode: the memory limit counts a refusal through cuDeviceGet,
     * which must fail instead of calling the empty entry. */
    CUdevice dev = 7;
    if (cuDeviceGet(&dev, 0) != CUDA_ERROR_NOT_INITIALIZED || dev != 7) {
        fprintf(stderr, "cuDeviceGet without the driver entry did not fail cleanly\n");
        return 1;
    }

    /* With the original log statement, NULL causes a SIGSEGV here. */
    if (cuDeviceGetCount(NULL) != CUDA_ERROR_NOT_INITIALIZED) {
        fprintf(stderr, "failed count query did not return the driver error\n");
        return 1;
    }

    /* A non-null output is still unreadable when the driver reports failure. */
    int *guard = mmap(NULL, sizeof(*guard), PROT_NONE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (guard == MAP_FAILED) {
        perror("mmap");
        return 1;
    }
    CUresult result = cuDeviceGetCount(guard);
    munmap(guard, sizeof(*guard));
    if (result != CUDA_ERROR_NOT_INITIALIZED) {
        fprintf(stderr, "failed query with protected output lost the driver error\n");
        return 1;
    }

    int count = 42;
    if (cuDeviceGetCount(&count) != CUDA_ERROR_NOT_INITIALIZED || count != 42) {
        fprintf(stderr, "failed count query changed its output\n");
        return 1;
    }
    return 0;
}
