/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * GPU-free regression test for cuMemAllocPitch_v2() size-overflow guards,
 * NULL output-pointer forwarding, and aligned-pitch accounting, and for
 * charging cuMemAlloc and cuMemAllocPitch allocations their whole pages.
 *
 * Pre-allocation size estimation must not wrap unsigned size_t arithmetic
 * when rounding WidthInBytes up to ElementSizeBytes or multiplying by Height,
 * NULL output pointers must forward directly to the driver without touching
 * quota accounting, and valid allocations must charge the driver-aligned size.
 */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "allocator/allocator.h"
#include "include/libcuda_hook.h"
#include "multiprocess/multiprocess_memory_limit.h"

#define KIB 1024ULL
#define MIB (1024ULL * 1024ULL)

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];
int pidfound = 1;

static int failures;
static size_t g_usage[CUDA_DEVICE_MAX_COUNT];
static uint64_t g_limit[CUDA_DEVICE_MAX_COUNT];
static CUdevice g_ctx_device;
static CUresult g_ctx_result = CUDA_SUCCESS;

static int g_add_calls;
static int g_rm_calls;
static int g_driver_pitch_calls;
static int g_driver_free_calls;
static CUdeviceptr g_last_freed;
static CUresult g_driver_pitch_result = CUDA_SUCCESS;
static CUresult g_driver_free_result = CUDA_SUCCESS;
static size_t g_driver_pitch_out = 512;
static CUdeviceptr g_next_ptr = 0x2000ULL;

static void check_eq(const char *what, int64_t got, int64_t want) {
    if (got != want) {
        fprintf(stderr, "FAIL %s: got %" PRId64 ", expected %" PRId64 "\n",
                what, got, want);
        failures++;
    }
}

static void check_u64(const char *what, uint64_t got, uint64_t want) {
    if (got != want) {
        fprintf(stderr, "FAIL %s: got %" PRIu64 ", expected %" PRIu64 "\n",
                what, got, want);
        failures++;
    }
}

void ensure_initialized(void) {}
void ensure_hostpid(void) {}
void lock_shrreg(void) {}
void unlock_shrreg(void) {}
int is_gpu_core_limit_enabled(void) { return 0; }
int wait_status_self(int status) { return status == 1; }
int clear_proc_slot_nolock(int force) {
    (void)force;
    return 0;
}
void count_memory_refusal(int cudadev) {
    (void)cudadev;
}

unsigned int cuda_to_nvml_map(unsigned int dev) {
    if (dev >= CUDA_DEVICE_MAX_COUNT) {
        return CUDA_DEVICE_MAX_COUNT;
    }
    return dev;
}

uint64_t get_current_device_memory_limit(const int dev) {
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        failures++;
        return 0;
    }
    return g_limit[dev];
}

size_t get_gpu_memory_usage(const int dev) {
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        failures++;
        return 0;
    }
    return g_usage[dev];
}

int add_gpu_device_memory_usage(int32_t pid, int dev, size_t usage, int type) {
    check_eq("add_gpu_device_memory_usage pid", pid, getpid());
    check_eq("add_gpu_device_memory_usage type", type, 2);
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        failures++;
        return -1;
    }
    g_usage[dev] += usage;
    g_add_calls++;
    return 0;
}

int rm_gpu_device_memory_usage(int32_t pid, int dev, size_t usage, int type) {
    check_eq("rm_gpu_device_memory_usage pid", pid, getpid());
    check_eq("rm_gpu_device_memory_usage type", type, 2);
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        failures++;
        return -1;
    }
    if (g_usage[dev] < usage) {
        fprintf(stderr, "FAIL rm_gpu_device_memory_usage: underflow on dev=%d\n",
                dev);
        failures++;
        g_usage[dev] = 0;
    } else {
        g_usage[dev] -= usage;
    }
    g_rm_calls++;
    return 0;
}

CUresult cuCtxGetDevice(CUdevice *device) {
    if (g_ctx_result == CUDA_SUCCESS && device != NULL) {
        *device = g_ctx_device;
    }
    return g_ctx_result;
}

static CUresult stub_cuMemAllocPitch_v2(CUdeviceptr *dptr, size_t *pPitch,
                                        size_t width, size_t height,
                                        unsigned int elem_size) {
    g_driver_pitch_calls++;
    if (dptr == NULL || pPitch == NULL || width == 0 || height == 0 ||
        (elem_size != 4 && elem_size != 8 && elem_size != 16)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (g_driver_pitch_result != CUDA_SUCCESS) {
        return g_driver_pitch_result;
    }
    *dptr = ++g_next_ptr;
    *pPitch = g_driver_pitch_out;
    return CUDA_SUCCESS;
}

static int g_driver_alloc_calls;

static CUresult stub_cuMemAlloc_v2(CUdeviceptr *dptr, size_t size) {
    (void)size;
    g_driver_alloc_calls++;
    *dptr = ++g_next_ptr;
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemFree_v2(CUdeviceptr dptr) {
    g_driver_free_calls++;
    g_last_freed = dptr;
    return g_driver_free_result;
}

static void reset_state(void) {
    memset(g_usage, 0, sizeof(g_usage));
    memset(g_limit, 0, sizeof(g_limit));
    g_ctx_device = 0;
    g_ctx_result = CUDA_SUCCESS;
    g_add_calls = 0;
    g_rm_calls = 0;
    g_driver_pitch_calls = 0;
    g_driver_free_calls = 0;
    g_last_freed = 0;
    g_driver_pitch_result = CUDA_SUCCESS;
    g_driver_free_result = CUDA_SUCCESS;
    g_driver_pitch_out = 512;
    g_driver_alloc_calls = 0;
}

static void test_guess_pitch_overflow(void) {
    CUdeviceptr dptr = 0;
    size_t pitch = 0;
    CUresult res;

    reset_state();
    g_limit[0] = 100 * MIB;
    g_driver_pitch_result = CUDA_ERROR_OUT_OF_MEMORY;

    /* Rounding SIZE_MAX up to a multiple of 16 overflows size_t to 0. */
    res = cuMemAllocPitch_v2(&dptr, &pitch, SIZE_MAX, 1, 16);
    check_eq("guess_pitch overflow (SIZE_MAX) status", res,
             CUDA_ERROR_OUT_OF_MEMORY);
    check_eq("guess_pitch overflow (SIZE_MAX) driver calls",
             g_driver_pitch_calls, 0);
    check_eq("guess_pitch overflow (SIZE_MAX) add calls", g_add_calls, 0);
    check_u64("guess_pitch overflow (SIZE_MAX) usage", g_usage[0], 0);

    reset_state();
    g_limit[0] = 100 * MIB;
    g_driver_pitch_result = CUDA_ERROR_OUT_OF_MEMORY;
    res = cuMemAllocPitch_v2(&dptr, &pitch, SIZE_MAX - 7, 1, 16);
    check_eq("guess_pitch overflow (SIZE_MAX-7) status", res,
             CUDA_ERROR_OUT_OF_MEMORY);
    check_eq("guess_pitch overflow (SIZE_MAX-7) driver calls",
             g_driver_pitch_calls, 0);
    check_eq("guess_pitch overflow (SIZE_MAX-7) add calls", g_add_calls, 0);
    check_u64("guess_pitch overflow (SIZE_MAX-7) usage", g_usage[0], 0);

    /* Exact maximum non-overflowing multiple of 16 must still hit quota OOM. */
    reset_state();
    g_limit[0] = 100 * MIB;
    res = cuMemAllocPitch_v2(&dptr, &pitch, SIZE_MAX - 15, 1, 16);
    check_eq("max aligned pitch status", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_eq("max aligned pitch driver calls", g_driver_pitch_calls, 0);
    check_eq("max aligned pitch add calls", g_add_calls, 0);
}

static void test_bytesize_multiply_overflow(void) {
    CUdeviceptr dptr = 0;
    size_t pitch = 0;
    CUresult res;
    size_t one = 1;

    /* 2^32 * 2^32 wraps to 0 on 64-bit size_t. */
    reset_state();
    g_limit[0] = 100 * MIB;
    g_driver_pitch_result = CUDA_ERROR_OUT_OF_MEMORY;
    res = cuMemAllocPitch_v2(&dptr, &pitch, one << 32, one << 32, 4);
    check_eq("mul overflow (wrap to 0) status", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_eq("mul overflow (wrap to 0) driver calls", g_driver_pitch_calls, 0);
    check_eq("mul overflow (wrap to 0) add calls", g_add_calls, 0);
    check_u64("mul overflow (wrap to 0) usage", g_usage[0], 0);

    /* (2^44 + 16) * 2^20 wraps modulo 2^64 to 16 MiB (< 100 MiB limit). */
    reset_state();
    g_limit[0] = 100 * MIB;
    g_driver_pitch_result = CUDA_ERROR_OUT_OF_MEMORY;
    res = cuMemAllocPitch_v2(&dptr, &pitch, (one << 44) + 16, one << 20, 16);
    check_eq("mul overflow (wrap to 16 MiB) status", res,
             CUDA_ERROR_OUT_OF_MEMORY);
    check_eq("mul overflow (wrap to 16 MiB) driver calls",
             g_driver_pitch_calls, 0);
    check_eq("mul overflow (wrap to 16 MiB) add calls", g_add_calls, 0);
    check_u64("mul overflow (wrap to 16 MiB) usage", g_usage[0], 0);
}

static void test_null_out_pointers_forwarded(void) {
    CUdeviceptr dptr = 0;
    size_t pitch = 0;
    CUresult res;

    reset_state();
    g_limit[0] = 100 * MIB;
    res = cuMemAllocPitch_v2(NULL, &pitch, 200 * MIB, 1, 16);
    check_eq("NULL dptr status", res, CUDA_ERROR_INVALID_VALUE);
    check_eq("NULL dptr driver calls", g_driver_pitch_calls, 1);
    check_eq("NULL dptr add calls", g_add_calls, 0);

    reset_state();
    g_limit[0] = 100 * MIB;
    res = cuMemAllocPitch_v2(&dptr, NULL, 200 * MIB, 1, 16);
    check_eq("NULL pPitch status", res, CUDA_ERROR_INVALID_VALUE);
    check_eq("NULL pPitch driver calls", g_driver_pitch_calls, 1);
    check_eq("NULL pPitch add calls", g_add_calls, 0);

    reset_state();
    cuda_library_entry[OVERRIDE_cuMemAllocPitch_v2].fn_ptr = NULL;
    res = cuMemAllocPitch_v2(NULL, &pitch, 64, 1, 16);
    check_eq("NULL dptr missing entry status", res, CUDA_ERROR_NOT_SUPPORTED);
    cuda_library_entry[OVERRIDE_cuMemAllocPitch_v2].fn_ptr =
        stub_cuMemAllocPitch_v2;
}

static void test_zero_dimensions_forwarded(void) {
    CUdeviceptr dptr = 0;
    size_t pitch = 0;
    CUresult res;

    /* Height == 0 must forward to driver even if WidthInBytes is SIZE_MAX. */
    reset_state();
    g_limit[0] = 100 * MIB;
    res = cuMemAllocPitch_v2(&dptr, &pitch, SIZE_MAX, 0, 16);
    check_eq("zero height with SIZE_MAX width status", res,
             CUDA_ERROR_INVALID_VALUE);
    check_eq("zero height driver calls", g_driver_pitch_calls, 1);
    check_u64("zero height usage", g_usage[0], 0);

    reset_state();
    g_limit[0] = 100 * MIB;
    res = cuMemAllocPitch_v2(&dptr, &pitch, 0, 10, 16);
    check_eq("zero width status", res, CUDA_ERROR_INVALID_VALUE);
    check_eq("zero width driver calls", g_driver_pitch_calls, 1);

    reset_state();
    g_limit[0] = 100 * MIB;
    res = cuMemAllocPitch_v2(&dptr, &pitch, 64, 10, 0);
    check_eq("zero element size status", res, CUDA_ERROR_INVALID_VALUE);
    check_eq("zero element size driver calls", g_driver_pitch_calls, 1);
}

static void test_no_context_preserves_error(void) {
    CUdeviceptr dptr = 0;
    size_t pitch = 0;
    CUresult res;

    reset_state();
    g_ctx_result = CUDA_ERROR_INVALID_CONTEXT;
    res = cuMemAllocPitch_v2(&dptr, &pitch, SIZE_MAX, 1, 16);
    check_eq("no-context status", res, CUDA_ERROR_INVALID_CONTEXT);
    check_eq("no-context driver calls", g_driver_pitch_calls, 0);
    check_eq("no-context add calls", g_add_calls, 0);
}

static void test_valid_alignment_and_rollbacks(void) {
    CUdeviceptr dptr = 0;
    size_t pitch = 0;
    CUresult res;

    /* Valid allocation: driver aligns pitch from 112 up to 512. */
    reset_state();
    g_limit[0] = 1 * MIB;
    g_driver_pitch_out = 512;
    res = cuMemAllocPitch_v2(&dptr, &pitch, 100, 1024, 16);
    check_eq("valid aligned status", res, CUDA_SUCCESS);
    check_u64("valid aligned pitch", pitch, 512);
    check_u64("valid aligned usage", g_usage[0], 512 * KIB);
    if (res == CUDA_SUCCESS) {
        res = cuMemFree_v2(dptr);
        check_eq("valid aligned free status", res, CUDA_SUCCESS);
        check_u64("valid aligned usage after free", g_usage[0], 0);
    }

    /* Alignment delta exceeds limit: driver alloc must be freed and refunded. */
    reset_state();
    g_limit[0] = 256 * KIB;
    g_driver_pitch_out = 512;
    res = cuMemAllocPitch_v2(&dptr, &pitch, 100, 1024, 16);
    check_eq("aligned delta oom status", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_eq("aligned delta oom free calls", g_driver_free_calls, 1);
    check_u64("aligned delta oom usage", g_usage[0], 0);

    /* Driver returns overflowing pitch: alloc must be freed and refunded. */
    reset_state();
    g_limit[0] = 1 * MIB;
    g_driver_pitch_out = SIZE_MAX;
    res = cuMemAllocPitch_v2(&dptr, &pitch, 64, 2, 16);
    check_eq("driver pitch overflow status", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_eq("driver pitch overflow free calls", g_driver_free_calls, 1);
    check_u64("driver pitch overflow usage", g_usage[0], 0);

    /* Rollback free failure must preserve quota charge (alignment delta). */
    reset_state();
    g_limit[0] = 256 * KIB;
    g_driver_pitch_out = 512;
    g_driver_free_result = CUDA_ERROR_UNKNOWN;
    res = cuMemAllocPitch_v2(&dptr, &pitch, 100, 1024, 16);
    check_eq("failed free delta oom status", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_eq("failed free delta oom free calls", g_driver_free_calls, 1);
    check_eq("failed free delta oom rm calls", g_rm_calls, 0);
    check_u64("failed free delta oom keeps charge", g_usage[0], 112 * KIB);

    /* Rollback free failure must preserve quota charge (pitch overflow). */
    reset_state();
    g_limit[0] = 1 * MIB;
    g_driver_pitch_out = SIZE_MAX;
    g_driver_free_result = CUDA_ERROR_UNKNOWN;
    res = cuMemAllocPitch_v2(&dptr, &pitch, 64, 2, 16);
    check_eq("failed free overflow status", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_eq("failed free overflow free calls", g_driver_free_calls, 1);
    check_eq("failed free overflow rm calls", g_rm_calls, 0);
    check_u64("failed free overflow keeps charge", g_usage[0], 128);

    /* Missing cuMemFree_v2 entry during rollback must not crash or refund. */
    reset_state();
    g_limit[0] = 256 * KIB;
    g_driver_pitch_out = 512;
    cuda_library_entry[OVERRIDE_cuMemFree_v2].fn_ptr = NULL;
    res = cuMemAllocPitch_v2(&dptr, &pitch, 100, 1024, 16);
    cuda_library_entry[OVERRIDE_cuMemFree_v2].fn_ptr = stub_cuMemFree_v2;
    check_eq("missing free entry status", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_eq("missing free entry free calls", g_driver_free_calls, 0);
    check_eq("missing free entry rm calls", g_rm_calls, 0);
    check_u64("missing free entry keeps charge", g_usage[0], 112 * KIB);
}

/* An allocation over 1 MiB takes whole 2 MiB pages, and is charged for them. */
static void expect_alloc_charge(size_t size, size_t charge) {
    CUdeviceptr dptr = 0;
    CUresult res;
    char what[64];

    reset_state();
    g_limit[0] = 64 * MIB;
    res = cuMemAlloc_v2(&dptr, size);
    snprintf(what, sizeof(what), "cuMemAlloc(%zu) status", size);
    check_eq(what, res, CUDA_SUCCESS);
    snprintf(what, sizeof(what), "cuMemAlloc(%zu) charge", size);
    check_u64(what, g_usage[0], charge);
    if (res == CUDA_SUCCESS) {
        check_eq("page charge free status", cuMemFree_v2(dptr), CUDA_SUCCESS);
        check_u64("page charge refunded", g_usage[0], 0);
    }
}

static void test_page_rounding(void) {
    CUdeviceptr dptr = 0;
    size_t pitch = 0;
    CUresult res;

    /* Sizes the driver was measured to take on a T4. */
    expect_alloc_charge(4 * KIB, 4 * KIB);
    expect_alloc_charge(1 * MIB, 1 * MIB);
    expect_alloc_charge(1 * MIB + 1, 2 * MIB);
    expect_alloc_charge(2 * MIB, 2 * MIB);
    expect_alloc_charge(2 * MIB + 4 * KIB, 4 * MIB);
    expect_alloc_charge(4 * MIB + 1, 6 * MIB);

    /* 2 MiB + 4 KiB takes 4 MiB, so it does not fit in a 3 MiB limit. */
    reset_state();
    g_limit[0] = 3 * MIB;
    res = cuMemAlloc_v2(&dptr, 2 * MIB + 4 * KIB);
    check_eq("rounded over limit status", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_eq("rounded over limit driver calls", g_driver_alloc_calls, 0);
    check_u64("rounded over limit usage", g_usage[0], 0);

    /* A pitched allocation is rounded too: 1024 B x 2100 rows takes 4 MiB. */
    reset_state();
    g_limit[0] = 64 * MIB;
    g_driver_pitch_out = 1024;
    res = cuMemAllocPitch_v2(&dptr, &pitch, 1000, 2100, 4);
    check_eq("rounded pitch status", res, CUDA_SUCCESS);
    check_u64("rounded pitch charge", g_usage[0], 4 * MIB);
    if (res == CUDA_SUCCESS) {
        check_eq("rounded pitch free", cuMemFree_v2(dptr), CUDA_SUCCESS);
        check_u64("rounded pitch refunded", g_usage[0], 0);
    }
    reset_state();
    g_limit[0] = 3 * MIB;
    g_driver_pitch_out = 1024;
    res = cuMemAllocPitch_v2(&dptr, &pitch, 1000, 2100, 4);
    check_eq("rounded pitch over limit status", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_eq("rounded pitch over limit driver calls", g_driver_pitch_calls, 0);
    check_u64("rounded pitch over limit usage", g_usage[0], 0);
}

int main(void) {
    allocated_list list = {0};

    log_utils_init();
    device_overallocated = &list;
    cuda_library_entry[OVERRIDE_cuMemAllocPitch_v2].fn_ptr =
        stub_cuMemAllocPitch_v2;
    cuda_library_entry[OVERRIDE_cuMemFree_v2].fn_ptr = stub_cuMemFree_v2;
    cuda_library_entry[OVERRIDE_cuMemAlloc_v2].fn_ptr = stub_cuMemAlloc_v2;

    test_guess_pitch_overflow();
    test_bytesize_multiply_overflow();
    test_null_out_pointers_forwarded();
    test_zero_dimensions_forwarded();
    test_no_context_preserves_error();
    test_valid_alignment_and_rollbacks();
    test_page_rounding();

    device_overallocated = NULL;
    if (failures != 0) {
        fprintf(stderr, "%d cuMemAllocPitch assertion(s) failed\n", failures);
        return 1;
    }
    puts("cuMemAllocPitch overflow and accounting tests passed");
    return 0;
}
