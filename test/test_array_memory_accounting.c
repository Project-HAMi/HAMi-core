// Copyright 2026 The HAMi Authors.
/* GPU-free regression coverage for CUDA array memory-limit accounting. */
#include <stdint.h>
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>

#include "allocator/allocator.h"
#include "include/libcuda_hook.h"
#include "multiprocess/multiprocess_memory_limit.h"

CUresult cuArrayCreate_v2(CUarray *arr, const CUDA_ARRAY_DESCRIPTOR *desc);
CUresult cuArray3DCreate_v2(CUarray *arr, const CUDA_ARRAY3D_DESCRIPTOR *desc);
CUresult cuArrayDestroy(CUarray arr);
CUresult cuMipmappedArrayCreate(CUmipmappedArray *handle, const CUDA_ARRAY3D_DESCRIPTOR *desc,
                                unsigned int levels);
CUresult cuMipmappedArrayDestroy(CUmipmappedArray handle);
void array_context_destroyed(CUcontext ctx, cuuint64_t id);
void array_primary_context(CUdevice dev, CUcontext ctx);
void array_primary_context_released(CUdevice dev, int reset);

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];

static CUresult reserve_result = CUDA_SUCCESS;
static CUresult create_result = CUDA_SUCCESS;
static CUresult create_3d_result = CUDA_SUCCESS;
static CUresult destroy_result = CUDA_SUCCESS;
static CUresult mip_create_result = CUDA_SUCCESS;
static int mip_create_calls;
static int mip_destroy_calls;
static int oom_result;
/* The current context and the generation graph_context_id reports for it. */
static CUcontext current_ctx = (CUcontext)0x100;
static cuuint64_t current_ctx_id = 7;
/* Memory-op gate depth, and the depth the last driver call ran at. */
static int op_depth;
static int driver_depth = -1;
static int reserve_calls;
static int release_calls;
static int create_calls;
static int create_3d_calls;
static int destroy_calls;
static int failures;
static CUdevice reserved_device;
static size_t reserved_bytes;
static CUdevice released_device;
static size_t released_bytes;
static uintptr_t next_array = 0x1000;
/* Deferred-mapping twins the hooks create to ask the driver an array's size. */
static CUresult deferred_create_result = CUDA_SUCCESS;
static CUresult requirement_result = CUDA_SUCCESS;
static size_t requirement_size;
static int deferred_creates;
static int requirement_calls;
static CUdevice requirement_device;
static size_t requirement_desc_width;

#define EXPECT(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition); \
        failures++; \
    } \
} while (0)

/* Stops the test so a failed create is never followed by a destroy. */
#define EXPECT_CREATED(call) do { \
    if ((call) != CUDA_SUCCESS) { \
        fprintf(stderr, "FAIL line %d: %s did not succeed\n", __LINE__, #call); \
        failures++; \
        return; \
    } \
} while (0)

void ensure_initialized(void) {}
void memory_op_enter(void) { op_depth++; }
void memory_op_leave(void) { op_depth--; }
cuuint64_t graph_context_id(CUcontext ctx) {
    return ctx == current_ctx ? current_ctx_id : 0;
}

/* A live green context, and the primary context that owns its memory. */
static CUcontext green_ctx, green_owner;
static cuuint64_t green_owner_id;

void memory_owner_context(CUcontext *ctx, cuuint64_t *id) {
    if (*ctx != NULL && *ctx == green_ctx) {
        *ctx = green_owner;
        *id = green_owner_id;
    }
}

static CUresult driver_ctx_get_current(CUcontext *ctx) {
    *ctx = current_ctx;
    return CUDA_SUCCESS;
}

int oom_check(const int dev, size_t addon) {
    (void)dev;
    (void)addon;
    return oom_result;
}
void ensure_hostpid(void) {}
int is_gpu_core_limit_enabled(void) { return 0; }
int wait_status_self(int status) { return status == 1; }
CUresult cuCtxGetDevice(CUdevice *device) {
    *device = 3;
    return CUDA_SUCCESS;
}

int reserve_device_memory(CUdevice device, size_t bytes) {
    reserve_calls++;
    reserved_device = device;
    reserved_bytes = bytes;
    return reserve_result;
}

void release_device_memory(CUdevice device, size_t bytes) {
    release_calls++;
    released_device = device;
    released_bytes = bytes;
}

static CUresult driver_array_create(CUarray *arr, const CUDA_ARRAY_DESCRIPTOR *desc) {
    (void)desc;
    driver_depth = op_depth;
    create_calls++;
    if (create_result == CUDA_SUCCESS) {
        *arr = (CUarray)next_array++;
    }
    return create_result;
}

static CUresult driver_array_3d_create(CUarray *arr,
                                       const CUDA_ARRAY3D_DESCRIPTOR *desc) {
    if (desc->Flags & CUDA_ARRAY3D_DEFERRED_MAPPING) {
        if (deferred_create_result != CUDA_SUCCESS) {
            return deferred_create_result;
        }
        deferred_creates++;
        requirement_desc_width = desc->Width;
    }
    driver_depth = op_depth;
    create_3d_calls++;
    if (create_3d_result == CUDA_SUCCESS) {
        *arr = (CUarray)next_array++;
    }
    return create_3d_result;
}

static CUresult driver_array_destroy(CUarray arr) {
    (void)arr;
    driver_depth = op_depth;
    destroy_calls++;
    return destroy_result;
}

static CUresult driver_mipmapped_create(CUmipmappedArray *handle,
                                        const CUDA_ARRAY3D_DESCRIPTOR *desc,
                                        unsigned int levels) {
    (void)levels;
    if (desc->Flags & CUDA_ARRAY3D_DEFERRED_MAPPING) {
        if (deferred_create_result != CUDA_SUCCESS) {
            return deferred_create_result;
        }
        deferred_creates++;
        requirement_desc_width = desc->Width;
    }
    driver_depth = op_depth;
    mip_create_calls++;
    if (mip_create_result == CUDA_SUCCESS) {
        *handle = (CUmipmappedArray)next_array++;
    }
    return mip_create_result;
}

static CUresult driver_mipmapped_destroy(CUmipmappedArray handle) {
    (void)handle;
    driver_depth = op_depth;
    mip_destroy_calls++;
    return destroy_result;
}

static size_t requirement_alignment = 512;

static CUresult driver_array_requirements(CUDA_ARRAY_MEMORY_REQUIREMENTS *req, CUarray arr,
                                          CUdevice device) {
    (void)arr;
    requirement_calls++;
    requirement_device = device;
    req->size = requirement_size;
    req->alignment = requirement_alignment;
    return requirement_result;
}

static CUresult driver_mipmapped_requirements(CUDA_ARRAY_MEMORY_REQUIREMENTS *req,
                                              CUmipmappedArray handle, CUdevice device) {
    return driver_array_requirements(req, (CUarray)handle, device);
}

static void set_requirement_hooks(int on) {
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuArrayGetMemoryRequirements)].fn_ptr =
        on ? (void *)driver_array_requirements : NULL;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuMipmappedArrayGetMemoryRequirements)].fn_ptr =
        on ? (void *)driver_mipmapped_requirements : NULL;
}

static void reset_calls(void) {
    deferred_create_result = CUDA_SUCCESS;
    requirement_result = CUDA_SUCCESS;
    requirement_size = 0;
    deferred_creates = 0;
    requirement_calls = 0;
    requirement_device = -1;
    requirement_desc_width = 0;
    reserve_calls = 0;
    release_calls = 0;
    create_calls = 0;
    create_3d_calls = 0;
    destroy_calls = 0;
    reserve_result = CUDA_SUCCESS;
    create_result = CUDA_SUCCESS;
    create_3d_result = CUDA_SUCCESS;
    destroy_result = CUDA_SUCCESS;
    mip_create_result = CUDA_SUCCESS;
    mip_create_calls = 0;
    mip_destroy_calls = 0;
    oom_result = 0;
    current_ctx = (CUcontext)0x100;
    current_ctx_id = 7;
    driver_depth = -1;
}

static void expect_accounting(size_t bytes, int reserve_count, int release_count) {
    EXPECT(reserve_calls == reserve_count);
    EXPECT(release_calls == release_count);
    if (reserve_count != 0) {
        EXPECT(reserved_device == 3);
        EXPECT(reserved_bytes == bytes);
    }
    if (release_count != 0) {
        EXPECT(released_device == 3);
        EXPECT(released_bytes == bytes);
    }
}

static void test_array_create_and_destroy(void) {
    CUDA_ARRAY_DESCRIPTOR desc = {4, 2, CU_AD_FORMAT_UNSIGNED_INT16, 2};
    CUarray array = NULL;

    reset_calls();
    EXPECT_CREATED(cuArrayCreate_v2(&array, &desc));
    EXPECT(create_calls == 1);
    expect_accounting(32, 1, 0);

    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
    EXPECT(destroy_calls == 1);
    expect_accounting(32, 1, 1);

    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
    EXPECT(destroy_calls == 2);
    expect_accounting(32, 1, 1);
}

static void test_3d_array_create_and_destroy(void) {
    CUDA_ARRAY3D_DESCRIPTOR desc = {2, 3, 4, CU_AD_FORMAT_UNSIGNED_INT16, 2, 0};
    CUarray array = NULL;

    reset_calls();
    EXPECT_CREATED(cuArray3DCreate_v2(&array, &desc));
    EXPECT(create_3d_calls == 1);
    expect_accounting(96, 1, 0);

    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
    EXPECT(destroy_calls == 1);
    expect_accounting(96, 1, 1);
}

static void test_limit_and_driver_failures(void) {
    CUDA_ARRAY_DESCRIPTOR desc = {4, 2, CU_AD_FORMAT_UNSIGNED_INT16, 2};
    CUarray array = NULL;

    reset_calls();
    reserve_result = CUDA_ERROR_OUT_OF_MEMORY;
    EXPECT(cuArrayCreate_v2(&array, &desc) == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(create_calls == 0);
    expect_accounting(32, 1, 0);

    reset_calls();
    create_result = CUDA_ERROR_OUT_OF_MEMORY;
    EXPECT(cuArrayCreate_v2(&array, &desc) == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(create_calls == 1);
    expect_accounting(32, 1, 1);
}

static void test_destroy_failure_keeps_accounting(void) {
    CUDA_ARRAY_DESCRIPTOR desc = {4, 2, CU_AD_FORMAT_UNSIGNED_INT16, 2};
    CUarray array = NULL;

    reset_calls();
    EXPECT_CREATED(cuArrayCreate_v2(&array, &desc));
    destroy_result = CUDA_ERROR_INVALID_VALUE;
    EXPECT(cuArrayDestroy(array) == CUDA_ERROR_INVALID_VALUE);
    expect_accounting(32, 1, 0);

    destroy_result = CUDA_SUCCESS;
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
    expect_accounting(32, 1, 1);
}

static void expect_charged_2d(const CUDA_ARRAY_DESCRIPTOR *desc, size_t bytes) {
    CUarray array = NULL;

    reset_calls();
    EXPECT_CREATED(cuArrayCreate_v2(&array, desc));
    EXPECT(create_calls == 1);
    expect_accounting(bytes, 1, 0);
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
    expect_accounting(bytes, 1, 1);
}

static void expect_charged_3d(const CUDA_ARRAY3D_DESCRIPTOR *desc, size_t bytes) {
    CUarray array = NULL;

    reset_calls();
    EXPECT_CREATED(cuArray3DCreate_v2(&array, desc));
    EXPECT(create_3d_calls == 1);
    expect_accounting(bytes, 1, 0);
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
    expect_accounting(bytes, 1, 1);
}

static void test_normalized_and_compressed_formats(void) {
    CUDA_ARRAY_DESCRIPTOR unorm8 = {64, 64, CU_AD_FORMAT_UNORM_INT8X1, 1};
    CUDA_ARRAY_DESCRIPTOR snorm16x4 = {4, 2, CU_AD_FORMAT_SNORM_INT16X4, 4};
    CUDA_ARRAY_DESCRIPTOR bc1 = {5, 5, CU_AD_FORMAT_BC1_UNORM, 4};
    CUDA_ARRAY3D_DESCRIPTOR bc7 = {8, 8, 2, CU_AD_FORMAT_BC7_UNORM, 4, 0};

    expect_charged_2d(&unorm8, 64 * 64);
    expect_charged_2d(&snorm16x4, 4 * 2 * 8);
    /* 5x5 texels round up to 2x2 blocks of 8 bytes. */
    expect_charged_2d(&bc1, 2 * 2 * 8);
    expect_charged_3d(&bc7, 2 * 2 * 2 * 16);
}

static void test_unsized_descriptors_are_forwarded(void) {
    CUDA_ARRAY_DESCRIPTOR nv12 = {64, 64, CU_AD_FORMAT_NV12, 3};
    CUDA_ARRAY3D_DESCRIPTOR sparse = {64, 64, 1, CU_AD_FORMAT_FLOAT, 1, CUDA_ARRAY3D_SPARSE};
    CUDA_ARRAY3D_DESCRIPTOR deferred = {64, 64, 1, CU_AD_FORMAT_FLOAT, 1,
                                        CUDA_ARRAY3D_DEFERRED_MAPPING};
    CUarray array = NULL;

    /* Without a driver size, formats and flags with no size here stay uncharged. */
    reset_calls();
    EXPECT_CREATED(cuArrayCreate_v2(&array, &nv12));
    EXPECT_CREATED(cuArray3DCreate_v2(&array, &sparse));
    EXPECT_CREATED(cuArray3DCreate_v2(&array, &deferred));
    EXPECT(create_calls == 1);
    EXPECT(create_3d_calls == 2);
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
    expect_accounting(0, 0, 0);
}

static void test_invalid_descriptors(void) {
    CUDA_ARRAY_DESCRIPTOR valid = {4, 2, CU_AD_FORMAT_UNSIGNED_INT16, 2};
    CUDA_ARRAY_DESCRIPTOR invalid_channels = {4, 2, CU_AD_FORMAT_UNSIGNED_INT16, 3};
    CUDA_ARRAY_DESCRIPTOR overflow = {SIZE_MAX, 1, CU_AD_FORMAT_UNSIGNED_INT16, 2};
    CUDA_ARRAY3D_DESCRIPTOR invalid_format = {1, 1, 1, (CUarray_format)33, 1, 0};
    CUarray array = NULL;

    /* The driver keeps deciding what is invalid, as before accounting. */
    reset_calls();
    create_result = CUDA_ERROR_INVALID_VALUE;
    create_3d_result = CUDA_ERROR_INVALID_VALUE;
    EXPECT(cuArrayCreate_v2(NULL, &valid) == CUDA_ERROR_INVALID_VALUE);
    EXPECT(cuArrayCreate_v2(&array, NULL) == CUDA_ERROR_INVALID_VALUE);
    EXPECT(cuArrayCreate_v2(&array, &invalid_channels) == CUDA_ERROR_INVALID_VALUE);
    EXPECT(cuArray3DCreate_v2(&array, &invalid_format) == CUDA_ERROR_INVALID_VALUE);
    EXPECT(create_calls == 3);
    EXPECT(create_3d_calls == 1);

    /* A size that overflows can never be allocated or charged. */
    EXPECT(cuArrayCreate_v2(&array, &overflow) == CUDA_ERROR_INVALID_VALUE);
    EXPECT(create_calls == 3);
    expect_accounting(0, 0, 0);
}

static void test_gate_held_across_reserve_and_driver(void) {
    CUDA_ARRAY_DESCRIPTOR desc = {4, 2, CU_AD_FORMAT_UNSIGNED_INT16, 2};
    CUarray array = NULL;

    /* A usage sample must not see the reservation without the array. */
    reset_calls();
    EXPECT_CREATED(cuArrayCreate_v2(&array, &desc));
    EXPECT(driver_depth == 1);
    EXPECT(op_depth == 0);
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
    EXPECT(driver_depth == 1);
    EXPECT(op_depth == 0);

    reset_calls();
    reserve_result = CUDA_ERROR_OUT_OF_MEMORY;
    EXPECT(cuArrayCreate_v2(&array, &desc) == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(op_depth == 0);

    reset_calls();
    create_result = CUDA_ERROR_INVALID_VALUE;
    EXPECT(cuArrayCreate_v2(&array, &desc) == CUDA_ERROR_INVALID_VALUE);
    EXPECT(op_depth == 0);
}

static void expect_charged_mipmapped(const CUDA_ARRAY3D_DESCRIPTOR *desc, unsigned int levels,
                                     size_t bytes) {
    CUmipmappedArray mipmapped = NULL;

    reset_calls();
    EXPECT_CREATED(cuMipmappedArrayCreate(&mipmapped, desc, levels));
    EXPECT(mip_create_calls == 1);
    EXPECT(driver_depth == 1);
    expect_accounting(bytes, 1, 0);
    EXPECT(cuMipmappedArrayDestroy(mipmapped) == CUDA_SUCCESS);
    EXPECT(mip_destroy_calls == 1);
    EXPECT(driver_depth == 1);
    expect_accounting(bytes, 1, 1);
    EXPECT(op_depth == 0);
}

static void test_mipmapped_arrays(void) {
    CUDA_ARRAY3D_DESCRIPTOR plain = {8, 4, 0, CU_AD_FORMAT_FLOAT, 1, 0};
    CUDA_ARRAY3D_DESCRIPTOR volume = {8, 8, 8, CU_AD_FORMAT_UNSIGNED_INT8, 1, 0};
    CUDA_ARRAY3D_DESCRIPTOR layered = {4, 4, 3, CU_AD_FORMAT_UNSIGNED_INT8, 1,
                                       CUDA_ARRAY3D_LAYERED};
    CUDA_ARRAY3D_DESCRIPTOR cubemap = {4, 4, 6, CU_AD_FORMAT_UNSIGNED_INT8, 1,
                                       CUDA_ARRAY3D_CUBEMAP};
    CUDA_ARRAY3D_DESCRIPTOR nv12 = {64, 64, 0, CU_AD_FORMAT_NV12, 3, 0};
    CUmipmappedArray mipmapped = NULL;

    /* Each level halves every dimension, down to 1. */
    expect_charged_mipmapped(&plain, 3, 8 * 4 * 4 + 4 * 2 * 4 + 2 * 1 * 4);
    expect_charged_mipmapped(&volume, 2, 8 * 8 * 8 + 4 * 4 * 4);
    /* Layered and cubemap arrays keep their layers on every level. */
    expect_charged_mipmapped(&layered, 2, 4 * 4 * 3 + 2 * 2 * 3);
    expect_charged_mipmapped(&cubemap, 3, 4 * 4 * 6 + 2 * 2 * 6 + 1 * 1 * 6);

    /* Over the limit: refused before the driver allocates anything. */
    reset_calls();
    reserve_result = CUDA_ERROR_OUT_OF_MEMORY;
    EXPECT(cuMipmappedArrayCreate(&mipmapped, &plain, 3) == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(mip_create_calls == 0);
    EXPECT(op_depth == 0);

    /* A driver failure gives the reservation back. */
    reset_calls();
    mip_create_result = CUDA_ERROR_INVALID_VALUE;
    EXPECT(cuMipmappedArrayCreate(&mipmapped, &plain, 3) == CUDA_ERROR_INVALID_VALUE);
    expect_accounting(8 * 4 * 4 + 4 * 2 * 4 + 2 * 1 * 4, 1, 1);
    EXPECT(op_depth == 0);

    /* Unsized arrays keep the old check after the driver call. */
    reset_calls();
    oom_result = 1;
    EXPECT(cuMipmappedArrayCreate(&mipmapped, &nv12, 2) == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(mip_create_calls == 1);
    EXPECT(mip_destroy_calls == 1);
    expect_accounting(0, 0, 0);
}

static void test_normalized_format_checks_channels(void) {
    CUDA_ARRAY_DESCRIPTOR bad = {64, 64, CU_AD_FORMAT_UNORM_INT8X1, 3};
    CUarray array = NULL;

    /* An invalid channel count reaches the driver, not the quota check. */
    reset_calls();
    reserve_result = CUDA_ERROR_OUT_OF_MEMORY;
    create_result = CUDA_ERROR_INVALID_VALUE;
    EXPECT(cuArrayCreate_v2(&array, &bad) == CUDA_ERROR_INVALID_VALUE);
    EXPECT(create_calls == 1);
    expect_accounting(0, 0, 0);
}

static void test_mipmapped_level_count_is_clamped(void) {
    CUDA_ARRAY3D_DESCRIPTOR one = {1, 1, 0, CU_AD_FORMAT_FLOAT, 1, 0};
    CUDA_ARRAY3D_DESCRIPTOR plain = {8, 4, 0, CU_AD_FORMAT_FLOAT, 1, 0};
    CUDA_ARRAY3D_DESCRIPTOR layered = {4, 4, 64, CU_AD_FORMAT_UNSIGNED_INT8, 1,
                                       CUDA_ARRAY3D_LAYERED};
    const size_t plain_full = 8 * 4 * 4 + 4 * 2 * 4 + 2 * 1 * 4 + 1 * 1 * 4;

    /* The driver clamps the count to [1, 1 + floor(log2(largest side))]. */
    expect_charged_mipmapped(&one, 0, 4);
    expect_charged_mipmapped(&one, 1, 4);
    expect_charged_mipmapped(&one, 64, 4);
    expect_charged_mipmapped(&one, 65, 4);
    expect_charged_mipmapped(&plain, 0, 8 * 4 * 4);
    expect_charged_mipmapped(&plain, 4, plain_full);
    expect_charged_mipmapped(&plain, 64, plain_full);
    expect_charged_mipmapped(&plain, 65, plain_full);
    /* Layers do not add levels: a 4x4 array has 3 levels however many layers. */
    expect_charged_mipmapped(&layered, 64, (4 * 4 + 2 * 2 + 1 * 1) * 64);
}

static void test_forked_child_drops_parent_arrays(void) {
    CUDA_ARRAY_DESCRIPTOR desc = {4, 2, CU_AD_FORMAT_UNSIGNED_INT16, 2};
    CUarray array = NULL;
    int status = 0;
    pid_t child;

    reset_calls();
    EXPECT_CREATED(cuArrayCreate_v2(&array, &desc));
    child = fork();
    if (child == 0) {
        /* The parent's charge is not the child's to refund. */
        cuArrayDestroy(array);
        _exit(release_calls == 0 ? 0 : 1);
    }
    EXPECT(child > 0);
    if (child > 0) {
        EXPECT(waitpid(child, &status, 0) == child);
        EXPECT(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
    expect_accounting(32, 1, 1);
}

static void test_block_formats_check_channels(void) {
    CUDA_ARRAY_DESCRIPTOR bc1_wrong = {64, 64, CU_AD_FORMAT_BC1_UNORM, 1};
    CUDA_ARRAY_DESCRIPTOR bc4 = {8, 8, CU_AD_FORMAT_BC4_UNORM, 1};
    CUDA_ARRAY_DESCRIPTOR bc5 = {8, 8, CU_AD_FORMAT_BC5_UNORM, 2};
    CUDA_ARRAY_DESCRIPTOR bc6h = {8, 8, CU_AD_FORMAT_BC6H_UF16, 3};
    CUarray array = NULL;

    /* A wrong channel count reaches the driver, not the quota check. */
    reset_calls();
    reserve_result = CUDA_ERROR_OUT_OF_MEMORY;
    create_result = CUDA_ERROR_INVALID_VALUE;
    EXPECT(cuArrayCreate_v2(&array, &bc1_wrong) == CUDA_ERROR_INVALID_VALUE);
    EXPECT(create_calls == 1);
    expect_accounting(0, 0, 0);

    /* Each block format is charged with its own channel count. */
    expect_charged_2d(&bc4, 2 * 2 * 8);
    expect_charged_2d(&bc5, 2 * 2 * 16);
    expect_charged_2d(&bc6h, 2 * 2 * 16);
}

static void test_context_destroy_refunds_its_arrays(void) {
    CUDA_ARRAY_DESCRIPTOR desc = {4, 2, CU_AD_FORMAT_UNSIGNED_INT16, 2};
    CUDA_ARRAY3D_DESCRIPTOR mip = {8, 4, 0, CU_AD_FORMAT_FLOAT, 1, 0};
    CUarray kept = NULL, freed = NULL;
    CUmipmappedArray freed_mip = NULL;

    reset_calls();
    current_ctx = (CUcontext)0x200;
    current_ctx_id = 9;
    EXPECT_CREATED(cuArrayCreate_v2(&kept, &desc));
    current_ctx = (CUcontext)0x100;
    current_ctx_id = 7;
    EXPECT_CREATED(cuArrayCreate_v2(&freed, &desc));
    EXPECT_CREATED(cuMipmappedArrayCreate(&freed_mip, &mip, 1));

    /* A failed teardown or another generation of the handle keeps the charge. */
    array_context_destroyed((CUcontext)0x100, 8);
    array_context_destroyed(NULL, 7);
    EXPECT(release_calls == 0);

    /* Destroying the context refunds its two arrays, but not the other one. */
    array_context_destroyed((CUcontext)0x100, 7);
    EXPECT(release_calls == 2);
    EXPECT(op_depth == 0);

    /* The arrays are gone, so a later destroy does not refund them again. */
    EXPECT(cuArrayDestroy(freed) == CUDA_SUCCESS);
    EXPECT(cuMipmappedArrayDestroy(freed_mip) == CUDA_SUCCESS);
    EXPECT(release_calls == 2);

    EXPECT(cuArrayDestroy(kept) == CUDA_SUCCESS);
    EXPECT(release_calls == 3);
}

static void test_primary_context_release_refunds_its_arrays(void) {
    CUDA_ARRAY_DESCRIPTOR desc = {4, 2, CU_AD_FORMAT_UNSIGNED_INT16, 2};
    CUarray array = NULL;

    /* A reset destroys the arrays and keeps the handle for the next generation. */
    reset_calls();
    array_primary_context(3, current_ctx);
    EXPECT_CREATED(cuArrayCreate_v2(&array, &desc));
    array_primary_context_released(3, 1);
    expect_accounting(32, 1, 1);

    current_ctx_id = 8;
    array_primary_context(3, current_ctx);
    EXPECT_CREATED(cuArrayCreate_v2(&array, &desc));
    /* The final release refunds what the new generation created. */
    array_primary_context_released(3, 0);
    EXPECT(release_calls == 2);
    /* After the final release nothing is left to refund. */
    array_primary_context_released(3, 0);
    EXPECT(release_calls == 2);

    /* Out-of-range devices are ignored. */
    array_primary_context(-1, current_ctx);
    array_primary_context_released(CUDA_DEVICE_MAX_COUNT, 0);
    EXPECT(op_depth == 0);
}

/* The driver keeps an array made in a green context until the primary context
 * is torn down, so destroying the green context must not refund it. */
static void test_green_context_keeps_its_arrays(void) {
    CUDA_ARRAY_DESCRIPTOR desc = {4, 2, CU_AD_FORMAT_UNSIGNED_INT16, 2};
    CUDA_ARRAY3D_DESCRIPTOR mip = {8, 4, 0, CU_AD_FORMAT_FLOAT, 1, 0};
    CUcontext old_ctx = current_ctx;
    cuuint64_t old_id = current_ctx_id;
    CUarray array = NULL, freed = NULL;
    CUmipmappedArray mipmapped = NULL;

    reset_calls();
    current_ctx = green_owner = (CUcontext)0x300;
    current_ctx_id = green_owner_id = 20;
    array_primary_context(3, green_owner);
    current_ctx = green_ctx = (CUcontext)0x301;
    current_ctx_id = 21;
    EXPECT_CREATED(cuArrayCreate_v2(&array, &desc));
    EXPECT_CREATED(cuArrayCreate_v2(&freed, &desc));
    EXPECT_CREATED(cuMipmappedArrayCreate(&mipmapped, &mip, 1));

    array_context_destroyed(green_ctx, 21);
    green_ctx = NULL;
    EXPECT(release_calls == 0);
    /* The arrays stay usable, and each one is refunded once. */
    EXPECT(cuArrayDestroy(freed) == CUDA_SUCCESS);
    EXPECT(release_calls == 1);
    array_primary_context_released(3, 0);
    EXPECT(release_calls == 3);
    EXPECT(op_depth == 0);
    current_ctx = old_ctx;
    current_ctx_id = old_id;
}

/* An array over 1 MiB takes whole 2 MiB pages, like other allocations. */
static void test_arrays_take_whole_pages(void) {
    CUDA_ARRAY_DESCRIPTOR one_mib = {1024, 256, CU_AD_FORMAT_FLOAT, 1};
    CUDA_ARRAY_DESCRIPTOR over = {513, 513, CU_AD_FORMAT_FLOAT, 1};
    CUarray array = NULL;

    reset_calls();
    EXPECT_CREATED(cuArrayCreate_v2(&array, &one_mib));
    expect_accounting(1 << 20, 1, 0);
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
    expect_accounting(1 << 20, 1, 1);

    reset_calls();
    EXPECT_CREATED(cuArrayCreate_v2(&array, &over));
    expect_accounting(2 << 20, 1, 0);
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
    expect_accounting(2 << 20, 1, 1);
}

/* The driver pads arrays; its size for a deferred twin is what gets charged. */
static void test_driver_padded_size(void) {
    CUDA_ARRAY_DESCRIPTOR desc = {1, 16384, CU_AD_FORMAT_FLOAT, 1};
    CUDA_ARRAY3D_DESCRIPTOR desc3d = {4, 2, 0, CU_AD_FORMAT_UNSIGNED_INT16, 2, 0};
    CUDA_ARRAY3D_DESCRIPTOR mip = {64, 64, 0, CU_AD_FORMAT_FLOAT, 1, 0};
    CUDA_ARRAY3D_DESCRIPTOR rgba_mip = {64, 64, 0, CU_AD_FORMAT_UNSIGNED_INT8, 4, 0};
    CUarray array = NULL;
    CUmipmappedArray mipmap = NULL;

    set_requirement_hooks(1);

    /* A 1 x 16384 float array has 64 KiB of texels and takes 1 MiB. */
    reset_calls();
    requirement_size = 1 << 20;
    EXPECT_CREATED(cuArrayCreate_v2(&array, &desc));
    EXPECT(deferred_creates == 1);
    EXPECT(requirement_calls == 1);
    EXPECT(requirement_device == 3);
    EXPECT(requirement_desc_width == 1);
    /* The twin is destroyed, and the real array is created once. */
    EXPECT(destroy_calls == 1);
    EXPECT(create_3d_calls == 1);
    EXPECT(create_calls == 1);
    expect_accounting(1 << 20, 1, 0);
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
    expect_accounting(1 << 20, 1, 1);

    /* The same holds for 3D arrays. */
    reset_calls();
    requirement_size = 2 << 20;
    EXPECT_CREATED(cuArray3DCreate_v2(&array, &desc3d));
    EXPECT(deferred_creates == 1);
    EXPECT(create_3d_calls == 2);
    expect_accounting(2 << 20, 1, 0);
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
    expect_accounting(2 << 20, 1, 1);

    /* A driver size below the texel count never lowers the charge. */
    reset_calls();
    requirement_size = 16;
    EXPECT_CREATED(cuArray3DCreate_v2(&array, &desc3d));
    expect_accounting(32, 1, 0);
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);

    /* An array the driver sizes at one alignment unit (512 here) is charged
     * its tiles (64-byte rows, 16 rows: 1 KiB for this 4 x 2 array) up to the
     * unit; larger arrays are charged the driver's full size. */
    reset_calls();
    requirement_size = 512;
    EXPECT_CREATED(cuArray3DCreate_v2(&array, &desc3d));
    expect_accounting(512, 1, 0);
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
    reset_calls();
    requirement_size = 1024;
    EXPECT_CREATED(cuArray3DCreate_v2(&array, &desc3d));
    expect_accounting(1024, 1, 0);
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
    reset_calls();
    requirement_size = 1536;
    EXPECT_CREATED(cuArray3DCreate_v2(&array, &desc3d));
    expect_accounting(1536, 1, 0);
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);

    /* With 64 KiB units, as on real GPUs: a 64 x 64 RGBA8 texture takes
     * 16 KiB, a 1 x 1024 float array a whole unit, a 1 x 1 array one 1 KiB
     * tile; two units are charged in full. */
    {
        CUDA_ARRAY3D_DESCRIPTOR rgba = {64, 64, 0, CU_AD_FORMAT_UNSIGNED_INT8, 4, 0};
        CUDA_ARRAY3D_DESCRIPTOR row1024 = {1024, 1, 0, CU_AD_FORMAT_FLOAT, 1, 0};
        CUDA_ARRAY3D_DESCRIPTOR texel = {1, 1, 0, CU_AD_FORMAT_FLOAT, 1, 0};
        CUDA_ARRAY3D_DESCRIPTOR cube = {16, 16, 16, CU_AD_FORMAT_FLOAT, 1, 0};
#if CUDA_VERSION >= 11050
        /* Block-compressed rows are block rows: 32 rows of 32 BC7 blocks. */
        CUDA_ARRAY3D_DESCRIPTOR bc7 = {128, 128, 0, CU_AD_FORMAT_BC7_UNORM, 4, 0};
        CUDA_ARRAY3D_DESCRIPTOR bc1 = {64, 64, 0, CU_AD_FORMAT_BC1_UNORM, 4, 0};
#endif
        requirement_alignment = 64 << 10;
        reset_calls();
        requirement_size = 64 << 10;
        EXPECT_CREATED(cuArray3DCreate_v2(&array, &rgba));
        expect_accounting(16 << 10, 1, 0);
        EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
        reset_calls();
        requirement_size = 64 << 10;
        EXPECT_CREATED(cuArray3DCreate_v2(&array, &row1024));
        expect_accounting(64 << 10, 1, 0);
        EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
        reset_calls();
        requirement_size = 64 << 10;
        EXPECT_CREATED(cuArray3DCreate_v2(&array, &texel));
        expect_accounting(1 << 10, 1, 0);
        EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
        reset_calls();
        requirement_size = 64 << 10;
        EXPECT_CREATED(cuArray3DCreate_v2(&array, &cube));
        expect_accounting(16 << 10, 1, 0);
        EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
#if CUDA_VERSION >= 11050
        reset_calls();
        requirement_size = 64 << 10;
        EXPECT_CREATED(cuArray3DCreate_v2(&array, &bc7));
        expect_accounting(16 << 10, 1, 0);
        EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
        reset_calls();
        requirement_size = 64 << 10;
        EXPECT_CREATED(cuArray3DCreate_v2(&array, &bc1));
        expect_accounting(2 << 10, 1, 0);
        EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
#endif
        reset_calls();
        requirement_size = 128 << 10;
        EXPECT_CREATED(cuArray3DCreate_v2(&array, &rgba));
        expect_accounting(128 << 10, 1, 0);
        EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
        requirement_alignment = 512;
    }

    /* A mipmapped array of one unit is charged its levels' tiles, from 8 rows:
     * a 32 x 32 RGBA8 chain of 6 levels takes 4 + 1 + 4 x 0.5 = 7 KiB, rounded
     * to 8 KiB, as measured. Chains over 8 KiB take 2 KiB more, layers repeat
     * the rounded chain, the level count is clamped, and two units are
     * charged in full. */
    {
        CUDA_ARRAY3D_DESCRIPTOR tex = {32, 32, 0, CU_AD_FORMAT_UNSIGNED_INT8, 4, 0};
        CUDA_ARRAY3D_DESCRIPTOR vol = {16, 16, 16, CU_AD_FORMAT_FLOAT, 1, 0};
        CUDA_ARRAY3D_DESCRIPTOR cube = {32, 32, 6, CU_AD_FORMAT_UNSIGNED_INT8, 4,
                                        CUDA_ARRAY3D_CUBEMAP};
        struct {
            const CUDA_ARRAY3D_DESCRIPTOR *desc;
            unsigned int levels;
            size_t size;
            size_t charged;
        } cases[] = {
            {&tex, 6, 64 << 10, 8 << 10},
            {&tex, 64, 64 << 10, 8 << 10},
            {&tex, 1, 64 << 10, 4 << 10},
            {&rgba_mip, 7, 64 << 10, 26 << 10},
            {&vol, 5, 64 << 10, 26 << 10},
            {&cube, 6, 64 << 10, 50 << 10},
            {&tex, 6, 128 << 10, 128 << 10},
        };

        requirement_alignment = 64 << 10;
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
            reset_calls();
            requirement_size = cases[i].size;
            EXPECT(cuMipmappedArrayCreate(&mipmap, cases[i].desc, cases[i].levels) ==
                   CUDA_SUCCESS);
            expect_accounting(cases[i].charged, 1, 0);
            EXPECT(cuMipmappedArrayDestroy(mipmap) == CUDA_SUCCESS);
        }
        requirement_alignment = 512;
    }

    /* Without deferred mapping the texel count is charged. */
    reset_calls();
    requirement_size = 1 << 20;
    deferred_create_result = CUDA_ERROR_NOT_SUPPORTED;
    EXPECT_CREATED(cuArrayCreate_v2(&array, &desc));
    EXPECT(requirement_calls == 0);
    EXPECT(destroy_calls == 0);
    expect_accounting(65536, 1, 0);
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);

    /* A failed query still destroys the twin. */
    reset_calls();
    requirement_size = 1 << 20;
    requirement_result = CUDA_ERROR_INVALID_VALUE;
    EXPECT_CREATED(cuArrayCreate_v2(&array, &desc));
    EXPECT(destroy_calls == 1);
    expect_accounting(65536, 1, 0);
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);

    /* The padded size counts against the limit before the driver allocates. */
    reset_calls();
    requirement_size = 1 << 20;
    reserve_result = CUDA_ERROR_OUT_OF_MEMORY;
    EXPECT(cuArrayCreate_v2(&array, &desc) == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(deferred_creates == 1);
    EXPECT(create_calls == 0);
    EXPECT(reserved_bytes == 1 << 20);

    /* Mipmapped arrays are sized the same way, and 3 MiB takes two pages. */
    reset_calls();
    requirement_size = 3 << 20;
    EXPECT_CREATED(cuMipmappedArrayCreate(&mipmap, &mip, 4));
    EXPECT(deferred_creates == 1);
    EXPECT(mip_create_calls == 2);
    EXPECT(mip_destroy_calls == 1);
    expect_accounting(4 << 20, 1, 0);
    EXPECT(cuMipmappedArrayDestroy(mipmap) == CUDA_SUCCESS);
    expect_accounting(4 << 20, 1, 1);

    /* An array already created for deferred mapping gets no twin. */
    reset_calls();
    mip.Flags = CUDA_ARRAY3D_DEFERRED_MAPPING;
    EXPECT(cuMipmappedArrayCreate(&mipmap, &mip, 4) == CUDA_SUCCESS);
    EXPECT(mip_create_calls == 1);
    EXPECT(requirement_calls == 0);
    EXPECT(reserve_calls == 0);

    set_requirement_hooks(0);
    EXPECT(op_depth == 0);
}

/*
 * A video format is charged the size the driver reports for a deferred twin,
 * with the same refund and refusal as any other array.
 */
static void test_video_formats_take_driver_size(void) {
    const size_t frame = 24 << 20;  /* 4096 x 4096 NV12 on an RTX 3060 */
    CUDA_ARRAY_DESCRIPTOR nv12 = {4096, 4096, CU_AD_FORMAT_NV12, 3};
    CUDA_ARRAY3D_DESCRIPTOR nv12_3d = {4096, 4096, 0, CU_AD_FORMAT_NV12, 3,
                                       CUDA_ARRAY3D_SURFACE_LDST};
    CUDA_ARRAY3D_DESCRIPTOR sparse = {4096, 4096, 0, CU_AD_FORMAT_NV12, 3,
                                      CUDA_ARRAY3D_SPARSE};
    CUDA_ARRAY3D_DESCRIPTOR deferred = {4096, 4096, 0, CU_AD_FORMAT_NV12, 3,
                                        CUDA_ARRAY3D_DEFERRED_MAPPING};
    CUarray array = NULL;
    CUmipmappedArray mipmap = NULL;

    set_requirement_hooks(1);

    reset_calls();
    requirement_size = frame;
    EXPECT_CREATED(cuArray3DCreate_v2(&array, &nv12_3d));
    EXPECT(deferred_creates == 1);
    expect_accounting(frame, 1, 0);
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
    expect_accounting(frame, 1, 1);

    reset_calls();
    requirement_size = frame;
    EXPECT_CREATED(cuArrayCreate_v2(&array, &nv12));
    EXPECT(create_calls == 1);
    expect_accounting(frame, 1, 0);
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);
    expect_accounting(frame, 1, 1);

    reset_calls();
    requirement_size = frame;
    EXPECT_CREATED(cuMipmappedArrayCreate(&mipmap, &nv12_3d, 2));
    expect_accounting(frame, 1, 0);
    EXPECT(cuMipmappedArrayDestroy(mipmap) == CUDA_SUCCESS);
    expect_accounting(frame, 1, 1);

    /* Over the limit: refused before the driver allocates the real array. */
    reset_calls();
    requirement_size = frame;
    reserve_result = CUDA_ERROR_OUT_OF_MEMORY;
    EXPECT(cuArrayCreate_v2(&array, &nv12) == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(create_calls == 0);
    EXPECT(op_depth == 0);

    /* The driver reports its own error for a descriptor it rejects. */
    reset_calls();
    requirement_size = frame;
    deferred_create_result = CUDA_ERROR_INVALID_VALUE;
    create_result = CUDA_ERROR_INVALID_VALUE;
    EXPECT(cuArrayCreate_v2(&array, &nv12) == CUDA_ERROR_INVALID_VALUE);
    EXPECT(create_calls == 1);
    expect_accounting(0, 0, 0);

    /* Neither kind has memory of its own yet, so neither is charged. */
    reset_calls();
    requirement_size = frame;
    EXPECT_CREATED(cuArray3DCreate_v2(&array, &sparse));
    EXPECT_CREATED(cuArray3DCreate_v2(&array, &deferred));
    EXPECT(create_3d_calls == 2);
    EXPECT(requirement_calls == 0);
    expect_accounting(0, 0, 0);

    /* NULL arguments still reach the driver. */
    reset_calls();
    create_result = CUDA_ERROR_INVALID_VALUE;
    EXPECT(cuArrayCreate_v2(&array, NULL) == CUDA_ERROR_INVALID_VALUE);
    EXPECT(cuArrayCreate_v2(NULL, &nv12) == CUDA_ERROR_INVALID_VALUE);
    EXPECT(create_calls == 2);
    EXPECT(requirement_calls == 0);
    expect_accounting(0, 0, 0);

    set_requirement_hooks(0);
    EXPECT(op_depth == 0);
}

int main(void) {
    log_utils_init();
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuArrayCreate_v2)].fn_ptr = driver_array_create;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuArray3DCreate_v2)].fn_ptr = driver_array_3d_create;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuArrayDestroy)].fn_ptr = driver_array_destroy;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuMipmappedArrayCreate)].fn_ptr = driver_mipmapped_create;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxGetCurrent)].fn_ptr = driver_ctx_get_current;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuMipmappedArrayDestroy)].fn_ptr = driver_mipmapped_destroy;

    test_array_create_and_destroy();
    test_3d_array_create_and_destroy();
    test_limit_and_driver_failures();
    test_destroy_failure_keeps_accounting();
    test_normalized_and_compressed_formats();
    test_unsized_descriptors_are_forwarded();
    test_invalid_descriptors();
    test_gate_held_across_reserve_and_driver();
    test_mipmapped_arrays();
    test_normalized_format_checks_channels();
    test_mipmapped_level_count_is_clamped();
    test_forked_child_drops_parent_arrays();
    test_block_formats_check_channels();
    test_context_destroy_refunds_its_arrays();
    test_primary_context_release_refunds_its_arrays();
    test_green_context_keeps_its_arrays();
    test_driver_padded_size();
    test_video_formats_take_driver_size();
    test_arrays_take_whole_pages();

    printf("CUDA array accounting: %d failures\n", failures);
    return failures != 0;
}
