// Copyright 2026 The HAMi Authors.
/* GPU-free regression: a primary context stays charged while it lives.
 * The release hook used to drop the charge on every release, so retain,
 * retain, release left a live context with no charge, and a failed release
 * dropped it too. The fake driver keeps a real reference count.
 * A green context holds a primary reference the hooks never saw, so the
 * primary context it brought up went uncharged and its teardown refunded
 * nothing. */
#include <stdio.h>

#include "include/libcuda_hook.h"
#include "include/libvgpu.h"
#include "allocator/allocator.h"
#include "multiprocess/multiprocess_memory_limit.h"

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];
size_t context_size = 4096;
int ctx_activate[CUDA_DEVICE_MAX_COUNT];
static long charged;
static int references;
static CUresult release_result = CUDA_SUCCESS;
static int failures;

#define EXPECT(x) do { \
    if (!(x)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); \
        failures++; \
    } \
} while (0)

void ensure_hostpid(void) {}
int driver_admission_enabled(void) { return 0; }
int driver_admission_acquire(hostpid_driver_admission_operation_t operation) {
    (void)operation;
    return -1;
}
void driver_admission_release(int *lease_fd) { *lease_fd = -1; }
void driver_admission_cleanup(void *lease_fd) { driver_admission_release(lease_fd); }
void size_primary_context_lazily(int cudadev) { (void)cudadev; }
cuuint64_t graph_context_id(CUcontext ctx) { (void)ctx; return 0; }
void graph_context_prepare_destroy(CUcontext ctx, cuuint64_t id) { (void)ctx; (void)id; }
void graph_context_destroyed(CUcontext ctx, cuuint64_t id) { (void)ctx; (void)id; }
void graph_primary_context(CUdevice dev, CUcontext ctx) { (void)dev; (void)ctx; }
/* Eager library placement in new contexts is the allocator's (not linked). */
int module_context_reserve(CUdevice dev, void **records) {
    (void)dev;
    *records = NULL;
    return 1;
}
void module_context_unreserve(void *records) { (void)records; }
/* No eager loading here, so contexts never wait for module loads. */
int module_eager_loading(void) { return 0; }
void module_load_lock(void) {}
void module_load_unlock(void) {}
void module_context_placed(CUcontext ctx, cuuint64_t id, CUdevice dev, void *records) {
    (void)ctx; (void)id; (void)dev; (void)records;
}
void graph_primary_context_prepare_release(CUdevice dev) { (void)dev; }
void graph_primary_context_released(CUdevice dev, int reset) { (void)dev; (void)reset; }
void module_primary_context(CUdevice dev, CUcontext ctx) { (void)dev; (void)ctx; }
void module_primary_context_released(CUdevice dev, int reset) { (void)dev; (void)reset; }
static int teardown_begins;
void module_teardown_begin(void) { teardown_begins++; }
void module_teardown_end(void) {}
void module_context_destroyed(CUcontext ctx, cuuint64_t id) { (void)ctx; (void)id; }
void array_primary_context(CUdevice dev, CUcontext ctx) { (void)dev; (void)ctx; }
void array_primary_context_released(CUdevice dev, int reset) { (void)dev; (void)reset; }
void array_context_destroyed(CUcontext ctx, cuuint64_t id) { (void)ctx; (void)id; }
void chunk_primary_context(CUdevice dev, CUcontext ctx) { (void)dev; (void)ctx; }
static int primary_teardowns, primary_resets;
void chunk_primary_context_released(CUdevice dev, int reset) {
    (void)dev;
    if (reset) primary_resets++;
    else primary_teardowns++;
}
static int green_records;
static int green_record_result;
int chunk_green_context(CUcontext ctx, cuuint64_t id, CUdevice dev) {
    (void)ctx; (void)id; (void)dev;
    if (green_record_result != 0) return green_record_result;
    green_records++;
    return 0;
}
static CUcontext green_destroyed_ctx;
void chunk_green_context_destroyed(CUcontext ctx, cuuint64_t id) {
    (void)id;
    green_destroyed_ctx = ctx;
    green_records--;
}
/* The real helpers (allocator.c) hold off cancellation the same way. */
static int no_cancel_saved;
void allocator_no_cancel_enter(void) { pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &no_cancel_saved); }
void allocator_no_cancel_leave(void) { pthread_setcancelstate(no_cancel_saved, NULL); }
void chunk_context_destroyed(CUcontext ctx, cuuint64_t id) { (void)ctx; (void)id; }
void memory_op_enter(void) {}
void memory_op_leave(void) {}
uint64_t graph_sync_begin(void) { return 0; }
void graph_synchronized(CUcontext ctx, CUstream stream, int whole_context,
                        uint64_t submitted) {
    (void)ctx; (void)stream; (void)whole_context; (void)submitted;
}
/* While set, the shared region refuses to add or remove usage. */
static int add_fails, rm_fails;
int add_gpu_device_memory_usage(int32_t pid, int dev, size_t usage, int type) {
    (void)pid; (void)dev; (void)type;
    if (add_fails) return -1;
    charged += (long)usage;
    return 0;
}
int rm_gpu_device_memory_usage(int32_t pid, int dev, size_t usage, int type) {
    (void)pid; (void)dev; (void)type;
    if (rm_fails) return -1;
    charged -= (long)usage;
    return 0;
}

static CUresult retain_result = CUDA_SUCCESS;
static int driver_retains;
/* Set by a reset: like the real driver, the context is destroyed but its
 * references stay, and it is inactive until the next retain. */
static int reset_destroyed;
/* Whether cancellation was enabled when the driver last released. */
static int release_cancel_state = -1;

static CUresult driver_retain(CUcontext *ctx, CUdevice dev) {
    (void)dev;
    driver_retains++;
    if (retain_result != CUDA_SUCCESS) return retain_result;
    *ctx = (CUcontext)1;
    references++;
    reset_destroyed = 0;
    return CUDA_SUCCESS;
}
static CUresult driver_release(CUdevice dev) {
    (void)dev;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &release_cancel_state);
    pthread_setcancelstate(release_cancel_state, NULL);
    if (release_result != CUDA_SUCCESS) return release_result;
    references--;
    return CUDA_SUCCESS;
}
static CUresult driver_reset(CUdevice dev) {
    (void)dev;
    reset_destroyed = references > 0;
    return CUDA_SUCCESS;
}
static CUresult driver_get_state(CUdevice dev, unsigned int *flags, int *active) {
    (void)dev;
    *flags = 0;
    *active = references > 0 && !reset_destroyed;
    return CUDA_SUCCESS;
}

static void retain(void) {
    CUcontext ctx;
    EXPECT(cuDevicePrimaryCtxRetain(&ctx, 0) == CUDA_SUCCESS);
}

#if CUDA_VERSION >= 12040
static CUresult green_create_result = CUDA_SUCCESS;
static CUresult green_destroy_result = CUDA_SUCCESS;
static int green_destroys;
static int green_creates;
/* Set to have another thread's create get the handle back while it is
 * being destroyed. */
static int reuse_during_destroy;
static CUgreenCtx reused_green;

/* Like the real driver, a green context holds a primary reference. Every
 * green context gets the handle 0x70 and a context of its own. */
static CUresult driver_green_create(CUgreenCtx *green, CUdevResourceDesc desc, CUdevice dev,
                                    unsigned int flags) {
    (void)desc; (void)flags;
    if (dev < 0 || dev >= 16) return CUDA_ERROR_INVALID_DEVICE;
    if (green_create_result != CUDA_SUCCESS) return green_create_result;
    *green = (CUgreenCtx)0x70;
    green_creates++;
    references++;
    return CUDA_SUCCESS;
}
static CUresult driver_green_destroy(CUgreenCtx green) {
    (void)green;
    if (green_destroy_result != CUDA_SUCCESS) return green_destroy_result;
    green_destroys++;
    references--;
    if (reuse_during_destroy) {
        reuse_during_destroy = 0;
        EXPECT(cuGreenCtxCreate(&reused_green, NULL, 0, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS);
    }
    return CUDA_SUCCESS;
}
static CUresult driver_ctx_from_green(CUcontext *ctx, CUgreenCtx green) {
    (void)green;
    *ctx = (CUcontext)(uintptr_t)(0x100 + green_creates);
    return CUDA_SUCCESS;
}

static void test_green_contexts(void) {
    CUgreenCtx green;
    CUdevResourceDesc desc = NULL;

    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuGreenCtxCreate)].fn_ptr = driver_green_create;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuGreenCtxDestroy)].fn_ptr = driver_green_destroy;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxFromGreenCtx)].fn_ptr = driver_ctx_from_green;

    /* The first context of the process: the green context brings the
     * primary context up, so it is charged, and destroying the green
     * context tears it down and refunds it and its memory. */
    primary_teardowns = 0;
    EXPECT(cuGreenCtxCreate(&green, desc, 0, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS);
    EXPECT(charged == 4096);
    EXPECT(green_records == 1);
    EXPECT(cuGreenCtxDestroy(green) == CUDA_SUCCESS);
    EXPECT(references == 0);
    EXPECT(charged == 0);
    EXPECT(green_records == 0);
    EXPECT(primary_teardowns == 1);

    /* With the primary context already retained, its memory outlives the
     * green context and is refunded by the application's final release. */
    retain();
    EXPECT(cuGreenCtxCreate(&green, desc, 0, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS);
    EXPECT(charged == 4096);
    EXPECT(cuGreenCtxDestroy(green) == CUDA_SUCCESS);
    EXPECT(references == 1);
    EXPECT(charged == 4096);
    EXPECT(primary_teardowns == 1);
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    EXPECT(charged == 0);
    EXPECT(primary_teardowns == 2);

    /* A failed create takes back its primary reference. */
    green_create_result = CUDA_ERROR_INVALID_VALUE;
    EXPECT(cuGreenCtxCreate(&green, desc, 0, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_ERROR_INVALID_VALUE);
    EXPECT(references == 0);
    EXPECT(charged == 0);
    green_create_result = CUDA_SUCCESS;

    /* A green context whose memory cannot be tracked is destroyed again. */
    green_destroys = 0;
    green_record_result = -1;
    EXPECT(cuGreenCtxCreate(&green, desc, 0, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(green_destroys == 1);
    EXPECT(references == 0);
    EXPECT(charged == 0);
    EXPECT(green_records == 0);
    green_record_result = 0;

    /* A green context this hook did not create releases nothing extra. */
    retain();
    EXPECT(cuGreenCtxDestroy((CUgreenCtx)0x99) == CUDA_SUCCESS);
    references++;   /* the fake driver counted a reference it never had */
    EXPECT(charged == 4096);
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* The primary reference is released with cancellation held off, on
     * destroy and when a failed create takes it back. */
    EXPECT(cuGreenCtxCreate(&green, desc, 0, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS);
    release_cancel_state = -1;
    EXPECT(cuGreenCtxDestroy(green) == CUDA_SUCCESS);
    EXPECT(release_cancel_state == PTHREAD_CANCEL_DISABLE);
    green_create_result = CUDA_ERROR_INVALID_VALUE;
    release_cancel_state = -1;
    EXPECT(cuGreenCtxCreate(&green, desc, 0, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_ERROR_INVALID_VALUE);
    EXPECT(release_cancel_state == PTHREAD_CANCEL_DISABLE);
    green_create_result = CUDA_SUCCESS;
    green_record_result = -1;
    release_cancel_state = -1;
    EXPECT(cuGreenCtxCreate(&green, desc, 0, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(release_cancel_state == PTHREAD_CANCEL_DISABLE);
    green_record_result = 0;
    /* Cancellation is enabled again afterwards. */
    int state;
    pthread_setcancelstate(PTHREAD_CANCEL_ENABLE, &state);
    EXPECT(state == PTHREAD_CANCEL_ENABLE);
    EXPECT(references == 0 && charged == 0);

    /* A green context the driver did not destroy keeps its record and its
     * primary reference, and a later destroy releases them. */
    EXPECT(cuGreenCtxCreate(&green, desc, 0, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS);
    green_destroy_result = CUDA_ERROR_INVALID_CONTEXT;
    EXPECT(cuGreenCtxDestroy(green) == CUDA_ERROR_INVALID_CONTEXT);
    EXPECT(references == 2 && charged == 4096 && green_records == 1);
    green_destroy_result = CUDA_SUCCESS;
    EXPECT(cuGreenCtxDestroy(green) == CUDA_SUCCESS);
    EXPECT(references == 0 && charged == 0 && green_records == 0);

    /* A create that gets the handle back while it is being destroyed keeps
     * its own record: the destroy finishes with the old green context's. */
    EXPECT(cuGreenCtxCreate(&green, desc, 0, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS);
    CUcontext first = (CUcontext)(uintptr_t)(0x100 + green_creates);
    reuse_during_destroy = 1;
    EXPECT(cuGreenCtxDestroy(green) == CUDA_SUCCESS);
    EXPECT(green_destroyed_ctx == first);
    EXPECT(green_records == 1);
    EXPECT(cuGreenCtxDestroy(reused_green) == CUDA_SUCCESS);
    EXPECT(green_destroyed_ctx != first);
    EXPECT(references == 0 && charged == 0 && green_records == 0);

    /* An ordinal HAMi cannot index goes to the driver untouched. */
    driver_retains = 0;
    EXPECT(cuGreenCtxCreate(&green, desc, -1, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_ERROR_INVALID_DEVICE);
    EXPECT(cuGreenCtxCreate(&green, desc, 16, CU_GREEN_CTX_DEFAULT_STREAM) ==
           CUDA_ERROR_INVALID_DEVICE);
    EXPECT(driver_retains == 0);
    EXPECT(references == 0 && charged == 0);

    /* A green create whose primary retain fails leaves no charge behind. */
    retain_result = CUDA_ERROR_OUT_OF_MEMORY;
    EXPECT(cuGreenCtxCreate(&green, desc, 0, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(references == 0 && charged == 0 && green_records == 0);
    retain_result = CUDA_SUCCESS;
}
#endif

/* The old exports, which cuda.h maps to _v2. */
#undef cuDevicePrimaryCtxRelease
#undef cuDevicePrimaryCtxReset
CUresult cuDevicePrimaryCtxRelease(CUdevice dev);
CUresult cuDevicePrimaryCtxReset(CUdevice dev);
static int old_releases, old_resets;
/* Unlike _v2, the driver's old release accepts a call without a reference. */
static CUresult driver_old_release(CUdevice dev) {
    (void)dev;
    old_releases++;
    if (references > 0) references--;
    return CUDA_SUCCESS;
}
/* Unlike _v2, the old reset also clears the retain count. */
static CUresult driver_old_reset(CUdevice dev) {
    (void)dev;
    old_resets++;
    references = 0;
    return CUDA_SUCCESS;
}

static void test_old_exports(void) {
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDevicePrimaryCtxRelease)].fn_ptr = driver_old_release;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDevicePrimaryCtxReset)].fn_ptr = driver_old_reset;
    primary_teardowns = primary_resets = 0;
    retain();
    retain();
    EXPECT(cuDevicePrimaryCtxRelease(0) == CUDA_SUCCESS);
    EXPECT(charged == 4096);
    EXPECT(primary_teardowns == 0);
    EXPECT(cuDevicePrimaryCtxReset(0) == CUDA_SUCCESS);
    EXPECT(primary_resets == 1);
    EXPECT(cuDevicePrimaryCtxRelease(0) == CUDA_SUCCESS);
    EXPECT(charged == 0);
    EXPECT(primary_teardowns == 1);
    EXPECT(cuDevicePrimaryCtxRelease(0) == CUDA_SUCCESS);
    EXPECT(charged == 0);      /* an extra release refunds nothing twice */
    EXPECT(old_releases == 3 && old_resets == 1);

    /* A retain after the old reset starts a new count: its release is final. */
    retain();
    EXPECT(cuDevicePrimaryCtxReset(0) == CUDA_SUCCESS);
    retain();
    teardown_begins = 0;
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    EXPECT(teardown_begins == 1);
    EXPECT(charged == 0);
}

int main(void) {
    log_utils_init();
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDevicePrimaryCtxRetain)].fn_ptr = driver_retain;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDevicePrimaryCtxRelease_v2)].fn_ptr = driver_release;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDevicePrimaryCtxGetState)].fn_ptr = driver_get_state;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDevicePrimaryCtxReset_v2)].fn_ptr = driver_reset;

    /* The driver may support more devices than HAMi tracks. Run with
     * -fsanitize=bounds to catch even a zero-valued out-of-range access. */
    CUcontext untracked;
    EXPECT(cuDevicePrimaryCtxRetain(&untracked, CUDA_DEVICE_MAX_COUNT) == CUDA_SUCCESS);
    EXPECT(references == 1 && charged == 0);
    EXPECT(cuDevicePrimaryCtxRelease_v2(CUDA_DEVICE_MAX_COUNT) == CUDA_SUCCESS);
    EXPECT(references == 0 && charged == 0);

    retain();
    retain();
    EXPECT(charged == 4096);   /* charged once for two references */
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    EXPECT(charged == 4096);   /* one reference stays, so the charge stays */
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    EXPECT(charged == 0);      /* the last release frees it */

    retain();
    release_result = CUDA_ERROR_INVALID_VALUE;
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_ERROR_INVALID_VALUE);
    EXPECT(charged == 4096);   /* a failed release keeps the charge */
    release_result = CUDA_SUCCESS;
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    retain();                  /* a context retained again is charged again */
    EXPECT(charged == 4096);
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* A failed retain holds no context, so it is not charged. */
    CUcontext ctx;
    retain_result = CUDA_ERROR_OUT_OF_MEMORY;
    EXPECT(cuDevicePrimaryCtxRetain(&ctx, 0) == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(charged == 0);
    retain_result = CUDA_SUCCESS;
    retain();
    EXPECT(charged == 4096);   /* and the next retain that creates it is */
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* cudaDeviceReset destroys the primary context, not only its memory,
     * but keeps its references. Until a retain brings it back the context
     * holds no memory, so it is not charged. */
    retain();
    EXPECT(cuDevicePrimaryCtxReset_v2(0) == CUDA_SUCCESS);
    EXPECT(references == 1);
    EXPECT(charged == 0);      /* the destroyed context is refunded */
    retain();
    EXPECT(charged == 4096);   /* the retain that brings it back charges it */
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    EXPECT(charged == 4096);
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    EXPECT(charged == 0);
    retain();
    EXPECT(cuDevicePrimaryCtxReset_v2(0) == CUDA_SUCCESS);
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    EXPECT(references == 0);
    EXPECT(charged == 0);      /* a release after the reset refunds nothing twice */
    EXPECT(cuDevicePrimaryCtxReset_v2(0) == CUDA_SUCCESS);
    EXPECT(charged == 0);      /* resetting an inactive context refunds nothing */

    /* A reset whose refund fails keeps the charge, so the next retain does
     * not charge the context a second time. */
    retain();
    rm_fails = 1;
    EXPECT(cuDevicePrimaryCtxReset_v2(0) == CUDA_SUCCESS);
    rm_fails = 0;
    EXPECT(charged == 4096);
    retain();
    EXPECT(charged == 4096);
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    EXPECT(references == 0);
    EXPECT(charged == 0);

    /* A retain after a reset that cannot charge leaves nothing for the final
     * release to refund. */
    retain();
    EXPECT(cuDevicePrimaryCtxReset_v2(0) == CUDA_SUCCESS);
    EXPECT(charged == 0);
    add_fails = 1;
    retain();
    add_fails = 0;
    EXPECT(charged == 0);
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    EXPECT(references == 0);
    EXPECT(charged == 0);      /* no refund of a charge that never went in */

    /* A final release whose refund fails keeps the context marked charged,
     * so a later release cannot refund it twice. */
    retain();
    rm_fails = 1;
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    rm_fails = 0;
    EXPECT(charged == 4096);
    retain();
    EXPECT(charged == 4096);   /* still marked charged: not charged again */
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    EXPECT(charged == 0);

#if CUDA_VERSION >= 12040
    test_green_contexts();
#endif
    test_old_exports();

    /* Fork child reset clears ctx_activate so the child charges its own
     * slot on retain and releases cleanly to 0 without underflow. */
    retain();
    EXPECT(charged == 4096);
    EXPECT(ctx_activate[0] == 1);
    reset_primary_context_retains();
    EXPECT(ctx_activate[0] == 0);
    charged = 0;
    references = 0;
    retain();
    EXPECT(charged == 4096);
    EXPECT(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    if (failures) return 1;
    puts("primary context charge tests passed");
    return 0;
}
