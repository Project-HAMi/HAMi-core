// Copyright 2026 The HAMi Authors.
/* GPU-free regression: a context from cuCtxCreate holds device memory like
 * the primary context, so it is charged while it lives. Only the primary
 * context used to be charged, so a process could create contexts that the
 * memory limit never saw. */
#include <stdio.h>

#include "include/libcuda_hook.h"
#include "include/libvgpu.h"
#include "allocator/allocator.h"

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];
size_t context_size = 4096;
int ctx_activate[16];
static long charged;
static int failures;
static int next_ctx = 1;
static size_t lazy_size;
static CUresult create_result = CUDA_SUCCESS;
static CUresult destroy_result = CUDA_SUCCESS;
static CUresult detach_result = CUDA_SUCCESS;
static CUcontext current_ctx;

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
void size_primary_context_lazily(int cudadev) {
    (void)cudadev;
    if (context_size == 0) context_size = lazy_size;
}
cuuint64_t graph_context_id(CUcontext ctx) { (void)ctx; return 0; }
void graph_context_prepare_destroy(CUcontext ctx, cuuint64_t id) { (void)ctx; (void)id; }
void graph_context_destroyed(CUcontext ctx, cuuint64_t id) { (void)ctx; (void)id; }
void graph_primary_context(CUdevice dev, CUcontext ctx) { (void)dev; (void)ctx; }
void graph_primary_context_prepare_release(CUdevice dev) { (void)dev; }
void graph_primary_context_released(CUdevice dev, int reset) { (void)dev; (void)reset; }
void module_primary_context(CUdevice dev, CUcontext ctx) { (void)dev; (void)ctx; }
void module_primary_context_released(CUdevice dev, int reset) { (void)dev; (void)reset; }
void module_context_destroyed(CUcontext ctx, cuuint64_t id) { (void)ctx; (void)id; }
void array_primary_context(CUdevice dev, CUcontext ctx) { (void)dev; (void)ctx; }
void array_primary_context_released(CUdevice dev, int reset) { (void)dev; (void)reset; }
void array_context_destroyed(CUcontext ctx, cuuint64_t id) { (void)ctx; (void)id; }
void chunk_primary_context(CUdevice dev, CUcontext ctx) { (void)dev; (void)ctx; }
void chunk_primary_context_released(CUdevice dev, int reset) { (void)dev; (void)reset; }
void chunk_context_destroyed(CUcontext ctx, cuuint64_t id) { (void)ctx; (void)id; }
/* Depth of the memory-op gate, and whether creation and charging ran
 * outside it. */
static int memory_op_depth;
static int outside_gate;
/* How many of the next usage adds or removes miss the process slot. */
static int add_misses;
static int rm_misses;

void memory_op_enter(void) { memory_op_depth++; }
void memory_op_leave(void) { memory_op_depth--; }
uint64_t graph_sync_begin(void) { return 0; }
void graph_synchronized(CUcontext ctx, CUstream stream, int whole_context,
                        uint64_t submitted) {
    (void)ctx; (void)stream; (void)whole_context; (void)submitted;
}
int add_gpu_device_memory_usage(int32_t pid, int dev, size_t usage, int type) {
    (void)pid; (void)dev; (void)type;
    if (memory_op_depth == 0) outside_gate = 1;
    if (add_misses > 0) {
        add_misses--;
        return -1;
    }
    charged += (long)usage;
    return 0;
}
int rm_gpu_device_memory_usage(int32_t pid, int dev, size_t usage, int type) {
    (void)pid; (void)dev; (void)type;
    if (rm_misses > 0) {
        rm_misses--;
        return -1;
    }
    charged -= (long)usage;
    return 0;
}

static CUresult driver_create_v2(CUcontext *ctx, unsigned int flags, CUdevice dev) {
    (void)flags; (void)dev;
    if (memory_op_depth == 0) outside_gate = 1;
    if (create_result != CUDA_SUCCESS) return create_result;
    *ctx = (CUcontext)(uintptr_t)next_ctx++;
    return CUDA_SUCCESS;
}
static CUresult driver_create_v3(CUcontext *ctx, CUexecAffinityParam *params,
                                 int count, unsigned int flags, CUdevice dev) {
    (void)params; (void)count;
    return driver_create_v2(ctx, flags, dev);
}
static CUresult driver_create_v4(CUcontext *ctx, CUctxCreateParams *params,
                                 unsigned int flags, CUdevice dev) {
    (void)params;
    return driver_create_v2(ctx, flags, dev);
}
static CUresult driver_destroy(CUcontext ctx) {
    (void)ctx;
    return destroy_result;
}
static CUresult driver_attach(CUcontext *ctx, unsigned int flags) {
    (void)flags;
    *ctx = current_ctx;
    return CUDA_SUCCESS;
}
static CUresult driver_detach(CUcontext ctx) {
    (void)ctx;
    return detach_result;
}

int main(void) {
    CUcontext a, b, c, d;

    log_utils_init();
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxCreate_v2)].fn_ptr = driver_create_v2;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxCreate_v3)].fn_ptr = driver_create_v3;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxCreate_v4)].fn_ptr = driver_create_v4;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxDestroy_v2)].fn_ptr = driver_destroy;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxAttach)].fn_ptr = driver_attach;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxDetach)].fn_ptr = driver_detach;

    /* every created context is charged, whichever version made it */
    EXPECT(cuCtxCreate_v2(&a, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged == 4096);
    EXPECT(cuCtxCreate_v3(&b, NULL, 0, 0, 0) == CUDA_SUCCESS);
    EXPECT(cuCtxCreate_v4(&c, NULL, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged == 3 * 4096);

    /* destroying one refunds only that one, and only once */
    EXPECT(cuCtxDestroy_v2(b) == CUDA_SUCCESS);
    EXPECT(charged == 2 * 4096);
    EXPECT(cuCtxDestroy_v2(b) == CUDA_SUCCESS);
    EXPECT(charged == 2 * 4096);

    /* a failed destroy keeps the charge */
    destroy_result = CUDA_ERROR_INVALID_CONTEXT;
    EXPECT(cuCtxDestroy_v2(a) == CUDA_ERROR_INVALID_CONTEXT);
    EXPECT(charged == 2 * 4096);
    destroy_result = CUDA_SUCCESS;
    EXPECT(cuCtxDestroy_v2(a) == CUDA_SUCCESS);
    EXPECT(cuCtxDestroy_v2(c) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* a failed create charges nothing */
    create_result = CUDA_ERROR_OUT_OF_MEMORY;
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(charged == 0);
    create_result = CUDA_SUCCESS;

    /* with no primary context yet, the size is taken the same lazy way */
    context_size = 0;
    lazy_size = 8192;
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged == 8192);
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* creation and its charge run inside the memory-op gate */
    EXPECT(!outside_gate);
    EXPECT(memory_op_depth == 0);

    /* a charge that misses the slot once is retried and refunded once */
    add_misses = 1;
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged == 8192);
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* a long run of slot misses is still retried until the charge lands */
    add_misses = 100;
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged == 8192);
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* a charge that never lands is not refunded later */
    add_misses = 1000000;
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged == 0);
    add_misses = 0;
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* a refund that misses the slot once is retried */
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    rm_misses = 1;
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* a refund that keeps missing is kept and retried by the next call */
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    rm_misses = 1000000;
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 8192);
    rm_misses = 0;
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged == 8192);   /* old refund done, new context charged */
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* cuCtxDetach dropping the last reference frees the context like
     * cuCtxDestroy, so it refunds the charge, once */
    for (int i = 0; i < 3; i++) {
        EXPECT(cuCtxCreate_v4(&d, NULL, 0, 0) == CUDA_SUCCESS);
        EXPECT(charged == 8192);
        EXPECT(cuCtxDetach(d) == CUDA_SUCCESS);
        EXPECT(charged == 0);
    }
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* each cuCtxAttach adds a reference, so only the last detach refunds */
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    current_ctx = d;
    EXPECT(cuCtxAttach(&a, 0) == CUDA_SUCCESS);
    EXPECT(cuCtxAttach(&a, 0) == CUDA_SUCCESS);
    EXPECT(cuCtxDetach(d) == CUDA_SUCCESS);
    EXPECT(cuCtxDetach(d) == CUDA_SUCCESS);
    EXPECT(charged == 8192);
    EXPECT(cuCtxDetach(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* a failed detach keeps the charge and the reference */
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    detach_result = CUDA_ERROR_INVALID_CONTEXT;
    EXPECT(cuCtxDetach(d) == CUDA_ERROR_INVALID_CONTEXT);
    EXPECT(charged == 8192);
    detach_result = CUDA_SUCCESS;
    EXPECT(cuCtxDetach(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* destroying an attached context refunds it whatever its count */
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    current_ctx = d;
    EXPECT(cuCtxAttach(&a, 0) == CUDA_SUCCESS);
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* detaching a context this hook did not create changes nothing */
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    EXPECT(cuCtxDetach((CUcontext)(uintptr_t)0x7777) == CUDA_SUCCESS);
    EXPECT(charged == 8192);
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    if (failures) return 1;
    puts("created context charge tests passed");
    return 0;
}
