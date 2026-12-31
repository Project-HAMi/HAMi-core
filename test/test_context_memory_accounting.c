// Copyright 2026 The HAMi Authors.
/*
 * GPU-free regression test: context teardown (cuCtxDestroy, a primary
 * context reset or its final release) frees the context's cuMemAlloc, pitch
 * and managed memory without cuMemFree, so its charge must be refunded once,
 * and only for that context generation.
 */
#include <stdint.h>
#include <stdio.h>

#include "allocator/allocator.h"
#include "include/libcuda_hook.h"

#define MIB (1024ULL * 1024)

void allocator_init(void);
int add_chunk(CUdeviceptr *address, size_t size);

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];

static CUcontext current_ctx;
static cuuint64_t current_ctx_id;
static CUdeviceptr next_address = 0x100000;
static size_t charged;
static int driver_frees;
static int reuse_during_free;
static int failures;

#define EXPECT(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); \
        failures++; \
    } \
} while (0)

int add_gpu_device_memory_usage(int32_t pid, int dev, size_t usage, int type) {
    (void)pid;
    (void)dev;
    (void)type;
    charged += usage;
    return 0;
}

int rm_gpu_device_memory_usage(int32_t pid, int dev, size_t usage, int type) {
    (void)pid;
    (void)dev;
    (void)type;
    charged -= usage;
    return 0;
}

CUresult cuCtxGetDevice(CUdevice *dev) {
    *dev = 0;
    return CUDA_SUCCESS;
}

uint64_t get_current_device_memory_limit(const int dev) {
    (void)dev;
    return 0;
}

size_t get_gpu_memory_usage(const int dev) {
    (void)dev;
    return charged;
}

unsigned int cuda_to_nvml_map(unsigned int cudadev) { return cudadev; }
void lock_shrreg(void) {}
void unlock_shrreg(void) {}
int clear_proc_slot_nolock(int do_clear) {
    (void)do_clear;
    return 0;
}
void count_memory_refusal(int cudadev) {
    (void)cudadev;
}

CUresult cuMemoryAllocate(CUdeviceptr *dptr, size_t bytesize, void *data) {
    (void)bytesize;
    (void)data;
    *dptr = next_address;
    next_address += 0x100000;
    return CUDA_SUCCESS;
}

CUresult cuMemoryFree(CUdeviceptr dptr) {
    driver_frees++;
    if (reuse_during_free) {
        /* Simulate teardown and address reuse while the driver is running. */
        EXPECT(charged == 64 * MIB);
        chunk_context_destroyed(current_ctx, current_ctx_id);
        EXPECT(charged == 0);
        EXPECT(add_chunk_only(dptr, 8 * MIB, 0) == 0);
        charged += 8 * MIB;
    }
    return CUDA_SUCCESS;
}

static CUresult driver_ctx_get_current(CUcontext *ctx) {
    *ctx = current_ctx;
    return CUDA_SUCCESS;
}

static CUresult driver_ctx_get_id(CUcontext ctx, cuuint64_t *id) {
    (void)ctx;
    *id = current_ctx_id;
    return CUDA_SUCCESS;
}

static void use_context(uintptr_t handle, cuuint64_t id) {
    current_ctx = (CUcontext)handle;
    current_ctx_id = id;
}

static CUdeviceptr alloc(size_t size) {
    CUdeviceptr ptr = 0;

    EXPECT(add_chunk(&ptr, size) == CUDA_SUCCESS);
    return ptr;
}

/* cuCtxDestroy refunds the context's chunks once; cuMemFree after it does not. */
static void test_destroy_refunds_once(void) {
    CUdeviceptr ptr;

    use_context(0x10, 1);
    ptr = alloc(64 * MIB);
    EXPECT(charged == 64 * MIB);
    chunk_context_destroyed((CUcontext)0x10, 1);
    EXPECT(charged == 0);
    EXPECT(device_overallocated->length == 0);
    driver_frees = 0;
    EXPECT(free_raw(ptr) == CUDA_SUCCESS);
    EXPECT(charged == 0);
    EXPECT(driver_frees == 1);
}

/* Teardown refunds only its own context generation. */
static void test_other_contexts_keep_charges(void) {
    CUdeviceptr live;

    use_context(0x20, 2);
    live = alloc(8 * MIB);
    use_context(0x30, 3);
    alloc(16 * MIB);
    chunk_context_destroyed((CUcontext)0x20, 99);
    EXPECT(charged == 24 * MIB);
    chunk_context_destroyed((CUcontext)0x30, 3);
    EXPECT(charged == 8 * MIB);
    EXPECT(free_raw(live) == CUDA_SUCCESS);
    EXPECT(charged == 0);
}

/* Pitch and managed memory is refunded; VMM handles and untracked memory are not. */
static void test_only_context_owned_chunks(void) {
    use_context(0x40, 4);
    EXPECT(add_context_chunk_only(0x900000, 4 * MIB, 0) == 0);
    charged += 4 * MIB;
    EXPECT(add_chunk_only(0xa00000, 2 * MIB, 0) == 0);
    charged += 2 * MIB;
    chunk_context_destroyed((CUcontext)0x40, 4);
    EXPECT(charged == 2 * MIB);
    EXPECT(remove_chunk_only(0xa00000) == 0);
    EXPECT(charged == 0);

    use_context(0, 0);
    alloc(MIB);
    chunk_context_destroyed(NULL, 0);
    EXPECT(charged == MIB);
    EXPECT(device_overallocated->length == 1);
    EXPECT(free_raw(device_overallocated->head->entry->address) == CUDA_SUCCESS);
    EXPECT(charged == 0);
}

/* A reset refunds the old generation and tracks the new one until the final release. */
static void test_primary_reset_and_release(void) {
    use_context(0x50, 5);
    chunk_primary_context(0, (CUcontext)0x50);
    alloc(32 * MIB);
    /* The driver gives the same handle a new generation when it resets it. */
    use_context(0x50, 6);
    chunk_primary_context_released(0, 1);
    EXPECT(charged == 0);

    alloc(16 * MIB);
    chunk_primary_context_released(0, 0);
    EXPECT(charged == 0);
    chunk_primary_context_released(0, 0);
    EXPECT(charged == 0);
    EXPECT(device_overallocated->length == 0);
}

/* A new allocation at a dead chunk's address is refunded with its own size. */
static void test_reused_address_refunds_its_own_size(void) {
    CUdeviceptr first, second;

    use_context(0x60, 7);
    first = alloc(2048 * MIB);
    chunk_context_destroyed((CUcontext)0x60, 7);
    EXPECT(charged == 0);

    next_address = first;
    use_context(0x70, 8);
    second = alloc(512 * MIB);
    EXPECT(second == first);
    EXPECT(free_raw(second) == CUDA_SUCCESS);
    EXPECT(charged == 0);
}

/* Memory allocated in a green context belongs to its device's primary
 * context: destroying the green context keeps it, the primary context's
 * final release refunds it. */
static void test_green_context_memory(void) {
    CUdeviceptr live;
    use_context(0x80, 9);
    chunk_primary_context(0, (CUcontext)0x80);
    EXPECT(chunk_green_context((CUcontext)0x81, 10, 0) == 0);
    use_context(0x81, 10);
    alloc(32 * MIB);
    live = alloc(8 * MIB);
    EXPECT(charged == 40 * MIB);
    chunk_context_destroyed((CUcontext)0x81, 10);
    chunk_green_context_destroyed((CUcontext)0x81, 10);
    EXPECT(charged == 40 * MIB);
    EXPECT(free_raw(live) == CUDA_SUCCESS);
    EXPECT(charged == 32 * MIB);
    chunk_primary_context_released(0, 0);
    EXPECT(charged == 0);
    EXPECT(device_overallocated->length == 0);

    /* Once forgotten, a reused handle is an ordinary context again. */
    use_context(0x81, 10);
    alloc(4 * MIB);
    chunk_context_destroyed((CUcontext)0x81, 10);
    EXPECT(charged == 0);
}

/* The driver can reuse a destroyed context's address before its chunks are
 * retired. A free in the new owner refunds the new chunk, not the dead one. */
static void test_reuse_before_teardown_retires(void) {
    CUdeviceptr dead, live;

    use_context(0x90, 11);
    dead = alloc(64 * MIB);
    next_address = dead;
    use_context(0xa0, 12);
    live = alloc(8 * MIB);
    EXPECT(live == dead);
    EXPECT(free_raw(live) == CUDA_SUCCESS);
    EXPECT(charged == 64 * MIB);
    chunk_context_destroyed((CUcontext)0x90, 11);
    EXPECT(charged == 0);
    EXPECT(device_overallocated->length == 0);
}

int main(void) {
    log_utils_init();
    allocator_init();
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxGetCurrent)].fn_ptr = driver_ctx_get_current;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxGetId)].fn_ptr = driver_ctx_get_id;

    test_destroy_refunds_once();
    test_other_contexts_keep_charges();
    test_only_context_owned_chunks();
    test_primary_reset_and_release();
    test_reused_address_refunds_its_own_size();
    test_green_context_memory();
    test_reuse_before_teardown_retires();

    use_context(0x80, 9);
    CUdeviceptr ptr = alloc(64 * MIB);
    reuse_during_free = 1;
    EXPECT(free_raw(ptr) == CUDA_SUCCESS);
    reuse_during_free = 0;
    EXPECT(charged == 8 * MIB && device_overallocated->length == 1);
    EXPECT(free_raw(ptr) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    if (failures != 0) {
        return 1;
    }
    printf("context memory accounting tests passed\n");
    return 0;
}
