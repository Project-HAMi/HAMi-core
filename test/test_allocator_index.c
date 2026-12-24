// Copyright 2026 The HAMi Authors.
/*
 * GPU-free test for the address index of the allocation lists (issue #496):
 * frees find their entry through the index in any order, the oldest entry
 * wins when an address is listed twice, the index stays consistent across
 * growth and every kind of removal, and a list without an index still works.
 */
#include <stdint.h>
#include <stdio.h>

#include "allocator/allocator.h"
#include "include/libcuda_hook.h"

#define MANY 100000
#define CHUNK_SIZE 4096
#define BASE 0x7f0000000000ULL

void allocator_init(void);

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];

static size_t removed_bytes;
static int driver_frees;
static int failures;

#define EXPECT(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); \
        failures++; \
    } \
} while (0)

int rm_gpu_device_memory_usage(int32_t pid, int dev, size_t usage, int type) {
    (void)pid; (void)dev; (void)type;
    removed_bytes += usage;
    return 0;
}
int add_gpu_device_memory_usage(int32_t pid, int dev, size_t usage, int type) {
    (void)pid; (void)dev; (void)usage; (void)type;
    return 0;
}
CUresult cuCtxGetDevice(CUdevice *dev) { *dev = 0; return CUDA_SUCCESS; }
uint64_t get_current_device_memory_limit(const int dev) { (void)dev; return 0; }
size_t get_gpu_memory_usage(const int dev) { (void)dev; return 0; }
unsigned int cuda_to_nvml_map(unsigned int cudadev) { return cudadev; }
void lock_shrreg(void) {}
void unlock_shrreg(void) {}
int clear_proc_slot_nolock(int do_clear) { (void)do_clear; return 0; }
void count_memory_refusal(int cudadev) { (void)cudadev; }
CUresult cuMemoryAllocate(CUdeviceptr *dptr, size_t bytesize, void *data) {
    (void)bytesize; (void)data;
    *dptr = 0x1000;
    return CUDA_SUCCESS;
}
CUresult cuMemoryFree(CUdeviceptr dptr) { (void)dptr; driver_frees++; return CUDA_SUCCESS; }
static CUresult native_free_async(CUdeviceptr dptr, CUstream stream) {
    (void)dptr; (void)stream;
    driver_frees++;
    return CUDA_SUCCESS;
}

static CUresult no_capture(CUstream stream, CUstreamCaptureStatus *status, cuuint64_t *id,
                           CUgraph *graph, const CUgraphNode **deps, size_t *count) {
    (void)stream; (void)id; (void)graph; (void)deps; (void)count;
    *status = CU_STREAM_CAPTURE_STATUS_NONE;
    return CUDA_SUCCESS;
}

static CUdeviceptr addr(size_t i) { return (CUdeviceptr)(BASE + (uint64_t)i * CHUNK_SIZE); }

/* Every listed entry is indexed exactly once and found by its address. */
static int index_consistent(allocated_list *list) {
    size_t indexed = 0;
    if (list->buckets == NULL) return list->length == 0 || list->head != NULL;
    for (size_t b = 0; b < list->bucket_count; b++)
        for (allocated_list_entry *e = list->buckets[b]; e != NULL; e = e->bucket_next) {
            if (allocated_list_bucket(list->bucket_count, e->entry->address) != b) return 0;
            indexed++;
        }
    if (indexed != list->length) return 0;
    for (allocated_list_entry *e = list->head; e != NULL; e = e->next)
        if (allocated_list_find(list, e->entry->address) == NULL) return 0;
    return 1;
}

/* The reporter's worst case: free the newest of many live blocks first. */
static void test_many_newest_first(void) {
    removed_bytes = 0;
    for (size_t i = 0; i < MANY; i++) EXPECT(add_chunk_only(addr(i), CHUNK_SIZE, 0) == 0);
    EXPECT(device_overallocated->length == MANY);
    EXPECT(device_overallocated->buckets != NULL && device_overallocated->bucket_count >= MANY);
    EXPECT(index_consistent(device_overallocated));
    for (size_t i = MANY; i-- > 0;) EXPECT(free_raw(addr(i)) == 0);
    EXPECT(removed_bytes == (size_t)MANY * CHUNK_SIZE);
    EXPECT(device_overallocated->length == 0 && device_overallocated->head == NULL &&
           device_overallocated->tail == NULL);
    EXPECT(index_consistent(device_overallocated));
}

/* A walk from the head found the oldest entry for a repeated address. */
static void test_duplicate_oldest_first(void) {
    EXPECT(add_chunk_only(addr(1), 100, 0) == 0);
    EXPECT(add_chunk_only(addr(2), 300, 0) == 0);
    EXPECT(add_chunk_only(addr(1), 200, 0) == 0);
    removed_bytes = 0;
    EXPECT(free_raw(addr(1)) == 0 && removed_bytes == 100);
    EXPECT(device_overallocated->head->entry->length == 300);
    EXPECT(free_raw(addr(1)) == 0 && removed_bytes == 300);
    EXPECT(free_raw(addr(2)) == 0 && removed_bytes == 600);
    EXPECT(device_overallocated->length == 0 && index_consistent(device_overallocated));
}

/* Untracked pointers go to the driver; removals in mixed order keep the
 * index right while it grows and after it shrinks. */
static void test_mixed_removals(void) {
    removed_bytes = 0;
    for (size_t i = 0; i < 1000; i++) EXPECT(add_chunk_only(addr(i), CHUNK_SIZE, 0) == 0);
    for (size_t i = 0; i < 1000; i += 3) EXPECT(remove_chunk_only(addr(i)) == 0);
    for (size_t i = 1; i < 1000; i += 3) EXPECT(free_raw(addr(i)) == 0);
    EXPECT(index_consistent(device_overallocated));
    driver_frees = 0;
    EXPECT(free_raw(addr(5000)) == CUDA_SUCCESS && driver_frees == 1);
    EXPECT(remove_chunk_only(addr(5000)) == -1);
    EXPECT(remove_chunk_only(addr(0)) == -1);
    for (size_t i = 1000; i < 3000; i++) EXPECT(add_chunk_only(addr(i), CHUNK_SIZE, 0) == 0);
    EXPECT(index_consistent(device_overallocated));
    for (size_t i = 2; i < 3000; i++) {
        if (i < 1000 && i % 3 != 2) continue;
        EXPECT(free_raw(addr(i)) == 0);
    }
    EXPECT(device_overallocated->length == 0 && index_consistent(device_overallocated));
    EXPECT(removed_bytes == 3000ULL * CHUNK_SIZE);
}

/* INIT_ALLOCATED_LIST_ENTRY returns -1 from its caller on failure. */
static int add_async(allocated_list *list, CUdeviceptr address) {
    allocated_list_entry *e;
    INIT_ALLOCATED_LIST_ENTRY(e, address, CHUNK_SIZE, 0);
    LIST_ADD(list, e);
    list->limit += CHUNK_SIZE;
    return 0;
}

/* Stream-ordered frees use the same index on device_allocasync. */
static void test_async(void) {
    allocated_list *list = device_allocasync;
    cuda_library_entry[OVERRIDE_cuMemFreeAsync].fn_ptr = (void *)native_free_async;
    cuda_library_entry[OVERRIDE_cuStreamGetCaptureInfo_v2].fn_ptr = (void *)no_capture;
    for (size_t i = 0; i < 5000; i++) EXPECT(add_async(list, addr(i)) == 0);
    EXPECT(index_consistent(list));
    removed_bytes = 0;
    driver_frees = 0;
    for (size_t i = 5000; i-- > 0;) EXPECT(free_raw_async(addr(i), NULL) == 0);
    EXPECT(driver_frees == 5000 && removed_bytes == 5000ULL * CHUNK_SIZE);
    EXPECT(list->length == 0 && list->limit == 0 && index_consistent(list));
    driver_frees = 0;
    EXPECT(free_raw_async(addr(1), NULL) == CUDA_SUCCESS && driver_frees == 1);
}

/* A list built without LIST_ADD has no index and is walked instead. */
static void test_unindexed_list(void) {
    allocated_list list = {0};
    allocated_list *saved = device_overallocated;
    allocated_list_entry e = {0};
    allocated_device_memory m = {0};
    m.address = addr(7);
    e.entry = &m;
    list.head = list.tail = &e;
    list.length = 1;
    EXPECT(allocated_list_find(&list, addr(7)) == &e);
    EXPECT(allocated_list_find(&list, addr(8)) == NULL);
    allocated_list_index_remove(&list, &e);
    device_overallocated = saved;
}

int main(void) {
    log_utils_init();
    allocator_init();
    test_many_newest_first();
    test_duplicate_oldest_first();
    test_mixed_removals();
    test_async();
    test_unindexed_list();
    if (failures != 0) return 1;
    printf("allocator index tests passed\n");
    return 0;
}
