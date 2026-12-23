// Copyright 2026 The HAMi Authors.
/* GPU-free regression: link the production wrappers/allocator and replace only
 * their driver and accounting dependencies. No application-specific code. */
#include <pthread.h>
#include <stdio.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "allocator/allocator.h"
#include "include/libcuda_hook.h"
#include "multiprocess/multiprocess_memory_limit.h"

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];
static size_t usage, limit;
static CUresult query_result, context_result, free_result;
static int query_calls, free_calls, accounting_calls, failures;
static CUdeviceptr freed;
static size_t deducted;
static int deducted_dev;

#define EXPECT(x) do { \
    if (!(x)) { \
    fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); failures++; \
} } while (0)

void ensure_initialized(void) {}
/* When armed, lock_shrreg() blocks at a cancellation point the way the real
 * sem_timedwait() does, so a cancel lands inside cuMemCreate's quota wait. */
static pthread_mutex_t shrreg_gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t shrreg_cond = PTHREAD_COND_INITIALIZER;
static int shrreg_armed, shrreg_entered, shrreg_held;
static void unlock_shrreg_gate(void *arg) {
    (void)arg;
    pthread_mutex_unlock(&shrreg_gate);
}
void lock_shrreg(void) {
    pthread_mutex_lock(&shrreg_gate);
    pthread_cleanup_push(unlock_shrreg_gate, NULL);
    if (shrreg_armed) {
        shrreg_armed = 0;
        shrreg_entered = 1;
        pthread_cond_broadcast(&shrreg_cond);
        while (shrreg_held) pthread_cond_wait(&shrreg_cond, &shrreg_gate);
    }
    pthread_cleanup_pop(1);
}
void unlock_shrreg(void) {}
int is_gpu_core_limit_enabled(void) { return 0; }
int wait_status_self(int status) { (void)status; return 1; }
void ensure_hostpid(void) {}
size_t get_gpu_memory_usage(const int dev) {
    (void)dev;
    return 0;
}
int add_gpu_device_memory_usage(int32_t pid, int dev, size_t usage, int type) {
    (void)pid;
    (void)dev;
    (void)usage;
    (void)type;
    return 0;
}
int clear_proc_slot_nolock(int force) {
    (void)force;
    return 0;
}
void count_memory_refusal(int cudadev) {
    (void)cudadev;
}
unsigned int cuda_to_nvml_map(unsigned int dev) {
    EXPECT(dev == 0); return 3;
}
uint64_t get_current_device_memory_usage(const int dev) {
    EXPECT(dev == 3); return usage;
}
uint64_t get_current_device_memory_limit(const int dev) {
    EXPECT(dev == 0); return limit;
}
CUresult cuCtxGetDevice(CUdevice *dev) { *dev = 0; return context_result; }
int rm_gpu_device_memory_usage(int32_t pid, int dev, size_t bytes, int type) {
    EXPECT(pid == getpid()); EXPECT(type == 2);
    accounting_calls++; deducted = bytes; deducted_dev = dev; return 0;
}
static CUresult driver_query(size_t *available, size_t *total) {
    query_calls++;
    EXPECT(available != NULL && total != NULL);
    if (available) *available = 900;
    if (total) *total = 1000;
    return query_result;
}
static CUresult driver_free(CUdeviceptr ptr) {
    /* Production must release the allocator lock before entering the driver. */
    int rc = pthread_mutex_trylock(&mutex);
    EXPECT(rc == 0);
    if (rc == 0) pthread_mutex_unlock(&mutex);
    free_calls++; freed = ptr; return free_result;
}
static CUresult driver_mem_create(CUmemGenericAllocationHandle *handle, size_t size,
                                  const CUmemAllocationProp *prop, unsigned long long flags) {
    (void)size; (void)prop; (void)flags;
    *handle = 0x4242;
    return CUDA_SUCCESS;
}
static CUresult driver_mem_release(CUmemGenericAllocationHandle handle) {
    (void)handle;
    return CUDA_SUCCESS;
}
static CUresult driver_mem_alloc(CUdeviceptr *dptr, size_t size) {
    (void)size;
    *dptr = 0x5000;
    return CUDA_SUCCESS;
}
static int mem_create_done, gates_usable;
static void *canceled_mem_alloc_worker(void *arg) {
    (void)arg;
    CUdeviceptr ptr = 0;
    (void)cuMemAlloc_v2(&ptr, 64);
    pthread_testcancel();
    return NULL;
}
static void *canceled_mem_create_worker(void *arg) {
    (void)arg;
    CUmemGenericAllocationHandle handle = 0;
    CUmemAllocationProp prop = {0};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    if (cuMemCreate(&handle, 64, &prop, 0) == CUDA_SUCCESS && handle == 0x4242)
        mem_create_done = 1;
    pthread_testcancel();
    return NULL;
}
static void *gate_probe_worker(void *arg) {
    (void)arg;
    memory_sampling_enter();
    memory_sampling_leave();
    pthread_mutex_lock(&shrreg_gate);
    gates_usable = 1;
    pthread_cond_broadcast(&shrreg_cond);
    pthread_mutex_unlock(&shrreg_gate);
    return NULL;
}
/* Cancelling an allocation while it waits for its quota still finishes the
 * charge and releases the memory-operation gate. */
static void run_quota_wait_cancel(void *(*alloc_worker)(void *)) {
    pthread_t worker, probe;
    void *ret = NULL;
    struct timespec deadline;
    limit = 0; usage = 0; context_result = CUDA_SUCCESS;
    pthread_mutex_lock(&shrreg_gate);
    shrreg_armed = 1; shrreg_entered = 0; shrreg_held = 1;
    mem_create_done = 0; gates_usable = 0;
    pthread_mutex_unlock(&shrreg_gate);
    EXPECT(pthread_create(&worker, NULL, alloc_worker, NULL) == 0);
    pthread_mutex_lock(&shrreg_gate);
    while (!shrreg_entered) pthread_cond_wait(&shrreg_cond, &shrreg_gate);
    pthread_mutex_unlock(&shrreg_gate);
    usleep(10000);
    EXPECT(pthread_cancel(worker) == 0);
    usleep(10000);
    pthread_mutex_lock(&shrreg_gate);
    shrreg_held = 0;
    pthread_cond_broadcast(&shrreg_cond);
    pthread_mutex_unlock(&shrreg_gate);
    EXPECT(pthread_join(worker, &ret) == 0);
    EXPECT(ret == PTHREAD_CANCELED);
    /* A stuck count blocks sampling, so probe from a thread and fail instead. */
    EXPECT(pthread_create(&probe, NULL, gate_probe_worker, NULL) == 0);
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 2;
    pthread_mutex_lock(&shrreg_gate);
    while (!gates_usable &&
           pthread_cond_timedwait(&shrreg_cond, &shrreg_gate, &deadline) == 0) {}
    int usable = gates_usable;
    pthread_mutex_unlock(&shrreg_gate);
    EXPECT(usable);
    if (usable) pthread_join(probe, NULL);
}
static void test_mem_create_cancel(void) {
    allocated_list list = {0};
    device_overallocated = &list;
    run_quota_wait_cancel(canceled_mem_create_worker);
    EXPECT(mem_create_done);
    EXPECT(cuMemRelease(0x4242) == CUDA_SUCCESS);
    device_overallocated = NULL;
}
/* add_chunk takes the same gate and quota wait as cuMemCreate.  The wrapper
 * logs after the gate, which is a cancellation point, so check the tracked
 * chunk instead of whether the worker saw the return. */
static void test_mem_alloc_cancel(void) {
    allocated_list list = {0};
    device_overallocated = &list;
    run_quota_wait_cancel(canceled_mem_alloc_worker);
    EXPECT(list.length == 1 && list.head != NULL &&
           list.head->entry->address == 0x5000);
    free_calls = 0;
    EXPECT(cuMemFree_v2(0x5000) == CUDA_SUCCESS && free_calls == 1);
    device_overallocated = NULL;
}
static void test_query(void) {
    const size_t limits[] = {0, 600, 1500};
    const size_t usages[] = {0, 200, 600, 1000, 1200};
    for (int l = 0; l < 3; l++) for (int u = 0; u < 5; u++) {
        limit = limits[l]; usage = usages[u];
        /* Unlimited overcommit arithmetic is outside this compatibility test. */
        if (limit == 0 && usage > 1000) continue;
        size_t expected_total = l == 1 ? 600 : 1000;
        size_t expected_free = usage < expected_total ? expected_total - usage : 0;
        for (int mask = 0; mask < 4; mask++) {
            size_t available = 42, total = 43;
            query_calls = 0;
            EXPECT(cuMemGetInfo_v2(mask & 1 ? &available : NULL,
                                 mask & 2 ? &total : NULL) == CUDA_SUCCESS);
            EXPECT(query_calls == 1);
            EXPECT(available == (mask & 1 ? expected_free : 42));
            EXPECT(total == (mask & 2 ? expected_total : 43));
        }
    }
    for (int mask = 0; mask < 4; mask++) {
        size_t available = 42, total = 43;
        query_result = CUDA_ERROR_INVALID_VALUE;
        EXPECT(cuMemGetInfo_v2(mask & 1 ? &available : NULL,
                             mask & 2 ? &total : NULL) == query_result);
        EXPECT(available == 42 && total == 43);
    }
    query_result = CUDA_SUCCESS;
    context_result = CUDA_ERROR_INVALID_CONTEXT;
    query_calls = 0;
    size_t available = 42, total = 43;
    EXPECT(cuMemGetInfo_v2(&available, &total) == context_result);
    EXPECT(query_calls == 0 && available == 42 && total == 43);
    context_result = CUDA_SUCCESS;
}
static void test_free(void) {
    allocated_list list = {0};
    device_overallocated = &list;
    for (int populated = 0; populated < 2; populated++) {
        if (populated) {
            allocated_list_entry *e = calloc(1, sizeof(*e));
            e->entry = calloc(1, sizeof(*e->entry));
            e->entry->address = 123; e->entry->length = 64; e->entry->dev = 7;
            list.head = list.tail = e; list.length = 1;
        }
        for (int error = 0; error < 2; error++) {
            free_result = error ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
            free_calls = 0;
            EXPECT(cuMemFree_v2(456) == free_result);
            EXPECT(free_calls == 1 && freed == 456);
            EXPECT(accounting_calls == 0 && list.length == (size_t)populated);
            if (populated) EXPECT(list.head == list.tail && list.head->entry->address == 123);
        }
    }
    free_result = CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
    free_calls = 0;
    EXPECT(cuMemFree_v2(123) == free_result);
    EXPECT(free_calls == 1 && freed == 123);
    EXPECT(accounting_calls == 0 && list.length == 1);
    EXPECT(allocated_list_find(&list, 123) != NULL);

    /* A successful retry must still refund the recorded allocation once. */
    free_result = CUDA_SUCCESS; free_calls = 0;
    EXPECT(cuMemFree_v2(123) == CUDA_SUCCESS);
    EXPECT(free_calls == 1 && freed == 123);
    EXPECT(accounting_calls == 1 && deducted == 64 && deducted_dev == 7);
    EXPECT(list.length == 0 && list.head == NULL && list.tail == NULL);
    free_calls = 0;
    EXPECT(cuMemFree_v2(0) == CUDA_SUCCESS && free_calls == 0);
    device_overallocated = NULL;
}
/* A probe stuck in one case keeps sampling raised, so each case runs in its
 * own child. */
static void run_isolated(void (*test)(void), const char *name) {
    int status = 0;
    fflush(NULL);
    pid_t pid = fork();
    if (pid == 0) {
        failures = 0;
        alarm(8);
        test();
        fflush(NULL);
        _exit(failures != 0);
    }
    EXPECT(pid > 0 && waitpid(pid, &status, 0) == pid);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "FAIL %s\n", name);
        failures++;
    }
}
int main(void) {
    log_utils_init();
    cuda_library_entry[OVERRIDE_cuMemGetInfo_v2].fn_ptr = driver_query;
    cuda_library_entry[OVERRIDE_cuMemFree_v2].fn_ptr = driver_free;
    cuda_library_entry[OVERRIDE_cuMemCreate].fn_ptr = driver_mem_create;
    cuda_library_entry[OVERRIDE_cuMemRelease].fn_ptr = driver_mem_release;
    cuda_library_entry[OVERRIDE_cuMemAlloc_v2].fn_ptr = driver_mem_alloc;
    test_query(); test_free();
    run_isolated(test_mem_alloc_cancel, "mem_alloc_cancel");
    run_isolated(test_mem_create_cancel, "mem_create_cancel");
    printf("CUDA memory compatibility: %d failures\n", failures);
    return failures != 0;
}
