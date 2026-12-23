// Copyright 2026 The HAMi Authors.
#include <cuda.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "include/libcuda_hook.h"
#include "multiprocess/multiprocess_memory_limit.h"

#define MIB (1ull << 20)
#define CHECK(call) do { \
    CUresult result = (call); \
    if (result != CUDA_SUCCESS) { \
        fprintf(stderr, "FAIL line %d: %s = %d\n", __LINE__, #call, result); \
        return 1; \
    } \
} while (0)

/** Remove only the private cache created by this test's launcher. */
static void remove_test_cache(void) {
    const char *cache = getenv("HAMI_GRAPH_TEST_CACHE");
    if (cache != NULL && strncmp(cache, "/tmp/hami-graph-output-", 23) == 0) unlink(cache);
}

/** Prove the native driver can admit both graph allocations without HAMi. */
static int native_graph_headroom(size_t mib) {
    CUcontext context = NULL; CUstream stream = NULL;
    CUgraph graph = NULL; CUgraphExec exec = NULL;
    CUresult result = CUDA_SUCCESS;
    if (cuDevicePrimaryCtxRetain(&context, 0) != CUDA_SUCCESS) return 0;
    if (cuCtxSetCurrent(context) != CUDA_SUCCESS) {
        (void)cuDevicePrimaryCtxRelease_v2(0);
        return 0;
    }
    result = cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING);
    if (result == CUDA_SUCCESS) result = cuGraphCreate(&graph, 0);
    for (int i = 0; result == CUDA_SUCCESS && i < 2; i++) {
        CUDA_MEM_ALLOC_NODE_PARAMS params = {0}; CUgraphNode node;
        params.poolProps.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
        params.poolProps.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        params.poolProps.location.id = 0; params.bytesize = mib * MIB;
        result = cuGraphAddMemAllocNode(&node, graph, NULL, 0, &params);
    }
    if (result == CUDA_SUCCESS) result = cuGraphInstantiateWithFlags(&exec, graph, 0);
    if (result == CUDA_SUCCESS) result = cuGraphLaunch(exec, stream);
    if (result == CUDA_SUCCESS) result = cuStreamSynchronize(stream);
    if (exec != NULL) (void)cuGraphExecDestroy(exec);
    if (graph != NULL) (void)cuGraphDestroy(graph);
    if (stream != NULL) (void)cuStreamDestroy_v2(stream);
    (void)cuDeviceGraphMemTrim(0);
    (void)cuCtxSetCurrent(NULL);
    (void)cuDevicePrimaryCtxRelease_v2(0);
    return result == CUDA_SUCCESS;
}

/** Relaunch with an isolated preload and cache after checking GPU availability. */
static int launch_preloaded(char **argv, size_t mib) {
    int count = 0, pools = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&count) != CUDA_SUCCESS || count == 0) {
        puts("SKIP: no usable NVIDIA GPU");
        return 77;
    }
    CHECK(cuDeviceGetAttribute(&pools, CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED, 0));
    if (!pools) {
        puts("SKIP: graph memory is unsupported");
        return 77;
    }
    if (!native_graph_headroom(mib)) {
        puts("SKIP: native driver cannot admit the graph allocations");
        return 77;
    }
    const char *lib = getenv("LIBVGPU");
    if (lib == NULL) {
        fputs("LIBVGPU is required\n", stderr);
        return 1;
    }
    char cache[] = "/tmp/hami-graph-output-XXXXXX";
    int fd = mkstemp(cache);
    if (fd < 0) {
        perror("mkstemp");
        return 1;
    }
    close(fd); unlink(cache);
    setenv("LD_PRELOAD", lib, 1);
    /* The child measures its primary-context charge before setting its quota. */
    setenv("CUDA_DEVICE_MEMORY_LIMIT", "0", 1);
    setenv("CUDA_DEVICE_MEMORY_SHARED_CACHE", cache, 1); setenv("HAMI_GRAPH_TEST_CACHE", cache, 1);
    setenv("CUDA_DEVICE_SM_LIMIT", "100", 1); setenv("LIBVGPU_HOSTPID_BROKER", "0", 1);
    char *args[] = {argv[0], argv[1], "--preloaded", NULL};
    execv(argv[0], args);
    perror("execv"); unlink(cache);
    return 1;
}

/** Add a graph allocation and optionally its matching free node. */
static CUresult create_allocation(CUgraph *graph, CUdeviceptr *ptr, size_t mib, int temporary) {
    CUresult result = cuGraphCreate(graph, 0);
    if (result != CUDA_SUCCESS) return result;
    CUDA_MEM_ALLOC_NODE_PARAMS params = {0}; CUgraphNode node;
    params.poolProps.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    params.poolProps.location.type = CU_MEM_LOCATION_TYPE_DEVICE; params.poolProps.location.id = 0;
    params.bytesize = mib * MIB;
    result = cuGraphAddMemAllocNode(&node, *graph, NULL, 0, &params);
    if (result == CUDA_SUCCESS) *ptr = params.dptr;
    if (result == CUDA_SUCCESS && temporary) {
        CUgraphNode free_node;
        result = cuGraphAddMemFreeNode(&free_node, *graph, &node, 1, params.dptr);
    }
    return result;
}

/** Wait for GPU work without advancing HAMi's accounting poll. */
static CUresult native_stream_sync(CUstream stream) {
    const char *versions[] = {"GLIBC_2.34", "GLIBC_2.17", "GLIBC_2.2.5"};
    void *(*lookup)(void *, const char *) = NULL;
    for (size_t i = 0; i < sizeof(versions) / sizeof(versions[0]) && lookup == NULL; i++)
        lookup = dlvsym(RTLD_NEXT, "dlsym", versions[i]);
    if (lookup == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    void *driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (driver == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    CUresult (*sync)(CUstream) = lookup(driver, "cuStreamSynchronize");
    CUresult result = sync == NULL || sync == cuStreamSynchronize ? CUDA_ERROR_NOT_SUPPORTED : sync(stream);
    dlclose(driver);
    return result;
}

/** Map and validate the shared cache belonging to this test process. */
static shared_region_t *map_test_cache(int protection) {
    const char *cache = getenv("HAMI_GRAPH_TEST_CACHE");
    if (cache == NULL) {
        fputs("FAIL: missing graph test cache\n", stderr);
        return NULL;
    }
    int fd = open(cache, (protection & PROT_WRITE) ? O_RDWR : O_RDONLY);
    if (fd < 0) {
        perror("open(graph test cache)");
        return NULL;
    }
    struct stat st;
    /* The cache writer stores a trailing NUL after the mapped shared region. */
    if (fstat(fd, &st) != 0 || st.st_size != (off_t)SHARED_REGION_SIZE_MAGIC + 1) {
        fputs("FAIL: invalid graph test cache size\n", stderr);
        close(fd);
        return NULL;
    }
    shared_region_t *region = mmap(NULL, sizeof(*region), protection, MAP_SHARED, fd, 0);
    close(fd);
    if (region == MAP_FAILED) {
        perror("mmap(graph test cache)");
        return NULL;
    }
    if (atomic_load(&region->initialized_flag) != MULTIPROCESS_SHARED_REGION_MAGIC_FLAG ||
        region->major_version != MAJOR_VERSION || region->minor_version != MINOR_VERSION ||
        atomic_load(&region->proc_num) != 1 || atomic_load(&region->procs[0].pid) != getpid()) {
        fputs("FAIL: invalid graph test cache state\n", stderr);
        munmap(region, sizeof(*region));
        return NULL;
    }
    return region;
}

/** Read this test's accounting without depending on internal library exports. */
static int read_accounting(uint64_t *usage, uint64_t *limit) {
    const shared_region_t *region = map_test_cache(PROT_READ);
    if (region == NULL) return 1;

    /* This test allocates only on CUDA device 0. Sum NVML-indexed usage
     * across devices rather than assuming CUDA and NVML index 0 match. */
    *usage = 0;
    for (unsigned int i = 0; i < CUDA_DEVICE_MAX_COUNT; i++)
        *usage += atomic_load(&region->procs[0].used[i].total);
    *limit = region->limit[0];
    munmap((void *)region, sizeof(*region));
    return 0;
}

/** Set this isolated test process's CUDA 0 quota in its private shared cache. */
static int set_test_limit(uint64_t limit) {
    shared_region_t *region = map_test_cache(PROT_READ | PROT_WRITE);
    if (region == NULL) return 1;

    region->limit[0] = limit;
    munmap(region, sizeof(*region));
    return 0;
}

/** Check retired roots remain independent after the pending cache is rebuilt. */
static int check_retired_roots(void) {
    CUgraph graphs[2], other; CUgraphExec execs[2]; CUdeviceptr ptr, ordinary;
    for (int i = 0; i < 2; i++) {
        CHECK(create_allocation(&graphs[i], &ptr, 400, 1));
        CHECK(cuGraphInstantiateWithFlags(&execs[i], graphs[i], 0));
        CHECK(cuGraphDestroy(graphs[i]));
    }
    CHECK(create_allocation(&other, &ptr, 500, 1)); CHECK(cuGraphDestroy(other));
    CHECK(cuMemAlloc_v2(&ordinary, 300 * MIB)); CHECK(cuMemFree_v2(ordinary));
    for (int i = 0; i < 2; i++) CHECK(cuGraphExecDestroy(execs[i]));
    puts("PASS: retired roots permit a valid ordinary allocation");
    return 0;
}

/** Retain proof of a completed external free before its context destroys the event. */
static int check_context_free(CUstream origin_stream) {
    CUcontext origin, other; CUgraph a, b; CUgraphExec x, y; CUdeviceptr ptr, ordinary;
    CHECK(cuCtxGetCurrent(&origin));
    CHECK(create_allocation(&a, &ptr, 600, 0)); CHECK(cuGraphInstantiateWithFlags(&x, a, 0));
    CHECK(cuGraphLaunch(x, origin_stream)); CHECK(native_stream_sync(origin_stream));
#if CUDA_VERSION >= 13000
    CHECK(cuCtxCreate(&other, NULL, 0, 0));
#else
    CHECK(cuCtxCreate(&other, 0, 0));
#endif
    CUstream free_stream; CUgraphNode node;
    CHECK(cuStreamCreate(&free_stream, CU_STREAM_NON_BLOCKING)); CHECK(cuGraphCreate(&b, 0));
    CHECK(cuGraphAddMemFreeNode(&node, b, NULL, 0, ptr)); CHECK(cuGraphInstantiateWithFlags(&y, b, 0));
    CHECK(cuGraphLaunch(y, free_stream)); CHECK(native_stream_sync(free_stream));
    CHECK(cuCtxDestroy_v2(other)); CHECK(cuCtxSetCurrent(origin)); CHECK(cuDeviceGraphMemTrim(0));
    CHECK(cuMemAlloc_v2(&ordinary, 300 * MIB)); CHECK(cuMemFree_v2(ordinary));
    CHECK(cuGraphExecDestroy(y)); CHECK(cuGraphDestroy(b));
    CHECK(cuGraphExecDestroy(x)); CHECK(cuGraphDestroy(a));
    puts("PASS: context teardown preserves the completed external free");
    return 0;
}

static struct {
    CUcontext ctx;
    CUstream stream;
    CUdeviceptr ptr;
    CUgraphExec exec;
    int async, launch_first, late_free, paused;
    atomic_int freed_last;
    CUresult freed, launched;
    pthread_barrier_t start;
    sem_t progress, resume;
    CUresult (*free_sync)(CUdeviceptr);
    CUresult (*free_async)(CUdeviceptr, CUstream);
    CUresult (*launch)(CUgraphExec, CUstream);
    CUresult (*sync)(CUstream);
} replay;

/** Give the peer a chance to finish while allowing a serialized driver call to proceed. */
static void pause_for_peer(void) {
    replay.paused = 1;
    pthread_barrier_wait(&replay.start);
    struct timespec until;
    if (clock_gettime(CLOCK_REALTIME, &until) != 0) exit(EXIT_FAILURE);
    until.tv_sec++;
    while (sem_timedwait(&replay.progress, &until) != 0) {
        if (errno == ETIMEDOUT) break;
        if (errno != EINTR) exit(EXIT_FAILURE);
    }
}

/** Pause before an automatic replay's free or after the driver has released the old output. */
static CUresult paused_free(CUdeviceptr ptr, CUstream stream) {
    if (!replay.launch_first && !replay.late_free) pause_for_peer();
    replay.freed_last = 1;
    CUresult rc = replay.async ? replay.free_async(ptr, stream) : replay.free_sync(ptr);
    if (rc == CUDA_SUCCESS && replay.async) rc = replay.sync(stream);
    if (replay.late_free) pause_for_peer();
    return rc;
}

static CUresult paused_free_sync(CUdeviceptr ptr) {
    return paused_free(ptr, NULL);
}

/** Delay submission after admission or hold the native result until the late free is accounted. */
static CUresult paused_launch(CUgraphExec exec, CUstream stream) {
    if (replay.launch_first) pause_for_peer();
    replay.freed_last = 0;
    CUresult rc = replay.launch(exec, stream);
    if (rc == CUDA_SUCCESS) rc = replay.sync(stream);
    if (replay.late_free) {
        sem_post(&replay.progress);
        while (sem_wait(&replay.resume) != 0) {
            if (errno != EINTR) exit(EXIT_FAILURE);
        }
    }
    return rc;
}

/** Invoke the public CUDA entry point so HAMi handles both admission and completion. */
static void run_operation(int launch) {
    if (launch) {
        replay.launched = cuGraphLaunch(replay.exec, replay.stream);
    } else {
        replay.freed = replay.async ? cuMemFreeAsync(replay.ptr, replay.stream) : cuMemFree_v2(replay.ptr);
    }
}

/** Start the competing call only when the first thread reaches the driver boundary. */
static void *run_peer(void *unused) {
    (void)unused;
    if (cuCtxSetCurrent(replay.ctx) != CUDA_SUCCESS) exit(EXIT_FAILURE);
    pthread_barrier_wait(&replay.start);
    if (!replay.paused) return NULL;
    run_operation(!replay.launch_first);
    if (!replay.late_free) sem_post(&replay.progress);
    return NULL;
}

/** Interpose only the Debug library's driver calls for one free and one replay on the same stream. */
static int race_output(const char *mode, CUcontext ctx, CUstream stream, CUgraphExec exec, CUdeviceptr ptr) {
    cuda_entry_t *api = dlsym(RTLD_DEFAULT, "cuda_library_entry");
    if (api == NULL) {
        fputs("Replay tests require a Debug build of libvgpu\n", stderr);
        return 1;
    }
    replay.ctx = ctx;
    replay.stream = stream;
    replay.ptr = ptr;
    replay.exec = exec;
    replay.async = strstr(mode, "-async") != NULL;
    replay.launch_first = strstr(mode, "launch-first") != NULL;
    replay.late_free = strstr(mode, "late-free") != NULL;
    replay.free_sync = api[OVERRIDE_cuMemFree_v2].fn_ptr;
    replay.free_async = api[OVERRIDE_cuMemFreeAsync].fn_ptr;
    replay.launch = api[OVERRIDE_cuGraphLaunch].fn_ptr;
    replay.sync = api[OVERRIDE_cuStreamSynchronize].fn_ptr;
    if (!replay.free_sync || !replay.free_async || !replay.launch || !replay.sync) return 1;
    if (pthread_barrier_init(&replay.start, NULL, 2) || sem_init(&replay.progress, 0, 0) ||
        sem_init(&replay.resume, 0, 0)) return 1;
    pthread_t peer;
    if (pthread_create(&peer, NULL, run_peer, NULL)) return 1;
    api[OVERRIDE_cuMemFree_v2].fn_ptr = paused_free_sync;
    api[OVERRIDE_cuMemFreeAsync].fn_ptr = paused_free;
    api[OVERRIDE_cuGraphLaunch].fn_ptr = paused_launch;
    run_operation(replay.launch_first);
    if (!replay.paused) pthread_barrier_wait(&replay.start);
    sem_post(&replay.resume);
    if (pthread_join(peer, NULL)) return 1;
    api[OVERRIDE_cuMemFree_v2].fn_ptr = replay.free_sync;
    api[OVERRIDE_cuMemFreeAsync].fn_ptr = replay.free_async;
    api[OVERRIDE_cuGraphLaunch].fn_ptr = replay.launch;
    sem_destroy(&replay.resume);
    sem_destroy(&replay.progress);
    pthread_barrier_destroy(&replay.start);
    if (!replay.paused) {
        fprintf(stderr, "FAIL: %s did not reach the driver pause\n", mode);
        return 1;
    }
    CHECK(replay.freed);
    int may_reject = replay.freed_last && replay.launch_first && !strstr(mode, "auto-");
    if (!may_reject || replay.launched != CUDA_ERROR_INVALID_VALUE) CHECK(replay.launched);
    printf("mode=%s replay=%d retry=%d\n", mode, replay.launched, (int)replay.freed_last);
    CHECK(cuStreamSynchronize(stream));
    CHECK(cuDeviceGraphMemTrim(0));
    if (replay.freed_last) CHECK(cuGraphLaunch(exec, stream));
    CHECK(cuMemsetD8Async(ptr, 7, 4096, stream));
    CHECK(cuStreamSynchronize(stream));
    CHECK(cuDeviceGraphMemTrim(0));
    return 0;
}

/** Exercise persistent quota admission and retry against a real CUDA driver. */
int main(int argc, char **argv) {
    if (argc < 2) return 1;
    int race = strncmp(argv[1], "replay-", 7) == 0;
    size_t mib = race ? 600 : 512;
    if (argc == 2) return launch_preloaded(argv, mib);
    atexit(remove_test_cache);
    int mode = (race || strcmp(argv[1], "launch") == 0) ? 0 : strcmp(argv[1], "upload") == 0 ? 1 : 2;
    CHECK(cuInit(0));
    uint64_t usage, limit;
    if (read_accounting(&usage, &limit) != 0) return 1;
    CUcontext ctx; CUstream stream;
    CHECK(cuDevicePrimaryCtxRetain(&ctx, 0)); CHECK(cuCtxSetCurrent(ctx));
    CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    if (read_accounting(&usage, &limit) != 0) return 1;
    uint64_t baseline = usage;
    uint64_t allowance = (strcmp(argv[1], "retired-root") == 0 ? 1024ull : 768ull) * MIB;
    if (usage > UINT64_MAX - allowance || set_test_limit(usage + allowance) != 0) return 1;
    if (strcmp(argv[1], "retired-root") == 0 || strcmp(argv[1], "context-free") == 0) {
        int result = strcmp(argv[1], "retired-root") == 0 ? check_retired_roots() : check_context_free(stream);
        CHECK(cuStreamDestroy_v2(stream));
        return result;
    }
    CUgraph graphs[2]; CUgraphExec execs[2] = {NULL, NULL}; CUdeviceptr ptrs[2];
    for (int i = 0; i < 2; i++) CHECK(create_allocation(&graphs[i], &ptrs[i], mib, 0));
    CUresult second;
    if (mode == 2) {
        CUDA_GRAPH_INSTANTIATE_PARAMS params = {0};
        params.flags = CUDA_GRAPH_INSTANTIATE_FLAG_UPLOAD; params.hUploadStream = stream;
        CHECK(cuGraphInstantiateWithParams(&execs[0], graphs[0], &params));
        second = cuGraphInstantiateWithParams(&execs[1], graphs[1], &params);
    } else {
        cuuint64_t flags = race && strstr(argv[1], "auto-") ? CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH : 0;
        CHECK(cuGraphInstantiateWithFlags(&execs[0], graphs[0], flags));
        CHECK(cuGraphInstantiateWithFlags(&execs[1], graphs[1], 0));
        CUresult (*submit)(CUgraphExec, CUstream) = mode ? cuGraphUpload : cuGraphLaunch;
        CHECK(submit(execs[0], stream)); CHECK(cuStreamSynchronize(stream));
        if (race && race_output(argv[1], ctx, stream, execs[0], ptrs[0])) return 1;
        second = submit(execs[1], stream);
    }
    CHECK(cuStreamSynchronize(stream));
    if (read_accounting(&usage, &limit) != 0) return 1;
    printf("mode=%s second=%d usage=%" PRIu64 " limit=%" PRIu64 "\n",
        argv[1], second, usage, limit);
    if (second != CUDA_ERROR_OUT_OF_MEMORY || usage > limit || (race && usage < baseline + mib * MIB) ||
        (mode == 2 && execs[1] != NULL)) return 1;
    if (mode != 0) {
        CHECK(cuGraphLaunch(execs[0], stream));
        CHECK(cuStreamSynchronize(stream));
    }
    CHECK(cuMemFree_v2(ptrs[0])); CHECK(cuDeviceGraphMemTrim(0));
    if (execs[1] == NULL) CHECK(cuGraphInstantiateWithFlags(&execs[1], graphs[1], 0));
    CHECK(cuGraphLaunch(execs[1], stream)); CHECK(cuMemsetD8Async(ptrs[1], 7, 4096, stream));
    CHECK(cuStreamSynchronize(stream)); CHECK(cuMemFree_v2(ptrs[1]));
    for (int i = 0; i < 2; i++) {
        CHECK(cuGraphExecDestroy(execs[i]));
        CHECK(cuGraphDestroy(graphs[i]));
    }
    CHECK(cuDeviceGraphMemTrim(0)); CHECK(cuStreamDestroy_v2(stream));
    if (race && (read_accounting(&usage, &limit) != 0 || usage != baseline)) return 1;
    puts("PASS: rejected second output and admitted it after the first was freed");
    return 0;
}
