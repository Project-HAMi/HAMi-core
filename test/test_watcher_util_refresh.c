/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * GPU-free regression test for per-device utilization/monitor refresh.
 * Verifies single-store updates under a concurrent lock-free reader (never
 * transiently 0), container-PID fallback, and idle clearing without wiping
 * other devices.
 */
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "include/nvml_prefix.h"
#include <nvml.h>  // NOLINT(build/include_order)

#include "include/nvml_processes_utilization_subset.h"
#include "multiprocess/multiprocess_memory_limit.h"

int get_used_gpu_utilization(int *userutil, int *sysprocnum);
extern int cuda_to_nvml_map_array[CUDA_DEVICE_MAX_COUNT];

typedef unsigned long long nvml_ull;  // NOLINT(runtime/int)

static unsigned int fake_proc_count, fake_sample_count;
static nvmlProcessInfo_v1_t fake_procs[4];
static nvmlProcessUtilizationSample_t fake_samples[4];
static nvmlReturn_t fake_sample_rc = NVML_SUCCESS;

nvmlReturn_t nvmlDeviceGetCount(unsigned int *n) {
    *n = 1;
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int *n) {
    *n = 1;
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlInit_v2(void) { return NVML_SUCCESS; }
nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int i, nvmlDevice_t *d) {
    *d = (nvmlDevice_t)(uintptr_t)(0xBEEF0000u + i);
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t d, char *u, unsigned int len) {
    (void)d;
    if (len > 0) u[0] = '\0';
    return NVML_ERROR_NOT_SUPPORTED;
}
nvmlReturn_t nvmlDeviceGetComputeRunningProcesses(nvmlDevice_t d, unsigned int *n,
                                                  nvmlProcessInfo_v1_t *out) {
    (void)d;
    unsigned int c = fake_proc_count < *n ? fake_proc_count : *n;
    memcpy(out, fake_procs, c * sizeof(*out));
    *n = c;
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetProcessUtilization(nvmlDevice_t d,
                                             nvmlProcessUtilizationSample_t *out,
                                             unsigned int *n, nvml_ull ts) {
    (void)d;
    (void)ts;
    if (fake_sample_rc != NVML_SUCCESS) return fake_sample_rc;
    unsigned int c = fake_sample_count < *n ? fake_sample_count : *n;
    memcpy(out, fake_samples, c * sizeof(*out));
    *n = c;
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetProcessesUtilizationInfo(nvmlDevice_t d,
                                                   nvmlProcessesUtilizationInfo_t *p) {
    (void)d;
    (void)p;
    return NVML_ERROR_NOT_SUPPORTED;
}

typedef struct {
    shrreg_proc_slot_t *slot;
    _Atomic int stop, zero_seen;
} reader_ctx_t;

static void *lockfree_reader(void *arg) {
    reader_ctx_t *ctx = arg;
    while (!atomic_load_explicit(&ctx->stop, memory_order_acquire)) {
        if (atomic_load_explicit(&ctx->slot->device_util[0].sm_util, memory_order_relaxed) == 0 ||
            atomic_load_explicit(&ctx->slot->monitorused[0], memory_order_relaxed) == 0) {
            atomic_store_explicit(&ctx->zero_seen, 1, memory_order_release);
        }
    }
    return NULL;
}

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); \
        rc = 1; \
        goto out; \
    } \
} while (0)

int main(void) {
    char path[] = "/tmp/hami-watcher-refresh.XXXXXX";
    int rc = 0, fd = mkstemp(path);
    shared_region_t *region = MAP_FAILED;
    if (fd < 0) return 1;
    close(fd);
    unlink(path);

    REQUIRE(setenv(MULTIPROCESS_SHARED_REGION_CACHE_ENV, path, 1) == 0);
    for (int i = 0; i < CUDA_DEVICE_MAX_COUNT; i++) cuda_to_nvml_map_array[i] = i;
    ensure_initialized();

    fd = open(path, O_RDWR);
    REQUIRE(fd >= 0);
    region = mmap(NULL, sizeof(*region), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    REQUIRE(region != MAP_FAILED);

    /* 1. Single-store refresh never exposes 0 to a lock-free reader; GPU 1 untouched. */
    atomic_store(&region->procs[0].hostpid, 1001);
    atomic_store(&region->procs[0].device_util[0].sm_util, 40);
    atomic_store(&region->procs[0].device_util[1].sm_util, 88);
    atomic_store(&region->procs[0].monitorused[0], 1024);
    atomic_store(&region->procs[1].pid, 2002);
    atomic_store(&region->procs[1].hostpid, 2002);
    atomic_store(&region->procs[1].device_util[0].sm_util, 60);
    atomic_store(&region->procs[1].monitorused[0], 3000);
    atomic_store(&region->proc_num, 2);

    reader_ctx_t rctx = {.slot = &region->procs[0]};
    pthread_t th;
    int util[CUDA_DEVICE_MAX_COUNT], sysproc = 0;
    REQUIRE(pthread_create(&th, NULL, lockfree_reader, &rctx) == 0);
    for (unsigned int iter = 0; iter < 2000; iter++) {
        fake_proc_count = 2;
        fake_procs[0] = (nvmlProcessInfo_v1_t){.pid = 1001, .usedGpuMemory = 0};
        fake_procs[1] = (nvmlProcessInfo_v1_t){.pid = 1001, .usedGpuMemory = 1024 + iter};
        fake_sample_count = 2;
        memset(fake_samples, 0, sizeof(fake_samples));
        fake_samples[0].pid = 1001;
        fake_samples[1].pid = 1001;
        fake_samples[1].smUtil = 20 + (iter % 70);
        get_used_gpu_utilization(util, &sysproc);
    }
    atomic_store_explicit(&rctx.stop, 1, memory_order_release);
    pthread_join(th, NULL);
    REQUIRE(atomic_load(&rctx.zero_seen) == 0);
    REQUIRE(atomic_load(&region->procs[1].device_util[0].sm_util) == 0);
    REQUIRE(atomic_load(&region->procs[1].monitorused[0]) == 0);
    REQUIRE(atomic_load(&region->procs[0].device_util[1].sm_util) == 88);

    /* 2. Container-PID fallback & hostpid-over-pid precedence; pid=0 ignored. */
    atomic_store(&region->procs[0].pid, 42);
    atomic_store(&region->procs[0].hostpid, 100);
    atomic_store(&region->procs[1].pid, 100);
    atomic_store(&region->procs[1].hostpid, 0);
    fake_proc_count = 2;
    fake_procs[0] = (nvmlProcessInfo_v1_t){.pid = 100, .usedGpuMemory = 5000};
    fake_procs[1] = (nvmlProcessInfo_v1_t){.pid = 0, .usedGpuMemory = 999};
    fake_sample_count = 2;
    memset(fake_samples, 0, sizeof(fake_samples));
    fake_samples[0].pid = 100;
    fake_samples[0].smUtil = 85;
    fake_samples[1].pid = 0;
    fake_samples[1].smUtil = 55;
    get_used_gpu_utilization(util, &sysproc);
    REQUIRE(util[0] == 85);
    REQUIRE(atomic_load(&region->procs[0].device_util[0].sm_util) == 85);
    REQUIRE(atomic_load(&region->procs[0].monitorused[0]) == 5000);
    REQUIRE(atomic_load(&region->procs[1].device_util[0].sm_util) == 0);

    /* 3. NVML_ERROR_NOT_FOUND clears GPU 0 only. */
    fake_sample_rc = NVML_ERROR_NOT_FOUND;
    get_used_gpu_utilization(util, &sysproc);
    REQUIRE(util[0] == 0);
    REQUIRE(atomic_load(&region->procs[0].device_util[0].sm_util) == 0);
    REQUIRE(atomic_load(&region->procs[0].device_util[1].sm_util) == 88);

    atomic_store(&region->procs[0].pid, getpid());
    atomic_store(&region->proc_num, 1);
out:
    if (region != MAP_FAILED) munmap(region, sizeof(*region));
    unlink(path);
    printf("%s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
}
