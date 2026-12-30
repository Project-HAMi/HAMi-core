#include <stdio.h>
#include <string.h>
#include <dirent.h>
#include <ctype.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdlib.h>
#include <unistd.h>
#include <time.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <sys/file.h>
#include <unistd.h>
#include "include/utils.h"
#include "include/log_utils.h"
#include "include/nvml_prefix.h"
#include <nvml.h>
#include "include/nvml_override.h"
#include "include/libcuda_hook.h"
#include "include/libvgpu.h"
#include "include/hostpid_broker.h"
#include "include/hostpid_fallback_lock.h"
#include "multiprocess/multiprocess_memory_limit.h"

extern size_t context_size;
extern int cuda_to_nvml_map_array[CUDA_DEVICE_MAX_COUNT];

int mergepid(unsigned int *prev, unsigned int *current, nvmlProcessInfo_t1 *sub, nvmlProcessInfo_t1 *merged) {
    int i,j;
    int found=0;
    for (i=0;i<*prev;i++){
        found=0;
        for (j=0;j<*current;j++) {
            LOG_INFO("merge pid=%d",sub[i].pid);
            if (sub[i].pid == merged[j].pid) {
                found = 1;
                break;
            } 
        }
        if (!found) {
            LOG_DEBUG("merged pid=%d\n",sub[i].pid);
            merged[*current].pid = sub[i].pid;
            (*current)++;
        }
    }
    return 0;
}

int getextrapid(unsigned int prev, unsigned int current, nvmlProcessInfo_t1 *pre_pids_on_device, nvmlProcessInfo_t1 *pids_on_device) {
    int i,j;
    int found = 0;
    for (i=0; i<prev; i++){
        LOG_INFO("prev pids[%d]=%d",i,pre_pids_on_device[i].pid);
    }
    for (i=0; i< current; i++) {
        LOG_INFO("current pids[%d]=%d",i,pids_on_device[i].pid);
    }
    if (current <= prev)
        return 0;
    for (i=0; i<current; i++) {
        found = 0;
        for (j=0; j<prev; j++) {
            if (pids_on_device[i].pid == pre_pids_on_device[j].pid) {
                found = 1;
                break;
            }
        }
        if (!found)
            return pids_on_device[i].pid;
    }
    return 0;
}

/* Set once the map has been built from GPU UUIDs. */
static int g_map_from_uuid = 0;

/* nvmlDeviceGetIndex gives the v2 index. A legacy lookup skips GPUs
 * without permission and can return a different device for that index. */
static nvmlReturn_t mapped_nvml_device(int cudadev, nvmlDevice_t *device) {
    if (__atomic_load_n(&g_map_from_uuid, __ATOMIC_ACQUIRE))
        return nvmlDeviceGetHandleByIndex_v2(cuda_to_nvml_map(cudadev), device);
    return nvmlDeviceGetHandleByIndex(cuda_to_nvml_map(cudadev), device);
}

static nvmlReturn_t get_used_gpu_memory_by_pid(pid_t hostpid, int cudadev,
                                              unsigned long long *used) {
    nvmlProcessInfo_v1_t *processes;
    nvmlDevice_t device;
    nvmlReturn_t res;
    unsigned int count = SHARED_REGION_MAX_PROCESS_NUM;
    unsigned int i;

    res = mapped_nvml_device(cudadev, &device);
    if (res != NVML_SUCCESS) {
        return res;
    }
    processes = calloc(count, sizeof(*processes));
    if (processes == NULL) {
        return NVML_ERROR_MEMORY;
    }
    res = nvmlDeviceGetComputeRunningProcesses(device, &count, processes);
    if (res == NVML_SUCCESS) {
        // Newer drivers report the caller's own-namespace PID instead of the
        // host PID, so prefer the host PID and fall back to getpid().
        const nvmlProcessInfo_v1_t *self = NULL, *match = NULL;

        for (i = 0; i < count; i++) {
            if (processes[i].pid == (unsigned int)hostpid) {
                match = &processes[i];
                break;
            }
            if (self == NULL && processes[i].pid == (unsigned int)getpid()) {
                self = &processes[i];
            }
        }
        if (match == NULL) {
            match = self;
        }
        res = NVML_ERROR_NOT_FOUND;
        if (match != NULL &&
            match->usedGpuMemory != (unsigned long long)NVML_VALUE_NOT_AVAILABLE) {
            *used = match->usedGpuMemory;
            res = NVML_SUCCESS;
        }
    }
    free(processes);
    return res;
}

int get_process_gpu_memory(pid_t hostpid, int cudadev, uint64_t *used) {
    unsigned long long raw = 0;  // NOLINT(runtime/int)
    if (used == NULL) {
        return -1;
    }
    if (get_used_gpu_memory_by_pid(hostpid, cudadev, &raw) != NVML_SUCCESS) {
        return -1;
    }
    *used = (uint64_t)raw;
    return 0;
}

static pthread_mutex_t lazy_sizing_lock = PTHREAD_MUTEX_INITIALIZER;
static pid_t lazy_sizing_hostpid;

// The broker names this process's host PID without NVML discovery. The
// context is sized later, from the first primary context the application
// retains, so init creates no context of its own.
nvmlReturn_t set_task_pid_from_broker(void) {
    pid_t hostpid = 0;

    if (hostpid_broker_query_trusted(HOSTPID_BROKER_SOCKET_PATH,
                                    &hostpid) != 0) {
        LOG_WARN("Host PID broker unavailable: %s", strerror(errno));
        return NVML_ERROR_UNKNOWN;
    }
    LOG_INFO("hostPid=%d from broker", hostpid);
    if (set_host_pid(hostpid) != 0) {
        return NVML_ERROR_NOT_FOUND;
    }
    if (nvmlInit() != NVML_SUCCESS) {
        LOG_WARN("Primary context size unavailable");
        return NVML_SUCCESS;
    }
    pthread_mutex_lock(&lazy_sizing_lock);
    lazy_sizing_hostpid = hostpid;
    pthread_mutex_unlock(&lazy_sizing_lock);
    return NVML_SUCCESS;
}

// Called after a successful primary context retain while context_size is
// unknown. The broker PID lets NVML report this process's own usage, so no
// lock and no extra context are needed.
void size_primary_context_lazily(int cudadev) {
    unsigned long long used = 0;
    nvmlReturn_t res;

    pthread_mutex_lock(&lazy_sizing_lock);
    if (lazy_sizing_hostpid > 0 && context_size == 0) {
        res = get_used_gpu_memory_by_pid(lazy_sizing_hostpid, cudadev, &used);
        if (res == NVML_SUCCESS) {
            LOG_INFO("Primary Context Size==%llu", used);
            context_size = used;
        } else {
            LOG_WARN("Primary context size unavailable: %d", res);
        }
    }
    pthread_mutex_unlock(&lazy_sizing_lock);
}

void reset_lazy_context_sizing(void) {
    lazy_sizing_lock = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    lazy_sizing_hostpid = 0;
}

/*
 * Host PID discovery. A process inside a container cannot read its own host PID, so set_task_pid()
 * looks for it in NVML's process list for the device, which reports host PIDs.
 */
#ifndef HOSTPID_DETECT_MAX_ATTEMPTS
#define HOSTPID_DETECT_MAX_ATTEMPTS 8
#endif

static int pid_listed(const nvmlProcessInfo_t1 *list, unsigned int count, unsigned int pid) {
    unsigned int i;
    for (i = 0; i < count; i++) {
        if (list[i].pid == pid)
            return 1;
    }
    return 0;
}

static int pid_in(const unsigned int *pids, unsigned int count, unsigned int pid) {
    unsigned int i;
    for (i = 0; i < count; i++) {
        if (pids[i] == pid)
            return 1;
    }
    return 0;
}

// out must not overlap known.
unsigned int own_pid_candidates(const nvmlProcessInfo_t1 *before, unsigned int n_before,
                                const nvmlProcessInfo_t1 *during, unsigned int n_during,
                                const nvmlProcessInfo_t1 *after, unsigned int n_after,
                                const unsigned int *known, unsigned int n_known,
                                unsigned int *out, unsigned int max_out) {
    unsigned int i, n = 0, kept = 0;
    // With known set, only PIDs that matched every earlier probe count; never restart from scratch.
    for (i = 0; i < n_during; i++) {
        unsigned int pid = during[i].pid;
        if (pid_listed(during, i, pid))
            continue;
        if (pid_listed(before, n_before, pid) || pid_listed(after, n_after, pid))
            continue;
        if (n_known > 0 && !pid_in(known, n_known, pid))
            continue;
        if (n < max_out)
            out[kept++] = pid;
        n++;
    }
    return n;
}

// Containers often share small PIDs and start in the same second, so mix in the clock's nanoseconds.
unsigned int hostpid_retry_seed(const struct timespec *ts, unsigned int pid) {
    return (unsigned int)ts->tv_sec ^ (unsigned int)ts->tv_nsec ^ (pid << 16) ^ pid;
}

static nvmlReturn_t list_compute_processes(nvmlDevice_t device, nvmlProcessInfo_t1 *out, unsigned int *count) {
    nvmlReturn_t res;
    *count = SHARED_REGION_MAX_PROCESS_NUM;
    // nvmlProcessInfo_t1 has the layout of nvmlProcessInfo_v1_t
    res = nvmlDeviceGetComputeRunningProcesses(device, count, (nvmlProcessInfo_v1_t *)out);
    if (res != NVML_SUCCESS) {
        LOG_ERROR("nvmlDeviceGetComputeRunningProcesses failed %d (count %u)", res, *count);
        *count = 0;
    }
    return res;
}

static int nvml_probe(void *ctx, hostpid_probe_t *p) {
    nvmlDevice_t device = *(nvmlDevice_t *)ctx;
    nvmlReturn_t res;
    CUcontext pctx;

    res = list_compute_processes(device, p->before, &p->n_before);
    if (res != NVML_SUCCESS)
        return res;
    CHECK_CU_RESULT(cuDevicePrimaryCtxRetain(&pctx, 0));
    res = list_compute_processes(device, p->during, &p->n_during);
    CHECK_CU_RESULT(cuDevicePrimaryCtxRelease(0));
    if (res != NVML_SUCCESS)
        return res;
    return list_compute_processes(device, p->after, &p->n_after);
}

_Static_assert(HOSTPID_PROBE_MAX == SHARED_REGION_MAX_PROCESS_NUM, "probe buffers must match the shared region");

// A candidate is accepted only after it matched two probes in a row, so a neighbour that appears
// and exits inside one window cannot be taken even when our own PID is missing from the list.
int find_own_hostpid(hostpid_probe_fn probe, void *ctx, int max_attempts,
                     unsigned int *hostpid, uint64_t *used) {
    hostpid_probe_t p;
    unsigned int known[SHARED_REGION_MAX_PROCESS_NUM];
    unsigned int found[SHARED_REGION_MAX_PROCESS_NUM];
    unsigned int n_known = 0, i, seed;
    struct timespec now;
    int attempt;

    clock_gettime(CLOCK_MONOTONIC, &now);
    seed = hostpid_retry_seed(&now, (unsigned int)getpid());
    for (attempt = 1; attempt <= max_attempts; attempt++) {
        struct timespec t0, t1;
        int res;
        unsigned int n;
        int confirmed;

        clock_gettime(CLOCK_MONOTONIC, &t0);
        res = probe(ctx, &p);
        if (res != NVML_SUCCESS)
            return res;
        clock_gettime(CLOCK_MONOTONIC, &t1);

        n = own_pid_candidates(p.before, p.n_before, p.during, p.n_during, p.after, p.n_after,
                               known, n_known, found, SHARED_REGION_MAX_PROCESS_NUM);
        LOG_INFO("host pid probe %d: %u processes before, %u during, %u after, %u candidates",
                 attempt, p.n_before, p.n_during, p.n_after, n);
        confirmed = n_known > 0;
        if (n > 0) {
            n_known = n < SHARED_REGION_MAX_PROCESS_NUM ? n : SHARED_REGION_MAX_PROCESS_NUM;
            memcpy(known, found, n_known * sizeof(known[0]));
        } else {
            n_known = 0;
            LOG_WARN("host pid probe %d: no candidate; our PID may still be listed after the release", attempt);
        }
        if (n == 1 && confirmed) {
            *hostpid = known[0];
            *used = NVML_VALUE_NOT_AVAILABLE;
            for (i = 0; i < p.n_during; i++) {
                if (p.during[i].pid == *hostpid) {
                    *used = p.during[i].usedGpuMemory;
                    break;
                }
            }
            return NVML_SUCCESS;
        }
        if (n != 1)
            LOG_WARN("host pid detection attempt %d/%d: %u candidates, retrying", attempt, max_attempts, n);
        if (attempt < max_attempts) {
            int64_t probe_us = (int64_t)(t1.tv_sec - t0.tv_sec) * 1000000 + (t1.tv_nsec - t0.tv_nsec) / 1000;
            // Random delay up to twice the probe time, to break lockstep between processes
            usleep(1000 + rand_r(&seed) % (unsigned int)(2 * probe_us + 1000));
        }
    }
    LOG_ERROR("host pid is error!");
    return NVML_ERROR_DRIVER_NOT_LOADED;
}

nvmlReturn_t set_task_pid() {
    unsigned int hostpid;
    uint64_t used;
    nvmlDevice_t device;
    nvmlReturn_t res;

    CHECK_NVML_API(nvmlInit());
    // nvml_probe retains the primary context of CUDA device 0, so probe that device's NVML entry.
    CHECK_NVML_API(mapped_nvml_device(0, &device));

    res = find_own_hostpid(nvml_probe, &device, HOSTPID_DETECT_MAX_ATTEMPTS, &hostpid, &used);
    if (res != NVML_SUCCESS)
        return res;
    LOG_INFO("hostPid=%u", hostpid);
    if (set_host_pid(hostpid) == 0 && used != NVML_VALUE_NOT_AVAILABLE) {
        LOG_INFO("Primary Context Size==%" PRIu64, used);
        context_size = used;
    }
    return NVML_SUCCESS;
}

// NVML counts in 2 MiB steps, so a marker may read a little larger than it is.
#define GROWTH_SLACK (4ULL << 20)
static const uint64_t growth_markers[] = {64ULL << 20, 96ULL << 20};

unsigned int pids_grown_by(const nvmlProcessInfo_t1 *before, unsigned int n_before,
                           const nvmlProcessInfo_t1 *during, unsigned int n_during,
                           uint64_t marker, unsigned int *out, unsigned int max_out) {
    unsigned int i, j, n = 0;
    for (i = 0; i < n_during; i++) {
        for (j = 0; j < n_before && before[j].pid != during[i].pid; j++) {}
        if (j == n_before)
            continue;
        if (before[j].usedGpuMemory == NVML_VALUE_NOT_AVAILABLE ||
            during[i].usedGpuMemory == NVML_VALUE_NOT_AVAILABLE ||
            during[i].usedGpuMemory < before[j].usedGpuMemory)
            continue;
        uint64_t grew = during[i].usedGpuMemory - before[j].usedGpuMemory;
        if (grew >= marker && grew < marker + GROWTH_SLACK) {
            if (n < max_out)
                out[n] = during[i].pid;
            n++;
        }
    }
    return n;
}

// Accepted only when exactly one PID grew by every marker, so a neighbour that allocated at the same moment
// once is dropped by the next marker.
int find_own_hostpid_by_growth(growth_probe_fn probe, void *ctx, unsigned int *hostpid) {
    hostpid_probe_t p;
    unsigned int known[SHARED_REGION_MAX_PROCESS_NUM], found[SHARED_REGION_MAX_PROCESS_NUM];
    unsigned int n_known = 0, i, n;
    int res;

    for (i = 0; i < sizeof(growth_markers) / sizeof(growth_markers[0]); i++) {
        res = probe(ctx, growth_markers[i], &p);
        if (res != NVML_SUCCESS)
            return res;
        n = pids_grown_by(p.before, p.n_before, p.during, p.n_during, growth_markers[i],
                          found, SHARED_REGION_MAX_PROCESS_NUM);
        if (n > SHARED_REGION_MAX_PROCESS_NUM)
            n = SHARED_REGION_MAX_PROCESS_NUM;
        if (i == 0) {
            memcpy(known, found, n * sizeof(known[0]));
            n_known = n;
        } else {
            unsigned int k, w = 0;
            for (k = 0; k < n_known; k++) {
                if (pid_in(found, n, known[k]))
                    known[w++] = known[k];
            }
            n_known = w;
        }
        LOG_INFO("host pid by growth, marker %" PRIu64 ": %u grew, %u left", growth_markers[i], n, n_known);
        if (n_known == 0)
            return NVML_ERROR_NOT_FOUND;
    }
    if (n_known != 1) {
        LOG_WARN("host pid by growth: %u PIDs grew by every marker, not choosing", n_known);
        return NVML_ERROR_NOT_FOUND;
    }
    *hostpid = known[0];
    return NVML_SUCCESS;
}

// Allocates through the driver itself, so the marker is not counted against the limit.
static int nvml_growth_probe(void *ctx, uint64_t marker, hostpid_probe_t *p) {
    nvmlDevice_t device = *(nvmlDevice_t *)ctx;
    nvmlReturn_t res = NVML_SUCCESS;
    CUcontext pctx, popped;
    CUdeviceptr mem;
    CUresult cu;

    cu = cuDevicePrimaryCtxRetain(&pctx, 0);
    CHECK_CU_RESULT(cu);
    cu = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxPushCurrent_v2, pctx);
    if (cu == CUDA_SUCCESS) {
        // The baseline is taken with the context in place, so a process that had none on this device is in it.
        res = list_compute_processes(device, p->before, &p->n_before);
        if (res == NVML_SUCCESS)
            cu = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemAlloc_v2, &mem, marker);
        if (res == NVML_SUCCESS && cu == CUDA_SUCCESS) {
            res = list_compute_processes(device, p->during, &p->n_during);
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemFree_v2, mem);
        }
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxPopCurrent_v2, &popped);
    }
    CUresult released = cuDevicePrimaryCtxRelease(0);
    CHECK_CU_RESULT(released);
    if (cu != CUDA_SUCCESS) {
        LOG_WARN("host pid by growth: marker allocation failed: %d", cu);
        return NVML_ERROR_UNKNOWN;
    }
    return res;
}

nvmlReturn_t set_task_pid_by_growth(void) {
    unsigned int hostpid;
    nvmlDevice_t device;
    nvmlReturn_t res;
    int cancel_state;

    CHECK_NVML_API(nvmlInit());
    CHECK_NVML_API(mapped_nvml_device(0, &device));
    /* A cancel inside the probe would skip the marker free, the context pop and the release. */
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &cancel_state);
    res = find_own_hostpid_by_growth(nvml_growth_probe, &device, &hostpid);
    if (res == NVML_SUCCESS) {
        LOG_INFO("hostPid=%u by growth", hostpid);
        res = set_host_pid(hostpid) == 0 ? NVML_SUCCESS : NVML_ERROR_NOT_FOUND;
    }
    pthread_setcancelstate(cancel_state, NULL);
    return res;
}

/* Set by nvml_preInit when it resets the CUDA->NVML map to identity, cleared
 * once the map is rebuilt from CUDA_VISIBLE_DEVICES. Process-local: the shared
 * UUID table cannot tell whether this process's map still needs restoring,
 * because another process may have filled it, and a failed nvmlInit still
 * runs preInit, so "preInit ran" is not enough either. */
int nvml_map_reset_pending = 0;

/* Serializes the two writers of cuda_to_nvml_map_array: the rebuild from
 * CUDA_VISIBLE_DEVICES and the identity reset in nvml_preInit. Readers stay
 * lock-free; each writer publishes a whole map, never a mix of the two. */
static pthread_mutex_t g_map_write_lock = PTHREAD_MUTEX_INITIALIZER;
/* Set once the map has been built from CUDA_VISIBLE_DEVICES. */
static int g_map_from_cuda_visible = 0;

/* A fork while another thread held the lock would leave it locked in the
 * child, which may not be the owner. Registered on first use of the lock. */
static void map_write_lock_after_fork_child(void) {
    pthread_mutex_init(&g_map_write_lock, NULL);
}
static pthread_once_t g_map_atfork_once = PTHREAD_ONCE_INIT;
static void map_write_lock_register_atfork(void) {
    pthread_atfork(NULL, NULL, map_write_lock_after_fork_child);
}
static void map_write_lock(void) {
    pthread_once(&g_map_atfork_once, map_write_lock_register_atfork);
    pthread_mutex_lock(&g_map_write_lock);
}

/* Called by nvml_preInit. Resets the map to identity only when it has not
 * been built from CUDA_VISIBLE_DEVICES yet. Once it has, an identity write
 * would let a concurrent charge read the wrong NVML slot until the map is
 * restored, and its release would then read the right one. */
void reset_cuda_to_nvml_map_for_nvml(void) {
    map_write_lock();
    if (!g_map_from_cuda_visible) {
        for (int i = 0; i < CUDA_DEVICE_MAX_COUNT; i++) {
            __atomic_store_n(&cuda_to_nvml_map_array[i], i, __ATOMIC_RELAXED);
        }
        __atomic_store_n(&nvml_map_reset_pending, 1, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_map_write_lock);
}

/* Whether CUDA_VISIBLE_DEVICES names a MIG device. It is a part of a GPU,
 * not a GPU NVML can find by UUID, so such a list keeps the old map. */
static int visible_devices_have_mig(void) {
    const char *s = getenv("CUDA_VISIBLE_DEVICES");

    while (s != NULL) {
        s += strspn(s, " ");
        if (strncmp(s, "MIG-", 4) == 0) {
            return 1;
        }
        s = strchr(s, ',');
        if (s != NULL) {
            s++;
        }
    }
    return 0;
}

/* Fills map with the NVML index of each visible CUDA device, found by the
 * UUID CUDA reports for it. The text of CUDA_VISIBLE_DEVICES is not used: it
 * may shorten a UUID, or end at an invalid entry. Returns 0 only if every
 * device was found, and leaves map as it is otherwise. */
static int map_devices_by_uuid(int map[CUDA_DEVICE_MAX_COUNT]) {
    int found[CUDA_DEVICE_MAX_COUNT];
    int count = 0;

    /* No libcuda: no device to ask. */
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGetCount) == NULL) {
        return -1;
    }
    /* CUDA can start first, so NVML may not be up yet. If it does not
     * start, the lookups below still find each CUDA UUID in the shared
     * table another process filled, so both charge the GPU to one slot. */
    nvmlInit();
    if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetCount, &count) != CUDA_SUCCESS ||
        count > CUDA_DEVICE_MAX_COUNT) {
        return -1;
    }
    for (int i = 0; i < count; i++) {
        found[i] = nvml_index_for_cuda_device(i);
        if (found[i] < 0) {
            return -1;
        }
    }
    for (int i = 0; i < count; i++) {
        map[i] = found[i];
    }
    return 0;
}

int parse_cuda_visible_env() {
    char *s = getenv("CUDA_VISIBLE_DEVICES");
    int count = 0;
    /* Build the map locally and publish it in one pass: this can run while
     * other threads charge memory through cuda_to_nvml_map(), and writing
     * identity first would expose it to them. */
    int map[CUDA_DEVICE_MAX_COUNT];
    for (int i = 0; i < CUDA_DEVICE_MAX_COUNT; i++) {
        map[i] = i;
    }

    int from_uuid = 0;
    /* CUDA lists the GPUs fastest first unless CUDA_DEVICE_ORDER is
     * PCI_BUS_ID, while NVML lists them in PCI order, so neither an unset
     * list nor its indexes give the NVML index: with two GPU models CUDA
     * device 0 can be NVML device 1. Processes sharing a region must charge
     * a GPU to the same slot however they select it, so every list is
     * matched by UUID. If the lookup fails, the map is built as before. */
    int unset = s == NULL || s[0] == '\0';
    if (!visible_devices_have_mig()) {
        /* The numbering of a process never changes, so keep a map that is
         * already built rather than risk losing it to a failed lookup. */
        if (__atomic_load_n(&g_map_from_uuid, __ATOMIC_ACQUIRE)) {
            return 0;
        }
        /* Try twice: the map is not built again once memory can be charged. */
        from_uuid = map_devices_by_uuid(map) == 0 || map_devices_by_uuid(map) == 0;
        if (!from_uuid && !unset) {
            LOG_WARN("Cannot find the GPUs CUDA_VISIBLE_DEVICES names by UUID");
        }
    }
    if (!from_uuid && need_cuda_virtualize()) {
        int numeric = 1;
        int shown = 0;
        if (CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGetCount) == NULL ||
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetCount, &shown) != CUDA_SUCCESS) {
            shown = CUDA_DEVICE_MAX_COUNT;
        }
        for (int i = 0; i < strlen(s); i++) {
            if ((s[i] == ',') || (i == 0)) {
                if (count >= CUDA_DEVICE_MAX_COUNT) {
                    LOG_ERROR("CUDA_VISIBLE_DEVICES exceeds max count");
                    break;
                }
                /* CUDA shows no device for this entry or any after it. */
                if (count == shown) {
                    break;
                }
                const char *entry = (i == 0) ? s : s + i + 1;
                char *end = NULL;
                long tmp = strtol(entry, &end, 10);
                /* An entry that is not a plain index (a GPU UUID, a MIG
                 * device) cannot be mapped here. */
                if (end == entry || (*end != ',' && *end != '\0') ||
                    tmp < 0 || tmp > INT_MAX) {
                    numeric = 0;
                    break;
                }
                /* An index >= CUDA_DEVICE_MAX_COUNT has no slot. */
                map[count] = (int)tmp;
                count++;
            }
        }
        if (!numeric) {
            /* The rest get the unused slots, so no two ordinals share one. */
            int used[CUDA_DEVICE_MAX_COUNT] = {0};
            for (int i = 0; i < count; i++) {
                if (map[i] < CUDA_DEVICE_MAX_COUNT) used[map[i]] = 1;
            }
            for (int i = count, next = 0; i < CUDA_DEVICE_MAX_COUNT; i++) {
                while (used[next]) next++;
                map[i] = next++;
            }
            LOG_WARN("CUDA_VISIBLE_DEVICES has a non-index entry; mapping only the entries before it");
        }
    }
    map_write_lock();
    for (int i = 0; i < CUDA_DEVICE_MAX_COUNT; i++) {
        __atomic_store_n(&cuda_to_nvml_map_array[i], map[i], __ATOMIC_RELAXED);
    }
    g_map_from_cuda_visible = 1;
    __atomic_store_n(&g_map_from_uuid, from_uuid, __ATOMIC_RELEASE);
    __atomic_store_n(&nvml_map_reset_pending, 0, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_map_write_lock);
    for (int i = 0; i < CUDA_DEVICE_MAX_COUNT; i++) {
        LOG_INFO("device %d -> %d",i,cuda_to_nvml_map(i));
    }
    LOG_INFO("get default cuda from %s", getenv("CUDA_VISIBLE_DEVICES"));
    return count;
}

int map_cuda_visible_devices() {
    parse_cuda_visible_env();
    return 0;
}

int getenvcount() {
    char *s = getenv("CUDA_VISIBLE_DEVICES");
    if ((s == NULL) || (strlen(s)==0)){
        return -1;
    }
    LOG_DEBUG("get from env %s",s);
    int i,count=0;
    for (i=0;i<strlen(s);i++){
        if (s[i]==',')
            count++;
    }
    return count+1;
}

int need_cuda_virtualize() {
    int count1 = -1;
    char *s = getenv("CUDA_VISIBLE_DEVICES");
    if ((s == NULL) || (strlen(s)==0)){
        return 0;
    }
    /* No libcuda: trust CUDA_VISIBLE_DEVICES. */
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGetCount) == NULL) {
        return 1;
    }
    int fromenv = getenvcount();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuDeviceGetCount,&count1);
    if (res != CUDA_SUCCESS) {
        return 1;
    }
    LOG_DEBUG("count1=%d",count1);
    /* CUDA stops at an entry it cannot use, so it may show fewer GPUs than listed. */
    if (fromenv >= count1) {
        return 1;
    }
    return 0;
}
