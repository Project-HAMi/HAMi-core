/* libvgpu/src/hami_core_export.c */
#include "include/hami_core_export.h"

#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "include/hostpid_broker.h"
#include "include/hostpid_fallback_lock.h"
#include "include/libcuda_hook.h"
#include "include/libvgpu.h"
#include "include/log_utils.h"
#include "allocator/allocator.h"
#include "multiprocess/multiprocess_memory_limit.h"
#include "multiprocess/multiprocess_utilization_watcher.h"

#define HAMI_EXPORT __attribute__((visibility("default")))

static pthread_mutex_t g_core_lock = PTHREAD_MUTEX_INITIALIZER;
/* CORE_PENDING until cuInit has run with a final answer. CORE_NO_DEVICE is
 * final too: the process sees no CUDA device (for example
 * CUDA_VISIBLE_DEVICES=-1), and calling cuInit again cannot change that. */
enum { CORE_PENDING = 0, CORE_READY = 1, CORE_NO_DEVICE = 2 };
static int g_core_ready = CORE_PENDING;

/* The limit queries can run on several threads, and the process may fork()
 * during initialization. A fork while a thread holds g_core_lock leaves the
 * child with a permanently locked mutex, and a child that inherits
 * CORE_READY would skip the re-initialization HAMi-core's own atfork
 * handler (childReinitPostInit) performs. Reset both in the child so it
 * initializes again from scratch. CORE_NO_DEVICE is kept: the child has the
 * same environment, and calling cuInit in a child whose parent got
 * CUDA_ERROR_NO_DEVICE crashes inside the driver. */
static void vk_probe_after_fork_child(void);
static void core_after_fork_child(void) {
    pthread_mutex_init(&g_core_lock, NULL);
    vk_probe_after_fork_child();
    if (__atomic_load_n(&g_core_ready, __ATOMIC_ACQUIRE) == CORE_READY) {
        __atomic_store_n(&g_core_ready, CORE_PENDING, __ATOMIC_RELEASE);
    }
}
static void register_atfork(void) {
    pthread_atfork(NULL, NULL, core_after_fork_child);
}

/* No libcuda: initialize through NVML. */
static int core_init_nocuda(void) {
    if (nvmlInit_v2() != NVML_SUCCESS) return CORE_PENDING;
    ensure_post_init();
    return CORE_READY;
}

static int core_state_result(int state) {
    if (state == CORE_READY) return 0;
    if (state == CORE_NO_DEVICE) return -2;
    return -1;
}

/* PID of the process whose slot was registered again but whose host PID is still
 * unknown, so a later call to the hook looks for it again. A fork child inherits
 * the value but has another PID, so it does not look. */
static int32_t g_restore_hostpid_pending_pid;
/* Two lookups of one process at once would see each other's buffers as growth. */
static pthread_mutex_t g_restore_hostpid_lock = PTHREAD_MUTEX_INITIALIZER;

/* A fork child inherits the lock as a parent thread held it, and that thread does not exist there. */
static void restore_hostpid_lock_after_fork_child(void) {
    pthread_mutex_init(&g_restore_hostpid_lock, NULL);
}
static void register_restore_hostpid_atfork(void) {
    pthread_atfork(NULL, NULL, restore_hostpid_lock_after_fork_child);
}

HAMI_EXPORT void hami_core_restore_hook(void) {
    static pthread_once_t atfork_once = PTHREAD_ONCE_INIT;
    int32_t self = (int32_t)getpid();
    int cancel_state;

    pthread_once(&atfork_once, register_restore_hostpid_atfork);
    /* A cancel between registering the slot and recording that the host PID is pending would lose the retry. */
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &cancel_state);
    if (reattach_proc_slot()) {
        __atomic_store_n(&g_restore_hostpid_pending_pid, self, __ATOMIC_RELEASE);
    }
    pthread_setcancelstate(cancel_state, NULL);
    /* Checked before locking too: a fork child can inherit the lock held by a thread that does not exist there. */
    if (__atomic_load_n(&g_restore_hostpid_pending_pid, __ATOMIC_ACQUIRE) != self) {
        return;
    }
    pthread_mutex_lock(&g_restore_hostpid_lock);
    pthread_cleanup_push((void (*)(void *))pthread_mutex_unlock, &g_restore_hostpid_lock);
    if (__atomic_load_n(&g_restore_hostpid_pending_pid, __ATOMIC_ACQUIRE) == self) {
        if (set_task_pid_by_growth() == NVML_SUCCESS) {
            __atomic_store_n(&g_restore_hostpid_pending_pid, 0, __ATOMIC_RELEASE);
        } else {
            LOG_WARN("Host PID of the restored process unknown, memory loaded by modules is not sampled; "
                     "calling the hook again retries");
        }
    }
    pthread_cleanup_pop(1);
}

HAMI_EXPORT int hami_core_init(void) {
    int state = __atomic_load_n(&g_core_ready, __ATOMIC_ACQUIRE);
    if (state != CORE_PENDING) return core_state_result(state);
    static pthread_once_t atfork_once = PTHREAD_ONCE_INIT;
    pthread_once(&atfork_once, register_atfork);
    /* Retry until cuInit succeeds: a failed cuInit returns before postInit
     * builds the NVML-to-CUDA map, so marking it done after a failure would
     * leave that map empty for the rest of the process. The exception is
     * CUDA_ERROR_NO_DEVICE, which is final, so it is recorded and not
     * retried on every call. cuInit can be
     * canceled mid-call (driver admission wait); unlock through a cleanup
     * handler so a cancellation does not leave g_core_lock held forever. */
    pthread_mutex_lock(&g_core_lock);
    pthread_cleanup_push((void (*)(void *))pthread_mutex_unlock, &g_core_lock);
    if (g_core_ready == CORE_PENDING && !cuda_driver_loaded()) {
        __atomic_store_n(&g_core_ready, core_init_nocuda(), __ATOMIC_RELEASE);
    } else if (g_core_ready == CORE_PENDING) {
        CUresult res = cuInit(0);
        if (res == CUDA_SUCCESS) {
            __atomic_store_n(&g_core_ready, CORE_READY, __ATOMIC_RELEASE);
        } else if (res == CUDA_ERROR_NO_DEVICE) {
            __atomic_store_n(&g_core_ready, CORE_NO_DEVICE, __ATOMIC_RELEASE);
        }
    }
    pthread_cleanup_pop(1);  /* unlocks g_core_lock */
    return core_state_result(__atomic_load_n(&g_core_ready, __ATOMIC_ACQUIRE));
}

HAMI_EXPORT int hami_core_reserve_memory(int dev, size_t size) {
    hami_core_init();
    return reserve_device_memory((CUdevice)dev, size);
}

HAMI_EXPORT void hami_core_release_memory(int dev, size_t size) {
    release_device_memory((CUdevice)dev, size);
}

HAMI_EXPORT void hami_core_get_memory_usage(int dev, uint64_t *pod_total,
                                           uint64_t *self_total) {
    hami_core_init();
    /* Same device index the cuMemGetInfo hook uses for the pod total. Both
     * values come from one pass over the process slots; a process that has
     * charged nothing yet has no slot, and its usage is 0. */
    uint64_t self = 0;
    *pod_total = get_current_device_memory_usage_with_self(cuda_to_nvml_map((unsigned int)dev), &self);
    *self_total = self;
}

HAMI_EXPORT void hami_core_set_reclaim_hook(void (*hook)(void)) {
    allocator_set_reclaim_hook(hook);
}

HAMI_EXPORT void hami_core_memory_op_enter(void) {
    memory_op_enter();
}

HAMI_EXPORT void hami_core_memory_op_leave(void) {
    memory_op_leave();
}

HAMI_EXPORT uint64_t hami_core_get_memory_limit(int dev) {
    hami_core_init();
    return get_current_device_memory_limit(dev);
}

extern int pidfound;
void ensure_post_init(void);

/* Host PID of a Vulkan-only process: the PID NVML newly lists across vkCreateDevice. */
static void format_cuda_uuid(const CUuuid *u, char out[48]);
static int nocuda_nvml_to_cuda(unsigned int nvml_index);
static pthread_mutex_t g_vk_probe_lock = PTHREAD_MUTEX_INITIALIZER;
/* Set while this thread holds g_vk_probe_lock, with cancellation off until _end. */
static __thread int t_vk_probe_locked, t_vk_cancel_state;
static nvmlProcessInfo_v1_t g_vk_before[SHARED_REGION_MAX_PROCESS_NUM];
static unsigned int g_vk_n_before;
static nvmlDevice_t g_vk_probe_dev;
static int g_vk_probing;
static int g_vk_postinit_locked;
static int g_vk_fallback_locked;
/* This process held a context on the GPU before vkCreateDevice, so NVML listed it already. */
static int g_vk_listed;
/* Bit per CUDA ordinal with a Vulkan device of this process; _end sets it under g_vk_probe_lock. */
static uint32_t g_vk_devs;

/* The child has no thread inside a probe. */
static void vk_probe_after_fork_child(void) {
    pthread_mutex_init(&g_vk_probe_lock, NULL);
    t_vk_probe_locked = 0;
    g_vk_probing = 0;
    g_vk_postinit_locked = 0;
    g_vk_fallback_locked = 0;
    g_vk_listed = 0;
    g_vk_devs = 0;
}

/* NVML lists host PIDs: our own PID is one only in the initial PID namespace. */
static int in_init_pid_ns(void) {
    char ns[32];
    ssize_t len = readlink("/proc/self/ns/pid", ns, sizeof(ns) - 1);
    if (len <= 0) return 0;
    ns[len] = '\0';
    return strcmp(ns, "pid:[4026531836]") == 0;  /* PROC_PID_INIT_INO */
}

static int own_pid_listed(const nvmlProcessInfo_v1_t *list, unsigned int n) {
    if (!in_init_pid_ns()) return 0;
    for (unsigned int i = 0; i < n; i++) {
        if (list[i].pid == (unsigned int)getpid()) return 1;
    }
    return 0;
}

/* As on the CUDA path, an enabled broker names the host PID. */
static int host_pid_from_broker(void) {
    pid_t hostpid = 0;
    if (!hostpid_broker_enabled(getenv("LIBVGPU_HOSTPID_BROKER")) ||
        hostpid_broker_query_trusted(HOSTPID_BROKER_SOCKET_PATH, &hostpid) != 0 ||
        set_host_pid(hostpid) != 0)
        return 0;
    LOG_INFO("hostPid=%d from broker", hostpid);
    __atomic_store_n(&pidfound, 1, __ATOMIC_RELEASE);
    return 1;
}

static int vk_nvml_device(int dev, nvmlDevice_t *out) {
    CUdevice cu;
    CUuuid uuid;
    char s[48];
    if (!cuda_driver_loaded()) {
        /* No libcuda: the NVML index CUDA_VISIBLE_DEVICES maps to `dev`. */
        unsigned int n = 0;
        if (nvmlDeviceGetCount_v2(&n) != NVML_SUCCESS) return -1;
        for (unsigned int i = 0; i < n; i++) {
            if (nocuda_nvml_to_cuda(i) == dev)
                return nvmlDeviceGetHandleByIndex_v2(i, out) == NVML_SUCCESS ? 0 : -1;
        }
        return -1;
    }
    if (cuDeviceGet(&cu, dev) != CUDA_SUCCESS || cuDeviceGetUuid(&uuid, cu) != CUDA_SUCCESS)
        return -1;
    format_cuda_uuid(&uuid, s);
    return nvmlDeviceGetHandleByUUID(s, out) == NVML_SUCCESS ? 0 : -1;
}

/* A failed query counts as a context: no PID is better than someone else's. */
static int has_cuda_context(int dev) {
    CUdevice cu;
    unsigned int flags = 0;
    int active = 0;
    if (!cuda_driver_loaded()) return 0;
    if (cuDeviceGet(&cu, dev) != CUDA_SUCCESS || cuDevicePrimaryCtxGetState(cu, &flags, &active) != CUDA_SUCCESS)
        return 1;
    return active || created_context_on(cu);
}

static int own_pid_on(int dev) {
    nvmlDevice_t nd;
    nvmlProcessInfo_v1_t list[SHARED_REGION_MAX_PROCESS_NUM];
    unsigned int n = SHARED_REGION_MAX_PROCESS_NUM;
    return in_init_pid_ns() && vk_nvml_device(dev, &nd) == 0 &&
           nvmlDeviceGetComputeRunningProcesses(nd, &n, list) == NVML_SUCCESS && own_pid_listed(list, n);
}

/* After vkCreateDevice: the broker, or our own PID if NVML lists it on a GPU in `devs`. */
static void find_host_pid_late(uint32_t devs) {
    if (__atomic_load_n(&pidfound, __ATOMIC_ACQUIRE) == 1 || host_pid_from_broker()) return;
    for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
        if ((devs & (1u << dev)) && own_pid_on(dev) && set_host_pid((int)getpid()) == 0) {
            LOG_INFO("hostPid=%d: own pid is listed", getpid());
            __atomic_store_n(&pidfound, 1, __ATOMIC_RELEASE);
            return;
        }
    }
}

/* The watcher's retry while the host PID is unknown: the broker or NVML may answer now. */
static void vk_retry_host_pid(void) {
    uint32_t devs = __atomic_load_n(&g_vk_devs, __ATOMIC_ACQUIRE);
    int cancel_state;
    if (!devs) return;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &cancel_state);
    if (pthread_mutex_trylock(&g_vk_probe_lock) == 0) {
        find_host_pid_late(devs);
        pthread_mutex_unlock(&g_vk_probe_lock);
    }
    pthread_setcancelstate(cancel_state, NULL);
}

static int vk_has_device(int dev) {
    return dev >= 0 && dev < CUDA_DEVICE_MAX_COUNT && (__atomic_load_n(&g_vk_devs, __ATOMIC_ACQUIRE) & (1u << dev));
}

static void vk_mark_device(int dev) {
    if (dev >= 0 && dev < CUDA_DEVICE_MAX_COUNT) __atomic_or_fetch(&g_vk_devs, 1u << dev, __ATOMIC_RELEASE);
}

/* As on the CUDA path: when the broker does not answer, the node-wide lock
 * keeps probes in other pods from running at the same time. A CUDA thread of
 * this process may hold it: wait for its probe to end. */
static int vk_lock_fallback(void) {
    struct timespec deadline;
    if (hostpid_fallback_lock_deadline_after_ms(&deadline, HOSTPID_FALLBACK_LOCK_TIMEOUT_MS) == 0 &&
        hostpid_fallback_lock_wait_until(&deadline) == 0)
        return 1;
    LOG_WARN("host pid from vkCreateDevice: fallback lock failed, not probing: %s", strerror(errno));
    return 0;
}

static void vk_unlock_probe(void) {
    if (g_vk_postinit_locked) unlock_postinit();
    g_vk_postinit_locked = 0;
    if (g_vk_fallback_locked && hostpid_fallback_lock_release() != 0)
        LOG_ERROR("Failed to release host PID fallback lock: %s", strerror(errno));
    g_vk_fallback_locked = 0;
}

static void vk_device_ready(void) {
    watcher_set_hostpid_retry(vk_retry_host_pid);
    init_utilization_watcher();
}

HAMI_EXPORT void hami_core_vk_create_device_begin(int dev) {
    if (hami_core_init() != 0 || dev < 0) return;
    ensure_post_init();
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &t_vk_cancel_state);
    pthread_mutex_lock(&g_vk_probe_lock);
    t_vk_probe_locked = 1;
    g_vk_probing = 0;
    g_vk_listed = 0;
    if (__atomic_load_n(&pidfound, __ATOMIC_ACQUIRE) == 1) return;  /* unlocked in _end */
    if (host_pid_from_broker() || vk_nvml_device(dev, &g_vk_probe_dev) != 0) return;
    /* A device made here earlier already lists us: no PID can be taken, so wait for no lock. */
    if (vk_has_device(dev) && !in_init_pid_ns()) {
        LOG_WARN("host pid from vkCreateDevice: already listed in a PID namespace, not probing");
        return;
    }
    /* Taken before anything else: a CUDA thread of this process may be probing under them. */
    if (hostpid_broker_enabled(getenv("LIBVGPU_HOSTPID_BROKER"))) {
        g_vk_fallback_locked = vk_lock_fallback();
        if (!g_vk_fallback_locked) return;
    }
    /* Without the node-wide lock another PID could be taken, so skip as the CUDA path does. */
    g_vk_postinit_locked = lock_postinit();
    if (!g_vk_postinit_locked) {
        LOG_WARN("host pid from vkCreateDevice: postinit lock failed, not probing");
        vk_unlock_probe();
        return;
    }
    if (__atomic_load_n(&pidfound, __ATOMIC_ACQUIRE) == 1) {
        vk_unlock_probe();
        return;
    }
    /* Already listed: a PID new across the call is someone else's, so only our own PID can be taken. */
    g_vk_listed = vk_has_device(dev) || has_cuda_context(dev);
    if (g_vk_listed && !in_init_pid_ns()) {
        LOG_WARN("host pid from vkCreateDevice: already listed in a PID namespace, not probing");
        vk_unlock_probe();
        return;
    }
    g_vk_n_before = SHARED_REGION_MAX_PROCESS_NUM;
    if (nvmlDeviceGetComputeRunningProcesses(g_vk_probe_dev, &g_vk_n_before, g_vk_before) != NVML_SUCCESS) {
        vk_unlock_probe();
        return;
    }
    g_vk_probing = 1;
}

HAMI_EXPORT void hami_core_vk_create_device_end(int dev, int created) {
    if (!t_vk_probe_locked) return;
    t_vk_probe_locked = 0;
    if (g_vk_probing) {
        nvmlProcessInfo_v1_t after[SHARED_REGION_MAX_PROCESS_NUM];
        unsigned int n_after = 0, found = 0, n_new = 0;
        if (created) {
            n_after = SHARED_REGION_MAX_PROCESS_NUM;
            /* Only a successful query fills the list. */
            if (nvmlDeviceGetComputeRunningProcesses(g_vk_probe_dev, &n_after, after) != NVML_SUCCESS)
                n_after = 0;
        }
        for (unsigned int i = 0; i < n_after; i++) {
            int seen = 0;
            for (unsigned int j = 0; j < g_vk_n_before && !seen; j++)
                seen = after[i].pid == g_vk_before[j].pid;
            if (!seen) {
                found = after[i].pid;
                n_new++;
            }
        }
        /* Our own PID wins: a CUDA-first process (Isaac Sim) is listed before vkCreateDevice. */
        if (own_pid_listed(after, n_after)) {
            found = (unsigned int)getpid();
            n_new = 1;
            LOG_INFO("host pid from vkCreateDevice: own pid %u is listed", found);
        } else if (g_vk_listed) {
            n_new = 0;
        }
        if (n_new == 1 && set_host_pid((int)found) == 0) {
            LOG_INFO("hostPid=%u from vkCreateDevice", found);
            __atomic_store_n(&pidfound, 1, __ATOMIC_RELEASE);
        } else if (created) {
            LOG_WARN("host pid from vkCreateDevice: %u new processes, not set", n_new);
        }
        vk_unlock_probe();
        g_vk_probing = 0;
    }
    if (created) vk_mark_device(dev);  /* under the lock, so the next _begin sees it */
    pthread_mutex_unlock(&g_vk_probe_lock);
    pthread_setcancelstate(t_vk_cancel_state, NULL);
    if (created) vk_device_ready();
}

HAMI_EXPORT void hami_core_vk_device_resolved(int dev) {
    if (hami_core_init() != 0 || dev < 0) return;
    ensure_post_init();
    int cancel_state;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &cancel_state);
    pthread_mutex_lock(&g_vk_probe_lock);
    vk_mark_device(dev);
    find_host_pid_late(dev < CUDA_DEVICE_MAX_COUNT ? 1u << dev : 0);
    pthread_mutex_unlock(&g_vk_probe_lock);
    pthread_setcancelstate(cancel_state, NULL);
    vk_device_ready();
}

HAMI_EXPORT uint32_t hami_core_vk_submit_delay_us(int dev) {
    /* A group member first seen here gets the host PID retry too. */
    if (dev >= 0 && !vk_has_device(dev)) {
        vk_mark_device(dev);
        watcher_set_hostpid_retry(vk_retry_host_pid);
    }
    init_utilization_watcher();  /* retries a failed start */
    return vk_submit_delay_us(dev);
}

/* Formats a CUDA device UUID the way NVML prints one. */
static void format_cuda_uuid(const CUuuid *u, char out[48]) {
    const unsigned char *b = (const unsigned char *)u->bytes;
    snprintf(out, 48,
             "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-"
             "%02x%02x%02x%02x%02x%02x",
             b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
             b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
}

/* CUDA ordinal from CUDA_VISIBLE_DEVICES without libcuda. UUID, MIG and
 * indices past CUDA_DEVICE_MAX_COUNT stay untracked (-1). */
static int nocuda_nvml_to_cuda(unsigned int nvml_index) {
    unsigned int nvml_count = 0;
    if (nvmlDeviceGetCount_v2(&nvml_count) != NVML_SUCCESS) return -2;
    if (nvml_index >= nvml_count || nvml_index >= CUDA_DEVICE_MAX_COUNT) return -1;
    const char *p = getenv("CUDA_VISIBLE_DEVICES");
    if (p == NULL) return (int)nvml_index;
    for (int cuda = 0; *p != '\0' && cuda < CUDA_DEVICE_MAX_COUNT; cuda++) {
        if (strncmp(p, "GPU-", 4) == 0 || strncmp(p, "MIG-", 4) == 0) return -1;
        char *end;
        int64_t v = strtol(p, &end, 10);
        if (end == p || (*end != ',' && *end != '\0') ||
            v < 0 || v >= nvml_count) {
            break;
        }
        if ((unsigned int)v == nvml_index) return cuda;
        p = *end == ',' ? end + 1 : end;
    }
    return -1;
}

HAMI_EXPORT int hami_core_nvml_to_cuda(unsigned int nvml_index) {
    /* The limit slots are valid only after a successful cuInit. With no
     * CUDA device at all, no device can match: report a miss, not a
     * transient failure, so the caller does not retry forever. */
    int init = hami_core_init();
    if (init == -2) return -1;
    if (init != 0) return -2;
    if (!cuda_driver_loaded()) return nocuda_nvml_to_cuda(nvml_index);

    /* Match the device by UUID, not by enumeration index. NVML and CUDA may
     * enumerate GPUs in different orders, and CUDA_VISIBLE_DEVICES may hold
     * UUIDs or end at an invalid entry, so an index map parsed from it can
     * pick the wrong ordinal. This also never reads the shared
     * cuda_to_nvml_map_array, which nvml_preInit() resets without a lock.
     * A failed driver query returns -2 (not known yet); -1 is returned only
     * for a device confirmed not visible to CUDA. */
    unsigned int nvml_count = 0;
    if (nvmlDeviceGetCount_v2(&nvml_count) != NVML_SUCCESS) return -2;
    if (nvml_index >= nvml_count) return -1;

    nvmlDevice_t nvml_dev;
    char nvml_uuid[NVML_DEVICE_UUID_V2_BUFFER_SIZE];
    if (nvmlDeviceGetHandleByIndex_v2(nvml_index, &nvml_dev) != NVML_SUCCESS ||
        nvmlDeviceGetUUID(nvml_dev, nvml_uuid, sizeof(nvml_uuid)) != NVML_SUCCESS) {
        return -2;
    }

    int visible = 0;
    if (cuDeviceGetCount(&visible) != CUDA_SUCCESS) return -2;
    for (int i = 0; i < visible; i++) {
        CUdevice dev;
        CUuuid uuid;
        char cuda_uuid[48];
        if (cuDeviceGet(&dev, i) != CUDA_SUCCESS ||
            cuDeviceGetUuid(&uuid, dev) != CUDA_SUCCESS) {
            return -2;
        }
        format_cuda_uuid(&uuid, cuda_uuid);
        if (strcmp(cuda_uuid, nvml_uuid) == 0) return i;
    }
    return -1;
}

HAMI_EXPORT int hami_core_cuda_index_for_uuid(const uint8_t uuid[16]) {
    /* cuInit first: it loads the NVML override that ensure_device_uuid_table()
     * needs and installs the reordered CUDA->NVML map. */
    int init = hami_core_init();
    if (init == -2) return -1;   /* no CUDA device: a clean miss, not transient */
    if (init != 0) return -2;
    int nvml = nvml_index_for_device_uuid(uuid);
    if (nvml < 0) return nvml;   /* -1 no match, -2 not ready */
    return hami_core_nvml_to_cuda((unsigned int)nvml);
}

HAMI_EXPORT int hami_core_device_count(void) {
    int init = hami_core_init();
    if (init == -2) return -1;   /* no CUDA device: a clean miss for the zero-UUID path */
    if (init != 0) return -2;
    return shared_region_device_count();
}
