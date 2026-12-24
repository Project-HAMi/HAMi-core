/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * GPU-free tests for the vkCreateDevice host PID probe (#461).
 */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "hami_core_export.c"  // NOLINT(build/include)
#include "include/libcuda_hook.h"
#include "include/libvgpu.h"
#include "multiprocess/multiprocess_memory_limit.h"

int pidfound;

static int g_cuda_loaded = 1;
int cuda_driver_loaded(void) { return g_cuda_loaded; }
nvmlReturn_t nvmlInit_v2(void) { return NVML_SUCCESS; }
CUresult cuInit(unsigned int flags) {
    (void)flags;
    return CUDA_SUCCESS;
}
CUresult cuDeviceGet(CUdevice *device, int ordinal) {
    *device = ordinal;
    return CUDA_SUCCESS;
}
CUresult cuDeviceGetUuid(CUuuid *uuid, CUdevice dev) {
    memset(uuid, 0, sizeof(*uuid));
    uuid->bytes[0] = (char)(0x10 + dev);
    return CUDA_SUCCESS;
}

/* Contexts this process holds on the GPU, which put it in NVML's list. */
static int g_primary_active, g_created_on;
static CUresult g_state_result;
CUresult cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int *flags, int *active) {
    (void)dev;
    *flags = 0;
    *active = g_primary_active;
    return g_state_result;
}
int created_context_on(int dev) {
    (void)dev;
    return g_created_on;
}

static int g_index_asked;
nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int *count) {
    *count = 2;
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int index, nvmlDevice_t *device) {
    g_index_asked = (int)index;
    *device = (nvmlDevice_t)0x5678;
    return NVML_SUCCESS;
}

static char g_uuid_asked[96];
nvmlReturn_t nvmlDeviceGetHandleByUUID(const char *uuid, nvmlDevice_t *device) {
    snprintf(g_uuid_asked, sizeof(g_uuid_asked), "%s", uuid);
    *device = (nvmlDevice_t)0x1234;
    return NVML_SUCCESS;
}

/* NVML's process list: the first query answers g_before, the second g_after. */
static unsigned int g_before[4], g_n_before, g_after[4], g_n_after;
static nvmlReturn_t g_before_result, g_after_result;
static int g_queries;
nvmlReturn_t nvmlDeviceGetComputeRunningProcesses(nvmlDevice_t device, unsigned int *count,
                                                  nvmlProcessInfo_v1_t *infos) {
    const unsigned int *pids = g_queries == 0 ? g_before : g_after;
    unsigned int n = g_queries == 0 ? g_n_before : g_n_after;
    nvmlReturn_t result = g_queries == 0 ? g_before_result : g_after_result;
    (void)device;
    g_queries++;
    for (unsigned int i = 0; i < n; i++) infos[i].pid = pids[i];
    *count = n;
    return result;
}

void ensure_post_init(void) {}
/* Lock order: F/f take and release the node-wide lock, P/p the postinit lock. */
static char g_order[16];
static void note(char c) {
    size_t n = strlen(g_order);
    if (n + 1 < sizeof(g_order)) {
        g_order[n] = c;
        g_order[n + 1] = 0;
    }
}
static int g_postinit_locks, g_postinit_unlocks, g_lock_result, g_found_while_waiting;
int lock_postinit(void) {
    g_postinit_locks++;
    note('P');
    /* A CUDA thread of this process found it while this waited for the lock. */
    if (g_found_while_waiting) pidfound = 1;
    return g_lock_result;
}
void unlock_postinit(void) {
    g_postinit_unlocks++;
    note('p');
}
static int g_fallback_result, g_fallback_errno, g_fallback_busy;
int hostpid_fallback_lock_deadline_after_ms(struct timespec *deadline, unsigned int timeout_ms) {
    (void)timeout_ms;
    memset(deadline, 0, sizeof(*deadline));
    return 0;
}
int hostpid_fallback_lock_acquire_until(const struct timespec *deadline) {
    (void)deadline;
    note('F');
    /* Busy: another thread of this process holds it. */
    if (g_fallback_busy > 0) {
        g_fallback_busy--;
        errno = EDEADLK;
        return -1;
    }
    if (g_fallback_result != 0) errno = g_fallback_errno;
    return g_fallback_result;
}
int hostpid_fallback_lock_release(void) {
    note('f');
    return 0;
}
int hostpid_fallback_lock_held_by_this_thread(void) { return 0; }
static int g_host_pid, g_set_calls;
int set_host_pid(int hostpid) {
    g_host_pid = hostpid;
    g_set_calls++;
    return 0;
}
static int g_watcher_starts;
void init_utilization_watcher(void) { g_watcher_starts++; }
static int g_broker_on, g_broker_pid, g_broker_asks;
int hostpid_broker_enabled(const char *value) {
    (void)value;
    return g_broker_on;
}
int hostpid_broker_query_trusted(const char *socket_path, pid_t *host_pid) {
    (void)socket_path;
    g_broker_asks++;
    *host_pid = g_broker_pid;
    return g_broker_pid > 0 ? 0 : -1;
}
static const char *g_pid_ns;
ssize_t readlink(const char *path, char *buf, size_t size) {
    size_t n = strlen(g_pid_ns);
    if (strcmp(path, "/proc/self/ns/pid") != 0 || n > size) return -1;
    memcpy(buf, g_pid_ns, n);
    return (ssize_t)n;
}
uint32_t vk_submit_delay_us(int device_id) { return (uint32_t)device_id; }
static void (*g_retry)(void);
void watcher_set_hostpid_retry(void (*retry)(void)) { g_retry = retry; }

static int failures;

static void check(int ok, const char *what) {
    printf("%-4s %s\n", ok ? "OK" : "FAIL", what);
    if (!ok) {
        failures++;
    }
}

static void reset(void) {
    pidfound = 0;
    g_n_before = g_n_after = 0;
    g_before_result = g_after_result = NVML_SUCCESS;
    g_queries = g_postinit_locks = g_postinit_unlocks = 0;
    g_lock_result = 1;
    g_found_while_waiting = 0;
    g_order[0] = 0;
    g_fallback_result = g_fallback_busy = 0;
    g_fallback_errno = EACCES;
    g_host_pid = g_set_calls = g_watcher_starts = 0;
    g_uuid_asked[0] = 0;
    g_pid_ns = "pid:[4026531836]";
    g_broker_on = g_broker_pid = g_broker_asks = 0;
    g_primary_active = g_created_on = 0;
    vk_probe_after_fork_child();  /* no Vulkan device of ours yet */
    g_cuda_loaded = 1;
    g_index_asked = -1;
    g_state_result = CUDA_SUCCESS;
}

static void probe(int dev, int created) {
    hami_core_vk_create_device_begin(dev);
    hami_core_vk_create_device_end(dev, created);
}

static void *probe_thread(void *arg) {
    hami_core_vk_create_device_begin(0);
    __atomic_store_n((int *)arg, 1, __ATOMIC_RELEASE);
    hami_core_vk_create_device_end(0, 1);
    return NULL;
}

/* Cancelled inside a probe: the cancel waits for _end. */
static int g_cancel_go;
static void *cancelled_thread(void *arg) {
    struct timespec poll = {.tv_sec = 0, .tv_nsec = 1000 * 1000};
    hami_core_vk_create_device_begin(0);
    __atomic_store_n((int *)arg, 1, __ATOMIC_RELEASE);
    while (!__atomic_load_n(&g_cancel_go, __ATOMIC_ACQUIRE)) nanosleep(&poll, NULL);
    hami_core_vk_create_device_end(0, 1);
    for (;;) nanosleep(&poll, NULL);
    return NULL;
}

/* Holds a probe open until *arg is set. */
static int g_hold_entered;
static void *hold_thread(void *arg) {
    struct timespec poll = {.tv_sec = 0, .tv_nsec = 1000 * 1000};
    hami_core_vk_create_device_begin(0);
    __atomic_store_n(&g_hold_entered, 1, __ATOMIC_RELEASE);
    while (!__atomic_load_n((int *)arg, __ATOMIC_ACQUIRE)) nanosleep(&poll, NULL);
    hami_core_vk_create_device_end(0, 1);
    return NULL;
}

int main(void) {
    const unsigned int self = (unsigned int)getpid();

    reset();
    g_n_before = 1;
    g_before[0] = 100;
    g_n_after = 2;
    g_after[0] = 100;
    g_after[1] = 4242;
    probe(1, 1);
    check(strncmp(g_uuid_asked, "GPU-11000000-", 13) == 0, "NVML is asked about the device's GPU");
    check(g_host_pid == 4242 && pidfound == 1, "the PID that appears in vkCreateDevice is the host PID");
    check(g_watcher_starts == 1, "the watcher starts once the device exists");
    check(g_postinit_locks == 1 && g_postinit_unlocks == 1, "the postinit lock is released");

    reset();
    g_n_before = g_n_after = 1;
    g_before[0] = g_after[0] = self;
    probe(0, 1);
    check(g_host_pid == (int)self && pidfound == 1, "already listed (CUDA first): our own PID");

    reset();
    g_n_before = 1;
    g_before[0] = self;
    g_n_after = 2;
    g_after[0] = self;
    g_after[1] = 4242;
    probe(0, 1);
    check(g_host_pid == (int)self && g_set_calls == 1, "our own PID wins over a process that starts meanwhile");

    /* In a PID namespace our PID can match an unrelated host process. */
    reset();
    g_pid_ns = "pid:[4026532123]";
    g_n_before = 1;
    g_before[0] = self;
    g_n_after = 2;
    g_after[0] = self;
    g_after[1] = 4242;
    probe(0, 1);
    check(g_host_pid == 4242, "in a PID namespace our own PID is not taken from NVML");

    /* Already listed under a host PID we cannot see: the new PID belongs to someone else. */
    for (int kind = 0; kind < 3; kind++) {
        static const char *const what[] = {
            "a process with a Vulkan device on the GPU takes no new PID in a PID namespace",
            "a process with a CUDA primary context takes no new PID in a PID namespace",
            "a process with a context from cuCtxCreate takes no new PID in a PID namespace"};
        reset();
        g_pid_ns = "pid:[4026532123]";
        g_vk_devs = kind == 0 ? 1u : 0;
        g_primary_active = kind == 1;
        g_created_on = kind == 2;
        g_n_before = 1;
        g_before[0] = 500;
        g_n_after = 2;
        g_after[0] = 500;
        g_after[1] = 4242;
        probe(0, 1);
        check(g_set_calls == 0 && pidfound == 0 && g_queries == 0 && g_postinit_locks == g_postinit_unlocks,
              what[kind]);
    }

    /* A device made here earlier already lists us: no lock is worth waiting for. */
    reset();
    g_pid_ns = "pid:[4026532123]";
    g_broker_on = 1;
    g_vk_devs = 1u;
    probe(0, 1);
    check(g_order[0] == 0 && g_queries == 0 && g_set_calls == 0,
          "a process with a Vulkan device on the GPU takes no lock in a PID namespace");

    /* A CUDA thread of this process may be probing: wait for it before creating the device. */
    reset();
    g_pid_ns = "pid:[4026532123]";
    g_broker_on = 1;
    g_primary_active = 1;
    probe(0, 1);
    check(strcmp(g_order, "FPpf") == 0 && g_queries == 0,
          "an already listed process waits for the locks before vkCreateDevice");

    reset();
    g_pid_ns = "pid:[4026532123]";
    g_state_result = CUDA_ERROR_INVALID_CONTEXT;
    g_n_before = 1;
    g_before[0] = 500;
    g_n_after = 2;
    g_after[0] = 500;
    g_after[1] = 4242;
    probe(0, 1);
    check(g_set_calls == 0 && pidfound == 0, "an unknown CUDA context state takes no new PID in a PID namespace");

    reset();
    g_pid_ns = "pid:[4026532123]";
    g_cuda_loaded = 0;
    g_state_result = CUDA_ERROR_NOT_INITIALIZED;
    g_n_after = 1;
    g_after[0] = 4242;
    probe(0, 1);
    check(g_host_pid == 4242 && pidfound == 1, "without libcuda no CUDA context can hold the GPU");

    /* A device created earlier lists us, even when its probe found no PID. */
    reset();
    g_after_result = NVML_ERROR_UNKNOWN;
    probe(0, 1);
    g_after_result = NVML_SUCCESS;
    g_pid_ns = "pid:[4026532123]";
    g_queries = 0;
    g_n_before = 1;
    g_before[0] = 500;
    g_n_after = 2;
    g_after[0] = 500;
    g_after[1] = 4242;
    probe(0, 1);
    check(g_set_calls == 0 && pidfound == 0, "a second vkCreateDevice on the GPU takes no new PID in a PID namespace");

    reset();
    g_vk_devs = 1;
    g_n_before = 1;
    g_before[0] = 500;
    g_n_after = 2;
    g_after[0] = 500;
    g_after[1] = 4242;
    probe(0, 1);
    check(g_set_calls == 0 && pidfound == 0, "already listed without our own PID: a new PID is not taken");

    reset();
    g_vk_devs = 1;
    g_n_before = 1;
    g_before[0] = self;
    g_n_after = 2;
    g_after[0] = self;
    g_after[1] = 4242;
    probe(0, 1);
    check(g_host_pid == (int)self && pidfound == 1, "already listed in the initial PID namespace: our own PID");

    /* Without libcuda, CUDA_VISIBLE_DEVICES names the GPU. */
    reset();
    g_cuda_loaded = 0;
    setenv("CUDA_VISIBLE_DEVICES", "1,0", 1);
    g_n_after = 1;
    g_after[0] = 4242;
    probe(0, 1);
    unsetenv("CUDA_VISIBLE_DEVICES");
    check(g_index_asked == 1 && g_uuid_asked[0] == 0 && g_host_pid == 4242,
          "without libcuda NVML finds the GPU from CUDA_VISIBLE_DEVICES");

    reset();
    g_n_after = 2;
    g_after[0] = 7;
    g_after[1] = 8;
    probe(0, 1);
    check(g_set_calls == 0 && pidfound == 0, "two new PIDs: no host PID");
    check(g_watcher_starts == 1, "the watcher still starts");

    reset();
    g_n_before = 1;
    g_before[0] = self;
    probe(0, 0);
    check(g_set_calls == 0 && g_queries == 1, "a failed vkCreateDevice sets nothing");
    check(g_watcher_starts == 0, "a failed vkCreateDevice starts no watcher");
    check(g_postinit_locks == g_postinit_unlocks, "the postinit lock is released after a failure");

    /* Whatever a failed query left in the buffer is not a process list. */
    reset();
    g_after_result = NVML_ERROR_INSUFFICIENT_SIZE;
    g_n_after = 1;
    g_after[0] = self;
    probe(0, 1);
    check(g_set_calls == 0 && pidfound == 0, "a failed query after vkCreateDevice sets nothing");

    reset();
    g_before_result = NVML_ERROR_UNKNOWN;
    probe(0, 1);
    check(g_queries == 1 && g_set_calls == 0, "a failed query before vkCreateDevice skips the probe");
    check(g_postinit_locks == 1 && g_postinit_unlocks == 1, "the postinit lock is released when skipping");

    reset();
    g_lock_result = 0;
    g_n_after = 1;
    g_after[0] = 4242;
    probe(0, 1);
    check(g_queries == 0 && g_set_calls == 0 && pidfound == 0, "no probe without the postinit lock");
    check(g_postinit_unlocks == 0, "a lock not taken is not released");
    check(g_watcher_starts == 1, "the watcher still starts without the postinit lock");

    reset();
    pidfound = 1;
    probe(0, 1);
    check(g_queries == 0 && g_postinit_locks == 0, "a known host PID is not probed again");
    check(g_watcher_starts == 1, "the watcher still starts with a known host PID");

    /* A device resolved after vkCreateDevice: only our own PID is taken. */
    reset();
    g_n_before = 2;
    g_before[0] = 4242;
    g_before[1] = self;
    hami_core_vk_device_resolved(0);
    check(g_host_pid == (int)self && pidfound == 1, "a device resolved late takes our own listed PID");
    check(g_watcher_starts == 1, "a device resolved late starts the watcher");

    reset();
    g_n_before = 1;
    g_before[0] = 4242;
    hami_core_vk_device_resolved(0);
    check(g_set_calls == 0 && pidfound == 0, "a device resolved late takes no other PID");

    reset();
    g_pid_ns = "pid:[4026532123]";
    g_n_before = 1;
    g_before[0] = self;
    hami_core_vk_device_resolved(0);
    check(g_set_calls == 0 && pidfound == 0, "a device resolved late in a PID namespace takes no PID");

    reset();
    g_pid_ns = "pid:[4026532123]";
    g_broker_on = 1;
    g_broker_pid = 5150;
    hami_core_vk_device_resolved(0);
    check(g_host_pid == 5150 && pidfound == 1, "a device resolved late asks the broker");

    reset();
    g_broker_on = 1;
    g_broker_pid = 5150;
    g_n_after = 1;
    g_after[0] = 4242;
    probe(0, 1);
    check(g_host_pid == 5150 && g_queries == 0 && g_postinit_locks == 0, "an enabled broker replaces the probe");
    check(g_order[0] == 0, "a broker answer takes no lock");

    reset();
    g_broker_on = 1;
    g_n_after = 1;
    g_after[0] = 4242;
    probe(0, 1);
    check(g_broker_asks == 1 && g_host_pid == 4242, "the probe runs when the broker cannot answer");
    check(strcmp(g_order, "FPpf") == 0, "without a broker answer the node-wide lock is held around the probe");

    reset();
    g_broker_on = 1;
    g_fallback_result = -1;
    g_n_after = 1;
    g_after[0] = 4242;
    probe(0, 1);
    check(strcmp(g_order, "F") == 0 && g_queries == 0 && pidfound == 0,
          "without the node-wide lock the probe does not run");

    reset();
    g_broker_on = 1;
    g_fallback_busy = 2;
    g_n_after = 1;
    g_after[0] = 4242;
    probe(0, 1);
    check(strcmp(g_order, "FFFPpf") == 0 && g_host_pid == 4242,
          "a node-wide lock held by another thread of this process is waited for");

    reset();
    g_broker_on = 1;
    g_found_while_waiting = 1;
    g_n_after = 1;
    g_after[0] = 4242;
    probe(0, 1);
    check(strcmp(g_order, "FPpf") == 0 && g_queries == 0 && g_set_calls == 0,
          "a host PID found while waiting for the locks is not probed again");

    reset();
    g_broker_on = 1;
    g_lock_result = 0;
    probe(0, 1);
    check(strcmp(g_order, "FPf") == 0, "a failed postinit lock releases the node-wide lock");

    reset();
    g_broker_on = 1;
    g_before_result = NVML_ERROR_UNKNOWN;
    probe(0, 1);
    check(strcmp(g_order, "FPpf") == 0, "a failed NVML query releases both locks");

    reset();
    g_n_after = 1;
    g_after[0] = 4242;
    probe(0, 1);
    check(strcmp(g_order, "Pp") == 0 && g_host_pid == 4242, "without a broker only the postinit lock is taken");

    reset();
    pidfound = 1;
    hami_core_vk_device_resolved(0);
    check(g_queries == 0 && g_watcher_starts == 1, "a known host PID is kept for a device resolved late");

    /* The watcher retries while the host PID is unknown. */
    reset();
    g_after_result = NVML_ERROR_UNKNOWN;
    g_n_after = 1;
    g_after[0] = self;
    probe(0, 1);
    g_after_result = NVML_SUCCESS;
    check(g_retry != NULL && pidfound == 0, "a failed probe leaves a retry to the watcher");
    g_retry();
    check(g_host_pid == (int)self && pidfound == 1, "the retry takes our own PID once NVML lists it");

    reset();
    g_pid_ns = "pid:[4026532123]";
    g_broker_on = 1;
    g_n_after = 2;
    g_after[0] = 7;
    g_after[1] = 8;
    probe(0, 1);
    g_broker_pid = 5150;
    g_retry();
    check(g_host_pid == 5150 && pidfound == 1, "the retry asks the broker again");

    reset();
    g_pid_ns = "pid:[4026532123]";
    g_n_after = 2;
    g_after[0] = 7;
    g_after[1] = 8;
    probe(0, 1);
    int queries = g_queries;
    g_retry();
    check(pidfound == 0 && g_queries == queries, "in a PID namespace without a broker the retry asks NVML nothing");

    reset();
    pidfound = 1;
    g_broker_on = 1;
    g_broker_pid = 5150;
    g_retry();
    check(g_broker_asks == 0 && g_set_calls == 0, "the retry keeps a known host PID");

    reset();
    check(hami_core_vk_submit_delay_us(3) == 3 && g_watcher_starts == 1,
          "a submit asks for the watcher, so a failed start is retried");

    /* A device group member resolved only at submit, after a creator the layer could not map. */
    reset();
    g_retry = NULL;
    g_n_before = 1;
    g_before[0] = self;
    hami_core_vk_submit_delay_us(2);
    check(g_retry != NULL, "a submit to a group member leaves a retry to the watcher");
    if (g_retry) g_retry();
    check(g_host_pid == (int)self && pidfound == 1, "the retry finds our own PID on that member");

    /* A second probe waits until the first one ends. */
    reset();
    pidfound = 1;
    int entered = 0;
    pthread_t t;
    hami_core_vk_create_device_begin(0);
    pthread_create(&t, NULL, probe_thread, &entered);
    struct timespec wait = {.tv_sec = 0, .tv_nsec = 50 * 1000 * 1000};
    nanosleep(&wait, NULL);
    check(__atomic_load_n(&entered, __ATOMIC_ACQUIRE) == 0, "probes on two threads are serialized");
    hami_core_vk_create_device_end(0, 1);
    pthread_join(t, NULL);
    check(entered == 1, "the second probe runs after the first ends");

    reset();
    int in_probe = 0;
    pthread_t victim;
    void *ret = NULL;
    pthread_create(&victim, NULL, cancelled_thread, &in_probe);
    while (!__atomic_load_n(&in_probe, __ATOMIC_ACQUIRE)) nanosleep(&wait, NULL);
    pthread_cancel(victim);
    __atomic_store_n(&g_cancel_go, 1, __ATOMIC_RELEASE);
    pthread_join(victim, &ret);
    alarm(2);
    probe(0, 1);
    alarm(0);
    check(ret == PTHREAD_CANCELED && g_postinit_locks == 2 && g_postinit_unlocks == 2,
          "a thread cancelled in vkCreateDevice releases the probe");

    /* A child forked while another thread probes can still probe. */
    reset();
    pidfound = 1;
    int release = 0;
    pthread_t holder;
    pthread_create(&holder, NULL, hold_thread, &release);
    while (!__atomic_load_n(&g_hold_entered, __ATOMIC_ACQUIRE)) nanosleep(&wait, NULL);
    pid_t child = fork();
    if (child == 0) {
        alarm(2);
        probe(0, 1);
        _exit(0);
    }
    int status = 0;
    check(child > 0 && waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "a forked child does not inherit another thread's probe lock");
    __atomic_store_n(&release, 1, __ATOMIC_RELEASE);
    pthread_join(holder, NULL);

    printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
