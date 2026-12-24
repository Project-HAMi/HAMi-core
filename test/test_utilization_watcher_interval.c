/*
 * GPU-free tests for the utilization watcher's startup policy and interval.
 * The watcher needs 120 ms ticks only when a device has a core limit from 1
 * to 99; otherwise it polls once a second.  The watcher source is included to
 * reach its static helper; the shared region is stubbed below.
 */
#include <pthread.h>
#include <stdio.h>
#include <time.h>

/* Hold the watcher before its first poll, independently of thread timing. */
static int thread_result, thread_starts, thread_detaches;
#define pthread_create(tid, attr, start, arg) ((void)(tid), thread_starts++, thread_result)
#define pthread_detach(tid) ((void)(tid), thread_detaches++, 0)
#include "multiprocess/multiprocess_utilization_watcher.c"  // NOLINT(build/include)
#undef pthread_create
#undef pthread_detach

static int policy_switch;
static CUresult attribute_result;
static unsigned int device_count = 1;
static int missing_dev = -1;  /* the CUDA ordinal cuDeviceGet does not know */
int get_utilization_switch(void) { return policy_switch; }
int get_current_device_sm_limit(int dev) { (void)dev; return 50; }
nvmlReturn_t nvmlInit(void) { return NVML_SUCCESS; }
nvmlReturn_t nvmlDeviceGetCount(unsigned int *count) {
    *count = device_count;
    return NVML_SUCCESS;
}
CUresult cuDeviceGet(CUdevice *device, int ordinal) {
    if (ordinal == missing_dev) return CUDA_ERROR_INVALID_DEVICE;
    *device = ordinal;
    return CUDA_SUCCESS;
}
CUresult cuDeviceGetAttribute(int *value, CUdevice_attribute attr, CUdevice dev) {
    (void)dev;
    if (attribute_result != CUDA_SUCCESS) return attribute_result;
    *value = attr == CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT ? 20 : 1536;
    return CUDA_SUCCESS;
}

int get_recent_kernel(void) { return 0; }
int set_recent_kernel(int value) { (void)value; return 0; }

static int failures;

static void check(int ok, const char *what) {
    printf("%-4s %s\n", ok ? "OK" : "FAIL", what);
    if (!ok) {
        failures++;
    }
}

static int polls_every(const int *limits, unsigned int count, const struct timespec *want) {
    struct timespec got = {.tv_sec = -1, .tv_nsec = -1};

    choose_watcher_interval(limits, count, &got);
    return got.tv_sec == want->tv_sec && got.tv_nsec == want->tv_nsec;
}

int main(void) {
    const int unlimited[] = {100, 100, 100, 100};
    const int unset[] = {0, 0};
    const int one_limited[] = {100, 100, 50, 100};
    const int lowest[] = {1};
    const int highest[] = {99};
    const int out_of_range[] = {-1, 101};

    check(g_wait.tv_sec == 0 && g_wait.tv_nsec == 120 * MILLISEC, "limited poll is 120 ms");
    check(g_idle_wait.tv_sec == 1 && g_idle_wait.tv_nsec == 0, "idle poll is 1 s");

    check(polls_every(NULL, 0, &g_idle_wait), "no devices: 1 s");
    check(polls_every(unlimited, 4, &g_idle_wait), "limit 100 on every device: 1 s");
    check(polls_every(unset, 2, &g_idle_wait), "limit 0: 1 s");
    check(polls_every(one_limited, 4, &g_wait), "one device at 50: 120 ms");
    check(polls_every(lowest, 1, &g_wait), "limit 1: 120 ms");
    check(polls_every(highest, 1, &g_wait), "limit 99: 120 ms");
    check(polls_every(out_of_range, 2, &g_idle_wait), "limits outside 1..99 do not need the limiter: 1 s");
    check(polls_every(one_limited, 2, &g_idle_wait), "devices past count are ignored: 1 s");

    /* Each case starts the watcher as a fresh process does. */
    policy_switch = 1;
    attribute_result = CUDA_ERROR_INVALID_DEVICE;
    watcher_started = 0;
    init_utilization_watcher();
    check(device_limited(0) && cached_sm_limit[0] == 0 && g_sm_limit[0] == 50,
          "a device without capacity keeps its limit, but CUDA launches are not charged yet");
    check(thread_starts == 1, "the watcher starts to size it later");
    attribute_result = CUDA_SUCCESS;
    check(device_limited(0) && cached_sm_limit[0] == 50, "the watcher sizes the device once CUDA answers");

    /* Two devices, the second unknown to CUDA at first. */
    device_count = 3;
    missing_dev = 1;
    thread_starts = 0;
    watcher_started = 0;
    for (int dev = 0; dev < 3; dev++) {
        g_total_cuda_cores[dev] = 0;
        g_sized[dev] = 0;
    }
    init_utilization_watcher();
    check(g_total_cuda_cores[0] > 0 && g_total_cuda_cores[1] == 0 && g_total_cuda_cores[2] > 0,
          "setspec sizes the devices after one it cannot size");
    check(thread_starts == 1 && device_limited(1) && cached_sm_limit[1] == 0,
          "one watcher starts; the device CUDA cannot size takes no CUDA tokens yet");
    init_utilization_watcher();
    check(thread_starts == 1, "a later call does not start a second watcher");
    missing_dev = -1;
    check(device_limited(1) && cached_sm_limit[1] == 50, "the running watcher sizes the device later");
    g_total_cuda_cores[0] *= 2;
    int64_t doubled = g_total_cuda_cores[0];
    setspec();  /* as set_host_pid runs it on a CUDA thread */
    check(g_total_cuda_cores[0] == doubled, "setspec leaves a sized device to the running watcher");
    device_count = 1;
    watcher_started = 0;
    init_utilization_watcher();
    check(cached_util_switch == 1, "enforcement enabled before the first poll");
    policy_switch = 0;
    watcher_started = 0;
    init_utilization_watcher();
    check(cached_util_switch == 0, "disabled policy respected at startup");
    policy_switch = 1;
    thread_result = EAGAIN;
    thread_detaches = 0;
    watcher_started = 0;
    init_utilization_watcher();
    check(cached_util_switch == 0, "failed watcher startup cannot block launches on missing refills");
    check(thread_detaches == 0, "a watcher that did not start is not detached");
    thread_result = 0;
    init_utilization_watcher();
    check(cached_util_switch == 1, "a later caller starts the watcher after a failed start");
    check(thread_detaches == 1, "a started watcher is detached, so one that exits is not left unjoined");
    thread_result = EAGAIN;
    init_utilization_watcher();
    check(cached_util_switch == 1, "a running watcher is not started twice");

    printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
