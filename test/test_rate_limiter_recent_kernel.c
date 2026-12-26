/*
 * GPU-free regression test for rate_limiter() and recent_kernel (issue #350).
 * rate_limiter() must publish recent_kernel=2 even when the utilization
 * switch is off, and must wait while recent_kernel is negative.  The watcher
 * source is included to reach its static limit state; the driver and shared
 * region are stubbed below.
 */
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

#include "include/libcuda_hook.h"
static int sleep_calls;
static unsigned int counted_sleep(unsigned int seconds) {
    sleep_calls++;
    return sleep(seconds);
}
#define sleep counted_sleep
#include "multiprocess/multiprocess_utilization_watcher.c"  // NOLINT(build/include)
#undef sleep

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];
static _Atomic int fake_recent_kernel;
static int simulate_failed_cas;
static int cas_calls;
static CUdevice current_device;
static CUresult device_result;

int get_recent_kernel(void) { return fake_recent_kernel; }

int set_recent_kernel(int value) {
    fake_recent_kernel = value;
    return 0;
}

int cas_recent_kernel(int expected, int desired) {
    cas_calls++;
    if (simulate_failed_cas != 0) {
        int next = simulate_failed_cas < 0 ? -1 : 0;
        simulate_failed_cas = 0;
        fake_recent_kernel = next;
        return 0;
    }
    return atomic_compare_exchange_strong(&fake_recent_kernel, &expected,
                                          desired);
}

CUresult cuCtxGetDevice(CUdevice *device) {
    if (device_result == CUDA_SUCCESS) *device = current_device;
    return device_result;
}

static CUresult stream_device(CUstream stream, CUdevice *device) {
    if (stream != (CUstream)3) return CUDA_ERROR_INVALID_HANDLE;
    *device = 1;
    return CUDA_SUCCESS;
}

static int failures;

static void check(int ok, const char *what) {
    printf("%-4s %s\n", ok ? "OK" : "FAIL", what);
    if (!ok) {
        failures++;
    }
}

static void *release(void *arg) {
    (void)arg;
    usleep(200 * 1000);
    fake_recent_kernel = 0;
    return NULL;
}

static int seen_decayed, seen_negative;

static void *monitor(void *arg) {
    (void)arg;
    usleep(100 * 1000);
    fake_recent_kernel = 0;
    usleep(100 * 1000);
    seen_decayed = fake_recent_kernel;
    fake_recent_kernel = -1;
    usleep(100 * 1000);
    seen_negative = fake_recent_kernel;
    fake_recent_kernel = 0;
    g_cur_cuda_cores[0] = 1000;
    return NULL;
}

static void run(int sm_limit, int util_switch, int recent) {
    cached_sm_limit[0] = sm_limit;
    cached_util_switch = util_switch;
    fake_recent_kernel = recent;
    g_cur_cuda_cores[0] = 1000;
    rate_limiter(10, 1, NULL);
}

int main(void) {
    log_utils_init();

    device_result = CUDA_ERROR_INVALID_CONTEXT;
    run(50, 1, 0);
    check(fake_recent_kernel == 0 && g_cur_cuda_cores[0] == 1000,
          "missing context leaves device 0 and recent_kernel alone");

    cuda_library_entry[OVERRIDE_cuStreamGetDevice].fn_ptr = stream_device;
    cached_sm_limit[1] = 50;
    g_cur_cuda_cores[1] = 1000;
    rate_limiter(4, 32, (CUstream)3);
    check(fake_recent_kernel == 2 && g_cur_cuda_cores[1] == 872 && g_cur_cuda_cores[0] == 1000,
          "explicit stream charges its device without a current context");

    device_result = CUDA_SUCCESS;
    current_device = 0;
    fake_recent_kernel = 0;
    rate_limiter(4, 32, (CUstream)4);
    check(fake_recent_kernel == 0 && g_cur_cuda_cores[1] == 872 && g_cur_cuda_cores[0] == 1000,
          "failed stream lookup does not charge the current device");
    rate_limiter(4, 32, (CUstream)3);
    check(g_cur_cuda_cores[1] == 744 && g_cur_cuda_cores[0] == 1000,
          "stream device takes precedence over the current device");

    current_device = -1;
    run(50, 1, 0);
    check(fake_recent_kernel == 0 && g_cur_cuda_cores[0] == 1000,
          "negative device leaves device 0 and recent_kernel alone");
    current_device = CUDA_DEVICE_MAX_COUNT;
    run(50, 1, 0);
    check(fake_recent_kernel == 0 && g_cur_cuda_cores[0] == 1000,
          "unsupported device leaves device 0 and recent_kernel alone");
    current_device = CUDA_DEVICE_MAX_COUNT - 1;
    cached_sm_limit[current_device] = 50;
    g_cur_cuda_cores[current_device] = 1000;
    run(50, 1, 0);
    check(g_cur_cuda_cores[current_device] == 990 && g_cur_cuda_cores[0] == 1000,
          "only the last supported device pays for its launch");
    current_device = 0;

    run(50, 0, 0);
    check(fake_recent_kernel == 2, "switch off: recent_kernel set to 2");
    check(g_cur_cuda_cores[0] == 1000, "switch off: tokens untouched");

    run(50, 0, 1);
    check(fake_recent_kernel == 2, "switch off: decayed value refreshed");

    run(50, 1, 0);
    check(fake_recent_kernel == 2 && g_cur_cuda_cores[0] == 990,
          "switch on: recent_kernel set and tokens consumed");

    run(50, 1, 0);
    rate_limiter(4, 32, NULL);
    check(g_cur_cuda_cores[0] == 1000 - 10 - 128,
          "tokens are charged per thread, not per block");

    run(50, 1, 0);
    rate_limiter(INT64_MAX / 2 + 1, 4, NULL);
    check(g_cur_cuda_cores[0] < 0, "huge launch saturates instead of wrapping");

    run(50, 1, 0);
    g_total_cuda_cores[0] = 4000;
    rate_limiter(8192, 8192, NULL);
    check(g_cur_cuda_cores[0] == -4000, "a launch larger than the bucket leaves one bucket of debt");
    g_cur_cuda_cores[0] = 1000;
    rate_limiter(100, 30, NULL);
    check(g_cur_cuda_cores[0] == -2000, "a smaller debt is charged in full");
    g_total_cuda_cores[0] = 0;

    /* vGPUmonitor enforces the limits of other tasks on the GPU only while it
     * sees an active task, so a task without a core limit publishes activity. */
    run(100, 1, 0);
    check(fake_recent_kernel == 2 && g_cur_cuda_cores[0] == 1000,
          "no limit: recent_kernel set, tokens untouched");
    run(0, 1, 1);
    check(fake_recent_kernel == 2 && g_cur_cuda_cores[0] == 1000,
          "limit 0: decayed recent_kernel refreshed, tokens untouched");
    cas_calls = 0;
    simulate_failed_cas = 1;
    run(100, 1, 1);
    check(fake_recent_kernel == 2 && cas_calls == 2 && g_cur_cuda_cores[0] == 1000,
          "no limit: retry after monitor decays recent_kernel during CAS");
    cas_calls = 0;
    simulate_failed_cas = -1;
    run(100, 1, 1);
    check(fake_recent_kernel == -1 && cas_calls == 1 && g_cur_cuda_cores[0] == 1000,
          "no limit: do not retry past a concurrent pause state");
    /* A task with several GPUs publishes from any of them, as a limited one does. */
    current_device = 1;
    cached_sm_limit[1] = 0;
    fake_recent_kernel = 0;
    rate_limiter(10, 1, NULL);
    check(fake_recent_kernel == 2, "no limit: a launch on a second GPU sets recent_kernel");
    current_device = 0;
    /* Only tasks with an enforced limit are paused: no wait, -1 kept. */
    sleep_calls = 0;
    run(100, 1, -1);
    check(fake_recent_kernel == -1 && g_cur_cuda_cores[0] == 1000,
          "limit 100: negative recent_kernel kept, tokens untouched");
    run(0, 1, -1);
    check(fake_recent_kernel == -1 && g_cur_cuda_cores[0] == 1000,
          "limit 0: negative recent_kernel kept, tokens untouched");
    check(sleep_calls == 0,
          "no limit: negative recent_kernel does not block");

    pthread_t tid;
    struct timespec t0, t1;
    cached_sm_limit[0] = 50;
    cached_util_switch = 0;
    fake_recent_kernel = -1;
    pthread_create(&tid, NULL, release, NULL);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    rate_limiter(10, 1, NULL);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    pthread_join(tid, NULL);
    check(t1.tv_sec > t0.tv_sec || t1.tv_nsec - t0.tv_nsec > 150 * 1000000L,
          "negative recent_kernel blocks the caller");
    check(fake_recent_kernel == 2, "recent_kernel set after release");

    cached_util_switch = 1;
    fake_recent_kernel = 2;
    g_cur_cuda_cores[0] = -1;
    pthread_create(&tid, NULL, monitor, NULL);
    rate_limiter(10, 1, NULL);
    pthread_join(tid, NULL);
    check(seen_decayed == 2, "token wait refreshes decayed recent_kernel");
    check(seen_negative == -1, "token wait keeps negative recent_kernel");

    printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
