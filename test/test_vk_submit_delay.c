/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * GPU-free tests for the Vulkan submit delay (#461).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#include "multiprocess/multiprocess_utilization_watcher.c"  // NOLINT(build/include)

static int recent_kernel;
int get_recent_kernel(void) { return recent_kernel; }
int set_recent_kernel(int value) {
    recent_kernel = value;
    return 0;
}
int cas_recent_kernel(int expected, int desired) {
    if (recent_kernel != expected) return 0;
    recent_kernel = desired;
    return 1;
}

static int failures;

static void check(int ok, const char *what) {
    printf("%-4s %s\n", ok ? "OK" : "FAIL", what);
    if (!ok) {
        failures++;
    }
}

/* Largest distance from the limit over the last 50 of 300 ticks, NVML averaging 1 s.
 * One submitter: each wait starts after its previous work ends. */
#define TICKS_PER_SECOND 8
static int settled_error(uint32_t work_us, int limit) {
    int window[TICKS_PER_SECOND] = {0};
    uint32_t delay = 0;
    int worst = 0;

    for (int tick = 0; tick < 300; tick++) {
        int n = tick + 1 < TICKS_PER_SECOND ? tick + 1 : TICKS_PER_SECOND;
        int sum = 0;

        window[tick % TICKS_PER_SECOND] = (int)(100ULL * work_us / (work_us + delay));
        for (int i = 0; i < n; i++) sum += window[i];
        if (tick >= 250 && abs(sum / n - limit) > worst) worst = abs(sum / n - limit);
        delay = vk_delay_step(limit, sum / n, delay);
    }
    return worst;
}

static void test_step(void) {
    check(vk_delay_step(50, 100, 0) > 0, "above the limit the delay grows from 0");
    check(vk_delay_step(50, 20, 10000) < 10000, "below the limit the delay shrinks");
    check(vk_delay_step(90, 0, 100) == 0, "the delay does not go below 0");
    check(vk_delay_step(10, 100, VK_SUBMIT_DELAY_MAX_US - 1) == VK_SUBMIT_DELAY_MAX_US,
          "the delay stops at 1 s");
    check(vk_delay_step(50, 90, 10000) > vk_delay_step(50, 60, 10000),
          "a larger gap takes a larger step");

    const uint32_t works[] = {2000, 10000, 50000};
    const int limits[] = {50, 25};
    for (int w = 0; w < 3; w++) {
        for (int l = 0; l < 2; l++) {
            char what[96];
            snprintf(what, sizeof(what), "%u us per submit, limit %d: settles within 5 points",
                     works[w], limits[l]);
            check(settled_error(works[w], limits[l]) <= 5, what);
        }
    }
    /* 50 ms of work at 10% needs a 450 ms delay. */
    check(settled_error(50000, 10) <= 5, "50000 us per submit, limit 10: settles within 5 points");
    /* 200 ms at 10% needs 1.8 s; the 1 s cap leaves 200 / 1200 = 16%. */
    check(settled_error(200000, 10) == 6, "200000 us per submit, limit 10: the 1 s cap holds it at 16%");

    uint32_t delay = VK_SUBMIT_DELAY_MAX_US;
    int ticks = 0;
    while (delay > 0 && ticks < 1000) {
        delay = vk_delay_step(50, 0, delay);
        ticks++;
    }
    check(ticks <= 100, "an idle pod drains the largest delay within 100 ticks");
}

static void test_delay_for_device(void) {
    check(vk_submit_delay_us(-1) == 0 && vk_submit_delay_us(CUDA_DEVICE_MAX_COUNT) == 0,
          "no delay for a device out of range");

    g_vk_submit_delay_us[0] = 1234;
    g_sm_limit[0] = 0;
    check(vk_submit_delay_us(0) == 0 && g_vk_active[0] == 0, "no limit: no delay, device left alone");
    g_sm_limit[0] = 100;
    check(vk_submit_delay_us(0) == 0 && g_vk_active[0] == 0, "limit 100: no delay, device left alone");

    g_sm_limit[0] = 50;
    cached_util_switch = 0;
    recent_kernel = 0;
    check(vk_submit_delay_us(0) == 0, "disabled policy: no delay");
    check(g_vk_active[0] == 1, "a submit marks the device for the watcher");
    check(recent_kernel == 2, "a submit publishes activity as a kernel launch does");

    cached_util_switch = 1;
    check(vk_submit_delay_us(0) == 1234, "the watcher's delay is returned");
    check(cached_sm_limit[0] == 0, "also on a device without token capacity (no libcuda)");
}

static void test_unsized_device(void) {
    int64_t share = 0;

    g_sm_limit[1] = 50;
    g_vk_active[1] = 1;
    limit_device(1, 100, &share);
    check(g_vk_submit_delay_us[1] > 0, "a device without token capacity still gets a Vulkan delay");
    check(share == 0 && g_cur_cuda_cores[1] == 0, "a device without token capacity takes no token step");

    cached_sm_limit[1] = 50;
    g_total_cuda_cores[1] = 1000;
    limit_device(1, 0, &share);
    check(share > 0 && g_cur_cuda_cores[1] == share, "a sized device takes the token step");
}

static void test_failed_poll(void) {
    int64_t share = 200;
    g_sm_limit[1] = cached_sm_limit[1] = 50;
    g_total_cuda_cores[1] = 10240;
    g_cur_cuda_cores[1] = -400;
    g_vk_active[1] = 1;
    g_vk_submit_delay_us[1] = 500;
    limit_device(1, -1, &share);
    limit_device(1, -1, &share);
    check(share == 200 && g_cur_cuda_cores[1] == 0, "failed polls keep refilling at the previous rate");
    check(g_vk_submit_delay_us[1] == 500, "failed polls preserve Vulkan delay");
    limit_device(1, 0, &share);
    check(share > 200 && g_vk_submit_delay_us[1] < 500, "idle feedback resumes after recovery");

    share = 0;
    g_cur_cuda_cores[1] = -1;
    limit_device(1, -1, &share);
    check(share == 0 && g_cur_cuda_cores[1] == 0, "one token of debt gets exactly one token");
    limit_device(1, -1, &share);
    check(g_cur_cuda_cores[1] == 0, "failed polls cannot bank emergency credits");
    int64_t step = delta(50, 0, 0, 1);
    g_cur_cuda_cores[1] = -step - 1;
    limit_device(1, -1, &share);
    check(g_cur_cuda_cores[1] == -1, "large debt is repaid one startup step at a time");
    limit_device(1, -1, &share);
    check(share == 0 && g_cur_cuda_cores[1] == 0, "repeated failures allow the waiting launch to proceed");
    limit_device(1, 98, &share);
    check(share == 0 && g_cur_cuda_cores[1] == 0, "busy recovery inherits no emergency credits");

    share = g_total_cuda_cores[1];
    g_cur_cuda_cores[1] = -1;
    limit_device(1, -1, &share);
    check(share == 10240 && g_total_cuda_cores[1] == 10240, "failed polls cannot double capacity");
}

static void test_fork(void) {
    watcher_register_atfork();
    watcher_started = 1;
    g_vk_active[0] = 1;
    g_vk_submit_delay_us[0] = 5000;

    pid_t pid = fork();
    if (pid == 0) {
        _exit(watcher_started == 0 && g_vk_active[0] == 0 && g_vk_submit_delay_us[0] == 0 ? 0 : 1);
    }
    int status = 0;
    check(pid > 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "a forked child starts without the parent's watcher and delay");
    check(watcher_started == 1 && g_vk_submit_delay_us[0] == 5000, "the parent keeps both");
}

int main(void) {
    test_step();
    test_delay_for_device();
    test_unsized_device();
    test_failed_poll();
    test_fork();
    printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
