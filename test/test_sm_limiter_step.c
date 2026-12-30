/*
 * GPU-free regression test for the SM limiter step (issue #348).
 * The refill step per tick has to be the same fraction of the token bucket on
 * every device, and must stay what it was on an 80 SM device.  The watcher
 * source is included to reach its static state; the driver and shared region
 * are stubbed below.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static int poll_on_wait(const struct timespec *, struct timespec *);
#define nanosleep poll_on_wait

#include "multiprocess/multiprocess_utilization_watcher.c"  // NOLINT(build/include)

#undef nanosleep

CUresult resolve_stream_device(CUstream stream, CUdevice *dev) {
    (void)stream;
    *dev = 0;
    return CUDA_SUCCESS;
}

int cas_recent_kernel(int old, int desired) { (void)old; (void)desired; return 1; }
int get_recent_kernel(void) { return 2; }
int set_recent_kernel(int value) { (void)value; return 0; }

#define FACTOR_UNDER_TEST 32
#define MAX_THREADS_PER_SM 1536

static int failures;

static void check(int ok, const char *what) {
    printf("%-4s %s\n", ok ? "OK" : "FAIL", what);
    if (!ok) {
        failures++;
    }
}

static void setup(int sm_num) {
    g_sm_num[0] = sm_num;
    g_max_thread_per_sm[0] = MAX_THREADS_PER_SM;
    g_total_cuda_cores[0] = (int64_t)MAX_THREADS_PER_SM * sm_num * FACTOR_UNDER_TEST;
}

/* Step per tick, as parts per million of the bucket. */
static int64_t step_ppm(int sm_num, int up_limit, int current) {
    setup(sm_num);
    return delta(up_limit, current, 0, 0) * 1000000 / g_total_cuda_cores[0];
}

static int close_enough(int64_t a, int64_t b) {
    return a - b <= 1 && b - a <= 1;
}

/* Advance one watcher poll per limiter wait, without wall-clock timing. */
static int polls, idle_poll, periodic;
static int64_t launch_share;

static int poll_on_wait(const struct timespec *delay, struct timespec *remaining) {
    (void)delay;
    (void)remaining;
    if (++polls > 2) {
        fprintf(stderr, "launch still waiting after grace period\n");
        exit(1);
    }
    int util = polls == idle_poll ? 0 : UTIL_UNAVAILABLE;
    limit_device(0, periodic ? 17 : util, &launch_share);
    return 0;
}

static void check_waiting_launch(void) {
    setup(20);
    g_sm_limit[0] = cached_sm_limit[0] = 50;
    cached_util_switch = 1;
    int64_t step = delta(50, 0, 0, 0);
    g_cur_cuda_cores[0] = -2 * step;
    idle_poll = 2;
    rate_limiter(1, 1, NULL);
    check(polls == idle_poll && launch_share > 0 && g_cur_cuda_cores[0] == -1,
          "a valid idle sample after a missed poll releases a waiting launch");

    idle_poll = 0;
    launch_share = 0;
    g_cur_cuda_cores[0] = -2 * step;
    polls = 0;
    rate_limiter(1, 1, NULL);
    check(polls == 2 && launch_share == 0 && g_cur_cuda_cores[0] == -1,
          "persistent missing feedback repays debt and releases a waiting launch");
}

/* One full grid on a 20 SM GPU with 1536 threads per SM. */
#define GRID_THREADS (120 * 256)
#define BASE_TOKENS ((int64_t)GRID_THREADS * FACTOR_UNDER_TEST)

static int frame(int launches, int ticks) {
    polls = 0;
    for (int i = 0; i < launches; ++i) rate_limiter(120, 256, NULL);
    for (int i = polls; i < ticks; ++i) limit_device(0, 17, &launch_share);
    return polls;
}

static void full_bucket(void) {
    setup(20);
    g_sm_limit[0] = cached_sm_limit[0] = 50;
    cached_util_switch = 1;
    g_base_cuda_cores[0] = launch_share = BASE_TOKENS;
    g_cur_cuda_cores[0] = g_after_refill[0] = BASE_TOKENS;
    g_window_ticks[0] = g_window_peak_used[0] = g_debt_ticks[0] = 0;
    periodic = 1;
    /* Discard any earlier wait evidence before starting this case. */
    limit_device(0, 50, &launch_share);
}

static void check_bursts(void) {
    full_bucket();
    check(frame(33, 2) == 0 && g_cur_cuda_cores[0] == BASE_TOKENS,
          "a debit past zero without a waiter earns no carry");

    check(frame(34, 1) == 1 && g_cur_cuda_cores[0] == 30 * GRID_THREADS,
          "the first wait is paid from the normal refill");
    limit_device(0, 17, &launch_share);
    check(g_cur_cuda_cores[0] == BASE_TOKENS && g_carry[0] == 4 * GRID_THREADS,
          "save four grids separately without changing the admission balance");

    /* Five frames per second: three frames span five 120 ms ticks. */
    int waits = 0;
    for (int i = 0; i < 60; ++i) waits += frame(34, i % 3 == 0 ? 1 : 2);
    check(!waits && g_total_cuda_cores[0] == BASE_TOKENS && launch_share == BASE_TOKENS,
          "paced bursts stop blocking without increasing bucket or refill");
    check(frame(38, 2) == 1, "a burst beyond the carry bound still waits");
    for (int i = 0; i < BUCKET_SHRINK_WINDOW_TICKS; ++i) frame(32, 2);
    check(!g_carry[0], "carry expires when bursts fit the base");

    full_bucket();
    frame(34, 2);
    frame(33, 0);
    polls = 0;
    rate_limiter(262144, 256, NULL);
    check(polls == 1, "a giant kernel cannot use the final three saved credits");

    full_bucket();
    rate_limiter(33 * 120, 256, NULL);
    check(frame(1, 2) == 1 && !g_carry[0],
          "a single oversized launch and small waiter do not earn carry");

    /* Begin with a primed balance, then repeat the #421 launch every five ticks. */
    frame(34, 2);
    int bounded = 1;
    for (int i = 0; i < 100; ++i) {
        rate_limiter(262144, 256, NULL);
        frame(1, 5);
        if (g_carry[0] || g_cur_cuda_cores[0] != BASE_TOKENS || g_total_cuda_cores[0] != BASE_TOKENS ||
            launch_share != BASE_TOKENS) bounded = 0;
    }
    check(bounded, "spaced oversized launches clear carry and never compound it");

    const int samples[] = {UTIL_UNAVAILABLE, 50, 90, 101};
    int cleared = 1;
    for (size_t i = 0; i < sizeof(samples) / sizeof(samples[0]); ++i) {
        full_bucket();
        frame(34, 2);
        if (!g_carry[0]) cleared = 0;
        limit_device(0, samples[i], &launch_share);
        if (g_carry[0]) cleared = 0;
    }
    check(cleared, "missing, invalid and at- or above-limit readings discard carry");
    periodic = 0;
}

int main(void) {
    check_waiting_launch();
    check_bursts();

    /* {limit, current}: the second case takes the accelerated branch. */
    const int cases[][2] = {{50, 30}, {20, 0}};
    int j;

    for (j = 0; j < 2; j++) {
        int64_t small = step_ppm(20, cases[j][0], cases[j][1]);
        int64_t mid = step_ppm(80, cases[j][0], cases[j][1]);
        int64_t large = step_ppm(188, cases[j][0], cases[j][1]);
        char what[80];

        snprintf(what, sizeof(what), "limit %d, current %d: same fraction on 20/80/188 SMs",
                 cases[j][0], cases[j][1]);
        check(close_enough(small, mid) && close_enough(mid, large), what);
    }

    /* Without acceleration the 80 SM step is unchanged from the old formula. */
    setup(80);
    check(delta(50, 30, 0, 0) == 80LL * 80 * MAX_THREADS_PER_SM * 20 / 2560,
          "80 SM step matches the former formula");

    /* Above the limit the same step is taken away. */
    setup(188);
    check(delta(50, 100, g_total_cuda_cores[0], 0) == g_total_cuda_cores[0] - delta(50, 0, 0, 0),
          "above the limit the share shrinks by the same step");

    /* Doubling the bucket (oversized kernels) doubles the step, or share could
     * never come back down from the enlarged bucket. */
    setup(80);
    int64_t before = delta(50, 30, 0, 0);
    g_total_cuda_cores[0] *= 2;
    check(delta(50, 30, 0, 0) == 2 * before, "step follows the bucket when it is doubled");

    printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
