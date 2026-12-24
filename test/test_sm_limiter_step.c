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

static void check_missing_feedback(void) {
    setup(20);
    cached_sm_limit[0] = 50;
    g_cur_cuda_cores[0] = -1;
    int64_t share = refill_tokens(0, UTILIZATION_UNAVAILABLE, 0);
    check(share == 0 && g_cur_cuda_cores[0] == -1, "a failed first poll preserves zero");

    share = refill_tokens(0, 0, share);
    check(share > 0 && g_cur_cuda_cores[0] == share - 1, "a real idle reading increases the refill");
    int64_t previous = share;
    for (int i = 0; i < 3; i++) {
        share = refill_tokens(0, UTILIZATION_UNAVAILABLE, share);
    }
    check(share == previous && g_cur_cuda_cores[0] == 4 * previous - 1,
          "each failed poll adds the previous refill without increasing it");
    check(refill_tokens(0, 70, share) < previous, "a valid reading resumes adjustment");

    int64_t capacity = g_total_cuda_cores[0];
    g_cur_cuda_cores[0] = -1;
    share = refill_tokens(0, UTILIZATION_UNAVAILABLE, capacity);
    check(share == capacity && g_total_cuda_cores[0] == capacity && g_cur_cuda_cores[0] == capacity - 1,
          "a failed poll cannot double the bucket when the last refill was at capacity");
}

/* Advance one watcher poll per limiter wait, without wall-clock timing. */
static int polls, idle_poll;
static int64_t launch_share;

static int poll_on_wait(const struct timespec *delay, struct timespec *remaining) {
    (void)delay;
    (void)remaining;
    if (++polls > ZERO_REFILL_GRACE_POLLS) {
        fprintf(stderr, "launch still waiting after grace period\n");
        exit(1);
    }
    launch_share = refill_tokens(0, polls == idle_poll ? 0 : UTILIZATION_UNAVAILABLE,
                                 launch_share);
    return 0;
}

static void check_waiting_launch(void) {
    setup(20);
    cached_sm_limit[0] = 50;
    cached_util_switch = 1;
    g_cur_cuda_cores[0] = -1;
    idle_poll = 2;
    rate_limiter(1, 1, NULL);
    check(polls == idle_poll && launch_share > 0 && g_cur_cuda_cores[0] == launch_share - 2,
          "a valid idle sample after a missed poll releases a waiting launch");

    idle_poll = 0;
    launch_share = 0;
    g_cur_cuda_cores[0] = -1;
    for (int launch = 0; launch < 2; launch++) {
        polls = 0;
        rate_limiter(1, 1, NULL);
        check(polls == ZERO_REFILL_GRACE_POLLS && launch_share == 0 && g_cur_cuda_cores[0] == -1,
              "persistent failures allow one charged launch per grace period");
    }
}

int main(void) {
    check_missing_feedback();
    check_waiting_launch();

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
