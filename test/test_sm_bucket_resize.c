/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * GPU-free regression test for token bucket sizing (issue #421).
 * One launch far larger than the bucket must not grow it, sustained demand
 * must still grow it, and a grown bucket must shrink back once per-tick usage
 * is small.  The watcher source is included to reach its static state; the
 * shared region is stubbed below.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "multiprocess/multiprocess_utilization_watcher.c"  // NOLINT(build/include)

int get_recent_kernel(void) { return 0; }
int set_recent_kernel(int value) { (void)value; return 0; }
int cas_recent_kernel(int expected, int desired) { (void)expected; (void)desired; return 1; }

#define BASE ((int64_t)1536 * 20 * FACTOR)
#define LIMIT 50
#define GEMM_PER_TICK 360000

static int failures;
static int64_t share;

static void check(int ok, const char *what) {
    printf("%-4s %s\n", ok ? "OK" : "FAIL", what);
    if (!ok) {
        failures++;
    }
}

static void setup(void) {
    g_sm_limit[0] = LIMIT;
    cached_sm_limit[0] = LIMIT;
    g_total_cuda_cores[0] = BASE;
    g_base_cuda_cores[0] = BASE;
    g_cur_cuda_cores[0] = 0;
    g_debt_ticks[0] = 0;
    g_window_ticks[0] = 0;
    g_window_peak_used[0] = 0;
    g_after_refill[0] = 0;
    share = 0;
}

static int launch(int64_t threads) {
    int64_t after;

    if (g_cur_cuda_cores[0] < 0) return 0;
    after = g_cur_cuda_cores[0] - threads;
    if (after < -g_total_cuda_cores[0]) after = -g_total_cuda_cores[0];
    g_cur_cuda_cores[0] = after;
    return 1;
}

static int64_t tick(int util, int64_t demand, int64_t size) {
    int64_t done = 0;

    limit_device(0, util, &share);
    while (done < demand && launch(size)) done += size;
    return done;
}

static void idle_until_full_share(void) {
    for (int i = 0; i < 40; i++) tick(0, 0, 0);
}

static void test_one_big_launch(void) {
    int64_t largest = 0;

    setup();
    idle_until_full_share();
    check(share == BASE && g_cur_cuda_cores[0] == BASE, "an idle process reaches a full share and bucket");

    check(launch((int64_t)8192 * 8192), "the big launch is not held back");
    check(g_cur_cuda_cores[0] == -BASE, "it leaves one bucket of debt");
    for (int i = 0; i < 200; i++) {
        tick(40, GEMM_PER_TICK, GEMM_PER_TICK);
        if (g_total_cuda_cores[0] > largest) largest = g_total_cuda_cores[0];
    }
    check(largest == BASE, "one big launch after an idle period does not grow the bucket");

    setup();
    check(launch((int64_t)8192 * 8192), "a big launch at startup is not held back");
    for (int i = 0; i < 200; i++) {
        tick(40, GEMM_PER_TICK, GEMM_PER_TICK);
        if (g_total_cuda_cores[0] > largest) largest = g_total_cuda_cores[0];
    }
    check(largest == BASE, "one big launch at startup does not grow the bucket");

    setup();
    idle_until_full_share();
    launch((int64_t)8192 * 8192);
    for (int i = 0; i < 200; i++) {
        tick(40, BASE * 6 / 10, BASE * 6 / 10);
        if (g_total_cuda_cores[0] > largest) largest = g_total_cuda_cores[0];
    }
    check(largest == BASE, "debt that is being repaid does not grow the bucket");
}

static int64_t grow(void) {
    int64_t demand = 480000000, done = 0;
    int ticks = 0;

    setup();
    idle_until_full_share();
    while (done < demand && ticks < 100) {
        done = tick(0, demand, 100000);
        ticks++;
    }
    check(done >= demand, "sustained demand grows the bucket until a tick's launches fit");
    check(ticks <= 15, "it gets there within 15 ticks");
    check(g_total_cuda_cores[0] >= demand && g_total_cuda_cores[0] < 4 * demand,
          "the bucket ends within 4x of the demand");
    return g_total_cuda_cores[0];
}

static void test_shrink(void) {
    int64_t grown = grow();
    int ticks = 0;

    while (g_total_cuda_cores[0] > BASE && ticks < 1000) {
        tick(90, GEMM_PER_TICK, GEMM_PER_TICK);
        ticks++;
    }
    check(g_total_cuda_cores[0] == BASE, "a grown bucket shrinks back when per-tick usage is small");
    check(ticks <= 2 * BUCKET_SHRINK_WINDOW_TICKS, "within two windows");
    check(g_cur_cuda_cores[0] <= BASE && share <= BASE, "stock and share follow the smaller bucket");

    grown = grow();
    for (int i = 0; i < 4 * BUCKET_SHRINK_WINDOW_TICKS; i++) tick(0, grown / 2, 100000);
    check(g_total_cuda_cores[0] == grown, "usage of half the bucket keeps it");

    for (int i = 0; i < 4 * BUCKET_SHRINK_WINDOW_TICKS; i++) tick(0, 0, 0);
    check(g_total_cuda_cores[0] == grown, "an idle process keeps its bucket");

    g_base_cuda_cores[0] = 0;
    for (int i = 0; i < 4 * BUCKET_SHRINK_WINDOW_TICKS; i++) tick(90, GEMM_PER_TICK, GEMM_PER_TICK);
    check(g_total_cuda_cores[0] == grown, "a bucket without a sized capacity is not shrunk");
}

static void test_repeated_big_launches(void) {
    setup();
    idle_until_full_share();
    for (int i = 0; i < 20; i++) tick(0, (int64_t)8192 * 8192, (int64_t)8192 * 8192);
    check(g_total_cuda_cores[0] >= (int64_t)8192 * 8192, "a big launch every tick grows the bucket");

    setup();
    idle_until_full_share();
    for (int i = 0; i < 20; i++) tick(0, (int64_t)8192 * 8192, BASE * 2 / 3);
    check(g_total_cuda_cores[0] > BASE, "blocked demand whose debt alternates still grows the bucket");
}

static void test_unavailable_polls(void) {
    int64_t grown = grow();

    for (int i = 0; i < 4 * BUCKET_SHRINK_WINDOW_TICKS; i++) {
        launch(grown / 2);
        limit_device(0, UTIL_UNAVAILABLE, &share);
        launch(1);
        limit_device(0, 0, &share);
    }
    check(g_total_cuda_cores[0] == grown, "usage before an unavailable poll still counts");

    setup();
    idle_until_full_share();
    for (int i = 0; i < 2 * BUCKET_GROW_DEBT_TICKS; i++) {
        launch(BASE + 1);
        limit_device(0, 0, &share);
        limit_device(0, UTIL_UNAVAILABLE, &share);
    }
    check(g_total_cuda_cores[0] == BASE, "an unavailable poll without debt ends the debt streak");
}

static void test_stale_debt(void) {
    setup();
    g_cur_cuda_cores[0] = -8 * BASE;
    limit_device(0, 100, &share);
    check(g_cur_cuda_cores[0] == -BASE, "a refill bounds older debt to one bucket");

    setup();
    g_total_cuda_cores[0] = INT64_MAX / 200 + 1;
    for (int i = 0; i < 2 * BUCKET_GROW_DEBT_TICKS; i++) {
        g_cur_cuda_cores[0] = -1;
        share = g_total_cuda_cores[0];
        limit_device(0, LIMIT, &share);
    }
    check(g_total_cuda_cores[0] == INT64_MAX / 200 + 1, "growth stops before delta() can overflow");
}

int main(void) {
    test_one_big_launch();
    test_shrink();
    test_repeated_big_launches();
    test_unavailable_polls();
    test_stale_debt();

    printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
