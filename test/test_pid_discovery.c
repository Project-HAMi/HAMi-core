#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/include/utils.h"

// Simple assertion macro
#define ASSERT_EQ(actual, expected) \
    if ((actual) != (expected)) { \
        fprintf(stderr, "%s:%d: Assertion failed: %d != %d\n", __FILE__, __LINE__, (int)(actual), (int)(expected)); \
        exit(1); \
    }

void test_getextrapid_underflow() {
    nvmlProcessInfo_t1 pre[] = { {100, 0}, {101, 0}, {102, 0} };
    nvmlProcessInfo_t1 cur[] = { {999, 0} };
    int extra = getextrapid(3, 1, pre, cur);
    ASSERT_EQ(extra, 0); // underflow should be handled and return 0
}

void test_getextrapid_boundary() {
    nvmlProcessInfo_t1 pre[] = { {100, 0}, {101, 0} };
    nvmlProcessInfo_t1 cur[] = { {100, 0}, {101, 0} };
    int extra = getextrapid(2, 2, pre, cur);
    ASSERT_EQ(extra, 0); // same elements
}

void test_getextrapid_happy_path() {
    nvmlProcessInfo_t1 pre[] = { {100, 0} };
    nvmlProcessInfo_t1 cur[] = { {100, 0}, {102, 0} };
    int extra = getextrapid(1, 2, pre, cur);
    ASSERT_EQ(extra, 102); // 102 is the new one
}

void test_getextrapid_empty() {
    nvmlProcessInfo_t1 *pre = NULL;
    nvmlProcessInfo_t1 cur[] = { {103, 0} };
    int extra = getextrapid(0, 1, pre, cur);
    ASSERT_EQ(extra, 103);

    int extra2 = getextrapid(0, 0, pre, cur);
    ASSERT_EQ(extra2, 0);
}

void test_mergepid_no_duplicates() {
    nvmlProcessInfo_t1 sub[] = { {100, 0}, {101, 0} };
    nvmlProcessInfo_t1 merged[10];
    unsigned int prev = 2;
    unsigned int current = 0;

    mergepid(&prev, &current, sub, merged);
    
    ASSERT_EQ(current, 2);
    ASSERT_EQ(merged[0].pid, 100);
    ASSERT_EQ(merged[1].pid, 101);
}

void test_mergepid_with_duplicates() {
    nvmlProcessInfo_t1 sub[] = { {100, 0}, {102, 0} };
    nvmlProcessInfo_t1 merged[10] = { {100, 0}, {101, 0} };
    unsigned int prev = 2;
    unsigned int current = 2;

    mergepid(&prev, &current, sub, merged);
    
    ASSERT_EQ(current, 3); // 100 already exists, 102 is added
    ASSERT_EQ(merged[0].pid, 100);
    ASSERT_EQ(merged[1].pid, 101);
    ASSERT_EQ(merged[2].pid, 102);
}

void test_own_pid_alone() {
    nvmlProcessInfo_t1 before[] = { {100, 500} };
    nvmlProcessInfo_t1 during[] = { {100, 500}, {200, 248} };
    nvmlProcessInfo_t1 after[] = { {100, 500} };
    unsigned int out[4] = {0};
    ASSERT_EQ(own_pid_candidates(before, 1, during, 2, after, 1, NULL, 0, out, 4), 1);
    ASSERT_EQ(out[0], 200);
}

void test_own_pid_neighbour_starts() {
    nvmlProcessInfo_t1 before[] = { {100, 500} };
    nvmlProcessInfo_t1 during[] = { {100, 500}, {300, 2048}, {200, 248} };
    nvmlProcessInfo_t1 after[] = { {100, 500}, {300, 2048} };
    unsigned int out[4] = {0};
    ASSERT_EQ(getextrapid(1, 3, before, during), 300);
    ASSERT_EQ(own_pid_candidates(before, 1, during, 3, after, 2, NULL, 0, out, 4), 1);
    ASSERT_EQ(out[0], 200);
}

void test_own_pid_narrowed_by_earlier_probes() {
    nvmlProcessInfo_t1 before[] = { {100, 500} };
    nvmlProcessInfo_t1 during[] = { {100, 500}, {300, 248}, {200, 248} };
    nvmlProcessInfo_t1 after[] = { {100, 500} };
    unsigned int out[4] = {0};
    ASSERT_EQ(own_pid_candidates(before, 1, during, 3, after, 1, NULL, 0, out, 4), 2);
    nvmlProcessInfo_t1 during2[] = { {100, 500}, {200, 248}, {400, 248} };
    unsigned int known[2] = {300, 200};
    ASSERT_EQ(own_pid_candidates(before, 1, during2, 3, after, 1, known, 2, out, 4), 1);
    ASSERT_EQ(out[0], 200);
}

void test_own_pid_narrowing_keeps_every_repeat_match() {
    nvmlProcessInfo_t1 before[] = { {100, 500} };
    nvmlProcessInfo_t1 during[] = { {100, 500}, {200, 248}, {300, 248} };
    nvmlProcessInfo_t1 after[] = { {100, 500} };
    unsigned int known[2] = {300, 200};
    unsigned int out[4] = {0};
    ASSERT_EQ(own_pid_candidates(before, 1, during, 3, after, 1, known, 2, out, 4), 2);
    ASSERT_EQ(out[0], 200);
    ASSERT_EQ(out[1], 300);
    ASSERT_EQ(known[0], 300);  // `known` is only read
}

void test_own_pid_zero_when_known_matches_nothing() {
    nvmlProcessInfo_t1 before[] = { {100, 500} };
    nvmlProcessInfo_t1 during[] = { {100, 500}, {200, 248} };
    nvmlProcessInfo_t1 after[] = { {100, 500} };
    unsigned int known[1] = {300};
    unsigned int out[4] = {0};
    ASSERT_EQ(own_pid_candidates(before, 1, during, 2, after, 1, known, 1, out, 4), 0);
}

void test_own_pid_nothing_appeared() {
    nvmlProcessInfo_t1 before[] = { {100, 500}, {200, 248} };
    nvmlProcessInfo_t1 during[] = { {100, 500}, {200, 248} };
    nvmlProcessInfo_t1 after[] = { {100, 500}, {200, 248} };
    unsigned int out[4] = {0};
    ASSERT_EQ(own_pid_candidates(before, 2, during, 2, after, 2, NULL, 0, out, 4), 0);
    ASSERT_EQ(own_pid_candidates(before, 2, during, 0, after, 0, NULL, 0, out, 4), 0);
}

void test_own_pid_neighbour_exits_or_listed_twice() {
    nvmlProcessInfo_t1 before[] = { {100, 500}, {150, 600} };
    nvmlProcessInfo_t1 during[] = { {100, 500}, {200, 248}, {200, 248} };
    nvmlProcessInfo_t1 after[] = { {100, 500} };
    unsigned int out[4] = {0};
    ASSERT_EQ(own_pid_candidates(before, 2, during, 3, after, 1, NULL, 0, out, 4), 1);
    ASSERT_EQ(out[0], 200);
}

void test_retry_seed_differs_for_same_pid_same_second() {
    struct timespec a = {1000, 111}, b = {1000, 222};
    ASSERT_EQ(hostpid_retry_seed(&a, 7) != hostpid_retry_seed(&b, 7), 1);
    ASSERT_EQ(hostpid_retry_seed(&a, 7) != hostpid_retry_seed(&a, 8), 1);
}

// find_own_hostpid() with scripted probes. Each script entry is one probe's snapshot:
// {during pids (0 ends the list), our pid listed in during}. before/after stay empty, so every
// during pid is a candidate.
#define NOT_AVAILABLE UINT64_MAX

typedef struct {
    unsigned int during[3][4];
    int calls, fail_at;
} probe_script_t;

static int scripted_probe(void *ctx, hostpid_probe_t *p) {
    probe_script_t *s = (probe_script_t *)ctx;
    int i, k = s->calls < 3 ? s->calls : 2;
    s->calls++;
    if (s->fail_at && s->calls == s->fail_at)
        return 9;
    p->n_before = p->n_after = p->n_during = 0;
    for (i = 0; s->during[k][i] != 0; i++) {
        p->during[i].pid = s->during[k][i];
        p->during[i].usedGpuMemory = s->during[k][i] == 999 ? UINT64_MAX : 1000 + s->during[k][i];
        p->n_during++;
    }
    return 0;
}

void test_find_needs_two_matching_probes() {
    probe_script_t s = {{{200, 0}, {200, 0}, {200, 0}}, 0, 0};
    unsigned int pid = 0;
    uint64_t used = 0;
    ASSERT_EQ(find_own_hostpid(scripted_probe, &s, 8, &pid, &used), 0);
    ASSERT_EQ(pid, 200);
    ASSERT_EQ(used == 1200, 1);
    ASSERT_EQ(s.calls, 2);
}

void test_find_rejects_single_sighting() {
    // A neighbour seen once (our own pid missing from the list) must not be taken.
    probe_script_t s = {{{300, 0}, {0}, {0}}, 0, 0};
    unsigned int pid = 0;
    uint64_t used = 0;
    ASSERT_EQ(find_own_hostpid(scripted_probe, &s, 4, &pid, &used) != 0, 1);
    ASSERT_EQ(s.calls, 4);
    ASSERT_EQ(pid, 0);
}

void test_find_requires_consecutive_probes() {
    // PID A, then nothing, then PID A again is not two matches in a row.
    probe_script_t s = {{{200, 0}, {0}, {200, 0}}, 0, 0};
    unsigned int pid = 0;
    uint64_t used = 0;
    ASSERT_EQ(find_own_hostpid(scripted_probe, &s, 3, &pid, &used) != 0, 1);
    ASSERT_EQ(s.calls, 3);
    ASSERT_EQ(pid, 0);
}

void test_find_narrows_to_one() {
    probe_script_t s = {{{200, 300, 0}, {200, 0}, {200, 0}}, 0, 0};
    unsigned int pid = 0;
    uint64_t used = 0;
    ASSERT_EQ(find_own_hostpid(scripted_probe, &s, 8, &pid, &used), 0);
    ASSERT_EQ(pid, 200);
    ASSERT_EQ(s.calls, 2);
}

void test_find_gives_up_when_ambiguous() {
    probe_script_t s = {{{200, 300, 0}, {200, 300, 0}, {200, 300, 0}}, 0, 0};
    unsigned int pid = 0;
    uint64_t used = 0;
    ASSERT_EQ(find_own_hostpid(scripted_probe, &s, 5, &pid, &used) != 0, 1);
    ASSERT_EQ(s.calls, 5);
}

void test_find_propagates_probe_error() {
    probe_script_t s = {{{200, 0}, {200, 0}, {200, 0}}, 0, 2};
    unsigned int pid = 0;
    uint64_t used = 0;
    ASSERT_EQ(find_own_hostpid(scripted_probe, &s, 8, &pid, &used), 9);
    ASSERT_EQ(s.calls, 2);
}

void test_find_passes_unavailable_usage_through() {
    probe_script_t s = {{{999, 0}, {999, 0}, {999, 0}}, 0, 0};
    unsigned int pid = 0;
    uint64_t used = 0;
    ASSERT_EQ(find_own_hostpid(scripted_probe, &s, 8, &pid, &used), 0);
    ASSERT_EQ(pid, 999);
    ASSERT_EQ(used == NOT_AVAILABLE, 1);
}

#define MIB (1ULL << 20)

typedef struct { const nvmlProcessInfo_t1 *plain; unsigned int n; unsigned int grower; int calls; } growth_fake_t;

// The fake process `grower` gains exactly the marker; everyone else is unchanged.
static int growth_fake_probe(void *ctx, uint64_t marker, hostpid_probe_t *p) {
    growth_fake_t *f = ctx;
    f->calls++;
    p->n_before = p->n_during = f->n;
    for (unsigned int i = 0; i < f->n; i++) {
        p->before[i] = f->plain[i];
        p->during[i] = f->plain[i];
        if (f->plain[i].pid == f->grower)
            p->during[i].usedGpuMemory += marker;
    }
    return 0;
}

static int growth_twin_probe(void *ctx, uint64_t marker, hostpid_probe_t *p) {
    growth_fake_probe(ctx, marker, p);
    p->during[0].usedGpuMemory += marker;
    return 0;
}

void test_growth_picks_the_one_that_grew() {
    nvmlProcessInfo_t1 before[] = { {100, 500 * MIB}, {200, 300 * MIB}, {300, 40 * MIB} };
    nvmlProcessInfo_t1 during[] = { {100, 500 * MIB}, {200, 364 * MIB}, {300, 40 * MIB} };
    unsigned int out[4];
    ASSERT_EQ(pids_grown_by(before, 3, during, 3, 64 * MIB, out, 4), 1);
    ASSERT_EQ(out[0], 200);
}

void test_growth_ignores_other_sizes_and_missing_pids() {
    nvmlProcessInfo_t1 before[] = { {100, 500 * MIB}, {200, 300 * MIB} };
    nvmlProcessInfo_t1 during[] = { {100, 520 * MIB}, {200, 300 * MIB}, {999, 64 * MIB} };
    unsigned int out[4];
    ASSERT_EQ(pids_grown_by(before, 2, during, 3, 64 * MIB, out, 4), 0);
}

void test_growth_skips_unavailable_usage() {
    nvmlProcessInfo_t1 before[] = { {100, UINT64_MAX} };
    nvmlProcessInfo_t1 during[] = { {100, UINT64_MAX} };
    unsigned int out[4];
    ASSERT_EQ(pids_grown_by(before, 1, during, 1, 64 * MIB, out, 4), 0);
}

void test_find_by_growth_returns_own_pid() {
    nvmlProcessInfo_t1 plain[] = { {100, 500 * MIB}, {200, 300 * MIB}, {300, 40 * MIB} };
    growth_fake_t f = { plain, 3, 200, 0 };
    unsigned int pid = 0;
    ASSERT_EQ(find_own_hostpid_by_growth(growth_fake_probe, &f, &pid), 0);
    ASSERT_EQ(pid, 200);
    ASSERT_EQ(f.calls, 2);
}

// A neighbour that happens to grow by the first marker only is dropped by the second one.
static int growth_neighbour_probe(void *ctx, uint64_t marker, hostpid_probe_t *p) {
    growth_fake_t *f = ctx;
    growth_fake_probe(ctx, marker, p);
    if (f->calls == 1)
        p->during[0].usedGpuMemory += marker;  // pid 100 grows once, by the same amount
    return 0;
}

void test_find_by_growth_drops_a_neighbour_that_matched_once() {
    nvmlProcessInfo_t1 plain[] = { {100, 500 * MIB}, {200, 300 * MIB} };
    growth_fake_t f = { plain, 2, 200, 0 };
    unsigned int pid = 0;
    ASSERT_EQ(find_own_hostpid_by_growth(growth_neighbour_probe, &f, &pid), 0);
    ASSERT_EQ(pid, 200);
}

static int growth_failing_probe(void *ctx, uint64_t marker, hostpid_probe_t *p) {
    (void)ctx; (void)marker; (void)p;
    return 2;
}

// A failed lookup leaves nothing behind: the next call, with a probe that works, finds the pid.
void test_find_by_growth_recovers_after_a_failed_probe() {
    nvmlProcessInfo_t1 plain[] = { {100, 500 * MIB}, {200, 300 * MIB} };
    growth_fake_t f = { plain, 2, 200, 0 };
    unsigned int pid = 0;
    ASSERT_EQ(find_own_hostpid_by_growth(growth_failing_probe, &f, &pid) != 0, 1);
    ASSERT_EQ(find_own_hostpid_by_growth(growth_fake_probe, &f, &pid), 0);
    ASSERT_EQ(pid, 200);
}

void test_find_by_growth_gives_up_when_nobody_grew() {
    nvmlProcessInfo_t1 plain[] = { {100, 500 * MIB} };
    growth_fake_t f = { plain, 1, 0, 0 };
    unsigned int pid = 0;
    ASSERT_EQ(find_own_hostpid_by_growth(growth_fake_probe, &f, &pid) != 0, 1);
}

void test_find_by_growth_gives_up_when_two_grow_together() {
    nvmlProcessInfo_t1 plain[] = { {100, 500 * MIB}, {200, 300 * MIB} };
    growth_fake_t f = { plain, 2, 200, 0 };
    // Both pids grow by every marker: the process cannot tell which one is its own.
    unsigned int pid = 0;
    ASSERT_EQ(find_own_hostpid_by_growth(growth_twin_probe, &f, &pid) != 0, 1);
}

int main() {
    printf("Running getextrapid tests...\n");
    test_getextrapid_underflow();
    test_getextrapid_boundary();
    test_getextrapid_happy_path();
    test_getextrapid_empty();

    printf("Running own_pid_candidates tests...\n");
    test_own_pid_alone();
    test_own_pid_neighbour_starts();
    test_own_pid_narrowed_by_earlier_probes();
    test_own_pid_narrowing_keeps_every_repeat_match();
    test_own_pid_zero_when_known_matches_nothing();
    test_own_pid_nothing_appeared();
    test_own_pid_neighbour_exits_or_listed_twice();

    test_retry_seed_differs_for_same_pid_same_second();

    printf("Running growth tests...\n");
    test_growth_picks_the_one_that_grew();
    test_growth_ignores_other_sizes_and_missing_pids();
    test_growth_skips_unavailable_usage();
    test_find_by_growth_returns_own_pid();
    test_find_by_growth_drops_a_neighbour_that_matched_once();
    test_find_by_growth_recovers_after_a_failed_probe();
    test_find_by_growth_gives_up_when_nobody_grew();
    test_find_by_growth_gives_up_when_two_grow_together();

    printf("Running find_own_hostpid tests...\n");
    test_find_needs_two_matching_probes();
    test_find_rejects_single_sighting();
    test_find_requires_consecutive_probes();
    test_find_narrows_to_one();
    test_find_gives_up_when_ambiguous();
    test_find_propagates_probe_error();
    test_find_passes_unavailable_usage_through();

    printf("Running mergepid tests...\n");
    test_mergepid_no_duplicates();
    test_mergepid_with_duplicates();

    printf("pid discovery tests passed\n");
    return 0;
}
