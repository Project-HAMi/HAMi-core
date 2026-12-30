/*
 * GPU-free regression for issue #474: a process restored by CRIU with
 * cuda-checkpoint keeps its memory, but the cache file behind its mapping is
 * recreated, so the table has no slot for its PID and the memory limit is
 * whatever the first process on the new file had in its environment.  The
 * restored process's memory was then neither counted nor charged against the
 * limit.
 *
 * The test wipes the slots and the limit in place, as a recreated file looks,
 * and checks that reattach_proc_slot(), which the application calls after a
 * restore, registers the process again with the memory it had charged, that a
 * release made while its slot was missing is not lost, that nothing registers
 * the process without the call, and that a forked child does not inherit its
 * parent's charges.  A caller that retries a failed charge or refund must not
 * apply it more than once, a miss while the slot is only being moved must leave
 * the private charges alone, and the call must return at once on a region
 * nothing has initialized yet.
 */
#include <fcntl.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <signal.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include "multiprocess/multiprocess_memory_limit.h"

#define DEV 0
#define GIB ((size_t)1 << 30)
#define MIB ((size_t)1 << 20)

static shared_region_t *region;
static int failures;

/* set_host_pid sizes the devices through NVML; nothing here has one. */
int setspec(void) {
    return 0;
}

unsigned int cuda_to_nvml_map(unsigned int cudadev) {
    return cudadev;
}

static void expect_u64(const char *what, uint64_t got, uint64_t want) {
    if (got != want) {
        fprintf(stderr, "%s: got %" PRIu64 ", want %" PRIu64 "\n", what, got,
                want);
        failures++;
    }
}

static shrreg_proc_slot_t *find_slot(int32_t pid) {
    int n = atomic_load_explicit(&region->proc_num, memory_order_acquire);

    for (int i = 0; i < n; i++) {
        if (atomic_load_explicit(&region->procs[i].pid, memory_order_acquire) ==
            pid) {
            return &region->procs[i];
        }
    }
    return NULL;
}

/* What a recreated cache file looks like to a process that was restored. */
static void recreate_file(void) {
    memset(region->procs, 0, sizeof(region->procs));
    atomic_store_explicit(&region->proc_num, 0, memory_order_release);
    for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
        region->limit[dev] = 0;
    }
}

static void expect_registered(const char *what, uint64_t total, uint64_t data) {
    shrreg_proc_slot_t *slot = find_slot(getpid());

    if (slot == NULL) {
        fprintf(stderr, "%s: no slot for pid %d\n", what, getpid());
        failures++;
        return;
    }
    expect_u64(what, atomic_load(&slot->used[DEV].total), total);
    expect_u64("data_size", atomic_load(&slot->used[DEV].data_size), data);
}

static void test_reattach_keeps_charges_and_limit(void) {
    add_gpu_device_memory_usage(getpid(), DEV, 2 * GIB, 2);
    add_gpu_device_memory_usage(getpid(), DEV, 3 * MIB, 0);
    add_gpu_device_memory_usage(getpid(), DEV, 1 * MIB, 1);
    expect_u64("limit before", get_current_device_memory_limit(DEV), 8 * GIB);

    recreate_file();
    expect_u64("usage with the slot missing", get_gpu_memory_usage(DEV), 0);

    reattach_proc_slot();
    expect_registered("total after reattach", 2 * GIB + 4 * MIB, 2 * GIB);
    shrreg_proc_slot_t *slot = find_slot(getpid());
    if (slot != NULL) {
        expect_u64("context_size", atomic_load(&slot->used[DEV].context_size),
                   3 * MIB);
        expect_u64("module_size", atomic_load(&slot->used[DEV].module_size),
                   1 * MIB);
    }
    expect_u64("usage after reattach", get_gpu_memory_usage(DEV),
               2 * GIB + 4 * MIB);
    expect_u64("limit restored", get_current_device_memory_limit(DEV), 8 * GIB);

    reattach_proc_slot();
    expect_u64("second call adds no slot",
               atomic_load_explicit(&region->proc_num, memory_order_acquire), 1);
}

static void test_release_while_slot_missing(void) {
    recreate_file();
    rm_gpu_device_memory_usage(getpid(), DEV, 1 * GIB, 2);
    reattach_proc_slot();
    expect_registered("total after a release during the gap", 1 * GIB + 4 * MIB,
                      1 * GIB);
}

static void test_nothing_registers_without_the_hook(void) {
    uint64_t self = 0;

    recreate_file();
    lock_shrreg();
    add_gpu_device_memory_usage(getpid(), DEV, 1 * GIB, 2);
    unlock_shrreg();
    get_current_device_memory_usage_with_self(DEV, &self);
    if (find_slot(getpid()) != NULL) {
        fprintf(stderr, "a slot appeared without the restore hook\n");
        failures++;
    }
    reattach_proc_slot();
    expect_registered("a charge made while the slot was missing",
                      2 * GIB + 4 * MIB, 2 * GIB);
    get_current_device_memory_usage_with_self(DEV, &self);
    expect_u64("reported own share after the hook", self, 2 * GIB + 4 * MIB);
}

static void fill_table(int32_t first_pid, int32_t step) {
    recreate_file();
    for (int i = 0; i < SHARED_REGION_MAX_PROCESS_NUM; i++) {
        atomic_store(&region->procs[i].pid, first_pid + i * step);
    }
    atomic_store(&region->proc_num, SHARED_REGION_MAX_PROCESS_NUM);
}

static void test_full_table_of_dead_slots_is_cleaned_first(void) {
    fill_table(4000000, 1);
    reattach_proc_slot();
    if (find_slot(getpid()) == NULL) {
        fprintf(stderr, "no slot after reattaching into a table full of dead slots\n");
        failures++;
    }
}

/* The last slot is alive, so the table stays full, but a slot below is free or dead. */
static void test_full_table_reuses_a_lower_slot(void) {
    for (int dead = 0; dead < 2; dead++) {
        fill_table(1, 0);
        atomic_store(&region->procs[5].pid, dead ? 4000000 : 0);
        expect_u64("registers in a full table", (uint64_t)reattach_proc_slot(), 1);
        expect_u64("takes the free slot", atomic_load(&region->procs[5].pid), (uint64_t)getpid());
        expect_registered("total in the reused slot", 2 * GIB + 4 * MIB, 2 * GIB);
        expect_u64("no slot moved", atomic_load(&region->proc_num), SHARED_REGION_MAX_PROCESS_NUM);
    }
}

static void test_full_table_of_live_slots_does_not_exit(void) {
    fill_table(1, 0);
    expect_u64("nothing registers in a table full of live slots", (uint64_t)reattach_proc_slot(), 0);
    expect_u64("a failed registration leaves the shared limit alone", region->limit[DEV], 0);
    recreate_file();
}

static void test_limit_not_overwritten(void) {
    recreate_file();
    region->limit[DEV] = 4 * GIB;
    reattach_proc_slot();
    expect_u64("a limit the new file already has is kept",
               get_current_device_memory_limit(DEV), 4 * GIB);
    region->limit[DEV] = 8 * GIB;
}

static void test_fork_child_starts_empty(void) {
    pid_t child = fork();
    int status;

    if (child < 0) {
        perror("fork");
        failures++;
        return;
    }
    if (child == 0) {
        uint64_t self = 1;

        get_current_device_memory_usage_with_self(DEV, &self);
        recreate_file();
        reattach_proc_slot();
        get_current_device_memory_usage_with_self(DEV, &self);
        _exit(self == 0 && find_slot(getpid()) != NULL ? 0 : 1);
    }
    if (waitpid(child, &status, 0) < 0 || !WIFEXITED(status) ||
        WEXITSTATUS(status) != 0) {
        fprintf(stderr, "forked child inherited its parent's charges\n");
        failures++;
    }
}

/* What change_usage() in cuda/context.c does: retry until the call succeeds. */
static int retry_until_done(int add, size_t size, int tries) {
    for (int i = 0; i < tries; i++) {
        int ret = add ? add_gpu_device_memory_usage(getpid(), DEV, size, 2)
                      : rm_gpu_device_memory_usage(getpid(), DEV, size, 2);
        if (ret == 0) {
            return i + 1;
        }
    }
    return tries;
}

static void test_retried_calls_count_once(void) {
    uint64_t before, data_before;

    reattach_proc_slot();
    before = atomic_load(&find_slot(getpid())->used[DEV].total);
    data_before = atomic_load(&find_slot(getpid())->used[DEV].data_size);
    recreate_file();
    retry_until_done(0, 1 * MIB, 1000);
    retry_until_done(1, 2 * MIB, 1000);
    reattach_proc_slot();
    expect_registered("a retried refund and charge count once", before + 1 * MIB,
                      data_before + 1 * MIB);
}

/* While another process compacts the table, this process's slot sits past
 * proc_num for a moment: the miss is transient and must change nothing. */
static void test_transient_miss_changes_nothing(void) {
    uint64_t before, data_before;
    int n;

    reattach_proc_slot();
    before = atomic_load(&find_slot(getpid())->used[DEV].total);
    data_before = atomic_load(&find_slot(getpid())->used[DEV].data_size);
    n = atomic_load_explicit(&region->proc_num, memory_order_acquire);
    atomic_store_explicit(&region->proc_num, 0, memory_order_release);
    if (rm_gpu_device_memory_usage(getpid(), DEV, 1 * MIB, 2) == 0) {
        fprintf(stderr, "a miss while the slot is being moved reported success\n");
        failures++;
    }
    atomic_store_explicit(&region->proc_num, n, memory_order_release);
    rm_gpu_device_memory_usage(getpid(), DEV, 1 * MIB, 2);
    expect_registered("the retry after the move counts once", before - 1 * MIB,
                      data_before - 1 * MIB);
    recreate_file();
    reattach_proc_slot();
    expect_registered("private charges agree with the slot", before - 1 * MIB,
                      data_before - 1 * MIB);
}

/* Another process compacting the table moves this process's slot down while
 * calls keep coming: the quick lookup can miss and the later one find the moved
 * slot. The compactor here flips the slot's PID as fast as it can, so the two
 * lookups of one call often disagree. Every call that reports success must
 * reach the private charges, or the next reattachment seeds a stale total. */
static atomic_int stop_flipping;

static void *flip_slot_pid(void *unused) {
    const int32_t me = getpid(), other = me + 1;
    (void)unused;

    while (!atomic_load_explicit(&stop_flipping, memory_order_relaxed)) {
        atomic_store_explicit(&region->procs[0].pid, other, memory_order_release);
        atomic_store_explicit(&region->procs[0].pid, me, memory_order_release);
    }
    atomic_store_explicit(&region->procs[0].pid, me, memory_order_release);
    return NULL;
}

static void test_calls_during_compaction_reach_private_charges(void) {
    pthread_t flipper;
    uint64_t total_before, data_before, done = 0;

    recreate_file();
    reattach_proc_slot();
    total_before = atomic_load(&find_slot(getpid())->used[DEV].total);
    data_before = atomic_load(&find_slot(getpid())->used[DEV].data_size);
    atomic_store_explicit(&region->procs[1].pid, getpid(), memory_order_release);

    atomic_store(&stop_flipping, 0);
    if (pthread_create(&flipper, NULL, flip_slot_pid, NULL) != 0) {
        perror("pthread_create");
        failures++;
        return;
    }
    for (int i = 0; i < 2000000; i++) {
        if (add_gpu_device_memory_usage(getpid(), DEV, 1, 2) == 0) {
            done++;
        }
    }
    atomic_store(&stop_flipping, 1);
    pthread_join(flipper, NULL);

    recreate_file();
    reattach_proc_slot();
    expect_registered("calls during compaction reach the private charges",
                      total_before + done, data_before + done);
}

/* A compaction copies a slot down and then clears the old place. A host PID
 * written between the lookup and the copy lands in the old place and is lost,
 * although the call reported success. The mover here makes that move as fast
 * as it can; the last value reported as set must be in the live slot. */
static void *move_slot(void *unused) {
    const int32_t me = getpid();
    int down = 1;
    (void)unused;

    while (!atomic_load_explicit(&stop_flipping, memory_order_relaxed) || !down) {
        shrreg_proc_slot_t *to = &region->procs[down ? 0 : 1], *from = &region->procs[down ? 1 : 0];

        lock_shrreg();
        atomic_store_explicit(&to->hostpid, atomic_load_explicit(&from->hostpid, memory_order_relaxed),
                              memory_order_relaxed);
        atomic_store_explicit(&to->pid, me, memory_order_release);
        atomic_store_explicit(&from->pid, 0, memory_order_release);
        atomic_store_explicit(&from->hostpid, 0, memory_order_relaxed);
        unlock_shrreg();
        down = !down;
    }
    return NULL;
}

static void test_host_pid_set_during_compaction_is_kept(void) {
    pthread_t mover;
    int32_t last_set = 0;
    int kept = 0;

    recreate_file();
    atomic_store(&region->proc_num, 2);
    atomic_store_explicit(&region->procs[1].pid, getpid(), memory_order_release);
    atomic_store(&stop_flipping, 0);
    if (pthread_create(&mover, NULL, move_slot, NULL) != 0) {
        perror("pthread_create");
        failures++;
        return;
    }
    for (int32_t i = 1; i <= 200000; i++) {
        if (set_host_pid(i) == 0) {
            last_set = i;
        }
    }
    atomic_store(&stop_flipping, 1);
    pthread_join(mover, NULL);

    for (int i = 0; i < 2; i++) {
        if (atomic_load(&region->procs[i].pid) == getpid() &&
                atomic_load(&region->procs[i].hostpid) == last_set) {
            kept = 1;
        }
    }
    if (!kept) {
        fprintf(stderr, "FAIL: host PID %d reported as set is not in the live slot\n", last_set);
        failures++;
    }
}

/* A region nothing has initialized has no usable semaphore: locking it waits
 * for minutes. alarm() turns such a hang into a failure. */
static void test_hook_on_uninitialized_region(void) {
    memset(region, 0, sizeof(*region));
    alarm(10);
    reattach_proc_slot();
    alarm(0);
    if (find_slot(getpid()) != NULL) {
        fprintf(stderr, "the hook registered a slot in an uninitialized region\n");
        failures++;
    }
}

static _Atomic int signals;

static void count_signal(int signo) {
    (void)signo;
    atomic_fetch_add(&signals, 1);
}

/* An empty slot has PID 0, and kill(0, ...) signals the whole process group, so use a group of its own. */
static void test_empty_slot_is_skipped(void) {
    int status = 0;
    pid_t child;

    recreate_file();
    child = fork();
    if (child == 0) {
        failures = 0;
        atomic_store(&region->procs[1].pid, getpid());
        atomic_store(&region->proc_num, 2);
        setpgid(0, 0);
        signal(SIGUSR1, count_signal);
        signal(SIGUSR2, count_signal);
        suspend_all();
        expect_u64("suspend_all signals the live slot only", atomic_load(&signals), 1);
        resume_all();
        expect_u64("resume_all signals the live slot only", atomic_load(&signals), 2);
        expect_u64("wait_status_all ignores the empty slot", (uint64_t)wait_status_all(1), 1);
        _exit(failures);
    }
    if (child < 0 || waitpid(child, &status, 0) != child || status != 0) {
        failures++;
    }
}

int main(void) {
    char cache_path[] = "/tmp/hami-restored-slot.XXXXXX";
    int cache_fd = mkstemp(cache_path);

    if (cache_fd < 0) {
        perror("mkstemp(shared-region cache)");
        return 1;
    }
    close(cache_fd);
    unlink(cache_path);
    if (setenv(MULTIPROCESS_SHARED_REGION_CACHE_ENV, cache_path, 1) != 0 ||
        setenv("CUDA_DEVICE_MEMORY_LIMIT_0", "8589934592", 1) != 0 ||
        setenv("LIBCUDA_LOG_LEVEL", "0", 1) != 0) {
        perror("setenv");
        return 1;
    }
    log_utils_init();
    ensure_initialized();

    int fd = open(cache_path, O_RDWR);
    if (fd < 0) {
        perror("open(shared-region cache)");
        return 1;
    }
    region = mmap(NULL, SHARED_REGION_SIZE_MAGIC, PROT_READ | PROT_WRITE,
                  MAP_SHARED, fd, 0);
    close(fd);
    if (region == MAP_FAILED) {
        perror("mmap(shared-region cache)");
        return 1;
    }

    test_reattach_keeps_charges_and_limit();
    test_release_while_slot_missing();
    test_nothing_registers_without_the_hook();
    test_limit_not_overwritten();
    test_full_table_of_dead_slots_is_cleaned_first();
    test_full_table_reuses_a_lower_slot();
    test_full_table_of_live_slots_does_not_exit();
    test_fork_child_starts_empty();
    test_retried_calls_count_once();
    test_transient_miss_changes_nothing();
    test_calls_during_compaction_reach_private_charges();
    test_host_pid_set_during_compaction_is_kept();
    test_empty_slot_is_skipped();
    test_hook_on_uninitialized_region();

    unlink(cache_path);
    munmap(region, SHARED_REGION_SIZE_MAGIC);
    if (failures != 0) {
        fprintf(stderr, "%d restored slot check(s) failed\n", failures);
        return 1;
    }
    puts("restored slot reattach tests passed");
    return 0;
}
