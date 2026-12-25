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
 * parent's charges.
 */
#include <fcntl.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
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
    test_fork_child_starts_empty();

    unlink(cache_path);
    munmap(region, SHARED_REGION_SIZE_MAGIC);
    if (failures != 0) {
        fprintf(stderr, "%d restored slot check(s) failed\n", failures);
        return 1;
    }
    puts("restored slot reattach tests passed");
    return 0;
}
