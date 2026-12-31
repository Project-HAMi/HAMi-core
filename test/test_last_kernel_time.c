// Copyright 2026 The HAMi Authors.
/*
 * GPU-free regression: the container's last kernel launch time, which
 * vGPUmonitor exports as hami_container_last_kernel_elapsed_seconds, starts
 * when the shared region is created and then moves only on kernel launches.
 * A process that only attaches to the region (a probe, or nvidia-smi run
 * through the preload) must not make an idle container look active, and
 * the first kernel of a process that attaches must still be recorded.
 */
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "multiprocess/multiprocess_memory_limit.h"

extern int _record_kernel_interval;

static shared_region_t *region;
static int failures;

#define EXPECT(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: ", __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        failures++; \
    } \
} while (0)

unsigned int cuda_to_nvml_map(unsigned int cudadev) {
    return cudadev;
}

static uint64_t last_kernel_time(void) {
    return atomic_load_explicit(&region->last_kernel_time, memory_order_acquire);
}

/* Runs a process that attaches to the region and, if launch is set,
 * records one kernel launch. Returns 0 when the child exited cleanly. */
static int run_child(int launch) {
    int status;
    pid_t child = fork();

    if (child < 0) {
        perror("fork");
        return -1;
    }
    if (child == 0) {
        ensure_initialized();
        if (launch) {
            pre_launch_kernel();
        }
        _exit(0);
    }
    while (waitpid(child, &status, 0) < 0) {
        if (errno != EINTR) {
            perror("waitpid");
            return -1;
        }
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0 ? 0 : -1;
}

int main(int argc, char **argv) {
    if (argc == 3 && setenv("RECORD_KERNEL_INTERVAL", argv[1], 1) != 0) {
        perror("setenv");
        return 1;
    }
    char cache_path[] = "/tmp/hami-last-kernel.XXXXXX";
    int cache_fd = mkstemp(cache_path);

    if (cache_fd < 0) {
        perror("mkstemp(shared-region cache)");
        return 1;
    }
    close(cache_fd);
    unlink(cache_path);
    if (setenv(MULTIPROCESS_SHARED_REGION_CACHE_ENV, cache_path, 1) != 0 ||
        setenv("LIBCUDA_LOG_LEVEL", "0", 1) != 0) {
        perror("setenv");
        return 1;
    }

    log_utils_init();
    uint64_t before_create = (uint64_t)time(NULL);
    ensure_initialized();
    if (argc == 3) {
        EXPECT(_record_kernel_interval == atoi(argv[2]),
               "RECORD_KERNEL_INTERVAL='%s' selected %d, expected %s",
               argv[1], _record_kernel_interval, argv[2]);
    }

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

    uint64_t now = (uint64_t)time(NULL);
    uint64_t created = last_kernel_time();
    EXPECT(created >= before_create && created <= now,
           "creating the region set %" PRIu64 ", want [%" PRIu64 ", %" PRIu64 "]",
           created, before_create, now);

    /* The container has been idle for an hour. */
    uint64_t idle_since = now - 3600;
    atomic_store_explicit(&region->last_kernel_time, idle_since, memory_order_release);

    EXPECT(run_child(0) == 0, "attaching child failed");
    EXPECT(last_kernel_time() == idle_since,
           "a process that only attached moved the time to %" PRIu64 ", want %" PRIu64,
           last_kernel_time(), idle_since);

    /* The coarse clock pre_launch_kernel reads may trail time() slightly. */
    uint64_t before_launch = (uint64_t)time(NULL) - 1;
    EXPECT(run_child(1) == 0, "launching child failed");
    EXPECT(last_kernel_time() >= before_launch,
           "the first launch of an attached process was not recorded: %" PRIu64 " < %" PRIu64,
           last_kernel_time(), before_launch);

    munmap(region, SHARED_REGION_SIZE_MAGIC);
    unlink(cache_path);
    if (failures != 0) {
        return 1;
    }
    printf("last kernel time tests passed\n");
    return 0;
}
