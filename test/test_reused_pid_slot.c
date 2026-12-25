// Copyright 2026 The HAMi Authors.
/*
 * GPU-free regression for issue #592: after a container restart in the same
 * Pod the cache file keeps the slots of killed processes, and the new PID
 * namespace hands their PIDs out again.  A slot whose PID now belongs to a
 * thread or to another process must not count, must be swept, and must not
 * keep the region lock if its process held it when it was killed.
 *
 * A slot from a library without start times keeps the old behaviour, and a
 * live process whose start time matches keeps counting.
 */
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <semaphore.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "multiprocess/multiprocess_memory_limit.h"

#define CHARGE ((uint64_t)1 << 30)
#define DEV 0
/* No real process started at this tick: the process killed before the restart. */
#define OLD_START_TIME 1

static shared_region_t *region;
static int failures;

unsigned int cuda_to_nvml_map(unsigned int cudadev) {
    return cudadev;
}

static double now_ms(void) {
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

static void expect_u64(const char *what, uint64_t got, uint64_t want) {
    if (got != want) {
        fprintf(stderr, "%s: got %" PRIu64 ", want %" PRIu64 "\n", what, got, want);
        failures++;
    }
}

static void expect_true(const char *what, int condition) {
    if (!condition) {
        fprintf(stderr, "%s\n", what);
        failures++;
    }
}

/* Field 22 of /proc/<pid>/stat, read independently of the library. */
static uint64_t read_start_time(pid_t pid) {
    char path[64];
    char buf[512];
    FILE *fp;
    size_t n;
    char *comm_end;
    uint64_t start = 0;

    snprintf(path, sizeof(path), "/proc/%d/stat", pid);
    fp = fopen(path, "r");
    if (fp == NULL) {
        return 0;
    }
    n = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);
    buf[n] = '\0';
    comm_end = strrchr(buf, ')');
    if (comm_end == NULL) {
        return 0;
    }
    for (int field = 3; field <= 22; field++) {
        comm_end = strchr(comm_end + 1, ' ');
        if (comm_end == NULL) {
            return 0;
        }
    }
    sscanf(comm_end + 1, "%" SCNu64, &start);
    return start;
}

static shrreg_proc_slot_t *find_slot(int32_t pid) {
    int n = atomic_load_explicit(&region->proc_num, memory_order_acquire);

    for (int i = 0; i < n; i++) {
        if (atomic_load_explicit(&region->procs[i].pid, memory_order_acquire) == pid) {
            return &region->procs[i];
        }
    }
    return NULL;
}

/* Append a slot the way a process registered before the restart left it. */
static void plant_slot(int32_t pid, uint64_t start_time, uint64_t charge) {
    lock_shrreg();
    int n = atomic_load_explicit(&region->proc_num, memory_order_acquire);
    shrreg_proc_slot_t *slot = &region->procs[n];

    memset(slot, 0, sizeof(*slot));
    atomic_store_explicit(&slot->start_time, start_time, memory_order_relaxed);
    atomic_store_explicit(&slot->start_time_pid, start_time != 0 ? (uint64_t)pid : 0,
                          memory_order_relaxed);
    atomic_store_explicit(&slot->used[DEV].total, charge, memory_order_relaxed);
    atomic_store_explicit(&slot->used[DEV].data_size, charge, memory_order_relaxed);
    atomic_store_explicit(&slot->status, 1, memory_order_relaxed);
    atomic_store_explicit(&slot->pid, pid, memory_order_release);
    atomic_store_explicit(&region->proc_num, n + 1, memory_order_release);
    unlock_shrreg();
}

static int sweep(void) {
    int res;

    lock_shrreg();
    res = clear_proc_slot_nolock(1);
    unlock_shrreg();
    return res;
}

static void drop_slot(int32_t pid) {
    shrreg_proc_slot_t *slot = find_slot(pid);

    if (slot != NULL) {
        atomic_store_explicit(&slot->pid, 0, memory_order_release);
        sweep();
    }
}

static _Atomic pid_t idle_tid;

static void *idle_thread(void *arg) {
    (void)arg;
    atomic_store_explicit(&idle_tid, (pid_t)syscall(SYS_gettid), memory_order_release);
    for (;;) {
        pause();
    }
    return NULL;
}

static void test_own_slot_is_stamped(void) {
    shrreg_proc_slot_t *self = find_slot(getpid());

    expect_true("own slot: not registered", self != NULL);
    if (self == NULL) {
        return;
    }
    expect_u64("own slot: start time", atomic_load(&self->start_time),
               read_start_time(getpid()));
    expect_u64("own slot: start time pid", atomic_load(&self->start_time_pid),
               (uint64_t)getpid());
}

/* The old process's PID now belongs to a live thread, as after a restart. */
static void test_pid_taken_by_thread(pid_t tid) {
    uint64_t before = get_gpu_memory_usage(DEV);

    /* The OOM path sweeps dead slots when an allocation does not fit. */
    plant_slot(tid, OLD_START_TIME, CHARGE);
    expect_true("thread pid: sweep did not drop the slot", sweep() == 1);
    expect_true("thread pid: slot is still in the table", find_slot(tid) == NULL);
    expect_u64("thread pid: oom view after sweep", get_gpu_memory_usage(DEV), before);

    /* The reporting path behind cuMemGetInfo and NVML skips it. */
    plant_slot(tid, OLD_START_TIME, CHARGE);
    expect_u64("thread pid: reported usage", get_current_device_memory_usage(DEV), before);
    drop_slot(tid);
}

/* A slot from a library without start times keeps today's behaviour. */
static void test_unstamped_slot_still_counts(pid_t tid) {
    uint64_t before = get_current_device_memory_usage(DEV);

    plant_slot(tid, 0, CHARGE);
    expect_u64("unstamped: reported usage", get_current_device_memory_usage(DEV),
               before + CHARGE);
    sweep();
    expect_true("unstamped: swept a slot whose pid looks alive", find_slot(tid) != NULL);
    drop_slot(tid);
}

/* A live process counts while its start time matches, and not once it differs. */
static void test_live_process(void) {
    pid_t child = fork();
    uint64_t before;

    if (child < 0) {
        perror("fork");
        failures++;
        return;
    }
    if (child == 0) {
        for (;;) {
            pause();
        }
    }
    before = get_current_device_memory_usage(DEV);
    plant_slot(child, read_start_time(child), CHARGE);
    expect_u64("live process: reported usage", get_current_device_memory_usage(DEV),
               before + CHARGE);
    sweep();
    expect_true("live process: swept a live slot", find_slot(child) != NULL);
    drop_slot(child);

    plant_slot(child, OLD_START_TIME, CHARGE);
    expect_u64("reused by a process: reported usage",
               get_current_device_memory_usage(DEV), before);
    sweep();
    expect_true("reused by a process: slot is still in the table", find_slot(child) == NULL);

    kill(child, SIGKILL);
    while (waitpid(child, NULL, 0) < 0 && errno == EINTR) {
    }
}

static _Atomic int locker_done;

static void *locker(void *arg) {
    (void)arg;
    lock_shrreg();
    atomic_store_explicit(&locker_done, 1, memory_order_release);
    unlock_shrreg();
    return NULL;
}

/* Leave the lock taken by owner, as a process killed while holding it does. */
static void take_lock_as(pid_t owner) {
    while (sem_trywait(&region->sem) != 0) {
    }
    atomic_store_explicit(&region->owner_pid, (size_t)owner, memory_order_release);
}

/* The killed owner's PID now belongs to a thread: the lock is recovered. */
static void test_lock_owner_pid_reused(pid_t tid) {
    double start;

    plant_slot(tid, OLD_START_TIME, 0);
    take_lock_as(tid);
    start = now_ms();
    lock_shrreg();
    expect_true("reused owner: lock took too long", now_ms() - start < 5000.0);
    unlock_shrreg();
    drop_slot(tid);
}

/* A live owner with a matching start time keeps the lock. */
static void test_live_lock_owner_keeps_lock(pid_t tid) {
    pthread_t thread;

    plant_slot(tid, read_start_time(tid), 0);
    take_lock_as(tid);
    atomic_store_explicit(&locker_done, 0, memory_order_release);
    pthread_create(&thread, NULL, locker, NULL);
    usleep((SEM_WAIT_TIME * 2 + 1) * 500 * 1000);
    expect_true("live owner: lock was taken from a live owner",
                atomic_load_explicit(&locker_done, memory_order_acquire) == 0);
    /* The owner releases the lock. */
    atomic_store_explicit(&region->owner_pid, 0, memory_order_release);
    sem_post(&region->sem);
    pthread_join(thread, NULL);
    expect_true("live owner: waiter never got the lock",
                atomic_load_explicit(&locker_done, memory_order_acquire) == 1);
    drop_slot(tid);
}

/* Sleep until ms milliseconds past the start of the second that is seconds
 * after the current one, or of the next second when that is already past. */
static void sleep_until_second_plus_ms(int seconds, int ms) {
    struct timeval tv;
    long long now_us;
    long long target_us;

    gettimeofday(&tv, NULL);
    now_us = (long long)tv.tv_sec * 1000000 + tv.tv_usec;
    target_us = ((long long)tv.tv_sec + seconds) * 1000000 + ms * 1000;
    if (target_us <= now_us) {
        target_us += 1000000;
    }
    usleep((useconds_t)(target_us - now_us));
}

/*
 * A process that got its old PID back holds the lock and stamps its old slot
 * just after a waiter's wait times out.  The waiter must not take the lock.
 */
static void test_owner_stamping_keeps_lock(pid_t tid) {
    pthread_t thread;
    shrreg_proc_slot_t *slot;

    plant_slot(tid, OLD_START_TIME, 0);
    slot = find_slot(tid);
    take_lock_as(tid);
    atomic_store_explicit(&locker_done, 0, memory_order_release);
    /* lock_shrreg waits until a whole second, so start just after one and
     * stamp just after the waiter's first timeout. */
    sleep_until_second_plus_ms(0, 50);
    pthread_create(&thread, NULL, locker, NULL);
    sleep_until_second_plus_ms(SEM_WAIT_TIME, 20);
    if (slot != NULL) {
        atomic_store_explicit(&slot->start_time, read_start_time(tid), memory_order_relaxed);
    }
    usleep(SEM_WAIT_TIME * 1000 * 1000);
    expect_true("stamping owner: lock was taken from a live owner",
                atomic_load_explicit(&locker_done, memory_order_acquire) == 0);
    atomic_store_explicit(&region->owner_pid, 0, memory_order_release);
    sem_post(&region->sem);
    pthread_join(thread, NULL);
    drop_slot(tid);
}

int main(void) {
    char cache_path[] = "/tmp/hami-reused-pid.XXXXXX";
    int cache_fd = mkstemp(cache_path);
    pthread_t thread;
    pid_t tid;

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
    alarm(60);
    log_utils_init();
    ensure_initialized();

    int fd = open(cache_path, O_RDWR);
    if (fd < 0) {
        perror("open(shared-region cache)");
        return 1;
    }
    region = mmap(NULL, SHARED_REGION_SIZE_MAGIC, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (region == MAP_FAILED) {
        perror("mmap(shared-region cache)");
        return 1;
    }

    pthread_create(&thread, NULL, idle_thread, NULL);
    while ((tid = atomic_load_explicit(&idle_tid, memory_order_acquire)) == 0) {
        usleep(1000);
    }

    test_own_slot_is_stamped();
    test_pid_taken_by_thread(tid);
    test_unstamped_slot_still_counts(tid);
    test_live_process();
    test_lock_owner_pid_reused(tid);
    test_live_lock_owner_keeps_lock(tid);
    test_owner_stamping_keeps_lock(tid);

    unlink(cache_path);
    munmap(region, SHARED_REGION_SIZE_MAGIC);
    if (failures != 0) {
        fprintf(stderr, "%d reused pid check(s) failed\n", failures);
        return 1;
    }
    puts("reused pid slot tests passed");
    return 0;
}
