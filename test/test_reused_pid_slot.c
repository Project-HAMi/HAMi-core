// Copyright 2026 The HAMi Authors.
/* GPU-free regression for stale PID slots after a container restart (#592). */
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include "multiprocess/multiprocess_memory_limit.h"

#ifndef CLONE_NEWTIME
#define CLONE_NEWTIME 0x00000080
#endif

#define CHARGE ((uint64_t)1 << 30)
#define DEV 0
/* No real process started at this tick: the process killed before the restart. */
#define OLD_START_TIME 1

static shared_region_t *region;
static int failures;

unsigned int cuda_to_nvml_map(unsigned int cudadev) {
    return cudadev;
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

    for (int tagged = 0; tagged < 2; tagged++) {
        plant_slot(tid, 0, CHARGE);
        /* A failed /proc read can leave a matching PID but no start time. */
        atomic_store(&find_slot(tid)->start_time_pid, tagged ? (uint64_t)tid : 0);
        expect_u64("unstamped: reported usage", get_current_device_memory_usage(DEV),
                   before + CHARGE);
        sweep();
        expect_true("unstamped: swept a slot whose pid looks alive", find_slot(tid) != NULL);
        drop_slot(tid);
    }
}

/* Exercise real kernel time offsets; ordinary unprivileged CI may skip this case. */
static void test_different_time_namespace(pid_t owner, uint64_t usage) {
    pid_t helper = fork();
    int status;

    if (helper < 0) {
        perror("fork(time namespace)");
        failures++;
        return;
    }
    if (helper == 0) {
        if (unshare(CLONE_NEWTIME) != 0) {
            _exit(errno == EPERM || errno == EINVAL || errno == ENOSYS ? 77 : 1);
        }
        int fd = open("/proc/self/timens_offsets", O_WRONLY);
        const char offset[] = "boottime 3600 0\n";
        if (fd < 0 || write(fd, offset, sizeof(offset) - 1) != sizeof(offset) - 1) {
            _exit(1);
        }
        close(fd);
        pid_t reader = fork();
        if (reader < 0) {
            _exit(1);
        }
        if (reader == 0) {
            uint64_t stamp = atomic_load(&find_slot(owner)->start_time);
            expect_true("time namespace: start time did not change", read_start_time(owner) != stamp);
            expect_u64("time namespace: live charge missing", get_current_device_memory_usage(DEV), usage);
            sweep();
            expect_true("time namespace: live slot swept", find_slot(owner) != NULL);
            expect_u64("time namespace: OOM usage lost", get_gpu_memory_usage(DEV), usage);
            _exit(failures != 0);
        }
        while (waitpid(reader, &status, 0) < 0) {
            if (errno != EINTR) {
                _exit(1);
            }
        }
        _exit(WIFEXITED(status) ? WEXITSTATUS(status) : 1);
    }
    while (waitpid(helper, &status, 0) < 0) {
        if (errno != EINTR) {
            perror("waitpid(time namespace)");
            failures++;
            return;
        }
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 77 && getenv("HAMI_REQUIRE_TIME_NS") == NULL) {
        puts("SKIP: time namespace case requires CLONE_NEWTIME permissions");
        return;
    }
    expect_true("time namespace regression failed", WIFEXITED(status) && WEXITSTATUS(status) == 0);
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
    test_different_time_namespace(child, before + CHARGE);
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

/* exec keeps the PID and start time but ends the CUDA context, so the slot the
 * process registered before exec no longer counts. */
static void test_exec_process(void) {
    int ready[2], go[2];
    char c = 0;

    if (pipe2(ready, O_CLOEXEC) != 0 || pipe2(go, O_CLOEXEC) != 0) {
        perror("pipe2");
        failures++;
        return;
    }
    pid_t child = fork();
    if (child < 0) {
        perror("fork");
        failures++;
        return;
    }
    if (child == 0) {
        ensure_initialized();
        (void)!write(ready[1], &c, 1);
        (void)!read(go[0], &c, 1);
        execlp("sleep", "sleep", "30", (char *)NULL);
        /* Tell the parent exec failed: on success the pipe only closes. */
        (void)!write(ready[1], &c, 1);
        _exit(127);
    }
    close(ready[1]);
    close(go[0]);
    uint64_t before = get_current_device_memory_usage(DEV);
    while (read(ready[0], &c, 1) < 0 && errno == EINTR) {
    }
    shrreg_proc_slot_t *slot = find_slot(child);
    expect_true("before exec: child registered", slot != NULL && atomic_load(&slot->exe_tag) != 0);
    if (slot == NULL) {
        kill(child, SIGKILL);
        waitpid(child, NULL, 0);
        return;
    }
    atomic_store(&slot->used[DEV].total, CHARGE);
    atomic_store(&slot->used[DEV].data_size, CHARGE);
    expect_u64("before exec: reported usage", get_current_device_memory_usage(DEV),
               before + CHARGE);
    sweep();
    expect_true("before exec: swept a live slot", find_slot(child) != NULL);

    (void)!write(go[1], &c, 1);
    close(go[1]);
    ssize_t got;
    while ((got = read(ready[0], &c, 1)) < 0 && errno == EINTR) {
    }
    close(ready[0]);
    expect_true("exec: sleep started", got == 0 && kill(child, 0) == 0);

    /* An older library registering the PID again after exec starts the seqlock
     * at 0 and leaves the stamp: the slot is then its live one. */
    uint64_t seq = atomic_load(&slot->seqlock);
    atomic_store(&slot->seqlock, 0);
    expect_u64("older library after exec: reported usage", get_current_device_memory_usage(DEV),
               before + CHARGE);
    atomic_store(&slot->seqlock, seq);
    expect_u64("after exec: reported usage", get_current_device_memory_usage(DEV), before);
    sweep();
    expect_true("after exec: slot is still in the table", find_slot(child) == NULL);
    kill(child, SIGKILL);
    while (waitpid(child, NULL, 0) < 0 && errno == EINTR) {
    }
}

/* Older regions retain PID-only checks. */
static void test_region_from_older_library(pid_t tid) {
    uint32_t minor = region->minor_version;
    uint64_t before = get_current_device_memory_usage(DEV);

    region->minor_version = 3;
    plant_slot(tid, OLD_START_TIME, CHARGE);
    expect_u64("older region: a live PID still counts", get_current_device_memory_usage(DEV),
               before + CHARGE);
    sweep();
    expect_true("older region: sweep dropped a slot whose PID is live", find_slot(tid) != NULL);
    drop_slot(tid);
    region->minor_version = minor;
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
    test_exec_process();
    test_region_from_older_library(tid);

    unlink(cache_path);
    munmap(region, SHARED_REGION_SIZE_MAGIC);
    if (failures != 0) {
        fprintf(stderr, "%d reused pid check(s) failed\n", failures);
        return 1;
    }
    puts("reused pid slot tests passed");
    return 0;
}
