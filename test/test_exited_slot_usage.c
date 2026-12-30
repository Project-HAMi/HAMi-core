/*
 * GPU-free regression for issue #432: memory charged by a process that has
 * exited must not be reported after the exit.  The slot outlives the
 * process until a new process registers, so a long-lived reader polling
 * nvmlDeviceGetMemoryInfo or cuMemGetInfo saw the old usage indefinitely.
 *
 * The other direction matters as much: a process whose memory the driver
 * still holds must keep counting.  That covers a process that has already
 * run exit_handler from atexit, and a process whose main thread has exited
 * (the leader shows Z) while another thread still runs.  A process past
 * exit_handler must also not block in ENSURE_RUNNING's status wait, even
 * when a suspend signal arrives after it.  A reader must not hang on the
 * seqlock of an owner killed mid-update, and cleaning up must never move a
 * live slot, whose owner updates it without the lock.
 */
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "multiprocess/multiprocess_memory_limit.h"

#define TEST_TIMEOUT_MS 5000.0
#define CHARGE ((size_t)1 << 30)
#define DEV 0

typedef enum {
    END_EXIT,
    END_UNDERSCORE_EXIT,
    END_WAIT_FOR_KILL,
    END_EXIT_HANDLER_THEN_WAIT,
    END_MAIN_THREAD_ONLY,
    END_ODD_SEQLOCK_THEN_WAIT,
    END_REFUND_IN_TWO_STEPS,
} child_end_t;

typedef struct {
    _Atomic int charged;
    _Atomic int runs_after_exit_handler;
    _Atomic int suspend_resume_ok;
    _Atomic int refund_step;
} test_state_t;

static test_state_t *state;
static shared_region_t *region;
static int failures;

void exit_handler(void);

unsigned int cuda_to_nvml_map(unsigned int cudadev) {
    return cudadev;
}

static double now_ms(void) {
    struct timespec ts;

    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0.0;
    }
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

static void sleep_ms(int milliseconds) {
    struct timespec ts;

    ts.tv_sec = milliseconds / 1000;
    ts.tv_nsec = (milliseconds % 1000) * 1000000L;
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
    }
}

static int wait_charged(double timeout_ms) {
    double deadline = now_ms() + timeout_ms;

    while (atomic_load_explicit(&state->charged, memory_order_acquire) == 0) {
        if (now_ms() >= deadline) {
            return -1;
        }
        sleep_ms(1);
    }
    return 0;
}

static int reap(pid_t child) {
    int status;

    while (waitpid(child, &status, 0) < 0) {
        if (errno != EINTR) {
            return -1;
        }
    }
    return 0;
}

/* Read the leader's state and the process's thread count from /proc. */
static int read_stat(pid_t pid, char *state_out, int64_t *threads_out) {
    char path[64];
    char buf[512];
    FILE *fp;
    size_t n;
    char *comm_end;

    snprintf(path, sizeof(path), "/proc/%d/stat", pid);
    fp = fopen(path, "r");
    if (fp == NULL) {
        return -1;
    }
    n = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);
    buf[n] = '\0';
    comm_end = strrchr(buf, ')');
    if (comm_end == NULL ||
        sscanf(comm_end + 1,
               " %c %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s"
               " %*s %*s %" SCNd64, state_out, threads_out) != 2) {
        return -1;
    }
    return 0;
}

/* Wait until the leader is a zombie with exactly want_threads threads. */
static int wait_zombie(pid_t child, int64_t want_threads, double timeout_ms) {
    double deadline = now_ms() + timeout_ms;

    for (;;) {
        char state_char;
        int64_t threads;

        if (read_stat(child, &state_char, &threads) == 0 &&
            state_char == 'Z' && threads == want_threads) {
            return 0;
        }
        if (now_ms() >= deadline) {
            return -1;
        }
        sleep_ms(1);
    }
}

static int proc_num(void) {
    return atomic_load_explicit(&region->proc_num, memory_order_acquire);
}

static shrreg_proc_slot_t *find_slot(int32_t pid) {
    for (int i = 0; i < proc_num(); i++) {
        if (atomic_load_explicit(&region->procs[i].pid, memory_order_acquire) ==
            pid) {
            return &region->procs[i];
        }
    }
    return NULL;
}

static uint64_t report(void) {
    return get_current_device_memory_usage(DEV);
}

static void expect_u64(const char *what, uint64_t got, uint64_t want) {
    if (got != want) {
        fprintf(stderr, "%s: got %" PRIu64 ", want %" PRIu64 "\n", what, got,
                want);
        failures++;
    }
}

static void expect_true(const char *what, int condition) {
    if (!condition) {
        fprintf(stderr, "%s\n", what);
        failures++;
    }
}

static void *block_forever(void *arg) {
    (void)arg;
    for (;;) {
        pause();
    }
    return NULL;
}

static pid_t spawn_charged_child(child_end_t end) {
    pid_t child;

    atomic_store_explicit(&state->charged, 0, memory_order_release);
    child = fork();
    if (child < 0) {
        perror("fork");
        return -1;
    }
    if (child == 0) {
        pthread_t thread;

        ensure_initialized();
        if (add_gpu_device_memory_usage(getpid(), DEV, CHARGE, 2) != 0) {
            _exit(3);
        }
        if (end == END_EXIT_HANDLER_THEN_WAIT) {
            shrreg_proc_slot_t *self = find_slot(getpid());
            int suspended, resumed;

            /* Suspend and resume still work before the exit mark. */
            raise(SIGUSR2);
            suspended = atomic_load_explicit(&self->status, memory_order_acquire) == 2;
            raise(SIGUSR1);
            resumed = atomic_load_explicit(&self->status, memory_order_acquire) == 1;
            atomic_store_explicit(&state->suspend_resume_ok, suspended && resumed,
                                  memory_order_release);
            /* What atexit runs before the driver tears the context down. */
            exit_handler();
            /* A suspend signal handled after the mark must not undo it. */
            raise(SIGUSR2);
            /* ENSURE_RUNNING spins on this; teardown calls must not block. */
            atomic_store_explicit(&state->runs_after_exit_handler,
                                  wait_status_self(1), memory_order_release);
        }
        if (end == END_ODD_SEQLOCK_THEN_WAIT) {
            /* As if killed between the two increments of an update. */
            atomic_fetch_add_explicit(&find_slot(getpid())->seqlock, 1,
                                      memory_order_release);
        }
        if (end == END_REFUND_IN_TWO_STEPS) {
            /* rm_gpu_device_memory_usage, paused inside its update. */
            shrreg_proc_slot_t *self = find_slot(getpid());

            atomic_fetch_add_explicit(&self->seqlock, 1, memory_order_release);
            atomic_store_explicit(&state->charged, 1, memory_order_release);
            while (atomic_load_explicit(&state->refund_step, memory_order_acquire) != 1) {
                sleep_ms(1);
            }
            atomic_fetch_sub_explicit(&self->used[DEV].total, CHARGE, memory_order_release);
            atomic_fetch_sub_explicit(&self->used[DEV].data_size, CHARGE, memory_order_release);
            atomic_fetch_add_explicit(&self->seqlock, 1, memory_order_release);
            atomic_store_explicit(&state->refund_step, 2, memory_order_release);
        }
        if (end == END_MAIN_THREAD_ONLY &&
            pthread_create(&thread, NULL, block_forever, NULL) != 0) {
            _exit(4);
        }
        atomic_store_explicit(&state->charged, 1, memory_order_release);
        switch (end) {
        case END_EXIT:
            exit(0);
        case END_UNDERSCORE_EXIT:
            _exit(0);
        case END_MAIN_THREAD_ONLY:
            /* End the leader thread only; the other thread keeps running. */
            syscall(SYS_exit, 0);
            break;
        case END_WAIT_FOR_KILL:
        case END_EXIT_HANDLER_THEN_WAIT:
        case END_ODD_SEQLOCK_THEN_WAIT:
        case END_REFUND_IN_TWO_STEPS:
            break;
        }
        for (;;) {
            pause();
        }
    }
    if (wait_charged(TEST_TIMEOUT_MS) != 0) {
        fprintf(stderr, "child %d never charged its slot\n", child);
        kill(child, SIGKILL);
        reap(child);
        return -1;
    }
    return child;
}

static void expect_gone(const char *name, pid_t child) {
    char what[128];

    snprintf(what, sizeof(what), "%s: report after exit", name);
    expect_u64(what, report(), 0);
    snprintf(what, sizeof(what), "%s: exited slot left in the table", name);
    expect_true(what, find_slot(child) == NULL && proc_num() == 1);
}

/* A live process keeps counting, and no reader removes its slot. */
static void test_live_child_counts(void) {
    pid_t child = spawn_charged_child(END_WAIT_FOR_KILL);

    if (child < 0) {
        failures++;
        return;
    }
    expect_u64("live: report", report(), CHARGE);
    expect_u64("live: oom view", get_gpu_memory_usage(DEV), CHARGE);
    expect_true("live: slot was removed", find_slot(child) != NULL);
    kill(child, SIGKILL);
    reap(child);
    expect_gone("live then SIGKILL", child);
}

/*
 * exit_handler runs from atexit, while the process still holds its memory
 * and its teardown still frees through the slot.  It must keep counting.
 */
static void test_exit_handler_keeps_counting_until_gone(void) {
    pid_t child = spawn_charged_child(END_EXIT_HANDLER_THEN_WAIT);
    shrreg_proc_slot_t *slot;

    if (child < 0) {
        failures++;
        return;
    }
    slot = find_slot(child);
    expect_true("exiting: exit_handler dropped the slot's pid", slot != NULL);
    if (slot != NULL) {
        expect_true("exiting: exit mark lost (to a late SIGUSR2?)",
                    atomic_load_explicit(&slot->status, memory_order_acquire) == 0);
    }
    expect_true("exiting: suspend or resume stopped working",
                atomic_load_explicit(&state->suspend_resume_ok,
                                     memory_order_acquire) == 1);
    expect_true("exiting: CUDA calls after exit_handler would block",
                atomic_load_explicit(&state->runs_after_exit_handler,
                                     memory_order_acquire) == 1);
    expect_u64("exiting: report", report(), CHARGE);
    expect_u64("exiting: oom view", get_gpu_memory_usage(DEV), CHARGE);
    kill(child, SIGKILL);
    reap(child);
    expect_gone("exiting then gone", child);
}

static void test_ended_child(const char *name, child_end_t end, int sigkill,
                             int leave_zombie) {
    pid_t child = spawn_charged_child(end);

    if (child < 0) {
        failures++;
        return;
    }
    if (sigkill) {
        kill(child, SIGKILL);
    }
    if (leave_zombie) {
        if (wait_zombie(child, 1, TEST_TIMEOUT_MS) != 0) {
            fprintf(stderr, "%s: child %d never became a zombie\n", name, child);
            failures++;
        }
    } else if (reap(child) != 0) {
        fprintf(stderr, "%s: waitpid failed: %s\n", name, strerror(errno));
        failures++;
    }
    expect_gone(name, child);
    if (leave_zombie) {
        reap(child);
    }
}

/*
 * The leader shows Z as soon as its own thread exits, but the process and
 * its memory live on in the other threads.  Only the last thread counts.
 */
static void test_zombie_leader_with_live_thread(void) {
    pid_t child = spawn_charged_child(END_MAIN_THREAD_ONLY);

    if (child < 0) {
        failures++;
        return;
    }
    if (wait_zombie(child, 2, TEST_TIMEOUT_MS) != 0) {
        fprintf(stderr, "leader zombie: child %d never reached Z with 2 threads\n",
                child);
        failures++;
    }
    expect_u64("leader zombie: report", report(), CHARGE);
    expect_true("leader zombie: slot was removed", find_slot(child) != NULL);

    kill(child, SIGKILL);
    if (wait_zombie(child, 1, TEST_TIMEOUT_MS) != 0) {
        fprintf(stderr, "leader zombie: child %d never lost its last thread\n",
                child);
        failures++;
    }
    expect_gone("leader zombie, last thread gone", child);
    reap(child);
}

/*
 * An owner killed between the two increments of an update leaves its
 * seqlock odd.  Neither the reporting path nor the OOM path may wait on it.
 */
static void test_dead_writer_does_not_hang_readers(void) {
    pid_t child = spawn_charged_child(END_ODD_SEQLOCK_THEN_WAIT);
    double start;
    uint64_t usage;

    if (child < 0) {
        failures++;
        return;
    }
    kill(child, SIGKILL);
    reap(child);

    start = now_ms();
    usage = get_gpu_memory_usage(DEV);
    expect_true("dead writer: oom view waited on the seqlock",
                now_ms() - start < 1000.0);
    expect_u64("dead writer: oom view", usage, 0);
    start = now_ms();
    usage = report();
    expect_true("dead writer: report waited on the seqlock",
                now_ms() - start < 1000.0);
    expect_u64("dead writer: report", usage, 0);
    expect_gone("dead writer", child);
}

/*
 * Cleaning up after a dead process must not move a live slot: its owner
 * writes through a pointer it validated without the lock.  The dead slot is
 * zeroed in place and only trailing dead slots leave the table.
 */
static void test_reap_keeps_live_slot_in_place(void) {
    pid_t dead = spawn_charged_child(END_WAIT_FOR_KILL);
    pid_t live = spawn_charged_child(END_WAIT_FOR_KILL);
    shrreg_proc_slot_t *before;

    if (dead < 0 || live < 0) {
        failures++;
        return;
    }
    before = find_slot(live);
    kill(dead, SIGKILL);
    reap(dead);
    expect_u64("in place: report", report(), CHARGE);
    expect_true("in place: dead slot still in use", find_slot(dead) == NULL);
    expect_true("in place: live slot was moved", find_slot(live) == before);
    expect_true("in place: table changed size", proc_num() == 3);

    kill(live, SIGKILL);
    reap(live);
    expect_gone("in place, then trailing", live);
}

static void stop_child(pid_t child) {
    if (child > 0) {
        kill(child, SIGKILL);
        reap(child);
    }
}

/*
 * A new process registers while a live one is in the middle of a refund and
 * dead slots sit below it.  The refund must land in the live slot, or its
 * memory stays charged and its odd seqlock blocks every reader.
 */
static void test_registration_keeps_live_slot_in_place(void) {
    pid_t dead = spawn_charged_child(END_WAIT_FOR_KILL);
    pid_t dead2 = spawn_charged_child(END_WAIT_FOR_KILL);
    pid_t live;
    pid_t newcomer;
    shrreg_proc_slot_t *freed;
    shrreg_proc_slot_t *before;
    shrreg_proc_slot_t *after;

    atomic_store_explicit(&state->refund_step, 0, memory_order_release);
    live = spawn_charged_child(END_REFUND_IN_TWO_STEPS);
    if (dead < 0 || dead2 < 0 || live < 0) {
        failures++;
        stop_child(dead);
        stop_child(dead2);
        stop_child(live);
        return;
    }
    freed = find_slot(dead);
    before = find_slot(live);
    stop_child(dead);
    stop_child(dead2);
    newcomer = spawn_charged_child(END_WAIT_FOR_KILL);
    if (newcomer < 0) {
        failures++;
        stop_child(live);
        return;
    }
    after = find_slot(live);
    expect_true("registration: live slot was moved", after == before);
    expect_true("registration: dead slot was not reused",
                find_slot(newcomer) == freed);
    expect_true("registration: table changed size", proc_num() == 4);

    atomic_store_explicit(&state->refund_step, 1, memory_order_release);
    double deadline = now_ms() + TEST_TIMEOUT_MS;
    while (atomic_load_explicit(&state->refund_step, memory_order_acquire) != 2 &&
           now_ms() < deadline) {
        sleep_ms(1);
    }
    expect_true("registration: the refund never finished",
                atomic_load_explicit(&state->refund_step, memory_order_acquire) == 2);
    expect_true("registration: live slot left with an odd seqlock",
                (atomic_load_explicit(&after->seqlock, memory_order_acquire) & 1) == 0);
    expect_u64("registration: live slot's usage after its refund",
               atomic_load_explicit(&after->used[DEV].total, memory_order_acquire), 0);

    stop_child(newcomer);
    stop_child(live);
    expect_gone("registration", live);
}

/* An OOM check retries as long as the sweep reports that it freed a charge. */
static void test_sweep_reports_each_charge_once(void) {
    pid_t dead = spawn_charged_child(END_WAIT_FOR_KILL);
    pid_t live = spawn_charged_child(END_WAIT_FOR_KILL);
    shrreg_proc_slot_t *before;
    shrreg_proc_slot_t *freed;

    if (dead < 0 || live < 0) {
        failures++;
        return;
    }
    freed = find_slot(dead);
    before = find_slot(live);
    kill(dead, SIGKILL);
    reap(dead);
    lock_shrreg();
    expect_true("sweep: dead slot kept", clear_proc_slot_nolock(1) == 1);
    expect_true("sweep: live slot was moved", find_slot(live) == before);
    expect_true("sweep: nothing left, but reported progress",
                clear_proc_slot_nolock(1) == 0);
    /* Older libraries set PID 0 on exit and leave the usage behind. */
    atomic_store_explicit(&freed->used[DEV].total, CHARGE, memory_order_release);
    expect_true("sweep: usage of a PID 0 slot kept", clear_proc_slot_nolock(1) == 1);
    expect_true("sweep: PID 0 slot reported twice", clear_proc_slot_nolock(1) == 0);
    unlock_shrreg();
    expect_u64("sweep: oom view", get_gpu_memory_usage(DEV), CHARGE);

    kill(live, SIGKILL);
    reap(live);
    expect_gone("sweep", live);
}

/*
 * Older libraries set only PID and status to 0 on exit.  The slot must not
 * keep the host PID, or a process that gets the same one is matched to it.
 */
static void test_sweep_empties_pid_zero_slot(void) {
    const int hostpid = 424242;
    pid_t old = spawn_charged_child(END_WAIT_FOR_KILL);
    pid_t live = spawn_charged_child(END_WAIT_FOR_KILL);
    shrreg_proc_slot_t *slot;

    if (old < 0 || live < 0) {
        failures++;
        return;
    }
    slot = find_slot(old);
    kill(old, SIGKILL);
    reap(old);
    atomic_store_explicit(&slot->used[DEV].total, 0, memory_order_release);
    atomic_store_explicit(&slot->used[DEV].data_size, 0, memory_order_release);
    atomic_store_explicit(&slot->hostpid, hostpid, memory_order_release);
    atomic_store_explicit(&slot->monitorused[DEV], CHARGE, memory_order_release);
    atomic_store_explicit(&slot->device_util[DEV].sm_util, 50, memory_order_release);
    atomic_store_explicit(&slot->status, 0, memory_order_release);
    atomic_store_explicit(&slot->pid, 0, memory_order_release);

    lock_shrreg();
    expect_true("PID 0: reported a charge that was not there",
                clear_proc_slot_nolock(1) == 0);
    unlock_shrreg();
    expect_true("PID 0: host PID kept", find_proc_by_hostpid(hostpid) == NULL);
    expect_u64("PID 0: monitored usage",
               atomic_load_explicit(&slot->monitorused[DEV], memory_order_acquire), 0);
    expect_u64("PID 0: utilization",
               atomic_load_explicit(&slot->device_util[DEV].sm_util, memory_order_acquire), 0);

    kill(live, SIGKILL);
    reap(live);
    expect_gone("PID 0", live);
}

/* A reader must not wait for the lock; it still reports the right value. */
static void test_reader_does_not_wait_for_lock(void) {
    pid_t child = spawn_charged_child(END_WAIT_FOR_KILL);

    if (child < 0) {
        failures++;
        return;
    }
    kill(child, SIGKILL);
    reap(child);

    lock_shrreg();
    double start = now_ms();
    uint64_t usage = report();
    expect_true("lock held: reader waited for the lock",
                now_ms() - start < 1000.0);
    expect_u64("lock held: report", usage, 0);
    expect_true("lock held: slot removed without the lock",
                find_slot(child) != NULL);
    unlock_shrreg();

    expect_gone("lock released", child);
}

int main(void) {
    char cache_path[] = "/tmp/hami-exited-slot.XXXXXX";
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

    state = mmap(NULL, sizeof(*state), PROT_READ | PROT_WRITE,
                 MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (state == MAP_FAILED) {
        perror("mmap(test state)");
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

    test_live_child_counts();
    test_exit_handler_keeps_counting_until_gone();
    test_ended_child("exit(0)", END_EXIT, 0, 0);
    test_ended_child("_exit(0)", END_UNDERSCORE_EXIT, 0, 0);
    test_ended_child("SIGKILL", END_WAIT_FOR_KILL, 1, 0);
    test_ended_child("SIGKILL zombie", END_WAIT_FOR_KILL, 1, 1);
    test_zombie_leader_with_live_thread();
    test_reader_does_not_wait_for_lock();
    test_dead_writer_does_not_hang_readers();
    test_reap_keeps_live_slot_in_place();
    test_registration_keeps_live_slot_in_place();
    test_sweep_reports_each_charge_once();
    test_sweep_empties_pid_zero_slot();

    unlink(cache_path);
    munmap(region, SHARED_REGION_SIZE_MAGIC);
    munmap(state, sizeof(*state));
    if (failures != 0) {
        fprintf(stderr, "%d exited slot check(s) failed\n", failures);
        return 1;
    }
    puts("exited slot usage tests passed");
    return 0;
}
