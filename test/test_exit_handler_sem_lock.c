/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * GPU-free regression test for exit_handler() semaphore ownership.
 * When a thread exits while a peer thread in the same process holds
 * lock_shrreg(), exit_handler() must not steal and post region->sem;
 * otherwise the peer's unlock_shrreg() posts a second time and leaves
 * sem == 2 permanently.  When the exiting thread itself holds lock_shrreg(),
 * exit_handler() must still release it.
 */
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "multiprocess/multiprocess_memory_limit.h"

static _Atomic int peer_locked;
static _Atomic int peer_unlock_now;
static _Atomic int peer_unlocked;
static const char *g_cache_path;

static void sleep_ms(int ms) {
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (ms % 1000) * 1000000L;
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
    }
}

static int inspect_cache(const char *path, int *sem_val_out, size_t *owner_out) {
    int fd = open(path, O_RDWR);
    if (fd < 0) {
        return -1;
    }
    shared_region_t *r = (shared_region_t *)mmap(NULL, SHARED_REGION_SIZE_MAGIC,
                                                 PROT_READ | PROT_WRITE,
                                                 MAP_SHARED, fd, 0);
    close(fd);
    if (r == MAP_FAILED) {
        return -1;
    }
    int val = -1;
    int rc = sem_getvalue(&r->sem, &val);
    size_t owner = atomic_load_explicit(&r->owner_pid, memory_order_acquire);
    munmap(r, SHARED_REGION_SIZE_MAGIC);
    if (rc != 0) {
        return -1;
    }
    *sem_val_out = val;
    *owner_out = owner;
    return 0;
}

static int wait_child(pid_t child, int *status_out) {
    pid_t waited;
    do {
        waited = waitpid(child, status_out, 0);
    } while (waited < 0 && errno == EINTR);
    return waited == child ? 0 : -1;
}

/* Registered before ensure_initialized(), so atexit LIFO runs exit_handler()
 * first and this handler second, giving the peer thread time to unlock before
 * _exit() terminates the process (as CUDA/C++ teardown does in practice). */
static void late_teardown_atexit(void) {
    int sem_val = -1;
    size_t owner = 0;
    if (inspect_cache(g_cache_path, &sem_val, &owner) != 0 ||
        sem_val != 0 || owner != (size_t)getpid()) {
        fprintf(stderr, "FAIL: exit_handler modified peer lock (sem=%d owner=%zu pid=%d)\n",
                sem_val, owner, (int)getpid());
        _exit(4);
    }
    atomic_store_explicit(&peer_unlock_now, 1, memory_order_release);
    for (int i = 0; i < 5000; i++) {
        if (atomic_load_explicit(&peer_unlocked, memory_order_acquire)) {
            return;
        }
        sleep_ms(1);
    }
    fprintf(stderr, "FAIL: timed out waiting for peer thread to unlock_shrreg\n");
    _exit(3);
}

static void *peer_lock_holder(void *arg) {
    (void)arg;
    lock_shrreg();
    atomic_store_explicit(&peer_locked, 1, memory_order_release);
    while (!atomic_load_explicit(&peer_unlock_now, memory_order_acquire)) {
        sleep_ms(1);
    }
    unlock_shrreg();
    atomic_store_explicit(&peer_unlocked, 1, memory_order_release);
    return NULL;
}

static int test_peer_thread_holds_lock(const char *cache_path) {
    unlink(cache_path);
    pid_t child = fork();
    if (child < 0) {
        return -1;
    }
    if (child == 0) {
        g_cache_path = cache_path;
        setenv("CUDA_DEVICE_MEMORY_SHARED_CACHE", cache_path, 1);
        atexit(late_teardown_atexit);
        ensure_initialized();

        pthread_t th;
        if (pthread_create(&th, NULL, peer_lock_holder, NULL) != 0) {
            _exit(2);
        }
        while (!atomic_load_explicit(&peer_locked, memory_order_acquire)) {
            sleep_ms(1);
        }
        exit(0);
    }
    int status = 0;
    if (wait_child(child, &status) != 0 || !WIFEXITED(status) ||
        WEXITSTATUS(status) != 0) {
        fprintf(stderr, "FAIL: peer_thread_holds_lock child status=%d\n", status);
        return -1;
    }
    int sem_val = -1;
    size_t owner = 999;
    if (inspect_cache(cache_path, &sem_val, &owner) != 0) {
        fprintf(stderr, "FAIL: inspect_cache failed\n");
        return -1;
    }
    if (sem_val != 1 || owner != 0) {
        fprintf(stderr, "FAIL: peer_thread_holds_lock got sem=%d owner=%zu (want sem=1 owner=0)\n",
                sem_val, owner);
        return -1;
    }
    printf("OK   peer thread holding lock_shrreg across exit() leaves sem=1 owner=0\n");
    return 0;
}

static int test_exiting_thread_holds_lock(const char *cache_path) {
    unlink(cache_path);
    pid_t child = fork();
    if (child < 0) {
        return -1;
    }
    if (child == 0) {
        setenv("CUDA_DEVICE_MEMORY_SHARED_CACHE", cache_path, 1);
        ensure_initialized();
        lock_shrreg();
        exit(0);
    }
    int status = 0;
    if (wait_child(child, &status) != 0 || !WIFEXITED(status) ||
        WEXITSTATUS(status) != 0) {
        fprintf(stderr, "FAIL: exiting_thread_holds_lock child status=%d\n", status);
        return -1;
    }
    int sem_val = -1;
    size_t owner = 999;
    if (inspect_cache(cache_path, &sem_val, &owner) != 0) {
        fprintf(stderr, "FAIL: inspect_cache failed\n");
        return -1;
    }
    if (sem_val != 1 || owner != 0) {
        fprintf(stderr, "FAIL: exiting_thread_holds_lock got sem=%d owner=%zu (want sem=1 owner=0)\n",
                sem_val, owner);
        return -1;
    }
    printf("OK   exiting thread holding lock_shrreg releases sem=1 owner=0\n");
    return 0;
}

int main(void) {
    char cache_path[] = "/tmp/test_exit_sem_XXXXXX";
    int fd = mkstemp(cache_path);
    if (fd < 0) {
        perror("mkstemp");
        return 1;
    }
    close(fd);
    unlink(cache_path);

    int rc = 0;
    if (test_peer_thread_holds_lock(cache_path) != 0) {
        rc = 1;
    }
    if (test_exiting_thread_holds_lock(cache_path) != 0) {
        rc = 1;
    }
    unlink(cache_path);
    printf("%s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
}
