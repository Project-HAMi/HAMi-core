// Copyright 2026 The HAMi Authors.
// The restore hook looks up the host PID under a lock. A thread cancelled inside
// the lookup must not leave that lock held, and a fork child must not wait on a
// lock a thread of the parent held when it forked. A restore is simulated by
// wiping this process's slot in the cache file, as a recreated file looks.
// Run under LD_PRELOAD=libvgpu.so with a GPU, LIBCUDA_LOG_LEVEL=4 (the log writes are the cancellation
// points inside the lookup) and a private CUDA_DEVICE_MEMORY_SHARED_CACHE; exit 77 (skip) without them,
// or when the cache in use is not that private file.
#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <semaphore.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "multiprocess/multiprocess_memory_limit.h"

#define CANCELS 600
#define FORKS 100

static void (*restore_hook)(void);
static shared_region_t *region;
static atomic_int stop_looping;

// The cache path can be moved by the environment or by /overrideEnv, so take it from the mapping
// and use it only when it is the private file asked for.
static shared_region_t *map_cache(void) {
    const char *private_cache = getenv("CUDA_DEVICE_MEMORY_SHARED_CACHE");
    FILE *maps = fopen("/proc/self/maps", "r");
    char line[1024];
    shared_region_t *mapped = NULL;

    while (maps != NULL && fgets(line, sizeof(line), maps) != NULL && mapped == NULL) {
        char *path = strchr(line, '/');
        size_t len = path == NULL ? 0 : strlen(path);

        if (len > 7 && strncmp(path + len - 7, ".cache\n", 7) == 0) {
            path[len - 1] = '\0';
            // The wipe below hides every live slot: only ever do it to a file made for this test.
            int fd = private_cache != NULL && strcmp(path, private_cache) == 0 ? open(path, O_RDWR) : -1;
            if (fd >= 0) {
                void *p = mmap(NULL, sizeof(shared_region_t), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                mapped = p == MAP_FAILED ? NULL : p;
                close(fd);
            }
        }
    }
    if (maps != NULL) fclose(maps);
    return mapped;
}

static void wipe_own_slot(void) {
    for (int i = 0; i < SHARED_REGION_MAX_PROCESS_NUM; i++) {
        if (region->procs[i].pid == getpid()) {
            memset(&region->procs[i], 0, sizeof(region->procs[i]));
        }
    }
    region->proc_num = 0;
}

static atomic_int cancelled_in_hook;

static void count_cancel(void *unused) {
    (void)unused;
    atomic_fetch_add(&cancelled_in_hook, 1);
}

static void *wipe_and_hook(void *unused) {
    (void)unused;
    wipe_own_slot();
    pthread_cleanup_push(count_cancel, NULL);
    restore_hook();
    pthread_cleanup_pop(0);
    return NULL;
}

static void *hook_forever(void *unused) {
    (void)unused;
    while (!atomic_load(&stop_looping)) {
        wipe_and_hook(NULL);
    }
    return NULL;
}

static int test_cancel_during_lookup_keeps_the_hook_usable(void) {
    alarm(60);  // a lock left held turns into a hang in the join or the hook
    for (int i = 0; i < CANCELS; i++) {
        pthread_t t;
        // Even rounds cancel early (the slot registration), odd rounds across the lookup.
        int64_t delay_us = i % 2 == 0 ? (i / 2 % 25) * 10 : (i / 2 % 25) * 60;
        struct timespec ts = {0, delay_us * 1000};

        pthread_create(&t, NULL, wipe_and_hook, NULL);
        nanosleep(&ts, NULL);
        pthread_cancel(t);
        pthread_join(t, NULL);
    }
    wipe_and_hook(NULL);
    alarm(0);
    int sem_value = -1;
    sem_getvalue(&region->sem, &sem_value);
    if (sem_value != 1) {
        fprintf(stderr, "FAIL: region semaphore is %d after the cancels, a cancelled thread kept it\n", sem_value);
        return 1;
    }
    if (atomic_load(&cancelled_in_hook) == 0) {
        fprintf(stderr, "FAIL: no cancel landed inside the hook, the test checks nothing\n");
        return 1;
    }
    return 0;
}

static int test_fork_child_does_not_wait_on_the_parents_lock(void) {
    pthread_t looper;
    int failed = 0;

    alarm(60);  // children that wait on a held lock each take their own alarm, so bound the whole run
    atomic_store(&stop_looping, 0);
    pthread_create(&looper, NULL, hook_forever, NULL);
    for (int i = 0; i < FORKS; i++) {
        pid_t pid = fork();
        int status;

        if (pid == 0) {
            alarm(10);
            restore_hook();
            _exit(0);
        }
        waitpid(pid, &status, 0);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            failed++;
        }
        usleep(2000);
    }
    atomic_store(&stop_looping, 1);
    pthread_join(looper, NULL);
    alarm(0);
    if (failed != 0) {
        fprintf(stderr, "FAIL: %d of %d fork children did not return from the hook\n", failed, FORKS);
    }
    return failed != 0;
}

// usage: test_restore_hook_threads [cancel|fork]: one check, both when omitted.
int main(int argc, char **argv) {
    const char *only = argc > 1 ? argv[1] : "";
    CUdevice dev;
    CUcontext ctx;
    CUdeviceptr mem;
    int failures = 0;

    restore_hook = (void (*)(void))dlsym(RTLD_DEFAULT, "hami_core_restore_hook");
    if (restore_hook == NULL) {
        fprintf(stderr, "SKIP: libvgpu.so not preloaded\n");
        return 77;
    }
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&dev, 0) != CUDA_SUCCESS ||
            cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS || cuCtxSetCurrent(ctx) != CUDA_SUCCESS ||
            cuMemAlloc(&mem, 64 << 20) != CUDA_SUCCESS) {
        fprintf(stderr, "SKIP: no usable GPU\n");
        return 77;
    }
    region = map_cache();
    if (region == NULL) {
        fprintf(stderr, "SKIP: cache file not mapped\n");
        return 77;
    }
    if (*only == '\0' || strcmp(only, "cancel") == 0) {
        failures += test_cancel_during_lookup_keeps_the_hook_usable();
    }
    if (*only == '\0' || strcmp(only, "fork") == 0) {
        failures += test_fork_child_does_not_wait_on_the_parents_lock();
    }
    if (failures == 0) {
        printf("ok (%d of %d cancels landed inside the hook)\n", atomic_load(&cancelled_in_hook), CANCELS);
    }
    return failures != 0;
}
