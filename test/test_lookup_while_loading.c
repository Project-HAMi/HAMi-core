// Copyright 2026 The HAMi Authors.
/* GPU-free: cuGetProcAddress_v2 before cuInit, first from a plugin's constructor.
 * It holds the loader lock while another thread waits for that lock to load the
 * driver. The other thread's load then fails, which must not undo the first. */
#include <cuda.h>
#include <dlfcn.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdio.h>
#include <string.h>

#undef cuGetProcAddress
extern CUresult cuGetProcAddress(const char *, void **, int, cuuint64_t);

static sem_t opening;
static pthread_t worker;
static __thread int is_worker;
static int failures;
static void *(*real_dlopen)(const char *, int);

void *dlopen(const char *path, int flags) {
    if (!is_worker || path == NULL || strcmp(path, "libcuda.so.1") != 0) return real_dlopen(path, flags);
    sem_post(&opening);
    real_dlopen(path, flags);
    return NULL;
}

static void *look_up(void *in_worker) {
    void *resolver = NULL, *entry = NULL;
    CUdriverProcAddressQueryResult status;
    is_worker = in_worker != NULL;
    if (cuGetProcAddress_v2("cuGetProcAddress_v2", &resolver, 2000, 0, &status) != CUDA_SUCCESS ||
        ((__typeof__(&cuGetProcAddress_v2))resolver)("cuInit", &entry, 2000, 0, &status) != CUDA_SUCCESS ||
        entry != (void *)cuInit) {
        fprintf(stderr, "FAIL lookup in the %s\n", is_worker ? "other thread" : "constructor");
        __atomic_add_fetch(&failures, 1, __ATOMIC_RELAXED);
    }
    return NULL;
}

void plugin_loading(void) {
    pthread_create(&worker, NULL, look_up, &opening);
    sem_wait(&opening);
    look_up(NULL);
}

int main(int argc, char **argv) {
    sem_init(&opening, 0, 0);
    real_dlopen = dlsym(RTLD_NEXT, "dlopen");
    if (argc < 2 || dlopen(argv[1], RTLD_NOW) == NULL) return 1;
    pthread_join(worker, NULL);
    void *entry;
    /* This driver only has the versioned resolver. */
    if (cuGetProcAddress("cuInit", &entry, 2000, 0) != CUDA_ERROR_NOT_SUPPORTED) return 1;
    return failures != 0 || cuInit(0) != CUDA_SUCCESS;
}
