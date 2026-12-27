// Copyright 2026 The HAMi Authors.
#include <cuda.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

#undef cuGetProcAddress
extern CUresult cuGetProcAddress(const char *, void **, int, cuuint64_t);

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL: %s\n", #expr); exit(1); } } while (0)

#ifdef REENTRY_DRIVER
extern void check_waiter(void);

/* This driver exports only v2. Use the same caller during and after loading. */
static void check_handles(void) {
    void *driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    CHECK(driver);
    CHECK(dlsym(RTLD_DEFAULT, "cuGetProcAddress") != NULL);
    CHECK(dlsym(RTLD_DEFAULT, "cuGetProcAddress_v2") != NULL);
    CHECK(dlsym(driver, "cuGetProcAddress") == NULL);
    CHECK(dlsym(driver, "cuGetProcAddress_v2") == dlsym(RTLD_DEFAULT, "cuGetProcAddress_v2"));
    CHECK(dlsym(RTLD_NEXT, "cuGetProcAddress") == NULL);
    CHECK(dlsym(RTLD_NEXT, "cuGetProcAddress_v2") == NULL);
    dlerror();
    dlclose(driver);
}

__attribute__((constructor)) static void query_during_load(void) {
    check_handles();
    void *entry = NULL;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    __typeof__(&cuGetProcAddress_v2) v2 = dlsym(RTLD_DEFAULT, "cuGetProcAddress_v2");
    __typeof__(&cuGetProcAddress) legacy = dlsym(RTLD_DEFAULT, "cuGetProcAddress");
    CHECK(v2 && legacy);
    CHECK(v2("cuInit", &entry, 2000, 0, &status) == CUDA_ERROR_NOT_INITIALIZED);
    CHECK(legacy("cuInit", &entry, 2000, 0) == CUDA_ERROR_NOT_INITIALIZED);
    CHECK(!entry && status == CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND);
    check_waiter();
}

CUresult cuInit(unsigned int flags) { return CUDA_SUCCESS; }

CUresult cuGetProcAddress_v2(const char *name, void **entry, int version, cuuint64_t flags,
                             CUdriverProcAddressQueryResult *status) {
    check_handles();
    *entry = (void *)cuInit;
    *status = CU_GET_PROC_ADDRESS_SUCCESS;
    return CUDA_SUCCESS;
}
#else
#include <errno.h>
#include <pthread.h>
#include <semaphore.h>
#include <time.h>

static sem_t start, ready, done;

static void resolve_init(void) {
    void *entry = NULL;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CHECK(cuGetProcAddress_v2("cuInit", &entry, 2000, 0, &status) == CUDA_SUCCESS);
    CHECK(entry == (void *)cuInit && status == CU_GET_PROC_ADDRESS_SUCCESS);
}

static void *worker(void *unused) {
    CHECK(sem_wait(&start) == 0);
    sem_post(&ready);
    CHECK(dlsym(RTLD_DEFAULT, "cuGetProcAddress_v2") == (void *)cuGetProcAddress_v2);
    sem_post(&done);
    resolve_init();
    return NULL;
}

/* Called by the driver constructor. Only this thread may skip pthread_once. */
void check_waiter(void) {
    sem_post(&start);
    CHECK(sem_wait(&ready) == 0);
    struct timespec limit;
    CHECK(clock_gettime(CLOCK_REALTIME, &limit) == 0);
    limit.tv_nsec += 100000000;
    limit.tv_sec += limit.tv_nsec / 1000000000;
    limit.tv_nsec %= 1000000000;
    CHECK(sem_timedwait(&done, &limit) == -1 && errno == ETIMEDOUT);
}

int main(void) {
    pthread_t thread;
    CHECK(sem_init(&start, 0, 0) == 0 && sem_init(&ready, 0, 0) == 0 && sem_init(&done, 0, 0) == 0);
    CHECK(pthread_create(&thread, NULL, worker, NULL) == 0);
    resolve_init();
    CHECK(pthread_join(thread, NULL) == 0);
    return 0;
}
#endif
