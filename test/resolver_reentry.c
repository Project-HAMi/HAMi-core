// Copyright 2026 The HAMi Authors.
#include <cuda.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

#undef cuGetProcAddress
extern CUresult cuGetProcAddress(const char *, void **, int, cuuint64_t);

#define REQUIRE(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "FAIL: %s\n", #expr); \
        exit(1); \
    } \
} while (0)

#include <string.h>

#if defined(REENTRY_PLUGIN)
extern void check_inversion(void);

__attribute__((constructor)) static void plugin_init(void) {
    check_inversion();
}
#elif defined(REENTRY_PRIVATE)
CUresult cuGetProcAddress_v2(const char *name, void **entry, int version, cuuint64_t flags,
                             CUdriverProcAddressQueryResult *status) {
    *entry = (void *)cuInit;
    *status = CU_GET_PROC_ADDRESS_SUCCESS;
    return CUDA_SUCCESS;
}
#elif defined(REENTRY_DRIVER)
static __typeof__(&cuGetProcAddress_v2) cached;
static __typeof__(&cuInit) fallback;
extern void check_waiter(void);

/* This driver exports only v2. Use the same caller during and after loading. */
static void check_handles(void) {
    void *driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    REQUIRE(driver);
    REQUIRE(dlsym(RTLD_DEFAULT, "cuGetProcAddress") != NULL);
    REQUIRE(dlsym(RTLD_DEFAULT, "cuGetProcAddress_v2") != NULL);
    REQUIRE(dlsym(driver, "cuGetProcAddress") == NULL);
    REQUIRE(dlsym(driver, "cuGetProcAddress_v2") == dlsym(RTLD_DEFAULT, "cuGetProcAddress_v2"));
    REQUIRE(dlsym(RTLD_NEXT, "cuGetProcAddress") == NULL);
    REQUIRE(dlsym(RTLD_NEXT, "cuGetProcAddress_v2") == NULL);
    dlerror();
    dlclose(driver);
}

__attribute__((constructor)) static void query_during_load(void) {
    check_handles();
    void *entry = NULL;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    __typeof__(&cuGetProcAddress_v2) v2 = dlsym(RTLD_DEFAULT, "cuGetProcAddress_v2");
    __typeof__(&cuGetProcAddress) legacy = dlsym(RTLD_DEFAULT, "cuGetProcAddress");
    REQUIRE(v2 && legacy);
    REQUIRE(v2("cuInit", &entry, 2000, 0, &status) == CUDA_ERROR_NOT_INITIALIZED);
    REQUIRE(legacy("cuInit", &entry, 2000, 0) == CUDA_ERROR_NOT_INITIALIZED);
    REQUIRE(!entry && status == CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND);
    fallback = dlsym(RTLD_DEFAULT, "cuInit");
    REQUIRE(fallback && fallback(0) == CUDA_ERROR_NOT_INITIALIZED);
    void *private = dlopen("libreentry_private.so", RTLD_NOW | RTLD_LOCAL);
    REQUIRE(private);
    REQUIRE(!dlsym(private, "cuGetProcAddress"));
    cached = dlsym(private, "cuGetProcAddress_v2");
    REQUIRE(cached && cached != v2);
    check_waiter();
}

CUresult cuInit(unsigned int flags) { return CUDA_SUCCESS; }

CUresult cuGetProcAddress_v2(const char *name, void **entry, int version, cuuint64_t flags,
                             CUdriverProcAddressQueryResult *status) {
    check_handles();
    REQUIRE(fallback == dlsym(RTLD_DEFAULT, "cuInit"));
    return cached(name, entry, version, flags, status);
}
#else
#include <errno.h>
#include <pthread.h>
#include <semaphore.h>
#include <time.h>

static sem_t start, ready, done;
static int inversion;
/* With failing set, every load of libcuda fails except the slow one, which
 * works unless missing is set too. With late set, the slow one stops before it
 * is counted as loading instead of in dlopen. */
static int failing, missing, late, loads;
static __thread int slow_loader;
static void *(*open_library)(const char *, int);
static int (*run_once)(pthread_once_t *, void (*)(void));

/* Signal just before the worker enters the real loader. The plugin
 * constructor can now finish driver resolution on its own thread. */
void *dlopen(const char *path, int flags) {
    if (!open_library) open_library = dlsym(RTLD_NEXT, "dlopen");
    REQUIRE(open_library);
    if (inversion && path && strcmp(path, "libcuda.so.1") == 0 && !(flags & RTLD_NOLOAD))
        sem_post(&ready);
    if (failing && path && strcmp(path, "libcuda.so.1") == 0 && !(flags & RTLD_NOLOAD)) {
        __atomic_add_fetch(&loads, 1, __ATOMIC_RELAXED);
        if (!slow_loader) return NULL;
        if (!late) {
            sem_post(&ready);
            REQUIRE(sem_wait(&start) == 0);
        }
        if (missing) return NULL;
    }
    return open_library(path, flags);
}

/* The first call a lookup makes once it has seen that nothing is published. */
int pthread_once(pthread_once_t *control, void (*routine)(void)) {
    static __thread int stopped;
    if (!run_once) run_once = dlsym(RTLD_NEXT, "pthread_once");
    REQUIRE(run_once);
    if (late && slow_loader && !stopped) {
        stopped = 1;
        sem_post(&ready);
        REQUIRE(sem_wait(&start) == 0);
    }
    return run_once(control, routine);
}

/* Starts with cu, but is no CUDA function. */
void curl_reentry_symbol(void) {}

static void check_not_loaded(void) {
    void *entry = NULL;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    REQUIRE(cuInit(0) == CUDA_ERROR_NOT_INITIALIZED);
    REQUIRE(cuGetProcAddress_v2("cuInit", &entry, 2000, 0, &status) == CUDA_ERROR_NOT_INITIALIZED);
    REQUIRE(!entry);
    REQUIRE(dlsym(RTLD_DEFAULT, "curl_reentry_symbol") == (void *)curl_reentry_symbol);
}

static void *load_slowly(void *unused) {
    slow_loader = 1;
    REQUIRE(dlsym(RTLD_DEFAULT, "curl_reentry_symbol") == (void *)curl_reentry_symbol);
    return NULL;
}

/* This thread cannot load libcuda while the other one is still loading it. With
 * late set, it settles the process as having no driver before the other loads. */
static void check_failed_load(void) {
    pthread_t thread;
    REQUIRE(pthread_create(&thread, NULL, load_slowly, NULL) == 0);
    REQUIRE(sem_wait(&ready) == 0);
    check_not_loaded();
    if (late)
        REQUIRE(loads == 1);
    else
        REQUIRE(dlsym(RTLD_DEFAULT, "cuMemAlloc_v2") == NULL);
    sem_post(&start);
    REQUIRE(pthread_join(thread, NULL) == 0);
    int settled = loads;
    REQUIRE(!late || settled == 2);
    if (missing) {
        check_not_loaded();
    } else {
        void *entry = NULL;
        CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
        REQUIRE(cuGetProcAddress_v2("cuInit", &entry, 2000, 0, &status) == CUDA_SUCCESS);
        REQUIRE(entry == (void *)cuInit && status == CU_GET_PROC_ADDRESS_SUCCESS);
        REQUIRE(cuInit(0) == CUDA_SUCCESS);
    }
    REQUIRE(loads == settled);
}

void check_inversion(void) {
    sem_post(&start);
    REQUIRE(sem_wait(&ready) == 0);
    void *entry = NULL;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    REQUIRE(cuGetProcAddress_v2("cuInit", &entry, 2000, 0, &status) == CUDA_SUCCESS);
    REQUIRE(entry == (void *)cuInit && status == CU_GET_PROC_ADDRESS_SUCCESS);
    REQUIRE(cuGetProcAddress("cuInit", &entry, 2000, 0) == CUDA_ERROR_NOT_SUPPORTED);
    REQUIRE(dlsym(RTLD_DEFAULT, "cuGetProcAddress_v2") == (void *)cuGetProcAddress_v2);
    REQUIRE(dlsym(RTLD_DEFAULT, "cuInit") == (void *)cuInit);
}

static void resolve_init(void) {
    void *entry = NULL;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    REQUIRE(cuGetProcAddress_v2("cuInit", &entry, 2000, 0, &status) == CUDA_SUCCESS);
    REQUIRE(entry == (void *)cuInit && status == CU_GET_PROC_ADDRESS_SUCCESS);
}

static void *worker(void *unused) {
    REQUIRE(sem_wait(&start) == 0);
    if (inversion) {
        resolve_init();
        return NULL;
    }
    sem_post(&ready);
    REQUIRE(dlsym(RTLD_DEFAULT, "cuGetProcAddress_v2") == (void *)cuGetProcAddress_v2);
    sem_post(&done);
    resolve_init();
    return NULL;
}

/* Hold the driver constructor longer than the former 250 ms deadline.
 * The ordinary waiter must still succeed on its first attempt. */
void check_waiter(void) {
    if (inversion || failing) return;
    sem_post(&start);
    REQUIRE(sem_wait(&ready) == 0);
    struct timespec limit;
    REQUIRE(clock_gettime(CLOCK_REALTIME, &limit) == 0);
    limit.tv_nsec += 600000000;
    limit.tv_sec += limit.tv_nsec / 1000000000;
    limit.tv_nsec %= 1000000000;
    REQUIRE(sem_timedwait(&done, &limit) == -1 && errno == ETIMEDOUT);
}

int main(int argc, char **argv) {
    pthread_t thread;
    missing = argc > 1 && strcmp(argv[1], "missing") == 0;
    late = argc > 1 && strcmp(argv[1], "late") == 0;
    failing = missing || late || (argc > 1 && strcmp(argv[1], "failed") == 0);
    inversion = argc > 1 && !failing;
    open_library = dlsym(RTLD_NEXT, "dlopen");
    run_once = dlsym(RTLD_NEXT, "pthread_once");
    REQUIRE(open_library && run_once);
    REQUIRE(sem_init(&start, 0, 0) == 0 && sem_init(&ready, 0, 0) == 0 && sem_init(&done, 0, 0) == 0);
    if (failing) {
        check_failed_load();
        return 0;
    }
    REQUIRE(pthread_create(&thread, NULL, worker, NULL) == 0);
    if (inversion)
        REQUIRE(dlopen(argv[1], RTLD_NOW | RTLD_LOCAL));
    else
        resolve_init();
    REQUIRE(pthread_join(thread, NULL) == 0);
    resolve_init();
    void *private = dlopen("libreentry_private.so", RTLD_NOW | RTLD_NOLOAD);
    REQUIRE(private && dlsym(private, "cuGetProcAddress_v2") == (void *)cuGetProcAddress_v2);
    dlclose(private);
    return 0;
}
#endif
