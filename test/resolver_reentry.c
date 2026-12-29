// Copyright 2026 The HAMi Authors.
#include <cuda.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

#undef cuGetProcAddress
extern CUresult cuGetProcAddress(const char *, void **, int, cuuint64_t);

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL: %s\n", #expr); exit(1); } } while (0)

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
    fallback = dlsym(RTLD_DEFAULT, "cuInit");
    CHECK(fallback && fallback(0) == CUDA_ERROR_NOT_INITIALIZED);
    void *private = dlopen("libreentry_private.so", RTLD_NOW | RTLD_LOCAL);
    CHECK(private);
    CHECK(!dlsym(private, "cuGetProcAddress"));
    cached = dlsym(private, "cuGetProcAddress_v2");
    CHECK(cached && cached != v2);
    check_waiter();
}

CUresult cuInit(unsigned int flags) { return CUDA_SUCCESS; }

CUresult cuGetProcAddress_v2(const char *name, void **entry, int version, cuuint64_t flags,
                             CUdriverProcAddressQueryResult *status) {
    check_handles();
    CHECK(fallback == dlsym(RTLD_DEFAULT, "cuInit"));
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
    CHECK(open_library);
    if (inversion && path && strcmp(path, "libcuda.so.1") == 0 && !(flags & RTLD_NOLOAD))
        sem_post(&ready);
    if (failing && path && strcmp(path, "libcuda.so.1") == 0 && !(flags & RTLD_NOLOAD)) {
        __atomic_add_fetch(&loads, 1, __ATOMIC_RELAXED);
        if (!slow_loader) return NULL;
        if (!late) {
            sem_post(&ready);
            CHECK(sem_wait(&start) == 0);
        }
        if (missing) return NULL;
    }
    return open_library(path, flags);
}

/* The first call a lookup makes once it has seen that nothing is published. */
int pthread_once(pthread_once_t *control, void (*routine)(void)) {
    static __thread int stopped;
    if (!run_once) run_once = dlsym(RTLD_NEXT, "pthread_once");
    CHECK(run_once);
    if (late && slow_loader && !stopped) {
        stopped = 1;
        sem_post(&ready);
        CHECK(sem_wait(&start) == 0);
    }
    return run_once(control, routine);
}

/* Starts with cu, but is no CUDA function. */
void curl_reentry_symbol(void) {}

static void check_not_loaded(void) {
    void *entry = NULL;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CHECK(cuInit(0) == CUDA_ERROR_NOT_INITIALIZED);
    CHECK(cuGetProcAddress_v2("cuInit", &entry, 2000, 0, &status) == CUDA_ERROR_NOT_INITIALIZED);
    CHECK(!entry);
    CHECK(dlsym(RTLD_DEFAULT, "curl_reentry_symbol") == (void *)curl_reentry_symbol);
}

static void *load_slowly(void *unused) {
    slow_loader = 1;
    CHECK(dlsym(RTLD_DEFAULT, "curl_reentry_symbol") == (void *)curl_reentry_symbol);
    return NULL;
}

/* This thread cannot load libcuda while the other one is still loading it. With
 * late set, it settles the process as having no driver before the other loads. */
static void check_failed_load(void) {
    pthread_t thread;
    CHECK(pthread_create(&thread, NULL, load_slowly, NULL) == 0);
    CHECK(sem_wait(&ready) == 0);
    check_not_loaded();
    if (late)
        CHECK(loads == 1);
    else
        CHECK(dlsym(RTLD_DEFAULT, "cuMemAlloc_v2") == NULL);
    sem_post(&start);
    CHECK(pthread_join(thread, NULL) == 0);
    int settled = loads;
    CHECK(!late || settled == 2);
    if (missing) {
        check_not_loaded();
    } else {
        void *entry = NULL;
        CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
        CHECK(cuGetProcAddress_v2("cuInit", &entry, 2000, 0, &status) == CUDA_SUCCESS);
        CHECK(entry == (void *)cuInit && status == CU_GET_PROC_ADDRESS_SUCCESS);
        CHECK(cuInit(0) == CUDA_SUCCESS);
    }
    CHECK(loads == settled);
}

void check_inversion(void) {
    sem_post(&start);
    CHECK(sem_wait(&ready) == 0);
    void *entry = NULL;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CHECK(cuGetProcAddress_v2("cuInit", &entry, 2000, 0, &status) == CUDA_SUCCESS);
    CHECK(entry == (void *)cuInit && status == CU_GET_PROC_ADDRESS_SUCCESS);
    CHECK(cuGetProcAddress("cuInit", &entry, 2000, 0) == CUDA_ERROR_NOT_SUPPORTED);
    CHECK(dlsym(RTLD_DEFAULT, "cuGetProcAddress_v2") == (void *)cuGetProcAddress_v2);
    CHECK(dlsym(RTLD_DEFAULT, "cuInit") == (void *)cuInit);
}

static void resolve_init(void) {
    void *entry = NULL;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CHECK(cuGetProcAddress_v2("cuInit", &entry, 2000, 0, &status) == CUDA_SUCCESS);
    CHECK(entry == (void *)cuInit && status == CU_GET_PROC_ADDRESS_SUCCESS);
}

static void *worker(void *unused) {
    CHECK(sem_wait(&start) == 0);
    if (inversion) {
        resolve_init();
        return NULL;
    }
    sem_post(&ready);
    CHECK(dlsym(RTLD_DEFAULT, "cuGetProcAddress_v2") == (void *)cuGetProcAddress_v2);
    sem_post(&done);
    resolve_init();
    return NULL;
}

/* Hold the driver constructor longer than the former 250 ms deadline.
 * The ordinary waiter must still succeed on its first attempt. */
void check_waiter(void) {
    if (inversion || failing) return;
    sem_post(&start);
    CHECK(sem_wait(&ready) == 0);
    struct timespec limit;
    CHECK(clock_gettime(CLOCK_REALTIME, &limit) == 0);
    limit.tv_nsec += 600000000;
    limit.tv_sec += limit.tv_nsec / 1000000000;
    limit.tv_nsec %= 1000000000;
    CHECK(sem_timedwait(&done, &limit) == -1 && errno == ETIMEDOUT);
}

int main(int argc, char **argv) {
    pthread_t thread;
    missing = argc > 1 && strcmp(argv[1], "missing") == 0;
    late = argc > 1 && strcmp(argv[1], "late") == 0;
    failing = missing || late || (argc > 1 && strcmp(argv[1], "failed") == 0);
    inversion = argc > 1 && !failing;
    open_library = dlsym(RTLD_NEXT, "dlopen");
    run_once = dlsym(RTLD_NEXT, "pthread_once");
    CHECK(open_library && run_once);
    CHECK(sem_init(&start, 0, 0) == 0 && sem_init(&ready, 0, 0) == 0 && sem_init(&done, 0, 0) == 0);
    if (failing) {
        check_failed_load();
        return 0;
    }
    CHECK(pthread_create(&thread, NULL, worker, NULL) == 0);
    if (inversion)
        CHECK(dlopen(argv[1], RTLD_NOW | RTLD_LOCAL));
    else
        resolve_init();
    CHECK(pthread_join(thread, NULL) == 0);
    resolve_init();
    void *private = dlopen("libreentry_private.so", RTLD_NOW | RTLD_NOLOAD);
    CHECK(private && dlsym(private, "cuGetProcAddress_v2") == (void *)cuGetProcAddress_v2);
    dlclose(private);
    return 0;
}
#endif
