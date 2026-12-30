/*
 * GPU-free regression test for NULL dlopen/real_dlsym handling in
 * load_cuda_libraries() and load_nvml_libraries().
 */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "include/libcuda_hook.h"
#include "include/libnvml_hook.h"
#include "include/log_utils.h"

extern entry_t nvml_library_entry[];

void load_cuda_libraries(void);
void load_nvml_libraries(void);

typedef void *(*fp_dlsym)(void *, const char *);
fp_dlsym real_dlsym = NULL;

static int g_failures = 0;
static void *g_fake_dlopen_result = NULL;
static int g_dlopen_calls = 0;
static int g_dlclose_calls = 0;
static int g_dlclose_null_calls = 0;
static void *g_last_dlclose_handle = NULL;
static int g_dlsym_null_handle_calls = 0;
static int g_dlsym_rtld_next_calls = 0;
static int g_dlsym_handle_calls = 0;
static int g_fake_cuda_sym = 0;
static int g_fake_nvml_sym = 0;
static int g_fake_lib_handle = 0;
static int g_fake_uuid_sym = 0;
static int g_fake_old_sym = 0;
static int g_old_spellings_only = 0;

/* Older spellings a driver can have without the newer entry. */
static int is_old_spelling(const char *symbol) {
    static const char *const names[] = {
        "cuMemAdvise", "cuMemPrefetchAsync", "cuCtxCreate_v2",
        "cuCtxCreate", "cuDeviceTotalMem", "cuGetProcAddress",
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        if (strcmp(symbol, names[i]) == 0) return 1;
    }
    return 0;
}

void *__wrap_dlopen(const char *filename, int flags) {
    (void)filename;
    (void)flags;
    g_dlopen_calls++;
    return g_fake_dlopen_result;
}

int __wrap_dlclose(void *handle) {
    g_dlclose_calls++;
    g_last_dlclose_handle = handle;
    if (handle == NULL) {
        g_dlclose_null_calls++;
    }
    return 0;
}

nvmlReturn_t nvmlDeviceGetCount(unsigned int *count);

static nvmlReturn_t legacy_count(unsigned int *count) {
    *count = 1;
    return NVML_SUCCESS;
}

static void *stub_dlsym(void *handle, const char *symbol) {
    if (handle == NULL) {
        g_dlsym_null_handle_calls++;
        return NULL;
    }
    if (g_old_spellings_only) {
        return is_old_spelling(symbol) ? &g_fake_old_sym : NULL;
    }
    if (handle == RTLD_NEXT) {
        g_dlsym_rtld_next_calls++;
        if (strcmp(symbol, "cuInit") == 0) {
            return &g_fake_cuda_sym;
        }
        return NULL;
    }
    g_dlsym_handle_calls++;
    if (strcmp(symbol, "cuInit") == 0) {
        return &g_fake_cuda_sym;
    }
    if (strcmp(symbol, "nvmlDeviceGetCount") == 0) return legacy_count;
    if (strcmp(symbol, "nvmlInit") == 0) {
        return &g_fake_nvml_sym;
    }
    /* A pre-11.4 driver: only the unversioned spelling, and only in the
     * dlopen'ed handle (RTLD_NEXT cannot see it). */
    if (strcmp(symbol, "cuDeviceGetUuid") == 0) {
        return &g_fake_uuid_sym;
    }
    return NULL;
}

static void reset_state(void) {
    g_dlopen_calls = 0;
    g_dlclose_calls = 0;
    g_dlclose_null_calls = 0;
    g_last_dlclose_handle = NULL;
    g_dlsym_null_handle_calls = 0;
    g_dlsym_rtld_next_calls = 0;
    g_dlsym_handle_calls = 0;
    for (int i = 0; i < CUDA_ENTRY_END; i++) {
        cuda_library_entry[i].fn_ptr = NULL;
    }
    for (int i = 0; i < NVML_ENTRY_END; i++) {
        nvml_library_entry[i].fn_ptr = NULL;
    }
}

static void check(int cond, const char *msg) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        g_failures++;
    }
}

int main(void) {
    log_utils_init();

    /* 1. load_cuda_libraries() with NULL real_dlsym must return safely. */
    reset_state();
    real_dlsym = NULL;
    g_fake_dlopen_result = &g_fake_lib_handle;
    load_cuda_libraries();
    check(g_dlopen_calls == 0, "cuda loader skips dlopen when real_dlsym is NULL");
    check(g_dlclose_calls == 0, "cuda loader skips dlclose when real_dlsym is NULL");

    /* 2. load_cuda_libraries() with dlopen() == NULL must not call
     * real_dlsym(NULL, ...) or dlclose(NULL), while keeping RTLD_NEXT. */
    reset_state();
    real_dlsym = stub_dlsym;
    g_fake_dlopen_result = NULL;
    load_cuda_libraries();
    check(g_dlopen_calls == 1, "cuda loader called dlopen once");
    check(g_dlclose_calls == 0 && g_dlclose_null_calls == 0,
          "cuda loader does not call dlclose(NULL)");
    check(g_dlsym_null_handle_calls == 0,
          "cuda loader does not call real_dlsym(NULL, ...)");
    check(g_dlsym_rtld_next_calls > 0,
          "cuda loader falls back to RTLD_NEXT when dlopen fails");
    check(cuda_library_entry[OVERRIDE_cuInit].fn_ptr == &g_fake_cuda_sym,
          "cuda loader resolves cuInit via RTLD_NEXT fallback");

    /* 3. load_cuda_libraries() with valid dlopen() handle resolves and closes. */
    reset_state();
    real_dlsym = stub_dlsym;
    g_fake_dlopen_result = &g_fake_lib_handle;
    load_cuda_libraries();
    check(g_dlsym_handle_calls > 0, "cuda loader resolves from valid dlopen handle");
    check(g_dlclose_calls == 1 && g_last_dlclose_handle == &g_fake_lib_handle,
          "cuda loader closes valid dlopen handle");
    check(cuda_library_entry[OVERRIDE_cuInit].fn_ptr == &g_fake_cuda_sym,
          "cuda loader resolves cuInit from valid handle");

    /* 3b. An entry missing from the driver falls back to its older spelling
     * in the dlopen'ed handle, not only through RTLD_NEXT. libvgpu.so does
     * not link libcuda, so RTLD_NEXT misses a driver the application opened
     * with RTLD_LOCAL. */
    check(cuda_library_entry[OVERRIDE_cuDeviceGetUuid_v2].fn_ptr == &g_fake_uuid_sym,
          "cuda loader resolves cuDeviceGetUuid_v2 to the older spelling in the handle");

    /* 4. load_nvml_libraries() with dlopen() == NULL must not call
     * real_dlsym(NULL, ...) or dlclose(NULL). */
    reset_state();
    real_dlsym = stub_dlsym;
    g_fake_dlopen_result = NULL;
    load_nvml_libraries();
    check(g_dlopen_calls == 1, "nvml loader called dlopen once");
    check(g_dlclose_calls == 0 && g_dlclose_null_calls == 0,
          "nvml loader does not call dlclose(NULL)");
    check(g_dlsym_null_handle_calls == 0,
          "nvml loader does not call real_dlsym(NULL, ...)");
    check(nvml_library_entry[0].fn_ptr == NULL,
          "nvml loader leaves entries NULL when dlopen fails");

    /* 5. load_nvml_libraries() with valid dlopen() handle resolves and closes. */
    reset_state();
    real_dlsym = stub_dlsym;
    g_fake_dlopen_result = &g_fake_lib_handle;
    load_nvml_libraries();
    check(g_dlsym_handle_calls == NVML_ENTRY_END,
          "nvml loader resolves all entries from valid handle");
    check(g_dlclose_calls == 1 && g_last_dlclose_handle == &g_fake_lib_handle,
          "nvml loader closes valid dlopen handle");
    check(nvml_library_entry[0].fn_ptr == &g_fake_nvml_sym,
          "nvml loader resolves nvmlInit from valid handle");

    unsigned int count = 0;
    check(nvmlDeviceGetCount(&count) == NVML_SUCCESS && count == 1,
          "legacy device count works without nvmlDeviceGetCount_v2");

    /* 6. load_nvml_libraries() with NULL real_dlsym must find the real dlsym
     * by itself. dlopen() fails here, so only the versioned RTLD_NEXT lookup
     * can find it; on arm64 that is dlsym@GLIBC_2.17. */
    reset_state();
    real_dlsym = NULL;
    g_fake_dlopen_result = NULL;
    load_nvml_libraries();
    check(real_dlsym != NULL,
          "nvml loader finds the real dlsym when real_dlsym is NULL");

    /* 7. A missing entry is not filled with an older spelling that takes
     * other arguments; compatible older spellings still are. */
    reset_state();
    real_dlsym = stub_dlsym;
    g_fake_dlopen_result = &g_fake_lib_handle;
    g_old_spellings_only = 1;
    load_cuda_libraries();
    g_old_spellings_only = 0;
    check(cuda_library_entry[OVERRIDE_cuGetProcAddress].fn_ptr == &g_fake_old_sym,
          "legacy cuGetProcAddress remains available");
    check(cuda_library_entry[OVERRIDE_cuGetProcAddress_v2].fn_ptr == NULL,
          "the four-argument resolver cannot supply the v2 status");
    check(cuda_library_entry[OVERRIDE_cuMemAdvise_v2].fn_ptr == NULL,
          "cuMemAdvise_v2 is not filled with cuMemAdvise");
    check(cuda_library_entry[OVERRIDE_cuMemPrefetchAsync_v2].fn_ptr == NULL,
          "cuMemPrefetchAsync_v2 is not filled with cuMemPrefetchAsync");
    check(cuda_library_entry[OVERRIDE_cuCtxCreate_v4].fn_ptr == NULL,
          "cuCtxCreate_v4 is not filled with an older cuCtxCreate");
    check(cuda_library_entry[OVERRIDE_cuCtxCreate_v3].fn_ptr == NULL,
          "cuCtxCreate_v3 is not filled with cuCtxCreate_v2");
    check(cuda_library_entry[OVERRIDE_cuDeviceTotalMem_v2].fn_ptr == &g_fake_old_sym,
          "cuDeviceTotalMem_v2 still falls back to cuDeviceTotalMem");

    if (g_failures != 0) {
        fprintf(stderr, "%d library loader assertion(s) failed\n", g_failures);
        return 1;
    }
    puts("library loader null-guard tests passed");
    return 0;
}
