#define _GNU_SOURCE

#include <assert.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

#include "static_config.h"

void* lookup_default_ompt(void);
void* lookup_next_ompt(void);

static int check_hook_exports(void) {
#ifdef HOOK_NVML_ENABLE
    void *management = dlopen("libnvidia-ml.so.1", RTLD_NOW);
    if (!management) {
        fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    void *wrapper = dlsym(RTLD_NEXT, "nvmlDeviceGetMemoryInfo");
    if (!wrapper || dlsym(management, "nvmlDeviceGetMemoryInfo") != wrapper) {
        fprintf(stderr, "nvmlDeviceGetMemoryInfo bypassed the memory limit hook\n");
        return 1;
    }
    dlclose(management);
#endif
    void *driver = dlopen("libcuda.so.1", RTLD_NOW);
    if (!driver) {
        fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    void *original = dlsym(driver, "cuDeviceGetUuid");
    void *version_two = dlsym(driver, "cuDeviceGetUuid_v2");
    if (!original || !version_two || original == version_two ||
        version_two != dlsym(RTLD_NEXT, "cuDeviceGetUuid_v2")) {
        fprintf(stderr, "unexpected cuDeviceGetUuid exports: %p, %p\n", original, version_two);
        return 1;
    }
    dlclose(driver);
    return 0;
}

/* RTLD_DEFAULT must also search the scope of a library opened with RTLD_LOCAL. */
static int check_local_library(const char *path) {
    void *library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!library) {
        fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    void *symbol = dlsym(library, "find_own_symbol");
    if (!symbol || ((void *(*)(void))symbol)() != symbol) {
        fprintf(stderr, "RTLD_DEFAULT missed the scope of the calling library\n");
        return 1;
    }
    return 0;
}

/*
 * Repeated RTLD_NEXT lookups must return the same address. The old
 * (thread, pointer) history map treated the second call as recursion
 * and replaced a valid pointer with NULL.
 */
int main(int argument_count, char **arguments) {
    if (argument_count == 2 && strcmp(arguments[1], "hooks") == 0)
        return check_hook_exports();
    if (argument_count == 2)
        return check_local_library(arguments[1]);

    void *first = dlsym(RTLD_NEXT, "open");
    void *second = dlsym(RTLD_NEXT, "open");

    if (first == NULL) {
        fprintf(stderr, "first RTLD_NEXT open lookup failed: %s\n", dlerror());
        return 1;
    }
    if (second == NULL) {
        fprintf(stderr, "second RTLD_NEXT open lookup returned NULL\n");
        return 1;
    }
    if (first != second) {
        fprintf(stderr, "RTLD_NEXT open lookup changed: %p then %p\n",
                first, second);
        return 1;
    }

    void *self = lookup_default_ompt();
    void *next = lookup_next_ompt();
    if (self == NULL) {
        fprintf(stderr, "failed to resolve exported ompt_start_tool\n");
        return 1;
    }
    if (next == self) {
        fprintf(stderr, "RTLD_NEXT resolved ompt_start_tool back to its caller\n");
        return 1;
    }

    printf("PASS %p\n", first);
    return 0;
}
