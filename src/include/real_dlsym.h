/*
 * Copyright 2026 Project-HAMi Authors.
 */
#ifndef SRC_INCLUDE_REAL_DLSYM_H_
#define SRC_INCLUDE_REAL_DLSYM_H_

#include <dlfcn.h>
#include <stddef.h>

typedef void *(*hami_dlsym_fn)(void *, const char *);

/*
 * Finds glibc's dlsym without going through the dlsym hook.
 *
 * dlsym has a different symbol version on each architecture: GLIBC_2.2.5 on
 * amd64, GLIBC_2.17 on arm64. Before glibc 2.34 it lives in libdl.so.2, not
 * in libc.so.6, so every version is tried in both libraries as well as in
 * RTLD_NEXT. A library that has it stays open, as libc and libdl always do.
 * Returns NULL when no lookup finds it.
 */
static inline hami_dlsym_fn hami_find_real_dlsym(void) {
    static const char *const versions[] = {
        "GLIBC_2.2.5",  /* amd64 */
        "GLIBC_2.17",   /* arm64 */
        "GLIBC_2.3",
        "GLIBC_2.4",
        "GLIBC_2.10",
        "GLIBC_2.18",
        "GLIBC_2.22",
        NULL
    };
    static const char *const libraries[] = {"libc.so.6", "libdl.so.2", NULL};
    void *found;

    for (size_t i = 0; versions[i] != NULL; i++) {
        found = dlvsym(RTLD_NEXT, "dlsym", versions[i]);
        if (found != NULL) return (hami_dlsym_fn)found;
    }
    for (size_t l = 0; libraries[l] != NULL; l++) {
        void *handle = dlopen(libraries[l], RTLD_LAZY);
        if (handle == NULL) continue;
        for (size_t i = 0; versions[i] != NULL; i++) {
            found = dlvsym(handle, "dlsym", versions[i]);
            if (found != NULL) return (hami_dlsym_fn)found;
        }
        dlclose(handle);
    }
    return NULL;
}

#endif  // SRC_INCLUDE_REAL_DLSYM_H_
