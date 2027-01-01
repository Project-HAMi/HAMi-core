// Copyright 2026 The HAMi Authors.
/* Opened with RTLD_LOCAL by test_dlsym_rtld_next, so only its own scope has this symbol. */
#define _GNU_SOURCE
#include <dlfcn.h>

void* find_own_symbol(void) {
    void* volatile result = dlsym(RTLD_DEFAULT, "find_own_symbol");
    return result;
}
