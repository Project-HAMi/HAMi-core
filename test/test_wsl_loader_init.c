// Copyright 2026 The HAMi Authors.
/*
 * GPU-free regression for WSL2: there libcuda.so.1 is a loader that looks up
 * the driver's cuInit with dlsym while cuInit runs. libvgpu.so's dlsym hook
 * used to hand it libvgpu.so's own cuInit, so cuInit called itself until the
 * stack overflowed. Run with libvgpu.so preloaded and wsl_loader_fixture as
 * libcuda.so.1; the fixture reports the recursion as an error instead of
 * crashing. While cuInit runs, the fixture also looks cuMemGetInfo_v2 up
 * through libcuda.so.1 as a plugin would; that lookup must still get HAMi's
 * hook, or the cached function bypasses the memory limit.
 */
#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "version") == 0) {
        int version = 0;
        if (cuDriverGetVersion(&version) != CUDA_SUCCESS || version != CUDA_VERSION) {
            fprintf(stderr, "FAIL driver version query before cuInit\n");
            return 1;
        }
    }
    if (argc > 1 && strncmp(argv[1], "export_table", strlen("export_table")) == 0) {
        CUresult (*get_table)(const void **, const CUuuid *) = cuGetExportTable;
        const void *driver_init = NULL;
        Dl_info found;
        /* The first CUDA lookup of the process, so the driver is not loaded yet. */
        if (strcmp(argv[1], "export_table_dlsym") == 0)
            get_table = dlsym(dlopen("libcuda.so.1", RTLD_NOW), "cuGetExportTable");
        if (get_table == NULL || get_table(&driver_init, NULL) != CUDA_SUCCESS || dladdr(driver_init, &found) == 0 ||
            strstr(found.dli_fname, "wsl_driver_fixture") == NULL) {
            fprintf(stderr, "FAIL the loader got HAMi's cuInit in cuGetExportTable\n");
            return 1;
        }
    }
    CUresult res = cuInit(0);

    if (res != CUDA_SUCCESS) {
        fprintf(stderr, "FAIL cuInit through a WSL-style loader returned %d\n", res);
        return 1;
    }
    void *cuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    void *(*plugin_lookup)(void) =
        cuda != NULL ? (void *(*)(void))dlsym(cuda, "wsl_fixture_plugin_mem_get_info") : NULL;
    void *hook = cuda != NULL ? dlsym(cuda, "cuMemGetInfo_v2") : NULL;
    Dl_info info;
    if (hook == NULL || dladdr(hook, &info) == 0 || info.dli_fname == NULL ||
        strstr(info.dli_fname, "libvgpu.so") == NULL) {
        fprintf(stderr, "FAIL cuMemGetInfo_v2 is not HAMi's hook; is libvgpu.so preloaded?\n");
        return 1;
    }
    if (plugin_lookup == NULL || plugin_lookup() != hook) {
        fprintf(stderr, "FAIL a lookup made during cuInit got the driver's cuMemGetInfo_v2\n");
        return 1;
    }
    puts("WSL loader init test passed");
    return 0;
}
