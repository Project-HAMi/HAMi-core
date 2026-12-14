#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <err.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { PROCEDURE, PROCEDURE_V2, EXPORTED, INTERFACE_COUNT };
enum { REQUEST_VERSION = 12000, SEQUENCE_LENGTH = 4096, REPETITIONS = 32, ROUNDS = 8 };

static const char *const interfaces[] = {"cuGetProcAddress", "cuGetProcAddress_v2", "dlsym"};
static void *driver;
static CUresult (*resolve)(const char *, void **, int, cuuint64_t);
static CUresult (*resolve_versioned)(const char *, void **, int, cuuint64_t,
                                     CUdriverProcAddressQueryResult *);

struct symbol {
    const char *name;
    const char *exported;
    int hooked;
};

static const struct symbol symbols[] = {
    {"cuMemAlloc", "cuMemAlloc_v2", 1},
    {"cuMemFree", "cuMemFree_v2", 1},
    {"cuCtxCreate", "cuCtxCreate_v3", 1},
    {"cuLaunchKernel", "cuLaunchKernel", 1},
    {"cuCtxGetCurrent", "cuCtxGetCurrent", 1},
    {"cuDeviceGetCount", "cuDeviceGetCount", 1},
    {"cuStreamSynchronize", "cuStreamSynchronize", 1},
    {"cuDriverGetVersion", "cuDriverGetVersion", 1},
    {"cuStreamWaitValue32", "cuStreamWaitValue32", 0},
    {"cuEventQuery", "cuEventQuery", 0},
    {"cuEventSynchronize", "cuEventSynchronize", 0},
    {"cuCtxEnablePeerAccess", "cuCtxEnablePeerAccess", 0},
    {"cuCtxGetId", "cuCtxGetId", 0},
    {"cuCtxDisablePeerAccess", "cuCtxDisablePeerAccess", 0},
    {"cuGetErrorName", "cuGetErrorName", 0},
    {"cuGetErrorString", "cuGetErrorString", 0}
};

static void *lookup(int interface, const struct symbol *symbol) {
    if (interface == EXPORTED)
        return dlsym(driver, symbol->exported);

    void *address = NULL;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CUresult result = interface == PROCEDURE
        ? resolve(symbol->name, &address, REQUEST_VERSION, 0)
        : resolve_versioned(symbol->name, &address, REQUEST_VERSION, 0, &status);
    if (result != CUDA_SUCCESS || (interface == PROCEDURE_V2 && status != CU_GET_PROC_ADDRESS_SUCCESS))
        errx(1, "%s failed for %s", interfaces[interface], symbol->name);
    return address;
}

static int64_t nanoseconds(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &now))
        err(1, "clock_gettime");
    return now.tv_sec * INT64_C(1000000000) + now.tv_nsec;
}

static int compare_durations(const void *left, const void *right) {
    int64_t difference = *(const int64_t *)left - *(const int64_t *)right;
    return (difference > 0) - (difference < 0);
}

int main(int argument_count, char **arguments) {
    if (argument_count != 2 || (strcmp(arguments[1], "native") && strcmp(arguments[1], "preload")))
        errx(1, "usage: %s native|preload", arguments[0]);
    int preloaded = strcmp(arguments[1], "preload") == 0;
    driver = dlopen("libcuda.so.1", RTLD_NOW);
    if (!driver)
        errx(1, "%s", dlerror());
    if (cuInit(0) != CUDA_SUCCESS)
        errx(1, "cuInit failed");
    resolve = dlsym(driver, interfaces[PROCEDURE]);
    resolve_versioned = dlsym(driver, interfaces[PROCEDURE_V2]);
    if (!resolve || !resolve_versioned)
        errx(1, "CUDA procedure lookup unavailable");

    enum { SYMBOL_COUNT = sizeof symbols / sizeof symbols[0] };
    int sequence[SEQUENCE_LENGTH];
    for (int index = 0; index < SEQUENCE_LENGTH; ++index)
        sequence[index] = index % SYMBOL_COUNT;
    uint32_t seed = 480;
    for (int index = SEQUENCE_LENGTH - 1; index > 0; --index) {
        seed = seed * 1664525u + 1013904223u;
        int position = ((uint64_t)seed * (index + 1)) >> 32;
        int saved = sequence[index];
        sequence[index] = sequence[position];
        sequence[position] = saved;
    }

    for (int interface = 0; interface < INTERFACE_COUNT; ++interface) {
        void *expected[SYMBOL_COUNT];
        for (int index = 0; index < SYMBOL_COUNT; ++index) {
            const struct symbol *symbol = &symbols[index];
            const char *library = preloaded && symbol->hooked ? "libvgpu.so" : "libcuda.so";
            expected[index] = lookup(interface, symbol);
            Dl_info source;
            if (!expected[index] || !dladdr(expected[index], &source) || !strstr(source.dli_fname, library))
                errx(1, "%s did not resolve %s to %s", interfaces[interface], symbol->name, library);
        }

        int64_t durations[ROUNDS];
        for (int round = -1; round < ROUNDS; ++round) {
            int64_t start = nanoseconds();
            for (int repeat = 0; repeat < REPETITIONS; ++repeat) {
                for (int index = 0; index < SEQUENCE_LENGTH; ++index) {
                    int entry = sequence[index];
                    if (lookup(interface, &symbols[entry]) != expected[entry])
                        errx(1, "%s returned a different address for %s", interfaces[interface], symbols[entry].name);
                }
            }
            if (round >= 0)
                durations[round] = nanoseconds() - start;
        }
        qsort(durations, ROUNDS, sizeof durations[0], compare_durations);
        double median = (durations[ROUNDS / 2 - 1] + durations[ROUNDS / 2]) / 2.0;
        printf("%s %.2f ns/lookup\n", interfaces[interface], median / (SEQUENCE_LENGTH * REPETITIONS));
    }
    return 0;
}
