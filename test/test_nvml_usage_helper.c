// Copyright 2026 The HAMi Authors.
#include <stdint.h>
#include <string.h>

#include "test_utils.h"

static nvmlReturn_t init_result, lookup_result;
static unsigned int init_calls, lookup_calls, query_calls;
static char device_token;

nvmlReturn_t nvmlInit(void) {
    init_calls++;
    return init_result;
}

nvmlReturn_t nvmlDeviceGetHandleByIndex(unsigned int index, nvmlDevice_t *device) {
    lookup_calls++;
    if (index != TEST_DEVICE_ID) return NVML_ERROR_INVALID_ARGUMENT;
    if (lookup_result == NVML_SUCCESS) *device = (nvmlDevice_t)&device_token;
    return lookup_result;
}

nvmlReturn_t nvmlDeviceGetMemoryInfo(nvmlDevice_t device, nvmlMemory_t *memory) {
    query_calls++;
    if (device != (nvmlDevice_t)&device_token) return NVML_ERROR_INVALID_ARGUMENT;
    memory->used = 32;
    memory->total = 64;
    return NVML_SUCCESS;
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    if (strcmp(argv[1], "init") == 0) init_result = NVML_ERROR_DRIVER_NOT_LOADED;
    else if (strcmp(argv[1], "lookup") == 0) lookup_result = NVML_ERROR_NOT_FOUND;
    else if (strcmp(argv[1], "success") != 0) return 1;

    nvmlReturn_t expected = init_result != NVML_SUCCESS ? init_result : lookup_result;
    size_t usage = 7;
    for (unsigned int call = 1; call <= 2; call++) {
        nvmlReturn_t result = get_current_memory_usage(&usage);
        if (result != expected || init_calls != 1 ||
            lookup_calls != (init_result == NVML_SUCCESS) ||
            query_calls != (expected == NVML_SUCCESS ? call : 0) ||
            usage != (expected == NVML_SUCCESS ? 32 : 7)) {
            fprintf(stderr, "%s: status=%d usage=%zu init=%u lookup=%u query=%u\n",
                    argv[1], result, usage, init_calls, lookup_calls, query_calls);
            return 1;
        }
    }
    return 0;
}
