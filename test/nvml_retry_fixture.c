#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NVML_NO_UNVERSIONED_FUNC_DEFS
#include <nvml.h>

/* Loaded as libnvidia-ml.so.1 by test_nvml_map_restore_retry. The first
 * nvmlInit_v2 fails, as a driver that is not ready yet would; later calls
 * succeed. Two GPUs with fixed UUIDs GPU-0000000<i>-0000-0000-0000-000000000000.
 * NVML_FIXTURE_UUID1_FAILS=<n> makes the first n UUID queries of GPU 1 fail.
 * NVML_FIXTURE_INIT_OK makes every nvmlInit_v2 succeed.
 * NVML_FIXTURE_INIT_FAILS_FIRST=<n> makes its first n calls fail instead.
 * NVML_FIXTURE_BY_UUID_FAILS makes nvmlDeviceGetHandleByUUID fail.
 * NVML_FIXTURE_COUNT_FAILS makes nvmlDeviceGetCount_v2 fail.
 * NVML_FIXTURE_COUNT_FAILS_FIRST=<n> makes its first n calls fail.
 * NVML_FIXTURE_COUNT=<n> makes nvmlDeviceGetCount_v2 report n GPUs.
 * NVML_FIXTURE_GPU0_FAILS denies access to GPU 0, as NVML does for a device
 * without permission: the v2 lookup fails for index 0, and the legacy v1
 * lookup skips the device, so v1 index 0 is GPU 1. */
static int init_calls;
static int uuid1_calls;
static int count_calls;
static int init_ok;   /* an nvmlInit_v2 has succeeded */

/* Called inside nvmlInit_v2, after the hook's nvml_preInit has run. */
static void (*init_hook)(void);

void nvml_fixture_set_init_hook(void (*hook)(void)) {
    init_hook = hook;
}

/* Lets the test see whether a lookup tried nvmlInit_v2 again. */
int nvml_fixture_init_calls(void) {
    return init_calls;
}

nvmlReturn_t nvmlInit_v2(void) {
    int first = init_calls++ == 0;
    if (init_hook != NULL) init_hook();
    const char *fails = getenv("NVML_FIXTURE_INIT_FAILS_FIRST");
    nvmlReturn_t ret;
    if (fails != NULL)
        ret = init_calls <= atoi(fails) ? NVML_ERROR_DRIVER_NOT_LOADED : NVML_SUCCESS;
    else if (getenv("NVML_FIXTURE_INIT_OK") != NULL)
        ret = NVML_SUCCESS;
    else
        ret = first ? NVML_ERROR_DRIVER_NOT_LOADED : NVML_SUCCESS;
    if (ret == NVML_SUCCESS) init_ok = 1;
    return ret;
}

nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int *count) {
    if (getenv("NVML_FIXTURE_COUNT_FAILS") != NULL) return NVML_ERROR_UNKNOWN;
    const char *fails = getenv("NVML_FIXTURE_COUNT_FAILS_FIRST");
    if (fails != NULL && count_calls++ < atoi(fails)) return NVML_ERROR_UNKNOWN;
    const char *n = getenv("NVML_FIXTURE_COUNT");
    *count = n != NULL ? (unsigned int)atoi(n) : 2;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int index, nvmlDevice_t *device) {
    if (index >= 2) return NVML_ERROR_INVALID_ARGUMENT;
    if (index == 0 && getenv("NVML_FIXTURE_GPU0_FAILS") != NULL) {
        return NVML_ERROR_NO_PERMISSION;
    }
    *device = (nvmlDevice_t)(uintptr_t)(index + 1);
    return NVML_SUCCESS;
}

/* Legacy lookup: counts only accessible devices. */
nvmlReturn_t nvmlDeviceGetHandleByIndex(unsigned int index, nvmlDevice_t *device) {
    if (getenv("NVML_FIXTURE_GPU0_FAILS") != NULL) index++;
    return nvmlDeviceGetHandleByIndex_v2(index, device);
}

nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t device, char *uuid, unsigned int length) {
    unsigned int index = (unsigned int)((uintptr_t)device - 1);
    if (index == 1) {
        const char *fails = getenv("NVML_FIXTURE_UUID1_FAILS");
        if (fails != NULL && uuid1_calls++ < atoi(fails)) {
            return NVML_ERROR_UNKNOWN;
        }
    }
    snprintf(uuid, length, "GPU-0000000%u-0000-0000-0000-000000000000", index);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetHandleByUUID(const char *uuid, nvmlDevice_t *device) {
    char want[NVML_DEVICE_UUID_V2_BUFFER_SIZE];

    if (!init_ok) return NVML_ERROR_UNINITIALIZED;   /* as real NVML */
    if (getenv("NVML_FIXTURE_BY_UUID_FAILS") != NULL) return NVML_ERROR_UNKNOWN;
    for (unsigned int i = 0; i < 2; i++) {
        snprintf(want, sizeof(want), "GPU-0000000%u-0000-0000-0000-000000000000", i);
        if (strcmp(uuid, want) == 0) {
            *device = (nvmlDevice_t)(uintptr_t)(i + 1);
            return NVML_SUCCESS;
        }
    }
    return NVML_ERROR_NOT_FOUND;
}

nvmlReturn_t nvmlDeviceGetIndex(nvmlDevice_t device, unsigned int *index) {
    *index = (unsigned int)((uintptr_t)device - 1);
    return NVML_SUCCESS;
}
