// Copyright 2026 The HAMi Authors.
// GPU-free regression test for #508: cuMemCreate must enforce memory limits
// and VMM accounting for both CU_MEM_LOCATION_TYPE_DEVICE and
// CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN allocations.
#include <stdio.h>
#include <string.h>

#include "allocator/allocator.h"
#include "include/libcuda_hook.h"
#include "multiprocess/multiprocess_memory_limit.h"

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];

#define MAX_TEST_DEVS 4
static uint64_t dev_usage[MAX_TEST_DEVS];
static uint64_t dev_limit[MAX_TEST_DEVS];
static CUdevice ctx_dev;
static CUresult ctx_res = CUDA_SUCCESS;
static CUresult drv_create_res = CUDA_SUCCESS;
static CUresult drv_release_res = CUDA_SUCCESS;
#if CUDA_VERSION >= 13040
static int dev_domain_count[MAX_TEST_DEVS];
static CUresult drv_attr_res = CUDA_SUCCESS;
#endif
static CUmemGenericAllocationHandle next_handle = 100;
static int create_calls;
static int release_calls;
static int failures;

#define EXPECT(x) do { \
    if (!(x)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); \
        failures++; \
    } \
} while (0)

void ensure_initialized(void) {}
void allocator_init(void);
int is_gpu_core_limit_enabled(void) { return 0; }
int wait_status_self(int status) { (void)status; return 0; }
void lock_shrreg(void) {}
void unlock_shrreg(void) {}
void ensure_hostpid(void) {}

size_t get_gpu_memory_usage(const int dev) {
    return (dev >= 0 && dev < MAX_TEST_DEVS) ? (size_t)dev_usage[dev] : 0;
}

int add_gpu_device_memory_usage(int32_t pid, int dev, size_t usage, int type) {
    (void)pid;
    (void)type;
    if (dev >= 0 && dev < MAX_TEST_DEVS) {
        dev_usage[dev] += usage;
    }
    return 0;
}

int rm_gpu_device_memory_usage(int32_t pid, int dev, size_t bytes, int type) {
    (void)pid;
    (void)type;
    if (dev >= 0 && dev < MAX_TEST_DEVS) {
        dev_usage[dev] = (dev_usage[dev] >= bytes) ? (dev_usage[dev] - bytes) : 0;
    }
    return 0;
}

int clear_proc_slot_nolock(int force) {
    (void)force;
    return 0;
}

void count_memory_refusal(int cudadev) {
    (void)cudadev;
}

unsigned int cuda_to_nvml_map(unsigned int dev) {
    return dev;
}

uint64_t get_current_device_memory_usage(const int dev) {
    return (dev >= 0 && dev < MAX_TEST_DEVS) ? dev_usage[dev] : 0;
}

uint64_t get_current_device_memory_limit(const int dev) {
    return (dev >= 0 && dev < MAX_TEST_DEVS) ? dev_limit[dev] : 0;
}

CUresult cuCtxGetDevice(CUdevice *dev) {
    if (ctx_res == CUDA_SUCCESS && dev != NULL) {
        *dev = ctx_dev;
    }
    return ctx_res;
}

static CUresult driver_mem_create(CUmemGenericAllocationHandle *handle, size_t size,
                                  const CUmemAllocationProp *prop, unsigned long long flags) {
    (void)size;
    (void)flags;
    create_calls++;
#if CUDA_VERSION >= 13040
    if (prop != NULL &&
        prop->location.type == CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN) {
        int d = (int)prop->location.localized.deviceId;
        int dom = (int)prop->location.localized.localityDomainId;
        if (d < 0 || d >= MAX_TEST_DEVS || dom < 0 || dom >= dev_domain_count[d]) {
            return CUDA_ERROR_INVALID_VALUE;
        }
    }
#else
    (void)prop;
#endif
    if (drv_create_res == CUDA_SUCCESS && handle != NULL) {
        *handle = next_handle++;
    }
    return drv_create_res;
}

#if CUDA_VERSION >= 13040
static CUresult driver_device_get_attribute(int *pi, CUdevice_attribute attrib, CUdevice dev) {
    if (drv_attr_res != CUDA_SUCCESS) {
        return drv_attr_res;
    }
    if (attrib == CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT && pi != NULL) {
        if (dev >= 0 && dev < MAX_TEST_DEVS) {
            *pi = dev_domain_count[dev];
            return CUDA_SUCCESS;
        }
        return CUDA_ERROR_INVALID_DEVICE;
    }
    return CUDA_ERROR_INVALID_VALUE;
}
#endif

static CUresult driver_mem_release(CUmemGenericAllocationHandle handle) {
    (void)handle;
    release_calls++;
    return drv_release_res;
}

static void reset_state(void) {
    memset(dev_usage, 0, sizeof(dev_usage));
    memset(dev_limit, 0, sizeof(dev_limit));
    ctx_dev = 0;
    ctx_res = CUDA_SUCCESS;
    drv_create_res = CUDA_SUCCESS;
    drv_release_res = CUDA_SUCCESS;
#if CUDA_VERSION >= 13040
    for (int i = 0; i < MAX_TEST_DEVS; i++) {
        dev_domain_count[i] = 2;
    }
    drv_attr_res = CUDA_SUCCESS;
#endif
    create_calls = 0;
    release_calls = 0;
}

static void test_device_location(void) {
    reset_state();
    dev_limit[0] = 1000;

    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof(prop));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;

    CUmemGenericAllocationHandle h1 = 0, h2 = 0;
    EXPECT(cuMemCreate(&h1, 600, &prop, 0) == CUDA_SUCCESS);
    EXPECT(create_calls == 1 && dev_usage[0] == 600);

    /* Exceeding limit must fail before calling driver cuMemCreate. */
    EXPECT(cuMemCreate(&h2, 500, &prop, 0) == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(create_calls == 1 && dev_usage[0] == 600);

    /* Release drops usage and allows another allocation. */
    EXPECT(cuMemRelease(h1) == CUDA_SUCCESS);
    EXPECT(release_calls == 1 && dev_usage[0] == 0);
    EXPECT(cuMemCreate(&h2, 500, &prop, 0) == CUDA_SUCCESS);
    EXPECT(dev_usage[0] == 500);
    EXPECT(cuMemRelease(h2) == CUDA_SUCCESS);
    EXPECT(dev_usage[0] == 0);
}

#if CUDA_VERSION >= 13040
static void test_locality_domain_location(void) {
    reset_state();
    /* Active context is on device 0, while locality-domain targets device 2. */
    ctx_dev = 0;
    dev_limit[0] = 1000;
    dev_limit[2] = 1000;

    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof(prop));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
    prop.location.localized.deviceId = 2;
    prop.location.localized.localityDomainId = 1;

    CUmemGenericAllocationHandle h1 = 0, h2 = 0;
    EXPECT(cuMemCreate(&h1, 700, &prop, 0) == CUDA_SUCCESS);
    EXPECT(create_calls == 1);
    EXPECT(dev_usage[0] == 0);
    EXPECT(dev_usage[2] == 700);

    /* Exceeding device 2 limit must fail without touching device 0 or calling driver. */
    EXPECT(cuMemCreate(&h2, 400, &prop, 0) == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(create_calls == 1 && dev_usage[2] == 700 && dev_usage[0] == 0);

    /* Driver failure must roll back the device 2 reservation. */
    drv_create_res = CUDA_ERROR_OUT_OF_MEMORY;
    EXPECT(cuMemCreate(&h2, 200, &prop, 0) == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(create_calls == 2 && dev_usage[2] == 700);
    drv_create_res = CUDA_SUCCESS;

    /* Release drops device 2 usage and permits a fresh 400-byte allocation. */
    EXPECT(cuMemRelease(h1) == CUDA_SUCCESS);
    EXPECT(release_calls == 1 && dev_usage[2] == 0);
    EXPECT(cuMemCreate(&h2, 400, &prop, 0) == CUDA_SUCCESS);
    EXPECT(dev_usage[2] == 400);
    EXPECT(cuMemRelease(h2) == CUDA_SUCCESS);
    EXPECT(dev_usage[2] == 0);
}

static void test_invalid_locality_domain(void) {
    reset_state();
    dev_limit[2] = 1000;
    dev_domain_count[2] = 1;

    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof(prop));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
    prop.location.localized.deviceId = 2;
    prop.location.localized.localityDomainId = 0;

    CUmemGenericAllocationHandle h1 = 0, h2 = 0;
    EXPECT(cuMemCreate(&h1, 700, &prop, 0) == CUDA_SUCCESS);
    EXPECT(create_calls == 1 && dev_usage[2] == 700);

    prop.location.localized.localityDomainId = 1;
    EXPECT(cuMemCreate(&h2, 700, &prop, 0) == CUDA_ERROR_INVALID_VALUE);
    EXPECT(create_calls == 2 && dev_usage[2] == 700);

    prop.location.localized.localityDomainId = 0;
    EXPECT(cuMemCreate(&h2, 700, &prop, 0) == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(create_calls == 2 && dev_usage[2] == 700);

    drv_attr_res = CUDA_ERROR_INVALID_DEVICE;
    EXPECT(cuMemCreate(&h2, 100, &prop, 0) == CUDA_ERROR_INVALID_DEVICE);
    EXPECT(create_calls == 2 && dev_usage[2] == 700);
    drv_attr_res = CUDA_SUCCESS;

    EXPECT(cuMemRelease(h1) == CUDA_SUCCESS);
    EXPECT(dev_usage[2] == 0);
}
#endif

int main(void) {
    log_utils_init();
    allocator_init();
    cuda_library_entry[OVERRIDE_cuMemCreate].fn_ptr = driver_mem_create;
    cuda_library_entry[OVERRIDE_cuMemRelease].fn_ptr = driver_mem_release;
#if CUDA_VERSION >= 13040
    cuda_library_entry[OVERRIDE_cuDeviceGetAttribute].fn_ptr = driver_device_get_attribute;
#endif

    test_device_location();
#if CUDA_VERSION >= 13040
    test_locality_domain_location();
    test_invalid_locality_domain();
#endif

    printf("VMM locality-domain test: %d failures\n", failures);
    return failures != 0;
}
