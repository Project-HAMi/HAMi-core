#ifndef __TEST_UTILS_H__
#define __TEST_UTILS_H__

#include "include/nvml_prefix.h"
#include <nvml.h>
#include <pthread.h>
#include <stdio.h>


#ifndef TEST_DEVICE_ID
#define TEST_DEVICE_ID 0
#endif


#define CHECK_RUNTIME_API(f) {                \
    cudaError_t status = (f);                 \
    if (status != cudaSuccess) {              \
        fprintf(stderr,                       \
            "CUDA runtime error at line "     \
            "%s:%d: %d\n",                    \
            __FILE__, __LINE__, status);      \
        return status;                        \
    } }                                       \


#define CHECK_DRV_API(f)  {                   \
    CUresult status = (f);                    \
    if (status != CUDA_SUCCESS) {             \
    	fprintf(stderr,                       \
    		"CUDA driver api error at line "  \
    		"%s:%d: %d\n",                    \
    		__FILE__, __LINE__, status);      \
    	return status;                        \
    } }                                       \

#define CHECK_NVML_API(f)  {                  \
    nvmlReturn_t status = (f);                \
    if (status != NVML_SUCCESS) {             \
    	fprintf(stderr,                       \
    		"NVML api error at line "         \
    		"%d: %d\n",                       \
    		__LINE__, status);                \
    	return status;                        \
    } }                                       \

#define CHECK_ALLOC_TEST(f) {				  \
	fprintf(stderr,"Testing %s\n",#f);	 	  \
    int status = (f); \
    if (status != 0) return status; \
	fprintf(stderr,"Test %s succeed\n",#f);	 \
}

static pthread_once_t nvml_setup_once = PTHREAD_ONCE_INIT;
static nvmlDevice_t test_nvml_device;
static nvmlReturn_t nvml_setup_status;

static void init_test_nvml_device(void) {
    nvml_setup_status = nvmlInit();
    if (nvml_setup_status == NVML_SUCCESS) {
        nvml_setup_status = nvmlDeviceGetHandleByIndex(TEST_DEVICE_ID, &test_nvml_device);
    }
}

nvmlReturn_t get_current_memory_usage(size_t* usage) {
    pthread_once(&nvml_setup_once, init_test_nvml_device);
    CHECK_NVML_API(nvml_setup_status);
    nvmlMemory_t memory;
    CHECK_NVML_API(nvmlDeviceGetMemoryInfo(test_nvml_device, &memory));
	int64_t diff = memory.used > (*usage) ? \
        memory.used - (*usage) :
        -((int64_t)((*usage) - memory.used));
	printf("Current usage: %llu bytes, diff: %ld bytes, total: %llu bytes\n",
		memory.used, diff, memory.total);
	*usage = memory.used;
	return NVML_SUCCESS;
}


#endif
