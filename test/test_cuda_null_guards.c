/* Regression test for NULL-pointer guards in CUDA hooks.
 *
 * NVIDIA OptiX/Aftermath internal init paths historically pass NULL into
 * cuMemAlloc_v2 during fallback probes. Without explicit guards in our
 * hooks the LD_PRELOAD-injected libvgpu.so would dereference NULL inside
 * allocate_raw and SegFault Isaac Sim Kit at startup. This test asserts
 * the hook returns the driver's CUDA_ERROR_INVALID_VALUE and does not crash.
 *
 * Pattern matches the cuMemGetInfo_v2 NULL forward.
 */

#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>

/* Checks survive NDEBUG, unlike assert. */
#define EXPECT_INVALID(call, r) do {                                          \
    if ((r) != CUDA_ERROR_INVALID_VALUE) {                                    \
        fprintf(stderr, "[FAIL] %s returned %d, want %d\n", (call), (r),      \
                CUDA_ERROR_INVALID_VALUE);                                    \
        exit(1);                                                              \
    }                                                                         \
    printf("[OK] %s returned CUDA_ERROR_INVALID_VALUE\n", (call));            \
} while (0)

extern CUresult cuMemAlloc_v2(CUdeviceptr* dptr, size_t bytesize);
extern CUresult cuMemAllocHost_v2(void** hptr, size_t bytesize);
extern CUresult cuMemAllocManaged(CUdeviceptr* dptr, size_t bytesize, unsigned int flags);
extern CUresult cuMemAllocPitch_v2(CUdeviceptr* dptr, size_t* pPitch,
                                    size_t WidthInBytes, size_t Height,
                                    unsigned int ElementSizeBytes);
extern CUresult cuMemHostAlloc(void** hptr, size_t bytesize, unsigned int flags);
extern CUresult cuMemHostRegister_v2(void* hptr, size_t bytesize, unsigned int flags);
extern CUresult cuCtxGetDevice(CUdevice* device);

static void test_cuMemAlloc_v2_null_dptr(void) {
    CUresult r = cuMemAlloc_v2(NULL, 4096);
    EXPECT_INVALID("cuMemAlloc_v2(NULL, 4096)", r);
}

static void test_cuMemAlloc_v2_zero_size(void) {
    CUdeviceptr dptr = 0;
    CUresult r = cuMemAlloc_v2(&dptr, 0);
    EXPECT_INVALID("cuMemAlloc_v2(&dptr, 0)", r);
}

static void test_cuMemAllocHost_v2_null_hptr(void) {
    CUresult r = cuMemAllocHost_v2(NULL, 4096);
    EXPECT_INVALID("cuMemAllocHost_v2(NULL, 4096)", r);
}

static void test_cuMemAllocManaged_null_dptr(void) {
    CUresult r = cuMemAllocManaged(NULL, 4096, CU_MEM_ATTACH_GLOBAL);
    EXPECT_INVALID("cuMemAllocManaged(NULL, 4096, CU_MEM_ATTACH_GLOBAL)", r);
}

static void test_cuMemAllocPitch_v2_null_dptr(void) {
    size_t pitch = 0;
    CUresult r = cuMemAllocPitch_v2(NULL, &pitch, 1024, 1024, 4);
    EXPECT_INVALID("cuMemAllocPitch_v2(NULL, &pitch, 1024, 1024, 4)", r);
}

static void test_cuMemAllocPitch_v2_null_pitch(void) {
    CUdeviceptr dptr = 0;
    CUresult r = cuMemAllocPitch_v2(&dptr, NULL, 1024, 1024, 4);
    EXPECT_INVALID("cuMemAllocPitch_v2(&dptr, NULL, 1024, 1024, 4)", r);
}

static void test_cuMemHostAlloc_null_hptr(void) {
    CUresult r = cuMemHostAlloc(NULL, 4096, 0);
    EXPECT_INVALID("cuMemHostAlloc(NULL, 4096, 0)", r);
}

static void test_cuMemHostRegister_v2_null_hptr(void) {
    CUresult r = cuMemHostRegister_v2(NULL, 4096, 0);
    EXPECT_INVALID("cuMemHostRegister_v2(NULL, 4096, 0)", r);
}

static void test_cuCtxGetDevice_null(void) {
    CUresult r = cuCtxGetDevice(NULL);
    EXPECT_INVALID("cuCtxGetDevice(NULL)", r);
}

int main(void) {
    CUresult r = cuInit(0);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "cuInit failed: %d (skipping - no GPU?)\n", r);
        return 0;
    }
    CUdevice dev;
    r = cuDeviceGet(&dev, 0);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "[FAIL] cuDeviceGet returned %d\n", r);
        return 1;
    }
    CUcontext ctx;
#if CUDA_VERSION >= 13000
    r = cuCtxCreate(&ctx, NULL, 0, dev);
#else
    r = cuCtxCreate(&ctx, 0, dev);
#endif
    if (r != CUDA_SUCCESS) {
        /* Includes CUDA_ERROR_OUT_OF_MEMORY under a tight HAMi limit: the
         * checks below need a current context to mean anything. */
        fprintf(stderr, "[FAIL] cuCtxCreate returned %d\n", r);
        return 1;
    }

    test_cuMemAlloc_v2_null_dptr();
    test_cuMemAlloc_v2_zero_size();
    test_cuMemAllocHost_v2_null_hptr();
    test_cuMemAllocManaged_null_dptr();
    test_cuMemAllocPitch_v2_null_dptr();
    test_cuMemAllocPitch_v2_null_pitch();
    test_cuMemHostAlloc_null_hptr();
    test_cuMemHostRegister_v2_null_hptr();
    test_cuCtxGetDevice_null();

    cuCtxDestroy_v2(ctx);
    return 0;
}
