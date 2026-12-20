// Copyright 2026 The HAMi Authors.
/*
 * GPU-free regression for WSL2: there libcuda.so.1 is a loader that looks up
 * the driver's cuInit with dlsym while cuInit runs. libvgpu.so's dlsym hook
 * used to hand it libvgpu.so's own cuInit, so cuInit called itself until the
 * stack overflowed. Run with libvgpu.so preloaded and wsl_loader_fixture as
 * libcuda.so.1; the fixture reports the recursion as an error instead of
 * crashing.
 */
#include <cuda.h>
#include <stdio.h>

int main(void) {
    CUresult res = cuInit(0);

    if (res != CUDA_SUCCESS) {
        fprintf(stderr, "FAIL cuInit through a WSL-style loader returned %d\n", res);
        return 1;
    }
    puts("WSL loader init test passed");
    return 0;
}
