// Copyright 2026 The HAMi Authors.
/* The "real driver" wsl_loader_fixture opens for test_wsl_loader_init. */
#include <cuda.h>

CUresult cuInit(unsigned int flags) {
    (void)flags;
    return CUDA_SUCCESS;
}

CUresult cuDriverGetVersion(int *version) {
    *version = CUDA_VERSION;
    return CUDA_SUCCESS;
}
