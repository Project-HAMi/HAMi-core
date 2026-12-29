/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * GPU regression, run with libvgpu.so preloaded and a 1 GiB limit: NV12 and
 * P010 frames, which video decoders and encoders exchange as CUDA arrays,
 * count against the memory limit like any other array.
 */
#include <stdio.h>
#include <string.h>

#include <cuda.h>

#define SKIP 77
#define FRAMES 64
#define MIB ((size_t)1 << 20)

static int failures;

#define EXPECT(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition); \
        failures++; \
    } \
} while (0)

#if CUDA_VERSION >= 12050
static size_t used_bytes(void) {
    size_t available = 0, total = 0;

    if (cuMemGetInfo(&available, &total) != CUDA_SUCCESS) return 0;
    return total - available;
}

/* Creates 4096 x 4096 frames until one is refused; 64 are over 1.5 GiB. */
static void test_frames_stop_at_limit(const char *name, CUarray_format format,
                                      unsigned int channels, unsigned int flags,
                                      size_t frame) {
    CUDA_ARRAY3D_DESCRIPTOR desc;
    CUarray frames[FRAMES];
    CUresult res = CUDA_SUCCESS;
    size_t before = used_bytes(), charged;
    int created = 0;

    memset(&desc, 0, sizeof(desc));
    desc.Width = 4096;
    desc.Height = 4096;
    desc.Format = format;
    desc.NumChannels = channels;
    desc.Flags = flags;
    while (created < FRAMES) {
        res = cuArray3DCreate(&frames[created], &desc);
        if (res != CUDA_SUCCESS) break;
        created++;
    }
    charged = used_bytes() - before;
    printf("%s: %d frames created, %zu MiB charged, last result %d\n", name, created,
           charged / MIB, (int)res);
    EXPECT(created > 0);
    EXPECT(res == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(created * frame <= 1024 * MIB);
    EXPECT(charged == created * frame);
    while (created > 0) EXPECT(cuArrayDestroy(frames[--created]) == CUDA_SUCCESS);
    EXPECT(used_bytes() == before);
}

int main(void) {
    CUDA_ARRAY3D_DESCRIPTOR desc;
    CUcontext ctx;
    CUarray array;
    size_t before;

    if (cuInit(0) != CUDA_SUCCESS || cuDevicePrimaryCtxRetain(&ctx, 0) != CUDA_SUCCESS ||
        cuCtxSetCurrent(ctx) != CUDA_SUCCESS) {
        return SKIP;
    }
    memset(&desc, 0, sizeof(desc));
    desc.Width = 64;
    desc.Height = 64;
    desc.Format = CU_AD_FORMAT_NV12;
    desc.NumChannels = 3;
    desc.Flags = CUDA_ARRAY3D_VIDEO_ENCODE_DECODE;
    if (cuArray3DCreate(&array, &desc) != CUDA_SUCCESS) return SKIP;
    EXPECT(cuArrayDestroy(array) == CUDA_SUCCESS);

    test_frames_stop_at_limit("RGBA8 (control)", CU_AD_FORMAT_UNSIGNED_INT8, 4, 0, 64 * MIB);
    test_frames_stop_at_limit("NV12", CU_AD_FORMAT_NV12, 3,
                              CUDA_ARRAY3D_VIDEO_ENCODE_DECODE, 24 * MIB);
    test_frames_stop_at_limit("P010", CU_AD_FORMAT_P010, 3,
                              CUDA_ARRAY3D_VIDEO_ENCODE_DECODE, 48 * MIB);

    /* The driver still reports a descriptor it rejects. */
    before = used_bytes();
    desc.NumChannels = 7;
    EXPECT(cuArray3DCreate(&array, &desc) == CUDA_ERROR_INVALID_VALUE);
    EXPECT(used_bytes() == before);

    printf("video array limit: %d failures\n", failures);
    return failures != 0;
}
#else
int main(void) {
    return SKIP;
}
#endif
