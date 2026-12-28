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
 * GPU regression for issue #622, run with libvgpu.so preloaded and a 1 GiB
 * limit: temporaries that take turns in the same graph memory need it once,
 * so a graph that fits the limit must be recorded and launched, while one
 * that does not fit is still refused.
 */
#include <stdio.h>
#include <string.h>

#include <cuda.h>

#define SKIP 77
#define MIB ((size_t)1 << 20)
#define LIMIT (1024 * MIB)

static int failures;

#define EXPECT(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition); \
        failures++; \
    } \
} while (0)

#if CUDA_VERSION >= 12000
static CUstream stream;

static size_t charged_bytes(void) {
    size_t available = 0, total = 0;

    if (cuMemGetInfo(&available, &total) != CUDA_SUCCESS) return 0;
    return total - available;
}

static size_t reserved_bytes(void) {
    cuuint64_t bytes = 0;

    cuDeviceGetGraphMemAttribute(0, CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT, &bytes);
    return bytes;
}

/* Each temporary holds i + 1 in every word, and its last word goes to out. */
static int capture_temporaries(CUgraph *graph, int count, size_t size, CUdeviceptr out) {
    CUdeviceptr ptr;
    int recorded = 0;

    if (cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) != CUDA_SUCCESS) return -1;
    for (; recorded < count; recorded++) {
        if (cuMemAllocAsync(&ptr, size, stream) != CUDA_SUCCESS) break;
        if (cuMemsetD32Async(ptr, recorded + 1, size / 4, stream) != CUDA_SUCCESS ||
            cuMemcpyAsync(out + 4 * recorded, ptr + size - 4, 4, stream) != CUDA_SUCCESS ||
            cuMemFreeAsync(ptr, stream) != CUDA_SUCCESS) break;
    }
    return cuStreamEndCapture(stream, graph) == CUDA_SUCCESS ? recorded : -1;
}

/* The same chain built from explicit allocation, memset, copy and free nodes. */
static int build_temporaries(CUgraph *graph, int count, size_t size, CUdeviceptr out) {
    CUcontext ctx;
    CUgraphNode last = NULL;
    int recorded = 0;

    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || cuGraphCreate(graph, 0) != CUDA_SUCCESS) return -1;
    for (; recorded < count; recorded++) {
        CUDA_MEM_ALLOC_NODE_PARAMS alloc;
        CUDA_MEMSET_NODE_PARAMS set;
        CUDA_MEMCPY3D copy;
        CUgraphNode node;

        memset(&alloc, 0, sizeof(alloc));
        alloc.poolProps.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
        alloc.poolProps.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        alloc.bytesize = size;
        if (cuGraphAddMemAllocNode(&node, *graph, &last, last != NULL, &alloc) != CUDA_SUCCESS) break;
        last = node;
        memset(&set, 0, sizeof(set));
        set.dst = alloc.dptr;
        set.value = recorded + 1;
        set.elementSize = 4;
        set.width = size / 4;
        set.height = 1;
        if (cuGraphAddMemsetNode(&node, *graph, &last, 1, &set, ctx) != CUDA_SUCCESS) break;
        last = node;
        memset(&copy, 0, sizeof(copy));
        copy.srcMemoryType = copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.srcDevice = alloc.dptr + size - 4;
        copy.dstDevice = out + 4 * recorded;
        copy.WidthInBytes = 4;
        copy.Height = copy.Depth = 1;
        if (cuGraphAddMemcpyNode(&node, *graph, &last, 1, &copy, ctx) != CUDA_SUCCESS) break;
        last = node;
        if (cuGraphAddMemFreeNode(&node, *graph, &last, 1, alloc.dptr) != CUDA_SUCCESS) break;
        last = node;
    }
    return recorded;
}

static void test_temporaries_fit(int explicit_nodes, int count, size_t size) {
    unsigned int values[32] = {0};
    CUdeviceptr out;
    CUgraph graph = NULL;
    CUgraphExec exec;
    size_t before;
    int recorded;

    EXPECT(cuMemAlloc(&out, sizeof(values)) == CUDA_SUCCESS);
    before = charged_bytes();
    recorded = explicit_nodes ? build_temporaries(&graph, count, size, out)
                              : capture_temporaries(&graph, count, size, out);
    printf("%s, %d x %zu MiB: recorded %d\n", explicit_nodes ? "explicit nodes" : "capture", count,
           size / MIB, recorded);
    EXPECT(recorded == count);
    if (recorded == count) {
        EXPECT(cuGraphInstantiate(&exec, graph, 0) == CUDA_SUCCESS);
        for (int i = 0; i < 2; i++) {
            EXPECT(cuGraphLaunch(exec, stream) == CUDA_SUCCESS);
            EXPECT(cuStreamSynchronize(stream) == CUDA_SUCCESS);
            EXPECT(reserved_bytes() <= LIMIT);
            EXPECT(charged_bytes() - before == reserved_bytes());
        }
        EXPECT(cuMemcpyDtoH(values, out, sizeof(values)) == CUDA_SUCCESS);
        for (int i = 0; i < count; i++) EXPECT(values[i] == (unsigned int)i + 1);
        EXPECT(cuGraphExecDestroy(exec) == CUDA_SUCCESS);
    }
    if (graph != NULL) EXPECT(cuGraphDestroy(graph) == CUDA_SUCCESS);
    EXPECT(cuDeviceGraphMemTrim(0) == CUDA_SUCCESS);
    EXPECT(charged_bytes() == before);
    EXPECT(cuMemFree(out) == CUDA_SUCCESS);
}

/* Control: two temporaries alive at once need memory for both. */
static void test_overlapping_temporaries_are_refused(void) {
    CUdeviceptr first, second;
    CUgraph graph = NULL;
    size_t before = charged_bytes();

    EXPECT(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS);
    EXPECT(cuMemAllocAsync(&first, 600 * MIB, stream) == CUDA_SUCCESS);
    EXPECT(cuMemAllocAsync(&second, 600 * MIB, stream) == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(cuMemFreeAsync(first, stream) == CUDA_SUCCESS);
    EXPECT(cuStreamEndCapture(stream, &graph) == CUDA_SUCCESS);
    EXPECT(cuGraphDestroy(graph) == CUDA_SUCCESS);
    EXPECT(charged_bytes() == before);
}

/*
 * Two streams with no dependency between them cannot share memory. The graph
 * needs 1200 MiB, so the driver must never get to launch it.
 */
static void test_unordered_temporaries_are_refused(void) {
    CUstream other;
    CUevent start, end;
    CUdeviceptr ptr;
    CUgraph graph = NULL;
    CUgraphExec exec = NULL;
    CUresult res;
    size_t before = charged_bytes();

    EXPECT(cuStreamCreate(&other, 0) == CUDA_SUCCESS);
    EXPECT(cuEventCreate(&start, CU_EVENT_DISABLE_TIMING) == CUDA_SUCCESS);
    EXPECT(cuEventCreate(&end, CU_EVENT_DISABLE_TIMING) == CUDA_SUCCESS);
    EXPECT(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS);
    EXPECT(cuEventRecord(start, stream) == CUDA_SUCCESS);
    EXPECT(cuStreamWaitEvent(other, start, 0) == CUDA_SUCCESS);
    EXPECT(cuMemAllocAsync(&ptr, 600 * MIB, stream) == CUDA_SUCCESS);
    EXPECT(cuMemFreeAsync(ptr, stream) == CUDA_SUCCESS);
    res = cuMemAllocAsync(&ptr, 600 * MIB, other);
    if (res == CUDA_SUCCESS) EXPECT(cuMemFreeAsync(ptr, other) == CUDA_SUCCESS);
    EXPECT(cuEventRecord(end, other) == CUDA_SUCCESS);
    EXPECT(cuStreamWaitEvent(stream, end, 0) == CUDA_SUCCESS);
    EXPECT(cuStreamEndCapture(stream, &graph) == CUDA_SUCCESS);
    if (res == CUDA_SUCCESS) {
        EXPECT(cuGraphInstantiate(&exec, graph, 0) == CUDA_SUCCESS);
        res = cuGraphLaunch(exec, stream);
        EXPECT(cuGraphExecDestroy(exec) == CUDA_SUCCESS);
    }
    EXPECT(res == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(reserved_bytes() == 0);
    EXPECT(cuGraphDestroy(graph) == CUDA_SUCCESS);
    EXPECT(charged_bytes() == before);
    EXPECT(cuEventDestroy(start) == CUDA_SUCCESS);
    EXPECT(cuEventDestroy(end) == CUDA_SUCCESS);
    EXPECT(cuStreamDestroy(other) == CUDA_SUCCESS);
}

int main(void) {
    CUcontext ctx;

    if (cuInit(0) != CUDA_SUCCESS || cuDevicePrimaryCtxRetain(&ctx, 0) != CUDA_SUCCESS ||
        cuCtxSetCurrent(ctx) != CUDA_SUCCESS || cuStreamCreate(&stream, 0) != CUDA_SUCCESS) {
        return SKIP;
    }
    for (int explicit_nodes = 0; explicit_nodes < 2; explicit_nodes++) {
        test_temporaries_fit(explicit_nodes, 1, 600 * MIB);  /* control */
        test_temporaries_fit(explicit_nodes, 2, 600 * MIB);
        test_temporaries_fit(explicit_nodes, 20, 128 * MIB);
    }
    test_overlapping_temporaries_are_refused();
    test_unordered_temporaries_are_refused();
    printf("graph temporary reuse: %d failures\n", failures);
    return failures != 0;
}
#else
int main(void) {
    return SKIP;
}
#endif
