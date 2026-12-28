// Copyright 2026 The HAMi Authors.
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "test/graph_accounting_fixture.h"
#include "multiprocess/multiprocess_memory_limit.h"

/* Module loading lives in event.c, which this test does not link; contexts
 * here never wait for library loads. */
int module_eager_loading(void) { return 0; }

size_t context_size;
int ctx_activate[CUDA_DEVICE_MAX_COUNT];
static CUresult context_destroy_result;
static int primary_active;
static void add_external_free(CUgraph graph, CUdeviceptr ptr, int generic);

/** Invalidate only events belonging to the context being destroyed. */
static CUresult driver_context_destroy(CUcontext ctx) {
    if (context_destroy_result != CUDA_SUCCESS) return context_destroy_result;
    for (int i = 0; i < 8192; i++) {
        if (events[i].ctx == ctx) events[i].alive = 0;
    }
    return CUDA_SUCCESS;
}

/** Model primary-context release or reset without invalidating failed calls. */
static CUresult driver_primary_destroy(CUdevice dev) {
    REQUIRE(dev == 0);
    return primary_active ? CUDA_SUCCESS : driver_context_destroy((CUcontext)2);
}

/** Return whether the simulated primary context still has another reference. */
static CUresult driver_primary_state(CUdevice dev, unsigned int *flags, int *active) {
    REQUIRE(dev == 0); *flags = 0; *active = primary_active;
    return CUDA_SUCCESS;
}

/** Keep independent retired roots separate while rebuilding pending demand. */
static void test_retired_roots(void) {
    CUgraph graphs[2]; CUgraphExec execs[2];
    for (int i = 0; i < 2; i++) {
        graphs[i] = make_graph();
        REQUIRE(add(graphs[i], 400, 1, NULL) == CUDA_SUCCESS);
        execs[i] = instantiate(graphs[i]);
        REQUIRE(cuGraphDestroy(graphs[i]) == CUDA_SUCCESS);
    }
    CUgraph other = make_graph();
    REQUIRE(add(other, 500, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(other) == CUDA_SUCCESS);
    REQUIRE(used == 656 * MIB);
    REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_SUCCESS);
    release_device_memory(0, 300 * MIB);
    REQUIRE(add(graphs[0], 200, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(graphs[0]) == CUDA_SUCCESS);
    REQUIRE(used == 656 * MIB);
    for (int i = 0; i < 2; i++) REQUIRE(cuGraphExecDestroy(execs[i]) == CUDA_SUCCESS);
    clean();
}

/** Apply only completed external frees before any supported context teardown. */
static void test_context_external_free(int mode, int completed, int newer) {
    CUgraph a = make_graph(), b = make_graph(); CUdeviceptr ptr;
    REQUIRE(add(a, 600, 0, &ptr) == CUDA_SUCCESS);
    add_external_free(b, ptr, 0);
    CUgraphExec x = instantiate(a), y = instantiate(b);
    REQUIRE(cuGraphLaunch(x, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(cuGraphLaunch(y, (CUstream)30) == CUDA_SUCCESS);
    if (newer) REQUIRE(cuGraphLaunch(x, (CUstream)10) == CUDA_SUCCESS);
    if (mode == 1 || mode == 2) graph_primary_context(0, (CUcontext)2);
    completed_stream = completed ? (CUstream)30 : NULL;
    if (mode == 0) {
        REQUIRE(cuCtxDestroy_v2((CUcontext)2) == CUDA_SUCCESS);
    } else if (mode == 1) {
        REQUIRE(cuDevicePrimaryCtxRelease_v2(0) == CUDA_SUCCESS);
    } else if (mode == 2) {
        REQUIRE(cuDevicePrimaryCtxReset_v2(0) == CUDA_SUCCESS);
    } else {
#if CUDA_VERSION >= 12040
        REQUIRE(cuGreenCtxDestroy((CUgreenCtx)2) == CUDA_SUCCESS);
#else
        REQUIRE(0);
#endif
    }
    REQUIRE(reserve_device_memory(0, 300 * MIB) ==
        (completed && !newer ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY));
    if (completed && !newer) release_device_memory(0, 300 * MIB);
    else REQUIRE(cuMemFree_v2(ptr) == CUDA_SUCCESS);
    completed_stream = NULL;
    destroy(a, x); destroy(b, y); clean();
}

/** Preserve capture safety and live metadata when native context destruction fails. */
static void test_context_cleanup_guards(int failure) {
    CUgraph a = make_graph(), b = make_graph(), captured = NULL; CUdeviceptr ptr;
    REQUIRE(add(a, 600, 0, &ptr) == CUDA_SUCCESS);
    add_external_free(b, ptr, 0);
    CUgraphExec x = instantiate(a), y = instantiate(b);
    REQUIRE(cuGraphLaunch(x, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(cuGraphLaunch(y, (CUstream)30) == CUDA_SUCCESS);
    if (!failure) REQUIRE(cuStreamBeginCapture_v2((CUstream)10, CU_STREAM_CAPTURE_MODE_GLOBAL) == CUDA_SUCCESS);
    completed_stream = (CUstream)30;
    int queries = event_queries;
    context_destroy_result = failure ? CUDA_ERROR_UNKNOWN : CUDA_SUCCESS;
    REQUIRE(cuCtxDestroy_v2((CUcontext)2) == context_destroy_result);
    context_destroy_result = CUDA_SUCCESS;
    if (failure) {
        REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_SUCCESS);
        release_device_memory(0, 300 * MIB);
        REQUIRE(cuGraphLaunch(x, (CUstream)10) == CUDA_SUCCESS);
        REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_ERROR_OUT_OF_MEMORY);
    } else {
        REQUIRE(event_queries == queries && used == 856 * MIB);
        REQUIRE(cuStreamEndCapture((CUstream)10, &captured) == CUDA_SUCCESS);
        REQUIRE(cuGraphDestroy(captured) == CUDA_SUCCESS);
    }
    REQUIRE(cuMemFree_v2(ptr) == CUDA_SUCCESS);
    completed_stream = NULL;
    destroy(a, x); destroy(b, y); clean();
}

/** Add an external free through either native node-creation ABI. */
static void add_external_free(CUgraph graph, CUdeviceptr ptr, int generic) {
    CUgraphNode node;
    if (generic) {
        CUgraphNodeParams params = {0};
        params.type = CU_GRAPH_NODE_TYPE_MEM_FREE;
        params.free.dptr = ptr;
        REQUIRE(cuGraphAddNode_v2(&node, graph, NULL, NULL, 0, &params) == CUDA_SUCCESS);
    } else {
        REQUIRE(cuGraphAddMemFreeNode(&node, graph, NULL, 0, ptr) == CUDA_SUCCESS);
    }
}

/** Keep external frees charged until completion, including native errors and retired graphs. */
static void test_cross_graph_free(int generic) {
    CUgraph a = make_graph(), b = make_graph(); CUdeviceptr ptr;
    REQUIRE(add(a, 600, 0, &ptr) == CUDA_SUCCESS);
    CUgraphExec x = instantiate(a), y;
    REQUIRE(cuGraphLaunch(x, (CUstream)10) == CUDA_SUCCESS);
    add_external_free(b, ptr, generic);
    REQUIRE(used == 856 * MIB);
    int before = instantiations;
    graph_query_result = CUDA_ERROR_UNKNOWN;
    REQUIRE(cuGraphInstantiateWithFlags(&y, b, 0) == graph_query_result);
    REQUIRE(instantiations == before && used == 856 * MIB);
    graph_query_result = CUDA_SUCCESS;
    y = instantiate(b);
    before = submissions;
    event_result = CUDA_ERROR_INVALID_CONTEXT;
    REQUIRE(cuGraphLaunch(y, (CUstream)10) == event_result && submissions == before);
    event_result = CUDA_SUCCESS;
    submit_result = CUDA_ERROR_INVALID_VALUE;
    REQUIRE(cuGraphLaunch(y, (CUstream)10) == submit_result && used == 856 * MIB);
    submit_result = CUDA_SUCCESS;
    REQUIRE(cuGraphLaunch(y, (CUstream)10) == CUDA_SUCCESS);
    destroy(a, x); destroy(b, y);
    REQUIRE(used == 856 * MIB);
    gpu_done = 1;
    REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_SUCCESS);
    REQUIRE(used == 556 * MIB);
    release_device_memory(0, 300 * MIB);
    clean();
}

/** Preserve a newer output and an older successful free when later submissions fail. */
static void test_external_free_generations(void) {
    CUgraph a = make_graph(), b = make_graph(); CUdeviceptr ptr;
    REQUIRE(add(a, 600, 0, &ptr) == CUDA_SUCCESS);
    add_external_free(b, ptr, 0);
    CUgraphExec x = instantiate(a), y = instantiate(b);
    REQUIRE(cuGraphLaunch(x, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(cuGraphLaunch(y, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(cuGraphLaunch(x, (CUstream)10) == CUDA_SUCCESS);
    gpu_done = 1;
    REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(used == 856 * MIB);
    gpu_done = 0;
    REQUIRE(cuGraphLaunch(y, (CUstream)10) == CUDA_SUCCESS);
    submit_result = CUDA_ERROR_INVALID_VALUE;
    REQUIRE(cuGraphLaunch(y, (CUstream)10) == submit_result);
    submit_result = CUDA_SUCCESS;
    gpu_done = 1;
    REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_SUCCESS);
    release_device_memory(0, 300 * MIB);
    destroy(a, x); destroy(b, y); clean();
}

/** Preserve live outputs when either upload ABI prepares an external-free graph. */
static void test_external_free_upload(int mode, int mixed) {
    CUgraph a = make_graph(), b = make_graph(), c = make_graph(); CUdeviceptr ptr;
    REQUIRE(add(a, 600, 0, &ptr) == CUDA_SUCCESS);
    add_external_free(b, ptr, 0);
    if (mixed) REQUIRE(add(b, 100, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(add(c, 300, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec x = instantiate(a), y, z = instantiate(c);
    REQUIRE(cuGraphLaunch(x, (CUstream)10) == CUDA_SUCCESS);
    reserved = 600 * MIB;
    if (mode < 2) {
        y = instantiate(b);
        CUresult (*upload)(CUgraphExec, CUstream) = mode ? cuGraphUpload_ptsz : cuGraphUpload;
        submit_result = CUDA_ERROR_INVALID_VALUE;
        REQUIRE(upload(y, (CUstream)10) == submit_result);
        submit_result = CUDA_SUCCESS;
        REQUIRE(upload(y, (CUstream)10) == CUDA_SUCCESS);
    } else {
        CUDA_GRAPH_INSTANTIATE_PARAMS params = {0};
        params.flags = CUDA_GRAPH_INSTANTIATE_FLAG_UPLOAD;
        params.hUploadStream = (CUstream)10;
        CUresult (*instantiate_upload)(CUgraphExec *, CUgraph, CUDA_GRAPH_INSTANTIATE_PARAMS *) =
            mode == 2 ? cuGraphInstantiateWithParams : cuGraphInstantiateWithParams_ptsz;
        REQUIRE(instantiate_upload(&y, b, &params) == CUDA_SUCCESS);
    }
    gpu_done = 1;
    int before = submissions;
    REQUIRE(cuGraphLaunch(z, (CUstream)20) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(submissions == before && used == 856 * MIB);
    gpu_done = 0;
    REQUIRE(cuGraphLaunch(y, (CUstream)10) == CUDA_SUCCESS);
    gpu_done = 1;
    REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_SUCCESS);
    release_device_memory(0, 300 * MIB);
    destroy(a, x); destroy(b, y); destroy(c, z); clean();
}

/** Preserve an earlier launch's completion proof across uploads on another stream. */
static void test_upload_after_external_free(void) {
    CUgraph a = make_graph(), b = make_graph(); CUdeviceptr ptr;
    REQUIRE(add(a, 600, 0, &ptr) == CUDA_SUCCESS);
    add_external_free(b, ptr, 0);
    CUgraphExec x = instantiate(a), y = instantiate(b);
    REQUIRE(cuGraphLaunch(x, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(cuGraphLaunch(y, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(cuGraphUpload(y, (CUstream)20) == CUDA_SUCCESS);
    completed_stream = (CUstream)20;
    REQUIRE(cuStreamSynchronize((CUstream)20) == CUDA_SUCCESS);
    REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(used == 856 * MIB);
    REQUIRE(cuStreamSynchronize((CUstream)10) == CUDA_SUCCESS);
    REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_SUCCESS);
    release_device_memory(0, 300 * MIB);
    completed_stream = NULL; gpu_done = 1;
    destroy(a, x); destroy(b, y); clean();
}

/** Keep referenced capture metadata alive until the external-free snapshot is retired. */
static void test_invalid_capture_free_reference(void) {
    CUgraph b = make_graph(), graph; CUdeviceptr ptr;
    REQUIRE(cuStreamBeginCapture_v2((CUstream)10, CU_STREAM_CAPTURE_MODE_GLOBAL) == CUDA_SUCCESS);
    REQUIRE(add(capturing, 100, 0, &ptr) == CUDA_SUCCESS);
    add_external_free(b, ptr, 0);
    CUgraphExec exec = instantiate(b);
    capture_end_result = CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    REQUIRE(cuStreamEndCapture((CUstream)10, &graph) == capture_end_result);
    capture_end_result = CUDA_SUCCESS;
    REQUIRE(used == 256 * MIB);
    destroy(b, exec); clean();
}

#if CUDA_VERSION >= 13000
static void move_child(CUgraph parent, CUgraph child) {
    CUgraphNodeParams params = {0}; CUgraphNode node;
    params.type = CU_GRAPH_NODE_TYPE_GRAPH;
    params.graph.graph = child;
    params.graph.ownership = CU_GRAPH_CHILD_GRAPH_OWNERSHIP_MOVE;
    REQUIRE(cuGraphAddNode_v2(&node, parent, NULL, NULL, 0, &params) == CUDA_SUCCESS);
}

/** Preserve combined child demand after its owning root is destroyed. */
static void test_retired_owned_roots(void) {
    CUgraph parents[2]; CUgraphExec execs[2];
    for (int i = 0; i < 2; i++) {
        parents[i] = make_graph();
        REQUIRE(add(parents[i], 100, 1, NULL) == CUDA_SUCCESS);
        for (int j = 0; j < 2; j++) {
            CUgraph child = make_graph();
            REQUIRE(add(child, 150, 1, NULL) == CUDA_SUCCESS);
            move_child(parents[i], child);
        }
        execs[i] = instantiate(parents[i]);
        REQUIRE(cuGraphDestroy(parents[i]) == CUDA_SUCCESS);
    }
    CUgraph other = make_graph();
    REQUIRE(add(other, 500, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(other) == CUDA_SUCCESS);
    REQUIRE(used == 656 * MIB);
    REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_SUCCESS);
    release_device_memory(0, 300 * MIB);
    REQUIRE(reserve_device_memory(0, 500 * MIB) == CUDA_ERROR_OUT_OF_MEMORY);
    for (int i = 0; i < 2; i++) REQUIRE(cuGraphExecDestroy(execs[i]) == CUDA_SUCCESS);
    clean();
}

/** Include moved and nested children in overlap admission and parent destruction. */
static void test_owned_children(void) {
    CUgraph parents[2], children[2]; CUgraphExec execs[2];
    for (int i = 0; i < 2; i++) {
        parents[i] = make_graph(); children[i] = make_graph();
        REQUIRE(add(children[i], 400, 1, NULL) == CUDA_SUCCESS);
        move_child(parents[i], children[i]);
        execs[i] = instantiate(parents[i]);
    }
    REQUIRE(cuGraphLaunch(execs[0], (CUstream)10) == CUDA_SUCCESS);
    int before = submissions;
    REQUIRE(cuGraphLaunch(execs[1], (CUstream)20) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(submissions == before && used == 656 * MIB);
    REQUIRE(cuGraphLaunch(execs[1], (CUstream)10) == CUDA_SUCCESS);
    gpu_done = 1;
    for (int i = 0; i < 2; i++) destroy(parents[i], execs[i]);
    clean();

    CUgraph child = make_graph(), parent = make_graph(), root = make_graph(), other = make_graph();
    REQUIRE(add(child, 400, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(add(other, 400, 1, NULL) == CUDA_SUCCESS);
    move_child(parent, child); move_child(root, parent);
    CUgraphExec x = instantiate(root), y = instantiate(other);
    REQUIRE(cuGraphLaunch(x, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(cuGraphLaunch(y, (CUstream)20) == CUDA_ERROR_OUT_OF_MEMORY);
    gpu_done = 1;
    destroy(root, x); destroy(other, y); clean();
}

/** Reject combined child demand before native graph mutation and restore failed moves. */
static void test_owned_child_admission(void) {
    CUgraph child = make_graph(), parent = make_graph(), root = make_graph();
    REQUIRE(add(child, 400, 1, NULL) == CUDA_SUCCESS);
    move_child(parent, child); move_child(root, parent);
    int before = nodes;
    REQUIRE(add(root, 400, 1, NULL) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(nodes == before && used == 656 * MIB);
    REQUIRE(add(root, 300, 1, NULL) == CUDA_SUCCESS);
    before = nodes;
    /* More than the 300 MiB the root has freed, so it cannot reuse them. */
    REQUIRE(add(root, 350, 1, NULL) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(nodes == before && used == 956 * MIB);
    REQUIRE(cuGraphDestroy(root) == CUDA_SUCCESS); clean();

    child = make_graph(); parent = make_graph();
    REQUIRE(add(child, 400, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(add(parent, 400, 1, NULL) == CUDA_SUCCESS);
    CUgraphNodeParams params = {0}; CUgraphNode node;
    params.type = CU_GRAPH_NODE_TYPE_GRAPH; params.graph.graph = child;
    params.graph.ownership = CU_GRAPH_CHILD_GRAPH_OWNERSHIP_MOVE;
    uintptr_t serial_before = serial;
    REQUIRE(cuGraphAddNode_v2(&node, parent, NULL, NULL, 0, &params) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(serial == serial_before && used == 656 * MIB);
    REQUIRE(cuGraphDestroy(child) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(parent) == CUDA_SUCCESS); clean();

    child = make_graph(); parent = make_graph();
    REQUIRE(add(child, 300, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(add(parent, 400, 1, NULL) == CUDA_SUCCESS);
    params.graph.graph = child;
    add_result = CUDA_ERROR_INVALID_VALUE;
    REQUIRE(cuGraphAddNode_v2(&node, parent, NULL, NULL, 0, &params) == add_result);
    add_result = CUDA_SUCCESS;
    REQUIRE(used == 656 * MIB);
    REQUIRE(cuGraphDestroy(child) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(parent) == CUDA_SUCCESS); clean();
}
#endif

static int block_destroy, destroy_entered, reused_ready, reused_done;
/** Pause native destruction after the handle becomes reusable. */
static CUresult driver_stream_destroy(CUstream stream) {
    (void)stream;
    pthread_mutex_lock(&submit_gate);
    destroy_entered = 1;
    pthread_cond_broadcast(&submit_cond);
    while (block_destroy) pthread_cond_wait(&submit_cond, &submit_gate);
    pthread_mutex_unlock(&submit_gate);
    return CUDA_SUCCESS;
}
static void *destroy_stream_once(void *unused) {
    (void)unused;
    REQUIRE(cuStreamDestroy_v2((CUstream)10) == CUDA_SUCCESS);
    return NULL;
}
static void *submit_reused_stream(void *exec) {
    pthread_mutex_lock(&submit_gate);
    reused_ready = 1; pthread_cond_broadcast(&submit_cond);
    pthread_mutex_unlock(&submit_gate);
    REQUIRE(cuGraphLaunch(exec, (CUstream)10) == CUDA_SUCCESS);
    pthread_mutex_lock(&submit_gate);
    reused_done = 1; pthread_cond_broadcast(&submit_cond);
    pthread_mutex_unlock(&submit_gate);
    return NULL;
}

/** Preserve ordering for a stream handle reused while old destruction is returning. */
static void test_stream_destroy_race(void) {
    void *native_id = cuda_library_entry[OVERRIDE_cuStreamGetId].fn_ptr;
    cuda_library_entry[OVERRIDE_cuStreamGetId].fn_ptr = NULL;
    CUgraph a = make_graph(), b = make_graph();
    REQUIRE(add(a, 400, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(add(b, 400, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec x = instantiate(a), y = instantiate(b);
    pthread_t destroying, submitting;
    block_destroy = 1; destroy_entered = reused_ready = reused_done = 0;
    REQUIRE(pthread_create(&destroying, NULL, destroy_stream_once, NULL) == 0);
    pthread_mutex_lock(&submit_gate);
    while (!destroy_entered) pthread_cond_wait(&submit_cond, &submit_gate);
    pthread_mutex_unlock(&submit_gate);
    REQUIRE(pthread_create(&submitting, NULL, submit_reused_stream, x) == 0);
    pthread_mutex_lock(&submit_gate);
    while (!reused_ready) pthread_cond_wait(&submit_cond, &submit_gate);
    struct timespec deadline; clock_gettime(CLOCK_REALTIME, &deadline); deadline.tv_sec++;
    int waited = 0;
    while (!reused_done && waited != ETIMEDOUT)
        waited = pthread_cond_timedwait(&submit_cond, &submit_gate, &deadline);
    block_destroy = 0; pthread_cond_broadcast(&submit_cond);
    pthread_mutex_unlock(&submit_gate);
    REQUIRE(pthread_join(destroying, NULL) == 0 && pthread_join(submitting, NULL) == 0);
    REQUIRE(cuGraphLaunch(y, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(used == 656 * MIB);
    gpu_done = 1; destroy(a, x); destroy(b, y); clean();
    cuda_library_entry[OVERRIDE_cuStreamGetId].fn_ptr = native_id;
}

/** Serialize a free against an allocation whose native submission has not returned. */
static void test_pending_allocation_free(void) {
    CUgraph a = make_graph(), b = make_graph(); CUdeviceptr ptr;
    REQUIRE(add(a, 600, 0, &ptr) == CUDA_SUCCESS);
    add_external_free(b, ptr, 0);
    CUgraphExec x = instantiate(a), y = instantiate(b);
    pthread_t allocating, freeing;
    int before = submissions;
    block_submit = 1; submit_entered = reused_ready = reused_done = 0;
    REQUIRE(pthread_create(&allocating, NULL, submit_reused_stream, x) == 0);
    pthread_mutex_lock(&submit_gate);
    while (!submit_entered) pthread_cond_wait(&submit_cond, &submit_gate);
    reused_ready = 0;
    REQUIRE(pthread_create(&freeing, NULL, submit_reused_stream, y) == 0);
    while (!reused_ready) pthread_cond_wait(&submit_cond, &submit_gate);
    struct timespec deadline; clock_gettime(CLOCK_REALTIME, &deadline); deadline.tv_sec++;
    int waited = 0;
    while (submissions == before + 1 && waited != ETIMEDOUT)
        waited = pthread_cond_timedwait(&submit_cond, &submit_gate, &deadline);
    REQUIRE(submissions == before + 1);
    block_submit = 0; pthread_cond_broadcast(&submit_cond);
    pthread_mutex_unlock(&submit_gate);
    REQUIRE(pthread_join(allocating, NULL) == 0 && pthread_join(freeing, NULL) == 0);
    gpu_done = 1;
    REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_SUCCESS);
    release_device_memory(0, 300 * MIB);
    destroy(a, x); destroy(b, y); clean();
}


static void test_serial_and_overlap(void) {
    CUgraph a = make_graph(), b = make_graph();
    REQUIRE(add(a, 300, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(add(b, 300, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec x = instantiate(a), y = instantiate(b);
    REQUIRE(cuGraphLaunch(x, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(cuGraphLaunch(y, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(used == 556 * MIB); /* Same stream, neither event complete. */
    REQUIRE(reserve_device_memory(0, 300 * MIB) == 0);
    release_device_memory(0, 300 * MIB);
    gpu_done = 1;
    REQUIRE(oom_check(0, 0) == 0);
    gpu_done = 0;
    REQUIRE(cuGraphLaunch(x, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(cuGraphLaunch(y, (CUstream)20) == CUDA_SUCCESS);
    REQUIRE(used == 856 * MIB); /* Separate streams need both allocations. */
    REQUIRE(cuGraphLaunch(x, (CUstream)20) == CUDA_SUCCESS);
    REQUIRE(used == 856 * MIB); /* x's previous launch can still overlap y. */
    pool_result = CUDA_ERROR_INVALID_VALUE;
    gpu_done = 1;
    REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(used == 856 * MIB); /* A failed pool query cannot justify a refund. */
    pool_result = CUDA_SUCCESS;
    reserved = 640 * MIB;
    gpu_done = 1;
    REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_SUCCESS);
    REQUIRE(used == 856 * MIB); /* Quota pressure trims completed backing before retrying. */
    release_device_memory(0, 300 * MIB);
    destroy(a, x); destroy(b, y);
    clean();
}


static void test_event_failure(void) {
    CUgraph graph = make_graph();
    REQUIRE(add(graph, 600, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec exec;
    int before = submissions;
    exec = instantiate(graph); /* Instantiation needs no completion event. */
    event_result = CUDA_ERROR_INVALID_CONTEXT;
    REQUIRE(cuGraphLaunch(exec, NULL) == event_result);
    REQUIRE(submissions == before);
    event_result = CUDA_SUCCESS;
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    destroy(graph, exec);
    clean();
}









/** Verify context release and reset reclaim only the appropriate graph charges. */
static void test_context_lifetime(void) {
    CUgraphExec exec;
    /* Instantiate in context 2, submit on context 1's stream. */
    CUgraph graph = make_graph();
    REQUIRE(add(graph, 300, 1, NULL) == CUDA_SUCCESS);
    current_ctx = (CUcontext)2;
    exec = instantiate(graph);
    current_ctx = (CUcontext)1;
    REQUIRE(cuGraphLaunch(exec, (CUstream)10) == CUDA_SUCCESS);
    /* Switch to another context while keeping the caller's context intact. */
    REQUIRE(cuGraphLaunch(exec, (CUstream)30) == CUDA_SUCCESS);
    REQUIRE(current_ctx == (CUcontext)1);
    gpu_done = 1;
    destroy(graph, exec);
    clean();

    graph = make_graph();
    REQUIRE(add(graph, 300, 1, NULL) == CUDA_SUCCESS);
    exec = instantiate(graph);
    REQUIRE(cuGraphLaunch(exec, (CUstream)30) == CUDA_SUCCESS);
    destroy(graph, exec); /* Retired, with GPU work still in flight. */
    REQUIRE(used == 556 * MIB);
    for (int i = 0; i < 8192; i++) {
        if (events[i].ctx == (CUcontext)2) events[i].alive = 0;
    }
    graph_context_destroyed((CUcontext)2, 2);
    REQUIRE(used == 256 * MIB); /* Never query an already destroyed event again. */
    clean();
}

/** Verify recycled context handles do not retain charges from an earlier generation. */
static void test_reused_context_handle(void) {
    CUgraph old = make_graph(); CUgraphExec old_exec;
    REQUIRE(add(old, 300, 1, NULL) == CUDA_SUCCESS); old_exec = instantiate(old);
    REQUIRE(cuGraphLaunch(old_exec, (CUstream)30) == CUDA_SUCCESS);
    destroy(old, old_exec);
    /* Native destruction finished, but its hook has not yet notified us. */
    for (int i = 0; i < 8192; i++) {
        if (events[i].ctx_id == 2) events[i].alive = 0;
    }
    context_ids[2] = 22; /* The same raw context handle now names a new context. */
    CUgraph graph = make_graph(), other = make_graph();
    REQUIRE(add(graph, 400, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(add(other, 400, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(graph), next = instantiate(other);
    REQUIRE(cuGraphLaunch(exec, (CUstream)30) == CUDA_SUCCESS);
    graph_context_destroyed((CUcontext)2, 2); /* Late cleanup of the OLD context. */
    REQUIRE(used == 656 * MIB);
    REQUIRE(cuGraphLaunch(next, (CUstream)20) == CUDA_ERROR_OUT_OF_MEMORY);
    gpu_done = 1; destroy(graph, exec); destroy(other, next); clean();
    context_ids[2] = 2;
}

static void test_record_failure_sync(void) {
    CUgraph graph = make_graph();
    REQUIRE(add(graph, 600, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(graph);
    record_result = CUDA_ERROR_INVALID_VALUE;
    REQUIRE(cuGraphLaunch(exec, (CUstream)10) == CUDA_SUCCESS);
    record_result = CUDA_SUCCESS;
    destroy(graph, exec);
    REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_ERROR_OUT_OF_MEMORY);
    gpu_done = 1;
    graph_synchronized(NULL, (CUstream)10, 0, graph_sync_begin());
    clean();
}

/** Verify missing stream IDs preserve conservative accounting across stream handle reuse. */
static void test_stream_fallback(void) {
    void *native_id = cuda_library_entry[CUDA_OVERRIDE_ENUM(cuStreamGetId)].fn_ptr;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuStreamGetId)].fn_ptr = NULL;
    CUgraph graphs[3]; CUgraphExec execs[3];
    for (int i = 0; i < 3; i++) {
        graphs[i] = make_graph();
        REQUIRE(add(graphs[i], 400, 1, NULL) == CUDA_SUCCESS);
        execs[i] = instantiate(graphs[i]);
    }
    REQUIRE(cuGraphLaunch(execs[0], (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(cuGraphLaunch(execs[1], (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(used == 656 * MIB);
    REQUIRE(cuStreamDestroy_v2((CUstream)10) == CUDA_SUCCESS);
    /* A new stream reusing the same raw handle must not alias queued work. */
    REQUIRE(cuGraphLaunch(execs[2], (CUstream)10) == CUDA_ERROR_OUT_OF_MEMORY);
    gpu_done = 1;
    REQUIRE(cuGraphLaunch(execs[2], (CUstream)10) == CUDA_SUCCESS);
    for (int i = 0; i < 3; i++) destroy(graphs[i], execs[i]);
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuStreamGetId)].fn_ptr = native_id;
    clean();
}

/** Verify repeated graph replay uses cached accounting instead of scanning every live graph. */
static void test_cached_replay(void) {
    CUgraph graphs[128]; CUgraphExec execs[128];
    int before = events_created;
    for (int i = 0; i < 128; i++) {
        graphs[i] = make_graph();
        REQUIRE(add(graphs[i], 1, 1, NULL) == CUDA_SUCCESS);
        execs[i] = instantiate(graphs[i]);
    }
    REQUIRE(events_created == before);
    REQUIRE(cuGraphLaunch(execs[0], (CUstream)10) == CUDA_SUCCESS);
    int queries = event_queries, pools = pool_queries, node_queries = graph_node_queries;
    for (int i = 0; i < 1000; i++) REQUIRE(cuGraphLaunch(execs[0], (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(event_queries == queries && pool_queries == pools);
    REQUIRE(graph_node_queries == node_queries);
    REQUIRE(events_created == before + 1);
    gpu_done = 1;
    for (int i = 0; i < 128; i++) destroy(graphs[i], execs[i]);
    clean();
}

/** Replay an executable graph repeatedly to exercise concurrent cached accounting. */
static void *replay_thread(void *exec) {
    for (int i = 0; i < 50; i++) REQUIRE(cuGraphLaunch(exec, (CUstream)10) == CUDA_SUCCESS);
    return NULL;
}
static void *submit_once(void *exec) {
    REQUIRE(cuGraphLaunch(exec, (CUstream)10) == CUDA_SUCCESS);
    return NULL;
}
typedef struct {
    CUdeviceptr ptr;
    int async;
    pthread_t thread;
} output_free;

static int free_started;

/** Exercise both public free paths and check the driver's status is preserved. */
static void *free_output(void *arg) {
    output_free *f = arg;
    pthread_mutex_lock(&submit_gate);
    free_started = 1;
    pthread_cond_broadcast(&submit_cond);
    pthread_mutex_unlock(&submit_gate);
    CUresult result = f->async ? cuMemFreeAsync(f->ptr, (CUstream)10) : cuMemFree_v2(f->ptr);
    REQUIRE(result == free_result);
    return NULL;
}

/** Wait until the driver has handled the free but HAMi has not yet seen its result. */
static void start_output_free(output_free *f) {
    block_free = 1;
    free_entered = 0;
    REQUIRE(pthread_create(&f->thread, NULL, free_output, f) == 0);
    pthread_mutex_lock(&submit_gate);
    while (!free_entered) pthread_cond_wait(&submit_cond, &submit_gate);
    pthread_mutex_unlock(&submit_gate);
}

static void finish_output_free(output_free *f) {
    pthread_mutex_lock(&submit_gate);
    block_free = 0;
    pthread_cond_broadcast(&submit_cond);
    pthread_mutex_unlock(&submit_gate);
    REQUIRE(pthread_join(f->thread, NULL) == 0);
}

/** Verify that an overlapping call stays outside the driver until the first call commits. */
static void require_blocked(int *started, int *entered) {
    pthread_mutex_lock(&submit_gate);
    while (!*started) pthread_cond_wait(&submit_cond, &submit_gate);
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_nsec += 100000000;
    if (deadline.tv_nsec >= 1000000000) {
        deadline.tv_sec++;
        deadline.tv_nsec -= 1000000000;
    }
    int rc = 0;
    while (!*entered && rc == 0) rc = pthread_cond_timedwait(&submit_cond, &submit_gate, &deadline);
    REQUIRE(!*entered && rc == ETIMEDOUT);
    pthread_mutex_unlock(&submit_gate);
}

/** Only a replay of the same output must wait for its native free and accounting. */
static void test_output_free_replay(int async) {
    CUgraph graph = make_graph(), other = make_graph();
    output_free f = {.async = async};
    REQUIRE(add(graph, 600, 0, &f.ptr) == CUDA_SUCCESS);
    REQUIRE(add(other, 64, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(graph), next = instantiate(other);
    REQUIRE(cuGraphLaunch(exec, (CUstream)10) == CUDA_SUCCESS);
    free_result = CUDA_ERROR_INVALID_VALUE;
    free_output(&f);
    REQUIRE(used == 856 * MIB);
    free_result = CUDA_SUCCESS;
    start_output_free(&f);
    REQUIRE(cuGraphLaunch(next, (CUstream)20) == CUDA_SUCCESS);
    pthread_t replay;
    int before = submissions;
    reused_ready = reused_done = 0;
    REQUIRE(pthread_create(&replay, NULL, submit_reused_stream, exec) == 0);
    require_blocked(&reused_ready, &reused_done);
    REQUIRE(submissions == before);
    finish_output_free(&f);
    REQUIRE(pthread_join(replay, NULL) == 0 && submissions == before + 1);
    gpu_done = 1;
    destroy(other, next);
    REQUIRE(oom_check(0, 0) == 0 && used == 856 * MIB);
    REQUIRE(reserve_device_memory(0, 600 * MIB) == CUDA_ERROR_OUT_OF_MEMORY);
    other = make_graph();
    REQUIRE(add(other, 600, 0, NULL) == CUDA_SUCCESS);
    next = instantiate(other);
    REQUIRE(cuGraphLaunch(next, (CUstream)20) == CUDA_ERROR_OUT_OF_MEMORY);
    destroy(other, next);
    free_output(&f);
    destroy(graph, exec);
    clean();
}

/** Pause between admission and native submission to cover both automatic release and launch failure. */
static void test_free_after_admission(int async, int auto_free) {
    CUgraph graph = make_graph();
    output_free f = {.async = async};
    REQUIRE(add(graph, 600, 0, &f.ptr) == CUDA_SUCCESS);
    CUgraphExec exec;
    unsigned int flags = auto_free ? CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH : 0;
    REQUIRE(cuGraphInstantiateWithFlags(&exec, graph, flags) == CUDA_SUCCESS);
    CUstream stream = (CUstream)10;
    REQUIRE(cuGraphLaunch(exec, stream) == CUDA_SUCCESS);
    REQUIRE(cuStreamSynchronize(stream) == CUDA_SUCCESS);
    graph_exec_state *state;
    module_graph_enter();
    REQUIRE(graph_exec_begin(exec, stream, 0, &state) == CUDA_SUCCESS && state != NULL);
    free_started = free_entered = 0;
    REQUIRE(pthread_create(&f.thread, NULL, free_output, &f) == 0);
    require_blocked(&free_started, &free_entered);
    submit_result = auto_free ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
    graph_exec_end(state, stream, driver_submit(exec, stream));
    module_graph_leave();
    submit_result = CUDA_SUCCESS;
    REQUIRE(pthread_join(f.thread, NULL) == 0);
    REQUIRE(used == 256 * MIB);
    destroy(graph, exec);
    clean();
}

/** An old free must leave a newly registered graph allocation at the same address intact. */
static void test_output_address_reuse(void) {
    CUgraph graph = make_graph();
    output_free f = {0};
    REQUIRE(add(graph, 300, 0, &f.ptr) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(graph);
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    start_output_free(&f);
    destroy(graph, exec);
    graph = make_graph();
    graph_charge_entry *replacement;
    REQUIRE(graph_alloc_begin(graph, 0, 100 * MIB, 0, 0, &replacement) == CUDA_SUCCESS);
    graph_alloc_end(replacement, f.ptr, CUDA_SUCCESS);
    finish_output_free(&f);
    REQUIRE(used == 356 * MIB);
    REQUIRE(cuGraphDestroy(graph) == CUDA_SUCCESS);
    clean();
}

/** Release older temporaries at the output address and reserve their quota again on replay. */
static void test_output_reuses_temporary_address(int async, int temporaries) {
    CUstream stream = (CUstream)10;
    CUdeviceptr temporary = 256 * MIB;
    size_t bytes = 256 * MIB / temporaries;
    for (int reuse = 0; reuse < 2; reuse++) {
        CUgraph graph;
        output_free output = {.ptr = reuse ? temporary : 512 * MIB, .async = async};
        REQUIRE(cuStreamBeginCapture_v2(stream, CU_STREAM_CAPTURE_MODE_GLOBAL) == CUDA_SUCCESS);
        for (int i = 0; i < temporaries; i++) {
            REQUIRE(graph_record(capturing, 0, bytes, temporary, capture_id) == CUDA_SUCCESS);
            REQUIRE(cuMemFreeAsync(temporary, stream) == CUDA_SUCCESS);
        }
        REQUIRE(graph_record(capturing, 0, bytes, output.ptr, capture_id) == CUDA_SUCCESS);
        REQUIRE(cuStreamEndCapture(stream, &graph) == CUDA_SUCCESS);
        CUgraphExec exec = instantiate(graph);
        REQUIRE(cuGraphDestroy(graph) == CUDA_SUCCESS);
        for (int replay = 0; replay < 2; replay++) {
            REQUIRE(cuGraphLaunch(exec, stream) == CUDA_SUCCESS);
            /* An output in a freed temporary's memory adds nothing to it. */
            REQUIRE(used == 256 * MIB + (reuse ? 1 : 2) * bytes);
            REQUIRE(cuStreamSynchronize(stream) == CUDA_SUCCESS);
            size_t before = used;
            free_result = CUDA_ERROR_INVALID_VALUE;
            free_output(&output);
            REQUIRE(used == before);
            free_result = CUDA_SUCCESS;
            free_output(&output);
            REQUIRE(cuStreamSynchronize(stream) == CUDA_SUCCESS);
            REQUIRE(cuDeviceGraphMemTrim(0) == CUDA_SUCCESS);
            REQUIRE(used == 256 * MIB + (reuse ? 0 : bytes));
            CUresult admission = reserve_device_memory(0, 768 * MIB);
            REQUIRE(admission == (reuse ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY));
            if (reuse) {
                REQUIRE(cuGraphLaunch(exec, stream) == CUDA_ERROR_OUT_OF_MEMORY);
                release_device_memory(0, 768 * MIB);
            }
        }
        REQUIRE(cuGraphExecDestroy(exec) == CUDA_SUCCESS);
        REQUIRE(reserve_device_memory(0, 640 * MIB) == CUDA_SUCCESS);
        release_device_memory(0, 640 * MIB);
        clean();
    }
}

/** A failed capture query must not retire allocations still being recorded. */
static void test_failed_capture_free_query(void) {
    CUstream stream = (CUstream)10;
    CUdeviceptr ptr = 256 * MIB;
    CUgraph graph;
    REQUIRE(cuStreamBeginCapture_v2(stream, CU_STREAM_CAPTURE_MODE_GLOBAL) == CUDA_SUCCESS);
    REQUIRE(graph_record(capturing, 0, 256 * MIB, ptr, capture_id) == CUDA_SUCCESS);
    REQUIRE(cuMemFreeAsync(ptr, stream) == CUDA_SUCCESS);
    REQUIRE(graph_record(capturing, 0, 256 * MIB, ptr, capture_id) == CUDA_SUCCESS);
    capture_info_result = CUDA_ERROR_UNKNOWN;
    REQUIRE(cuMemFreeAsync(ptr, stream) == CUDA_SUCCESS);
    capture_info_result = CUDA_SUCCESS;
    REQUIRE(used == 512 * MIB);
    REQUIRE(cuStreamEndCapture(stream, &graph) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(graph) == CUDA_SUCCESS);
    clean();
}

/** Add an allocation that the driver places at an address, optionally with its free. */
static CUresult add_at(CUgraph graph, size_t mib, CUdeviceptr ptr, int with_free) {
    next_address = ptr;
    CUresult result = add(graph, mib, with_free, NULL);
    next_address = 0;
    return result;
}

/** Launch a graph twice and leave no charge behind (issue #622). */
static void expect_graph_needs(CUgraph graph, size_t mib) {
    REQUIRE(used == (256 + mib) * MIB);
    CUgraphExec exec = instantiate(graph);
    for (int replay = 0; replay < 2; replay++) {
        REQUIRE(cuGraphLaunch(exec, (CUstream)10) == CUDA_SUCCESS);
        REQUIRE(used == (256 + mib) * MIB);
        REQUIRE(cuStreamSynchronize((CUstream)10) == CUDA_SUCCESS);
    }
    destroy(graph, exec);
    clean();
}

/**
 * Temporaries that take turns in the same memory are charged once (issue #622),
 * in the 32 MiB blocks the driver uses.
 */
static void test_sequential_temporaries(void) {
    const CUdeviceptr base = 4096 * MIB;
    CUgraph graph = make_graph();
    for (int i = 0; i < 8; i++) REQUIRE(add_at(graph, 400, base, 1) == CUDA_SUCCESS);
    expect_graph_needs(graph, 416);

    /* Two freed neighbours merge, and one freed range splits. */
    graph = make_graph();
    REQUIRE(add_at(graph, 300, base, 1) == CUDA_SUCCESS);
    REQUIRE(add_at(graph, 300, base + 300 * MIB, 1) == CUDA_SUCCESS);
    REQUIRE(add_at(graph, 600, base, 1) == CUDA_SUCCESS);
    REQUIRE(add_at(graph, 200, base + 400 * MIB, 1) == CUDA_SUCCESS);
    REQUIRE(add_at(graph, 200, base + 200 * MIB, 1) == CUDA_SUCCESS);
    expect_graph_needs(graph, 640);

    /* Only the part outside freed memory adds to the charge. */
    graph = make_graph();
    REQUIRE(add_at(graph, 200, base, 1) == CUDA_SUCCESS);
    REQUIRE(add_at(graph, 300, base + 100 * MIB, 1) == CUDA_SUCCESS);
    REQUIRE(add_at(graph, 100, base + 600 * MIB, 1) == CUDA_SUCCESS);
    REQUIRE(add_at(graph, 400, base, 1) == CUDA_SUCCESS);
    expect_graph_needs(graph, 576);

    /* Placements of a real driver, which reserved these totals for them. */
    static const struct { size_t mib, at; } small[] = {
        {2, 0}, {4, 2}, {6, 0}, {8, 6}, {10, 0}, {12, 0}, {14, 0}, {16, 14}, {18, 0},
        {20, 0}, {22, 0}, {24, 0}, {26, 0}, {28, 0}, {30, 0}, {32, 30}, {34, 0}, {36, 0},
    }, mixed[] = {{100, 0}, {10, 100}, {80, 0}, {40, 110}};
    graph = make_graph();
    for (size_t i = 0; i < sizeof(small) / sizeof(small[0]); i++)
        REQUIRE(add_at(graph, small[i].mib, base + small[i].at * MIB, 1) == CUDA_SUCCESS);
    expect_graph_needs(graph, 64);
    graph = make_graph();
    for (size_t i = 0; i < sizeof(mixed) / sizeof(mixed[0]); i++)
        REQUIRE(add_at(graph, mixed[i].mib, base + mixed[i].at * MIB, 1) == CUDA_SUCCESS);
    expect_graph_needs(graph, 192);

    /* Rounding up to blocks never charges more than the sizes add up to. */
    graph = make_graph();
    for (int i = 0; i < 3; i++) REQUIRE(add(graph, 40, 1, NULL) == CUDA_SUCCESS);
    expect_graph_needs(graph, 120);
}

/** Memory still in use, or too small, is not counted on for reuse. */
static void test_live_memory_is_not_reused(void) {
    CUgraph graph = make_graph();
    int before;
    REQUIRE(add(graph, 400, 0, NULL) == CUDA_SUCCESS);
    before = nodes;
    REQUIRE(add(graph, 400, 1, NULL) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(nodes == before && used == 656 * MIB);
    REQUIRE(cuGraphDestroy(graph) == CUDA_SUCCESS);
    clean();

    graph = make_graph();
    REQUIRE(add(graph, 400, 1, NULL) == CUDA_SUCCESS);
    before = nodes;
    REQUIRE(add(graph, 401, 1, NULL) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(nodes == before && used == 656 * MIB);
    /* Each graph has its own memory. */
    CUgraph other = make_graph();
    REQUIRE(add(other, 100, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(add(other, 400, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(used == 756 * MIB);
    REQUIRE(cuGraphDestroy(other) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(graph) == CUDA_SUCCESS);
    clean();
}

/**
 * The driver may place an allocation elsewhere although freed memory could
 * hold it, for example when no dependency orders it after the free. It is
 * charged if it fits; if not, the launch is refused before the driver takes
 * any memory.
 */
static void test_expected_reuse_that_did_not_happen(int with_free) {
    CUgraph graph = make_graph();
    REQUIRE(add(graph, 300, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(add(graph, 300, with_free, NULL) == CUDA_SUCCESS);
    REQUIRE(used == 856 * MIB);
    REQUIRE(add(graph, 300, with_free, NULL) == CUDA_SUCCESS);
    REQUIRE(used == 856 * MIB);
    CUgraphExec exec = instantiate(graph);
    int before = submissions;
    REQUIRE(cuGraphLaunch(exec, (CUstream)10) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(submissions == before && used == 856 * MIB);
    destroy(graph, exec);
    clean();

    /* A native failure after such an admission leaves the charge alone. */
    graph = make_graph();
    REQUIRE(add(graph, 400, 1, NULL) == CUDA_SUCCESS);
    add_result = CUDA_ERROR_INVALID_VALUE;
    REQUIRE(add(graph, 400, 1, NULL) == add_result);
    add_result = CUDA_SUCCESS;
    REQUIRE(used == 656 * MIB);
    REQUIRE(cuGraphDestroy(graph) == CUDA_SUCCESS);
    clean();
}

/** Outputs and temporaries that shared memory leave no charge in any order of release. */
static void test_outputs_among_reused_temporaries(int outputs, int graph_first, int free_first) {
    const CUdeviceptr base = 4096 * MIB;
    const CUstream stream = (CUstream)10;
    CUgraph graph = make_graph();
    CUdeviceptr ptr[6];
    for (int i = 0; i < 6; i++) {
        /* Outputs keep their memory; temporaries share the rest. */
        int output = (outputs >> i) & 1;
        ptr[i] = base + (output ? i * 50 : 300) * MIB;
        REQUIRE(add_at(graph, output ? 50 : 60 + 10 * i, ptr[i], !output) == CUDA_SUCCESS);
    }
    CUgraphExec exec = instantiate(graph);
    REQUIRE(cuGraphLaunch(exec, stream) == CUDA_SUCCESS);
    REQUIRE(cuStreamSynchronize(stream) == CUDA_SUCCESS);
    if (graph_first) REQUIRE(cuGraphDestroy(graph) == CUDA_SUCCESS);
    if (!free_first) REQUIRE(cuGraphExecDestroy(exec) == CUDA_SUCCESS);
    for (int i = 0; i < 6; i++) {
        if ((outputs >> i) & 1) REQUIRE(cuMemFree(ptr[i]) == CUDA_SUCCESS);
    }
    if (free_first) REQUIRE(cuGraphExecDestroy(exec) == CUDA_SUCCESS);
    if (!graph_first) REQUIRE(cuGraphDestroy(graph) == CUDA_SUCCESS);
    clean();
}

static void test_temporary_reuse(void) {
    for (int outputs = 0; outputs < 64; outputs++)
        for (int order = 0; order < 4; order++)
            test_outputs_among_reused_temporaries(outputs, order & 1, order >> 1);
    test_sequential_temporaries();
    test_live_memory_is_not_reused();
    test_expected_reuse_that_did_not_happen(0);
    test_expected_reuse_that_did_not_happen(1);
}

/** Exercise external free ordering through both public free entry points. */
static void test_output_frees(void) {
    for (int async = 0; async < 2; async++) {
        test_output_reuses_temporary_address(async, 1);
        test_output_reuses_temporary_address(async, 2);
        test_output_free_replay(async);
        test_free_after_admission(async, 0);
        test_free_after_admission(async, 1);
    }
    test_output_address_reuse();
    test_failed_capture_free_query();
}

/** Perform one stream or context synchronization in a test thread. */
static void *sync_once(void *whole_context) {
    if (whole_context != NULL) REQUIRE(cuCtxSynchronize() == CUDA_SUCCESS);
    else REQUIRE(cuStreamSynchronize((CUstream)10) == CUDA_SUCCESS);
    return NULL;
}

/** Verify synchronization preserves newer and still-pending graph submissions. */
static void test_sync_submission_race(int whole_context, int already_pending) {
    CUgraph a = make_graph(), b = make_graph();
    REQUIRE(add(a, 400, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(add(b, 400, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec x = instantiate(a), y = instantiate(b);
    pthread_t syncing, submitting;
    block_sync = 1; sync_entered = 0;
    if (already_pending) {
        block_submit = 1; submit_entered = 0;
        REQUIRE(pthread_create(&submitting, NULL, submit_once, x) == 0);
        pthread_mutex_lock(&submit_gate);
        while (!submit_entered) pthread_cond_wait(&submit_cond, &submit_gate);
        pthread_mutex_unlock(&submit_gate);
    }
    REQUIRE(pthread_create(&syncing, NULL, sync_once,
                         whole_context ? (void *)1 : NULL) == 0);
    pthread_mutex_lock(&submit_gate);
    while (!sync_entered) pthread_cond_wait(&submit_cond, &submit_gate);
    pthread_mutex_unlock(&submit_gate);
    /* Preserve new submissions and calls pending at sync entry until GPU completion. */
    if (already_pending) {
        pthread_mutex_lock(&submit_gate);
        block_submit = 0;
        pthread_cond_broadcast(&submit_cond);
        pthread_mutex_unlock(&submit_gate);
        REQUIRE(pthread_join(submitting, NULL) == 0);
    } else {
        REQUIRE(cuGraphLaunch(x, (CUstream)10) == CUDA_SUCCESS);
    }
    pthread_mutex_lock(&submit_gate);
    block_sync = 0;
    pthread_cond_broadcast(&submit_cond);
    pthread_mutex_unlock(&submit_gate);
    REQUIRE(pthread_join(syncing, NULL) == 0);
    REQUIRE(cuGraphLaunch(y, (CUstream)20) == CUDA_ERROR_OUT_OF_MEMORY);
    gpu_done = 1;
    destroy(a, x); destroy(b, y); clean();
}
/** Verify executable destruction and context cleanup respect in-flight host submissions. */
static void test_host_submission_lifetime(void) {
    CUgraph graph = make_graph();
    REQUIRE(add(graph, 600, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(graph);
    pthread_t threads[4];
    for (int i = 0; i < 4; i++) REQUIRE(pthread_create(&threads[i], NULL, replay_thread, exec) == 0);
    for (int i = 0; i < 4; i++) REQUIRE(pthread_join(threads[i], NULL) == 0);
    gpu_done = 1;
    destroy(graph, exec);
    clean();

    graph = make_graph();
    REQUIRE(add(graph, 600, 1, NULL) == CUDA_SUCCESS);
    exec = instantiate(graph);
    block_submit = 1; submit_entered = 0;
    REQUIRE(pthread_create(&threads[0], NULL, submit_once, exec) == 0);
    pthread_mutex_lock(&submit_gate);
    while (!submit_entered) pthread_cond_wait(&submit_cond, &submit_gate);
    pthread_mutex_unlock(&submit_gate);
    /* Native destroy can finish before our launch wrapper has returned. */
    destroy(graph, exec);
    REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_ERROR_OUT_OF_MEMORY);
    pthread_mutex_lock(&submit_gate);
    block_submit = 0;
    pthread_cond_broadcast(&submit_cond);
    pthread_mutex_unlock(&submit_gate);
    REQUIRE(pthread_join(threads[0], NULL) == 0);
    clean();
}

/** Verify persistent graph allocations are charged before launch, upload, or instantiation upload. */
static void test_persistent(int mode) {
    CUgraph a = make_graph(), b = make_graph();
    CUdeviceptr p, q;
    REQUIRE(add(a, 512, 0, &p) == CUDA_SUCCESS);
    REQUIRE(add(b, 512, 0, &q) == CUDA_SUCCESS);
    CUgraphExec x, y;
    if (mode == 2) {
        CUDA_GRAPH_INSTANTIATE_PARAMS params = {0};
        params.flags = CUDA_GRAPH_INSTANTIATE_FLAG_UPLOAD;
        REQUIRE(cuGraphInstantiateWithParams(&x, a, &params) == CUDA_SUCCESS);
        int before = instantiations;
        REQUIRE(cuGraphInstantiateWithParams(&y, b, &params) == CUDA_ERROR_OUT_OF_MEMORY);
        REQUIRE(instantiations == before);
        REQUIRE(cuGraphDestroy(b) == CUDA_SUCCESS);
    } else {
        x = instantiate(a); y = instantiate(b);
        CUresult (*submit)(CUgraphExec, CUstream) = mode == 1 ? cuGraphUpload : cuGraphLaunch;
        REQUIRE(submit(x, NULL) == CUDA_SUCCESS);
        int before = submissions;
        REQUIRE(submit(y, NULL) == CUDA_ERROR_OUT_OF_MEMORY);
        REQUIRE(submissions == before); /* Reject before submitting GPU work. */
        destroy(b, y);
    }
    REQUIRE(used == 768 * MIB);
    destroy(a, x);
    REQUIRE(cuMemFree_v2(p) == CUDA_SUCCESS);
    REQUIRE(cuMemFree_v2(q) == CUDA_SUCCESS);
    clean();
}

static void test_submission_failure(void) {
    CUgraph a = make_graph(), b = make_graph();
    CUdeviceptr p, q;
    REQUIRE(add(a, 400, 0, &p) == CUDA_SUCCESS);
    REQUIRE(add(b, 300, 0, &q) == CUDA_SUCCESS);
    CUgraphExec x = instantiate(a), y = instantiate(b);
    REQUIRE(cuGraphLaunch(x, NULL) == CUDA_SUCCESS);
    submit_result = CUDA_ERROR_INVALID_VALUE;
    REQUIRE(cuGraphLaunch(y, NULL) == submit_result);
    submit_result = CUDA_SUCCESS;
    REQUIRE(used == 656 * MIB);
    destroy(a, x); destroy(b, y);
    REQUIRE(cuMemFree_v2(p) == CUDA_SUCCESS);
    REQUIRE(cuMemFree_v2(q) == CUDA_SUCCESS);
    clean();
}

static void test_persistent_replay_after_free(void) {
    CUgraph graph = make_graph(); CUdeviceptr ptr;
    REQUIRE(add(graph, 512, 0, &ptr) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(graph);
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(used == 768 * MIB);
    reserved = 512 * MIB;
    REQUIRE(cuMemFree_v2(ptr) == CUDA_SUCCESS);
    REQUIRE(used == 768 * MIB); /* The driver still retains the physical pool. */
    gpu_done = 1;
    REQUIRE(cuDeviceGraphMemTrim(0) == CUDA_SUCCESS);
    REQUIRE(used == 256 * MIB);
    REQUIRE(reserve_device_memory(0, 600 * MIB) == 0);
    int before = submissions;
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(submissions == before);
    release_device_memory(0, 600 * MIB);
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(used == 768 * MIB);
    destroy(graph, exec);
    REQUIRE(cuMemFree_v2(ptr) == CUDA_SUCCESS);
    clean();
}

static void test_destroy_inflight(void) {
    CUgraph graph = make_graph();
    REQUIRE(add(graph, 600, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(graph);
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    reserved = 640 * MIB;
    destroy(graph, exec);
    REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_ERROR_OUT_OF_MEMORY);
    clean(); /* Completion and trim release even the retired exec's charge. */
}

#if CUDA_VERSION >= 12040
static CUresult driver_green_context(CUcontext *ctx, CUgreenCtx green) {
    (void)green; *ctx = (CUcontext)2; return CUDA_SUCCESS;
}

/** Invalidate the simulated event handles owned by the destroyed green context. */
static CUresult driver_green_destroy(CUgreenCtx green) {
    (void)green;
    for (int i = 0; i < 8192; i++) {
        if (events[i].ctx == (CUcontext)2) events[i].alive = 0;
    }
    return CUDA_SUCCESS;
}

/** Release in-flight tracking when a green context owns the completion event. */
static void test_green_context_lifetime(void) {
    CUgraph graph = make_graph();
    REQUIRE(add(graph, 300, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(graph);
    REQUIRE(cuGraphLaunch(exec, (CUstream)30) == CUDA_SUCCESS);
    destroy(graph, exec);
    REQUIRE(used == 556 * MIB);
    REQUIRE(cuGreenCtxDestroy((CUgreenCtx)2) == CUDA_SUCCESS);
    clean();
}
#endif

/** Return a failed stream lookup with an unusable output context. */
static CUresult failed_capture_context(CUstream stream, CUcontext *ctx) {
    (void)stream; *ctx = (CUcontext)99; return CUDA_ERROR_INVALID_HANDLE;
}

/** Ignore context outputs from failed lookups while retaining capture termination tracking. */
static void test_capture_context_failure(void) {
    cuda_library_entry[OVERRIDE_cuStreamGetCtx].fn_ptr = failed_capture_context;
    CUgraph graph;
    REQUIRE(cuStreamBeginCapture_v2((CUstream)10, CU_STREAM_CAPTURE_MODE_GLOBAL) == CUDA_SUCCESS);
    REQUIRE(cuStreamEndCapture((CUstream)10, &graph) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(graph) == CUDA_SUCCESS);
    cuda_library_entry[OVERRIDE_cuStreamGetCtx].fn_ptr = driver_stream_ctx;
    clean();
}

/** Relax internal queries for captures entered through native APIs and restore the caller's mode. */
static void test_external_capture_queries(void) {
    CUgraph graph = make_graph();
    REQUIRE(add(graph, 300, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(graph);
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    for (int mode = 0; mode < 3; mode++) {
        interaction_mode = mode; external_capture = 1;
        int before = event_queries;
        REQUIRE(oom_check(0, 0) == 0);
        REQUIRE(event_queries > before && interaction_mode == mode);
        exchange_result = CUDA_ERROR_UNKNOWN;
        before = event_queries;
        REQUIRE(oom_check(0, 0) == 0 && event_queries == before);
        REQUIRE(interaction_mode == mode);
        exchange_result = CUDA_SUCCESS; external_capture = 0;
    }
    interaction_mode = CU_STREAM_CAPTURE_MODE_GLOBAL;
    destroy(graph, exec); clean();
}

/** Verify graph submission admission, completion, and synchronization interleavings. */
int main(void) {
    setup_graph_queries();
#define DRIVER(name, fn) cuda_library_entry[CUDA_OVERRIDE_ENUM(name)].fn_ptr = (void *)(fn)
    DRIVER(cuGraphAddMemAllocNode, driver_add);
    DRIVER(cuGraphAddMemFreeNode, driver_free_node);
    DRIVER(cuGraphInstantiateWithFlags, driver_instantiate);
    DRIVER(cuGraphInstantiateWithParams, driver_params);
    DRIVER(cuGraphInstantiateWithParams_ptsz, driver_params);
    DRIVER(cuGraphLaunch, driver_submit);
    DRIVER(cuGraphUpload, driver_submit);
    DRIVER(cuGraphUpload_ptsz, driver_submit);
    DRIVER(cuGraphDestroy, driver_destroy);
    DRIVER(cuGraphExecDestroy, driver_destroy);
    DRIVER(cuEventCreate, driver_event_create);
    DRIVER(cuEventRecord, driver_event_record);
    DRIVER(cuEventQuery, driver_event_query);
    DRIVER(cuEventDestroy_v2, driver_event_destroy);
    DRIVER(cuDeviceGetGraphMemAttribute, driver_reserved);
    DRIVER(cuThreadExchangeStreamCaptureMode, driver_exchange_mode);
    DRIVER(cuDeviceGraphMemTrim, driver_trim);
    DRIVER(cuStreamGetId, driver_stream_id);
    DRIVER(cuStreamGetCtx, driver_stream_ctx);
    DRIVER(cuCtxGetCurrent, driver_current);
    DRIVER(cuCtxGetDevice, driver_device);
    DRIVER(cuDeviceGetCount, driver_device_count);
    DRIVER(cuCtxSynchronize, driver_context_sync);
    DRIVER(cuStreamSynchronize, driver_stream_sync);
    DRIVER(cuStreamDestroy_v2, driver_stream_destroy);
    DRIVER(cuCtxGetId, driver_context_id);
    DRIVER(cuCtxPushCurrent_v2, driver_push);
    DRIVER(cuCtxPopCurrent_v2, driver_pop);
    DRIVER(cuCtxDestroy_v2, driver_context_destroy);
    DRIVER(cuDevicePrimaryCtxRelease_v2, driver_primary_destroy);
    DRIVER(cuDevicePrimaryCtxReset_v2, driver_primary_destroy);
    DRIVER(cuDevicePrimaryCtxGetState, driver_primary_state);
#if CUDA_VERSION >= 12040
    DRIVER(cuCtxFromGreenCtx, driver_green_context);
    DRIVER(cuGreenCtxDestroy, driver_green_destroy);
#endif
    DRIVER(cuStreamGetCaptureInfo_v3, driver_capture);
    DRIVER(cuStreamBeginCapture_v2, driver_begin_capture);
    DRIVER(cuStreamEndCapture, driver_end_capture);
    const char *focus = getenv("HAMI_GRAPH_REVIEW_CASE");
    if (focus != NULL) {
        if (strcmp(focus, "free") == 0) {
            test_cross_graph_free(0); test_cross_graph_free(1);
        } else if (strcmp(focus, "generation") == 0) {
            test_external_free_generations();
        } else if (strcmp(focus, "stream") == 0) {
            test_stream_destroy_race();
        } else if (strcmp(focus, "pending-free") == 0) {
            test_pending_allocation_free();
        } else if (strcmp(focus, "output-free") == 0) {
            test_output_frees();
        } else if (strcmp(focus, "temporary-reuse") == 0) {
            test_temporary_reuse();
        } else if (strcmp(focus, "upload") == 0) {
            for (int mode = 0; mode < 4; mode++)
                for (int mixed = 0; mixed < 2; mixed++) test_external_free_upload(mode, mixed);
            test_upload_after_external_free();
        } else if (strcmp(focus, "child-admission") == 0) {
#if CUDA_VERSION >= 13000
            test_owned_child_admission();
#else
            REQUIRE(0);
#endif
        } else if (strcmp(focus, "child") == 0) {
#if CUDA_VERSION >= 13000
            test_owned_children();
#else
            REQUIRE(0);
#endif
        } else if (strcmp(focus, "retired-root") == 0) {
            test_retired_roots();
#if CUDA_VERSION >= 13000
            test_retired_owned_roots();
#endif
        } else if (strcmp(focus, "context-free") == 0) {
            for (int mode = 0; mode < 3 + (CUDA_VERSION >= 12040); mode++) {
                for (int completed = 0; completed < 2; completed++)
                    for (int newer = 0; newer <= completed; newer++)
                        test_context_external_free(mode, completed, newer);
            }
            test_context_cleanup_guards(0); test_context_cleanup_guards(1);
            primary_active = 1; test_context_external_free(1, 1, 0); primary_active = 0;
            graph_primary_context_released(0, 0);
        } else {
            REQUIRE(0);
        }
        puts("PASS: focused graph review regression");
        return 0;
    }
    test_cross_graph_free(0); test_cross_graph_free(1); test_external_free_generations();
    for (int mode = 0; mode < 4; mode++)
        for (int mixed = 0; mixed < 2; mixed++) test_external_free_upload(mode, mixed);
    test_upload_after_external_free();
    test_invalid_capture_free_reference();
    test_pending_allocation_free();
    test_output_frees();
    test_temporary_reuse();
    test_retired_roots();
#if CUDA_VERSION >= 13000
    test_owned_children();
    test_owned_child_admission();
    test_retired_owned_roots();
#endif
    for (int mode = 0; mode < 3 + (CUDA_VERSION >= 12040); mode++) {
        for (int completed = 0; completed < 2; completed++)
            for (int newer = 0; newer <= completed; newer++)
                test_context_external_free(mode, completed, newer);
    }
    test_context_cleanup_guards(0); test_context_cleanup_guards(1);
    primary_active = 1; test_context_external_free(1, 1, 0); primary_active = 0;
    graph_primary_context_released(0, 0);
    test_stream_destroy_race();
    test_external_capture_queries();
    test_capture_context_failure(); test_event_failure(); test_serial_and_overlap();
    for (int mode = 0; mode < 3; mode++) test_persistent(mode);
    test_submission_failure(); test_persistent_replay_after_free(); test_destroy_inflight();
    test_context_lifetime();
#if CUDA_VERSION >= 12040
    DRIVER(cuCtxFromGreenCtx, driver_green_context);
    DRIVER(cuGreenCtxDestroy, driver_green_destroy);
    test_green_context_lifetime();
#endif
    test_reused_context_handle(); test_record_failure_sync();
    test_stream_fallback(); test_cached_replay(); test_host_submission_lifetime();
    for (int context = 0; context < 2; context++)
        for (int pending = 0; pending < 2; pending++) test_sync_submission_race(context, pending);
    puts("PASS: graph overlap, persistent admission, event lifetime, and concurrent synchronization");
    return 0;
}
