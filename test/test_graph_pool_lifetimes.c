// Copyright 2026 The HAMi Authors.
#include <stdio.h>
#include <unistd.h>

#include "test/graph_accounting_fixture.h"

/** Keep serial graph reuse while charging retained pool backing. */
static void test_serial_pool(void) {
    CUgraph a = make_graph(), b = make_graph();
    REQUIRE(add(a, 300, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(add(b, 300, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec x = instantiate(a), y = instantiate(b);
    REQUIRE(cuGraphLaunch(x, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(cuGraphLaunch(y, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(used == 556 * MIB);
    REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_SUCCESS);
    release_device_memory(0, 300 * MIB);
    reserved = 640 * MIB;
    REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(used == 896 * MIB);
    destroy(a, x); destroy(b, y);
    REQUIRE(used == 896 * MIB);
    clean();
}

/** Preserve output metadata so replay restores the allocation charge after an external free. */
static void test_output_replay(void) {
    CUgraph graph = make_graph(); CUdeviceptr ptr;
    REQUIRE(add(graph, 512, 0, &ptr) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(graph);
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    reserved = 512 * MIB;
    REQUIRE(cuMemFree_v2(ptr) == CUDA_SUCCESS);
    REQUIRE(used == 768 * MIB);
    gpu_done = 1;
    REQUIRE(cuDeviceGraphMemTrim(0) == CUDA_SUCCESS);
    REQUIRE(used == 256 * MIB);
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(used == 768 * MIB);
    destroy(graph, exec);
    REQUIRE(cuMemFree_v2(ptr) == CUDA_SUCCESS);
    clean();
}

/** Recompute a cached peak after its largest graph is removed. */
static void test_peak_removal(void) {
    CUgraph a = make_graph(), b = make_graph(), c = make_graph();
    REQUIRE(add(a, 300, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(add(b, 500, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(add(c, 400, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(used == 756 * MIB);
    REQUIRE(cuGraphDestroy(b) == CUDA_SUCCESS);
    REQUIRE(used == 656 * MIB);
    REQUIRE(cuGraphDestroy(c) == CUDA_SUCCESS);
    REQUIRE(used == 556 * MIB);
    REQUIRE(cuGraphDestroy(a) == CUDA_SUCCESS);
    clean();
}

/** Account an updated executable graph by the allocations of the graph it was updated from. */
static void test_exec_update_output(int legacy) {
    CUgraph a = make_graph(), b = make_graph(); CUdeviceptr old_ptr, new_ptr;
    REQUIRE(add(a, 256, 0, &old_ptr) == CUDA_SUCCESS);
    REQUIRE(add(b, 512, 0, &new_ptr) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(a);
    if (legacy) {
        CUgraphNode error_node; CUgraphExecUpdateResult result;
        REQUIRE(cuGraphExecUpdate(exec, b, &error_node, &result) == CUDA_SUCCESS);
    } else {
        CUgraphExecUpdateResultInfo info;
        REQUIRE(cuGraphExecUpdate_v2(exec, b, &info) == CUDA_SUCCESS);
    }
    REQUIRE(cuGraphDestroy(a) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(b) == CUDA_SUCCESS);
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    reserved = 512 * MIB;
    REQUIRE(used == 768 * MIB);
    REQUIRE(cuGraphExecDestroy(exec) == CUDA_SUCCESS);
    REQUIRE(cuMemFree_v2(new_ptr) == CUDA_SUCCESS);
    clean();
}

/** An upload of the old graph is not charged once an update replaces it. */
static void test_exec_update_after_upload(void) {
    CUgraph a = make_graph(), b = make_graph(); CUdeviceptr old_ptr, new_ptr;
    REQUIRE(add(a, 256, 0, &old_ptr) == CUDA_SUCCESS);
    REQUIRE(add(b, 512, 0, &new_ptr) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(a);
    REQUIRE(cuGraphUpload(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(used == 768 * MIB);
    CUgraphExecUpdateResultInfo info;
    REQUIRE(cuGraphExecUpdate_v2(exec, b, &info) == CUDA_SUCCESS);
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    reserved = 512 * MIB;
    REQUIRE(used == 768 * MIB);
    REQUIRE(cuGraphExecDestroy(exec) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(a) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(b) == CUDA_SUCCESS);
    REQUIRE(cuMemFree_v2(new_ptr) == CUDA_SUCCESS);
    clean();
}

static void update_exec(CUgraphExec exec, CUgraph graph, int legacy) {
    if (legacy) {
        CUgraphNode error_node; CUgraphExecUpdateResult result;
        REQUIRE(cuGraphExecUpdate(exec, graph, &error_node, &result) == CUDA_SUCCESS);
    } else {
        CUgraphExecUpdateResultInfo info;
        REQUIRE(cuGraphExecUpdate_v2(exec, graph, &info) == CUDA_SUCCESS);
    }
}

/** Launches of one executable graph run in turn, also across an update and streams. */
static void test_exec_update_pending_launch(int legacy) {
    CUgraph a = make_graph();
    REQUIRE(add(a, 400, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(a);
    REQUIRE(cuGraphLaunch(exec, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(used == 656 * MIB);
    update_exec(exec, a, legacy);
    REQUIRE(cuGraphLaunch(exec, (CUstream)20) == CUDA_SUCCESS);
    REQUIRE(used == 656 * MIB);
    destroy(a, exec);
    clean();
}

/** Other work queued behind the old launch can still run beside the updated one. */
static void test_exec_update_beside_other_work(int legacy) {
    CUgraph a = make_graph(), b = make_graph();
    REQUIRE(add(a, 400, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(add(b, 400, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec x = instantiate(a), y = instantiate(b);
    REQUIRE(cuGraphLaunch(x, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(cuGraphLaunch(y, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(used == 656 * MIB);
    update_exec(x, a, legacy);
    int before = submissions;
    REQUIRE(cuGraphLaunch(x, (CUstream)20) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(submissions == before);
    REQUIRE(used == 656 * MIB);
    destroy(a, x); destroy(b, y);
    clean();
}

/** The old launch's memory stays in use for the work queued behind it on its stream. */
static void test_exec_update_stream_keeps_old(int legacy) {
    CUgraph a = make_graph(), b = make_graph(), c = make_graph();
    REQUIRE(add(a, 512, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(add(b, 384, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(add(c, 384, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec x = instantiate(a), y = instantiate(b);
    REQUIRE(cuGraphLaunch(x, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(cuGraphLaunch(y, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(used == 768 * MIB);
    update_exec(x, c, legacy);
    int before = submissions;
    REQUIRE(cuGraphLaunch(x, (CUstream)20) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(submissions == before);
    REQUIRE(used == 768 * MIB);
    destroy(a, x); destroy(b, y);
    REQUIRE(cuGraphDestroy(c) == CUDA_SUCCESS);
    clean();
}

/** Updated graphs relaunched on their own stream add no choices to try. */
static void test_exec_update_same_stream_many(void) {
    CUgraph g[7]; CUgraphExec x[7];
    for (int i = 0; i < 7; i++) {
        g[i] = make_graph();
        REQUIRE(add(g[i], 320, 1, NULL) == CUDA_SUCCESS);
        x[i] = instantiate(g[i]);
        REQUIRE(cuGraphLaunch(x[i], (CUstream)(uintptr_t)(i < 6 ? 10 : 20)) == CUDA_SUCCESS);
    }
    REQUIRE(used == 896 * MIB);
    for (int i = 0; i < 6; i++) {
        update_exec(x[i], g[i], 0);
        REQUIRE(cuGraphLaunch(x[i], (CUstream)10) == CUDA_SUCCESS);
    }
    update_exec(x[6], g[6], 0);
    REQUIRE(cuGraphLaunch(x[6], (CUstream)30) == CUDA_SUCCESS);
    REQUIRE(used == 896 * MIB);
    for (int i = 0; i < 7; i++) destroy(g[i], x[i]);
    clean();
}

/** Many updated graphs with launches pending are still counted once each. */
static void test_exec_update_many_pending(void) {
    CUgraph g[7]; CUgraphExec x[7];
    for (int i = 0; i < 7; i++) {
        g[i] = make_graph();
        REQUIRE(add(g[i], 100, 1, NULL) == CUDA_SUCCESS);
        x[i] = instantiate(g[i]);
        REQUIRE(cuGraphLaunch(x[i], (CUstream)(uintptr_t)(10 + i)) == CUDA_SUCCESS);
    }
    REQUIRE(used == 956 * MIB);
    for (int i = 0; i < 7; i++) {
        update_exec(x[i], g[i], 0);
        REQUIRE(cuGraphLaunch(x[i], (CUstream)(uintptr_t)(30 + i)) == CUDA_SUCCESS);
    }
    REQUIRE(used == 956 * MIB);
    for (int i = 0; i < 7; i++) destroy(g[i], x[i]);
    clean();
}

/** Keep the previous accounting when the driver rejects an update. */
static void test_exec_update_failure(void) {
    CUgraph a = make_graph(), b = make_graph(); CUdeviceptr ptr;
    REQUIRE(add(a, 256, 0, &ptr) == CUDA_SUCCESS);
    REQUIRE(add(b, 512, 0, NULL) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(a);
    CUgraphExecUpdateResultInfo info;
    update_result = CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE;
    REQUIRE(cuGraphExecUpdate_v2(exec, b, &info) == update_result);
    update_result = CUDA_SUCCESS;
    REQUIRE(cuGraphDestroy(b) == CUDA_SUCCESS);
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    reserved = 256 * MIB;
    destroy(a, exec);
    REQUIRE(used == 512 * MIB);
    REQUIRE(cuMemFree_v2(ptr) == CUDA_SUCCESS);
    clean();
}

/** Keep a previous charge when the driver cannot confirm that pool backing was freed. */
static void test_query_failure(void) {
    CUgraph graph = make_graph();
    REQUIRE(add(graph, 300, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(graph);
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    reserved = 640 * MIB;
    REQUIRE(oom_check(0, 0) == 0 && used == 896 * MIB);
    pool_result = CUDA_ERROR_INVALID_VALUE;
    gpu_done = 1;
    destroy(graph, exec);
    REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(used == 896 * MIB);
    pool_result = CUDA_SUCCESS;
    clean();
}

/** Protect allocation generations when a graph handle is reused. */
static void test_graph_handle_reuse(void) {
    CUgraph graph = make_graph(); CUdeviceptr old_ptr;
    REQUIRE(add(graph, 400, 0, &old_ptr) == CUDA_SUCCESS);
    CUgraphExec old_exec = instantiate(graph);
    REQUIRE(cuGraphLaunch(old_exec, NULL) == CUDA_SUCCESS);
    destroy(graph, old_exec);
    REQUIRE(add(graph, 300, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(used == 656 * MIB);
    REQUIRE(cuGraphDestroy(graph) == CUDA_SUCCESS);
    REQUIRE(cuMemFree_v2(old_ptr) == CUDA_SUCCESS);
    clean();
}

#if CUDA_VERSION >= 12030
static CUresult driver_destroy_node(CUgraphNode node) {
    graph_nodes[(uintptr_t)node].graph = NULL;
    return CUDA_SUCCESS;
}

/** Release a conditional body's memory nodes with its parent graph or its conditional node. */
static void test_conditional_body_release(int destroy_node) {
    CUgraph graph = make_graph();
    CUgraphNodeParams params = {0};
    params.type = CU_GRAPH_NODE_TYPE_CONDITIONAL;
    params.conditional.type = CU_GRAPH_COND_TYPE_IF;
    params.conditional.size = 1;
    CUgraphNode node;
    REQUIRE(cuGraphAddNode_v2(&node, graph, NULL, NULL, 0, &params) == CUDA_SUCCESS);
    REQUIRE(add(params.conditional.phGraph_out[0], 400, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(reserve_device_memory(0, 500 * MIB) == CUDA_ERROR_OUT_OF_MEMORY);
    if (destroy_node) REQUIRE(cuGraphDestroyNode(node) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(graph) == CUDA_SUCCESS);
    REQUIRE(reserve_device_memory(0, 500 * MIB) == CUDA_SUCCESS);
    release_device_memory(0, 500 * MIB);
    clean();
}
#endif

/** Suppress pool queries while graph allocations are captured. */
static void test_capture_queries(void) {
    CUgraph graph;
    CUdeviceptr ptr;
    REQUIRE(cuStreamBeginCapture_v2((CUstream)10, CU_STREAM_CAPTURE_MODE_GLOBAL) == CUDA_SUCCESS);
    int before = pool_queries;
    REQUIRE(add(capturing, 100, 0, &ptr) == CUDA_SUCCESS);
    REQUIRE(cuMemFreeAsync(ptr, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(used == 356 * MIB);
    REQUIRE(oom_check(0, 0) == 0 && pool_queries == before);
    REQUIRE(cuStreamEndCapture((CUstream)10, &graph) == CUDA_SUCCESS);
    REQUIRE(pool_queries > before);
    REQUIRE(cuGraphDestroy(graph) == CUDA_SUCCESS);
    clean();
}

/** End a simulated capture when its stream is destroyed, as the driver does. */
static CUresult driver_destroy_stream(CUstream stream) {
    (void)stream;
    if (capturing != NULL && capturing_mode == CU_STREAM_CAPTURE_MODE_GLOBAL) atomic_fetch_sub(&global_captures, 1);
    capturing = NULL;
    return CUDA_SUCCESS;
}

/** Refund captured allocations when the capturing stream or its context is destroyed. */
static void test_capture_teardown(void) {
    CUdeviceptr ptr;
    REQUIRE(cuStreamBeginCapture_v2((CUstream)10, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS);
    REQUIRE(add(capturing, 300, 0, &ptr) == CUDA_SUCCESS);
    REQUIRE(used == 556 * MIB);
    REQUIRE(graph_stream_destroy((CUstream)10) == CUDA_SUCCESS);
    REQUIRE(used == 256 * MIB);
    clean();
    REQUIRE(cuStreamBeginCapture_v2((CUstream)30, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS);
    REQUIRE(add(capturing, 300, 1, NULL) == CUDA_SUCCESS);
    REQUIRE(used == 556 * MIB);
    capturing = NULL;
    graph_context_destroyed((CUcontext)2, context_ids[2]);
    REQUIRE(used == 256 * MIB);
    clean();
}

/** A launch of the partial graph made the allocation: destroying the stream
 * leaves it charged until its pointer is freed, and destroying the context
 * frees it. */
static void test_capture_teardown_launched(int context) {
    CUdeviceptr ptr;
    /* Stream 30 belongs to context 2. */
    CUstream stream = context ? (CUstream)30 : (CUstream)10;
    REQUIRE(cuStreamBeginCapture_v2(stream, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS);
    REQUIRE(add(capturing, 300, 0, &ptr) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(capturing);
    REQUIRE(cuGraphLaunch(exec, (CUstream)20) == CUDA_SUCCESS);
    REQUIRE(used == 556 * MIB);
    REQUIRE(cuGraphExecDestroy(exec) == CUDA_SUCCESS);
    if (context) {
        capturing = NULL;
        graph_context_destroyed((CUcontext)2, context_ids[2]);
        REQUIRE(used == 256 * MIB);
        clean();
        return;
    }
    REQUIRE(graph_stream_destroy(stream) == CUDA_SUCCESS);
    REQUIRE(used == 556 * MIB);
    REQUIRE(reserve_device_memory(0, 500 * MIB) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(cuMemFree_v2(ptr) == CUDA_SUCCESS);
    gpu_done = 1;
    REQUIRE(cuDeviceGraphMemTrim(0) == CUDA_SUCCESS);
    REQUIRE(used == 256 * MIB);
    clean();
}

/** Refund a launched output freed while its capture is still open. */
static void test_capture_launched_free_first(void) {
    CUdeviceptr ptr;
    CUstream stream = (CUstream)10;
    REQUIRE(cuStreamBeginCapture_v2(stream, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS);
    REQUIRE(add(capturing, 300, 0, &ptr) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(capturing);
    REQUIRE(cuGraphLaunch(exec, (CUstream)20) == CUDA_SUCCESS);
    REQUIRE(cuGraphExecDestroy(exec) == CUDA_SUCCESS);
    REQUIRE(cuMemFree_v2(ptr) == CUDA_SUCCESS);
    REQUIRE(graph_stream_destroy(stream) == CUDA_SUCCESS);
    gpu_done = 1;
    REQUIRE(cuDeviceGraphMemTrim(0) == CUDA_SUCCESS);
    REQUIRE(used == 256 * MIB);
    clean();
}

/** End a capture without a graph after a launch of its partial graph. The
 * memory outlives the stream, and only destroying its context frees it. */
static void test_capture_aborted_context(int destroy_stream) {
    CUdeviceptr ptr;
    CUgraph graph;
    CUstream stream = (CUstream)30;  /* belongs to context 2 */
    REQUIRE(cuStreamBeginCapture_v2(stream, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS);
    REQUIRE(add(capturing, 300, 0, &ptr) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(capturing);
    REQUIRE(cuGraphLaunch(exec, (CUstream)20) == CUDA_SUCCESS);
    REQUIRE(cuGraphExecDestroy(exec) == CUDA_SUCCESS);
    if (destroy_stream) {
        REQUIRE(graph_stream_destroy(stream) == CUDA_SUCCESS);
    } else {
        capture_end_result = CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
        REQUIRE(cuStreamEndCapture(stream, &graph) == capture_end_result);
        capture_end_result = CUDA_SUCCESS;
    }
    REQUIRE(used == 556 * MIB);
    graph_context_destroyed((CUcontext)1, context_ids[1]);
    REQUIRE(used == 556 * MIB);
    graph_context_destroyed((CUcontext)2, context_ids[2]);
    REQUIRE(used == 256 * MIB);
    clean();
}

static void *launch_partial(void *exec) {
    REQUIRE(cuGraphLaunch(exec, (CUstream)20) == submit_result);
    return NULL;
}

/** End a capture without a graph while a launch of its partial graph is in the
 * driver: the charge stays during the call and afterwards only if it succeeds. */
static void test_capture_aborted_submission(int fail) {
    CUdeviceptr ptr;
    CUgraph graph;
    pthread_t thread;
    REQUIRE(cuStreamBeginCapture_v2((CUstream)10, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS);
    REQUIRE(add(capturing, 300, 0, &ptr) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(capturing);
    submit_result = fail ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
    block_submit = 1; submit_entered = 0;
    REQUIRE(pthread_create(&thread, NULL, launch_partial, exec) == 0);
    pthread_mutex_lock(&submit_gate);
    while (!submit_entered) pthread_cond_wait(&submit_cond, &submit_gate);
    pthread_mutex_unlock(&submit_gate);
    capture_end_result = CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    REQUIRE(cuStreamEndCapture((CUstream)10, &graph) == capture_end_result);
    capture_end_result = CUDA_SUCCESS;
    REQUIRE(used == 556 * MIB);
    pthread_mutex_lock(&submit_gate);
    block_submit = 0; pthread_cond_broadcast(&submit_cond);
    pthread_mutex_unlock(&submit_gate);
    REQUIRE(pthread_join(thread, NULL) == 0);
    submit_result = CUDA_SUCCESS;
    REQUIRE(used == (fail ? 256 : 556) * MIB);
    REQUIRE(cuGraphExecDestroy(exec) == CUDA_SUCCESS);
    if (!fail) REQUIRE(cuMemFree_v2(ptr) == CUDA_SUCCESS);
    clean();
}

static atomic_int destroy_started, destroy_done;
static pthread_t destroyer;

static void *destroy_stream_thread(void *arg) {
    atomic_store(&destroy_started, 1);
    REQUIRE(graph_stream_destroy((CUstream)arg) == CUDA_SUCCESS);
    atomic_store(&destroy_done, 1);
    return NULL;
}

/** Start destroying the stream on another thread and check that it waits for
 * the call in progress instead of finishing inside it. */
static void destroy_stream_meanwhile(CUstream stream) {
    atomic_store(&destroy_started, 0);
    atomic_store(&destroy_done, 0);
    REQUIRE(pthread_create(&destroyer, NULL, destroy_stream_thread, (void *)stream) == 0);
    while (!atomic_load(&destroy_started)) usleep(100);
    for (int i = 0; i < 200 && !atomic_load(&destroy_done); i++) usleep(1000);
    REQUIRE(!atomic_load(&destroy_done));
}

static CUresult driver_alloc_destroying(CUdeviceptr *ptr, size_t bytes, CUstream stream) {
    CUresult res = driver_alloc_async(ptr, bytes, stream);
    destroy_stream_meanwhile(stream);
    return res;
}

static CUresult driver_end_destroying(CUstream stream, CUgraph *graph) {
    CUresult res = driver_end_capture(stream, graph);
    destroy_stream_meanwhile(stream);
    return res;
}

/** Keep a captured allocation whole when its stream is destroyed during the
 * allocation or right after the native capture ends. */
static void test_capture_teardown_races(void) {
    CUdeviceptr ptr;
    void *alloc = cuda_library_entry[OVERRIDE_cuMemAllocAsync].fn_ptr;
    cuda_library_entry[OVERRIDE_cuMemAllocAsync].fn_ptr = driver_alloc_destroying;
    for (int fail = 0; fail < 2; fail++) {
        REQUIRE(cuStreamBeginCapture_v2((CUstream)10, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS);
        add_result = fail ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
        REQUIRE(cuMemAllocAsync(&ptr, 300 * MIB, (CUstream)10) == add_result);
        add_result = CUDA_SUCCESS;
        REQUIRE(pthread_join(destroyer, NULL) == 0);
        capturing = NULL;  /* the fixture keeps capture state per thread */
        REQUIRE(used == 256 * MIB);
        clean();
    }
    cuda_library_entry[OVERRIDE_cuMemAllocAsync].fn_ptr = alloc;

    CUgraph graph = NULL;
    void *end = cuda_library_entry[OVERRIDE_cuStreamEndCapture].fn_ptr;
    cuda_library_entry[OVERRIDE_cuStreamEndCapture].fn_ptr = driver_end_destroying;
    REQUIRE(cuStreamBeginCapture_v2((CUstream)10, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS);
    REQUIRE(add(capturing, 300, 0, &ptr) == CUDA_SUCCESS);
    REQUIRE(used == 556 * MIB);
    REQUIRE(cuStreamEndCapture((CUstream)10, &graph) == CUDA_SUCCESS);
    cuda_library_entry[OVERRIDE_cuStreamEndCapture].fn_ptr = end;
    REQUIRE(pthread_join(destroyer, NULL) == 0);
    REQUIRE(graph != NULL);
    /* The graph owns the allocation, so it stays charged until the graph goes. */
    REQUIRE(used == 556 * MIB);
    REQUIRE(cuGraphDestroy(graph) == CUDA_SUCCESS);
    REQUIRE(used == 256 * MIB);
    clean();
}

/** Reserve overlapping output and temporary demand before native submission. */
static void test_persistent_and_pending(void) {
    CUgraph a = make_graph(), b = make_graph(); CUdeviceptr ptr;
    REQUIRE(add(a, 400, 0, &ptr) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(a);
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(add(b, 400, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec other = instantiate(b);
    int before = submissions;
    REQUIRE(cuGraphLaunch(other, NULL) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(submissions == before && used == 656 * MIB);
    destroy(b, other); b = make_graph();
    REQUIRE(add(b, 300, 1, NULL) == CUDA_SUCCESS); other = instantiate(b);
    REQUIRE(cuGraphLaunch(other, NULL) == CUDA_SUCCESS);
    REQUIRE(used == 956 * MIB);
    destroy(b, other); destroy(a, exec);
    REQUIRE(cuMemFree_v2(ptr) == CUDA_SUCCESS);
    clean();
}

/** Preserve cached backing across rebuilds and trim it only for a refused reservation. */
static void test_trim_pressure(void) {
    int before = trim_calls;
    for (int i = 0; i < 8; i++) {
        CUgraph graph = make_graph();
        REQUIRE(add(graph, 300, 1, NULL) == CUDA_SUCCESS);
        CUgraphExec exec = instantiate(graph);
        REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
        reserved = 300 * MIB; gpu_done = 1;
        destroy(graph, exec);
        REQUIRE(used == 556 * MIB && trim_calls == before);
    }
    REQUIRE(reserve_device_memory(0, 600 * MIB) == CUDA_SUCCESS);
    REQUIRE(trim_calls == before + 1 && used == 856 * MIB);
    release_device_memory(0, 600 * MIB); clean();
}

/** Hold a global-mode capture on another thread until the test releases it. */
static void *hold_global_capture(void *unused) {
    (void)unused;
    CUgraph graph;
    REQUIRE(cuStreamBeginCapture_v2((CUstream)20, CU_STREAM_CAPTURE_MODE_GLOBAL) == CUDA_SUCCESS);
    pthread_mutex_lock(&submit_gate);
    capture_ready = 1; pthread_cond_broadcast(&submit_cond);
    while (!capture_finish) pthread_cond_wait(&submit_cond, &submit_gate);
    pthread_mutex_unlock(&submit_gate);
    REQUIRE(cuStreamEndCapture((CUstream)20, &graph) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(graph) == CUDA_SUCCESS);
    return NULL;
}

/** Trim retained backing while another thread holds a global-mode capture. */
static void test_trim_during_global_capture(void) {
    CUgraph graph = make_graph();
    REQUIRE(add(graph, 300, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(graph);
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    reserved = 300 * MIB; gpu_done = 1;
    destroy(graph, exec);
    REQUIRE(used == 556 * MIB);
    pthread_t thread;
    REQUIRE(pthread_create(&thread, NULL, hold_global_capture, NULL) == 0);
    pthread_mutex_lock(&submit_gate);
    while (!capture_ready) pthread_cond_wait(&submit_cond, &submit_gate);
    pthread_mutex_unlock(&submit_gate);
    REQUIRE(reserve_device_memory(0, 600 * MIB) == CUDA_SUCCESS);
    REQUIRE(used == 856 * MIB);
    release_device_memory(0, 600 * MIB);
    pthread_mutex_lock(&submit_gate);
    capture_finish = 1; pthread_cond_broadcast(&submit_cond);
    pthread_mutex_unlock(&submit_gate);
    REQUIRE(pthread_join(thread, NULL) == 0);
    clean();
}

/** Reject a second live output before Launch, Upload, or parameter-based upload. */
static void test_output_admission(int mode) {
    CUgraph a = make_graph(), b = make_graph(); CUdeviceptr p, q;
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
        CUresult (*submit)(CUgraphExec, CUstream) = mode ? cuGraphUpload : cuGraphLaunch;
        REQUIRE(submit(x, NULL) == CUDA_SUCCESS);
        int before = submissions;
        REQUIRE(submit(y, NULL) == CUDA_ERROR_OUT_OF_MEMORY);
        REQUIRE(submissions == before);
        destroy(b, y);
    }
    REQUIRE(used == 768 * MIB);
    destroy(a, x);
    REQUIRE(cuMemFree_v2(p) == CUDA_SUCCESS);
    REQUIRE(cuMemFree_v2(q) == CUDA_SUCCESS);
    clean();
}

/** Refund an output that was only uploaded once its graph and executable are gone:
 * without a launch the allocation never existed, only pool backing that a trim frees. */
static void test_upload_only_output(int mode) {
    CUgraph graph = make_graph(); CUdeviceptr ptr;
    REQUIRE(add(graph, 512, 0, &ptr) == CUDA_SUCCESS);
    CUgraphExec exec;
    if (mode) {
        CUDA_GRAPH_INSTANTIATE_PARAMS params = {0};
        params.flags = CUDA_GRAPH_INSTANTIATE_FLAG_UPLOAD;
        REQUIRE(cuGraphInstantiateWithParams(&exec, graph, &params) == CUDA_SUCCESS);
    } else {
        exec = instantiate(graph);
        REQUIRE(cuGraphUpload(exec, NULL) == CUDA_SUCCESS);
    }
    reserved = 512 * MIB;
    REQUIRE(used == 768 * MIB);
    destroy(graph, exec);
    REQUIRE(used == 768 * MIB);
    clean();
}

/** Keep an uploaded output charged once a later launch makes it a live allocation. */
static void test_upload_then_launch_output(void) {
    CUgraph graph = make_graph(); CUdeviceptr ptr;
    REQUIRE(add(graph, 512, 0, &ptr) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(graph);
    REQUIRE(cuGraphUpload(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    reserved = 512 * MIB;
    destroy(graph, exec);
    gpu_done = 1;
    REQUIRE(cuDeviceGraphMemTrim(0) == CUDA_SUCCESS);
    REQUIRE(used == 768 * MIB);
    REQUIRE(cuMemFree_v2(ptr) == CUDA_SUCCESS);
    clean();
}

/** Do not charge an upload of a launched graph: freeing its output ends the charge. */
static void test_upload_after_launch_output(int mode) {
    CUgraph graph = make_graph(); CUdeviceptr ptr;
    REQUIRE(add(graph, 512, 0, &ptr) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(graph);
    if (mode) REQUIRE(cuGraphUpload(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(cuGraphUpload(exec, NULL) == CUDA_SUCCESS);
    reserved = 512 * MIB;
    REQUIRE(cuMemFree_v2(ptr) == CUDA_SUCCESS);
    gpu_done = 1;
    REQUIRE(cuDeviceGraphMemTrim(0) == CUDA_SUCCESS);
    REQUIRE(used == 256 * MIB);
    destroy(graph, exec);
    clean();
}

/** Restore the prospective charge when the native submission fails. */
static void test_output_submission_failure(void) {
    CUgraph a = make_graph(), b = make_graph(); CUdeviceptr p, q;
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

/** Return from a deliberately paused native output submission. */
static void *submit_output(void *exec) {
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    return NULL;
}

/** Keep a pending output charged while its graph and executable are destroyed. */
static void test_output_host_lifetime(void) {
    CUgraph graph = make_graph(); CUdeviceptr ptr;
    REQUIRE(add(graph, 600, 0, &ptr) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(graph); pthread_t thread;
    block_submit = 1; submit_entered = 0;
    REQUIRE(pthread_create(&thread, NULL, submit_output, exec) == 0);
    pthread_mutex_lock(&submit_gate);
    while (!submit_entered) pthread_cond_wait(&submit_cond, &submit_gate);
    pthread_mutex_unlock(&submit_gate);
    destroy(graph, exec);
    REQUIRE(reserve_device_memory(0, 300 * MIB) == CUDA_ERROR_OUT_OF_MEMORY);
    pthread_mutex_lock(&submit_gate);
    block_submit = 0; pthread_cond_broadcast(&submit_cond);
    pthread_mutex_unlock(&submit_gate);
    REQUIRE(pthread_join(thread, NULL) == 0);
    REQUIRE(used == 856 * MIB);
    REQUIRE(cuMemFree_v2(ptr) == CUDA_SUCCESS);
    clean();
}

/** Skip futile eviction while retaining trims that cover only the quota shortfall. */
static void test_futile_trim(void) {
    CUgraph graph = make_graph();
    REQUIRE(add(graph, 300, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(graph);
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    reserved = 640 * MIB; gpu_done = 1;
    int before = trim_calls;
    REQUIRE(oom_check(0, 500 * MIB) != 0);
    REQUIRE(reserve_device_memory(0, 500 * MIB) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(trim_calls == before && used == 896 * MIB);
    REQUIRE(reserve_device_memory(0, 400 * MIB) == CUDA_SUCCESS);
    REQUIRE(trim_calls == before + 1 && used == 956 * MIB);
    release_device_memory(0, 400 * MIB);
    destroy(graph, exec); clean();
}

/* A stream-ordered pool on device 0 that keeps what is freed into it. */
static cuuint64_t pool_bytes;
static int pool_trims;
static CUresult pool_get(CUmemoryPool *pool, CUdevice dev) {
    REQUIRE(dev == 0); *pool = (CUmemoryPool)0x55; return CUDA_SUCCESS;
}
static CUresult pool_attribute(CUmemoryPool pool, CUmemPool_attribute attr, void *value) {
    REQUIRE(pool == (CUmemoryPool)0x55);
    *(cuuint64_t *)value = attr == CU_MEMPOOL_ATTR_RELEASE_THRESHOLD ? UINT64_MAX : pool_bytes;
    return CUDA_SUCCESS;
}
static CUresult pool_trim(CUmemoryPool pool, size_t keep) {
    REQUIRE(pool == (CUmemoryPool)0x55 && keep == 0); pool_trims++; pool_bytes = 0; return CUDA_SUCCESS;
}
static CUresult pool_alloc_async(CUdeviceptr *ptr, size_t bytes, CUstream stream) {
    REQUIRE(stream == (CUstream)10); *ptr = 0x7000 * MIB; pool_bytes = bytes; return CUDA_SUCCESS;
}

/** Trim graph backing and freed stream-ordered pool memory together when neither alone makes room. */
static void test_graph_and_pool_trim(void) {
    CUgraph graph = make_graph();
    REQUIRE(add(graph, 300, 1, NULL) == CUDA_SUCCESS);
    CUgraphExec exec = instantiate(graph);
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    reserved = 300 * MIB; gpu_done = 1;
    destroy(graph, exec);
    REQUIRE(used == 556 * MIB);
    CUdeviceptr ptr;
    REQUIRE(cuMemAllocAsync(&ptr, 200 * MIB, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(cuMemFreeAsync(ptr, (CUstream)10) == CUDA_SUCCESS);
    REQUIRE(used == 756 * MIB);
    int before = trim_calls;
    REQUIRE(reserve_device_memory(0, 600 * MIB) == CUDA_SUCCESS);
    REQUIRE(trim_calls == before + 1 && pool_trims == 1 && used == 856 * MIB);
    release_device_memory(0, 600 * MIB); clean();
}

/** Exercise pooled quota and pointer lifetimes through production CUDA wrappers. */
int main(void) {
    setup_graph_queries();
#define DRIVER(name, fn) cuda_library_entry[CUDA_OVERRIDE_ENUM(name)].fn_ptr = (void *)(fn)
    DRIVER(cuGraphAddMemAllocNode, driver_add);
    DRIVER(cuGraphAddMemFreeNode, driver_free_node);
    DRIVER(cuGraphInstantiateWithFlags, driver_instantiate);
    DRIVER(cuGraphInstantiateWithParams, driver_params);
    DRIVER(cuGraphLaunch, driver_submit);
    DRIVER(cuGraphUpload, driver_submit);
    DRIVER(cuGraphDestroy, driver_destroy);
    DRIVER(cuGraphExecDestroy, driver_destroy);
    DRIVER(cuDeviceGetGraphMemAttribute, driver_reserved);
    DRIVER(cuThreadExchangeStreamCaptureMode, driver_exchange_mode);
    DRIVER(cuDeviceGraphMemTrim, driver_trim);
    DRIVER(cuDeviceGetMemPool, pool_get);
    DRIVER(cuMemPoolGetAttribute, pool_attribute);
    DRIVER(cuMemPoolTrimTo, pool_trim);
    DRIVER(cuMemAllocAsync, pool_alloc_async);
    DRIVER(cuStreamGetCaptureInfo_v3, driver_capture);
    DRIVER(cuStreamBeginCapture_v2, driver_begin_capture);
    DRIVER(cuStreamEndCapture, driver_end_capture);
    DRIVER(cuCtxGetDevice, driver_device);
    DRIVER(cuDeviceGetCount, driver_device_count);
    DRIVER(cuEventCreate, driver_event_create);
    DRIVER(cuEventRecord, driver_event_record);
    DRIVER(cuEventQuery, driver_event_query);
    DRIVER(cuEventDestroy_v2, driver_event_destroy);
    DRIVER(cuStreamGetId, driver_stream_id);
    DRIVER(cuStreamGetCtx, driver_stream_ctx);
    DRIVER(cuCtxGetCurrent, driver_current);
    DRIVER(cuCtxGetId, driver_context_id);
    DRIVER(cuCtxPushCurrent_v2, driver_push);
    DRIVER(cuCtxPopCurrent_v2, driver_pop);
    DRIVER(cuGraphExecUpdate_v2, driver_exec_update);
    DRIVER(cuGraphExecUpdate, driver_exec_update_legacy);
    DRIVER(cuStreamDestroy_v2, driver_destroy_stream);
#if CUDA_VERSION >= 12030
    DRIVER(cuGraphDestroyNode, driver_destroy_node);
#endif
    test_persistent_and_pending(); test_trim_pressure(); test_futile_trim();
    test_trim_during_global_capture();
    test_graph_and_pool_trim();
    for (int mode = 0; mode < 3; mode++) test_output_admission(mode);
    for (int mode = 0; mode < 2; mode++) test_upload_only_output(mode);
    test_upload_then_launch_output();
    for (int mode = 0; mode < 2; mode++) test_upload_after_launch_output(mode);
    test_output_submission_failure(); test_output_host_lifetime();
    test_serial_pool(); test_output_replay(); test_peak_removal();
    test_query_failure(); test_graph_handle_reuse(); test_capture_queries(); test_capture_teardown();
#if CUDA_VERSION >= 12030
    test_conditional_body_release(0); test_conditional_body_release(1);
#endif
    test_capture_teardown_races();
    test_capture_teardown_launched(0); test_capture_teardown_launched(1);
    test_capture_launched_free_first();
    test_capture_aborted_context(0); test_capture_aborted_context(1);
    test_capture_aborted_submission(0); test_capture_aborted_submission(1);
    for (int legacy = 0; legacy < 2; legacy++) test_exec_update_output(legacy);
    test_exec_update_failure();
    test_exec_update_after_upload();
    test_exec_update_many_pending();
    test_exec_update_same_stream_many();
    for (int legacy = 0; legacy < 2; legacy++) {
        test_exec_update_pending_launch(legacy); test_exec_update_beside_other_work(legacy);
        test_exec_update_stream_keeps_old(legacy);
    }
    puts("PASS: graph pool reuse, retained backing, cached peaks, and output lifetimes");
    return 0;
}
