// Copyright 2026 The HAMi Authors.
/* A CUDA graph launch must pass the compute limiter like the kernels inside it would
 * one by one: each launch is charged the summed grid x block of its kernel nodes. */
#include <stdio.h>

#include "test/graph_accounting_fixture.h"

/* memory.c routes launches through event.c's first-use accounting (#442). */
CUresult module_kernel_first_use(const void *kernel, CUstream stream,
                                 CUresult (*call)(void *), void *arg) {
    (void)kernel;
    (void)stream;
    return call(arg);
}

/* Its launch-time stack reservation is tested in test_module_accounting. */
CUresult launch_reserve_local_memory(CUfunction f, CUstream stream, const launch_geometry_t *geo,
                                     launch_stack_raise_t *raise) {
    (void)f;
    (void)stream;
    (void)geo;
    if (raise != NULL) {
        raise->raised = 0;
    }
    return CUDA_SUCCESS;
}

CUresult launch_finish_local_memory(const launch_stack_raise_t *raise, CUresult res) {
    (void)raise;
    return res;
}

/** Add a kernel node with the given launch size to a simulated graph. */
static void add_kernel(CUgraph graph, unsigned int grid, unsigned int block) {
    graph_nodes[++serial].graph = graph;
    graph_nodes[serial].type = CU_GRAPH_NODE_TYPE_KERNEL;
    graph_nodes[serial].grid = grid;
    graph_nodes[serial].block = block;
}

/** Nest a child graph inside a simulated graph. */
static void add_child(CUgraph graph, CUgraph child) {
    graph_nodes[++serial].graph = graph;
    graph_nodes[serial].type = CU_GRAPH_NODE_TYPE_GRAPH;
    graph_nodes[serial].child = child;
}

static void reset_limits(void) {
    limited_threads = 0;
    limited_launches = 0;
    recorded_launches = 0;
}

/** Kernel nodes of the graph and of its child graphs are summed and charged per launch. */
static void test_launch_charges_kernel_threads(void) {
    CUgraph child = make_graph();
    add_kernel(child, 2, 32);
    CUgraph graph = make_graph();
    add_kernel(graph, 4, 128);
    add_kernel(graph, 3, 64);
    add_child(graph, child);
    CUgraphExec exec = instantiate(graph);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_launches == 1 && limited_threads == 4 * 128 + 3 * 64 + 2 * 32);
    REQUIRE(cuGraphLaunch_ptsz(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_launches == 2 && limited_threads == 2 * (4 * 128 + 3 * 64 + 2 * 32));
    REQUIRE(cuGraphUpload(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_launches == 2 && recorded_launches == 2);
    destroy(graph, exec);
}

/** A graph without kernels, or a process the limiter does not track, is not charged. */
static void test_uncharged_launches(void) {
    CUgraph empty = make_graph();
    CUgraphExec exec = instantiate(empty);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_launches == 0);
    destroy(empty, exec);

    CUgraph graph = make_graph();
    add_kernel(graph, 8, 256);
    exec = instantiate(graph);
    pidfound = 0;
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_launches == 0);
    pidfound = 1;
    destroy(graph, exec);
}

static CUresult driver_instantiate_v2(CUgraphExec *exec, CUgraph graph, CUgraphNode *error,
                                      char *log, size_t size) {
    (void)error; (void)log; (void)size;
    return driver_instantiate(exec, graph, 0);
}

/** cuGraphInstantiate_v2, the CUDA 11 header spelling, is charged like the other spellings. */
static void test_instantiate_v2_charged(void) {
    CUgraph graph = make_graph();
    add_kernel(graph, 4, 128);
    CUgraphExec exec;
    REQUIRE(cuGraphInstantiate_v2(&exec, graph, NULL, NULL, 0) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_launches == 1 && limited_threads == 4 * 128);
    destroy(graph, exec);
}

/** Destroying executable graphs keeps the remaining ones charged their own cost. */
static void test_destroy_keeps_other_costs(void) {
    enum { N = 2000 };
    static CUgraph graphs[N];
    static CUgraphExec execs[N];
    for (int i = 0; i < N; i++) {
        graphs[i] = make_graph();
        add_kernel(graphs[i], (unsigned int)i + 1, 1);
        execs[i] = instantiate(graphs[i]);
    }
    for (int i = 0; i < N; i += 2) destroy(graphs[i], execs[i]);
    for (int i = 1; i < N; i += 2) {
        reset_limits();
        REQUIRE(cuGraphLaunch(execs[i], NULL) == CUDA_SUCCESS);
        REQUIRE(limited_launches == 1 && limited_threads == i + 1);
    }
    for (int i = 1; i < N; i += 2) destroy(graphs[i], execs[i]);
}

#if CUDA_VERSION >= 12030
/** A conditional node is charged its largest body, since at most one body runs per evaluation. */
static void test_conditional_bodies(void) {
    CUgraph graph = make_graph();
    add_kernel(graph, 4, 32);
    CUgraphNodeParams params = {0};
    params.type = CU_GRAPH_NODE_TYPE_CONDITIONAL;
    params.conditional.type = CU_GRAPH_COND_TYPE_IF;
    params.conditional.size = 2;
    CUgraphNode node;
    REQUIRE(cuGraphAddNode_v2(&node, graph, NULL, NULL, 0, &params) == CUDA_SUCCESS);
    CUgraph then_body = params.conditional.phGraph_out[0];
    CUgraph else_body = params.conditional.phGraph_out[1];
    add_kernel(then_body, 8, 64);
    add_kernel(else_body, 2, 64);
    CUgraphExec exec = instantiate(graph);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_launches == 1 && limited_threads == 4 * 32 + 8 * 64);
    destroy(graph, exec);
    graph = make_graph();
    add_kernel(graph, 4, 32);
    exec = instantiate(graph);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 4 * 32);
    destroy(graph, exec);
}

/** With cuGraphNodeGetParams the driver's bodies are used, so a conditional node that was not
 * recorded at creation is still charged; if the call fails the recorded bodies are used. */
static void test_conditional_bodies_from_driver(void) {
    static CUgraph bodies[2];
    bodies[0] = make_graph();
    bodies[1] = make_graph();
    add_kernel(bodies[0], 8, 64);
    add_kernel(bodies[1], 2, 64);
    CUgraph unrecorded = make_graph();
    add_kernel(unrecorded, 4, 32);
    graph_nodes[++serial].graph = unrecorded;
    graph_nodes[serial].type = CU_GRAPH_NODE_TYPE_CONDITIONAL;
    graph_nodes[serial].bodies = bodies;
    graph_nodes[serial].size = 2;
    CUgraphExec exec = instantiate(unrecorded);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 4 * 32);
    REQUIRE(cuGraphExecDestroy(exec) == CUDA_SUCCESS);

    cuda_library_entry[OVERRIDE_cuGraphNodeGetParams].fn_ptr = (void *)driver_node_get_params;
    exec = instantiate(unrecorded);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 4 * 32 + 8 * 64);
    REQUIRE(cuGraphExecDestroy(exec) == CUDA_SUCCESS);

    test_conditional_bodies();
    node_params_result = CUDA_ERROR_NOT_SUPPORTED;
    test_conditional_bodies();
    node_params_result = CUDA_SUCCESS;
    cuda_library_entry[OVERRIDE_cuGraphNodeGetParams].fn_ptr = NULL;
    REQUIRE(cuGraphDestroy(unrecorded) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(bodies[0]) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(bodies[1]) == CUDA_SUCCESS);
}
#endif

static CUgraphNode device_updatable_node;

#ifdef CU_KERNEL_NODE_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE
static CUresult driver_attribute(CUgraphNode node, CUkernelNodeAttrID attr, CUkernelNodeAttrValue *value) {
    REQUIRE(attr == CU_KERNEL_NODE_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE);
    value->deviceUpdatableKernelNode.deviceUpdatable = node == device_updatable_node;
    return CUDA_SUCCESS;
}
#endif

static CUresult driver_enable(CUgraphExec exec, CUgraphNode node, unsigned int enabled) {
    return set_params_result;
}

/** Disabling a node affects one exec only. Re-enabling uses its latest launch size. */
static void test_kernel_enabled(void) {
    CUgraph graph = make_graph();
    add_kernel(graph, 4, 128);
    CUgraphNode node = (CUgraphNode)serial;
    CUgraph child = make_graph();
    add_kernel(child, 3, 64);
    add_child(graph, child);
#ifdef CU_KERNEL_NODE_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE
    const int discount = 1;
#else
    const int discount = 0;
#endif
    CUgraphExec exec = instantiate(graph);
    CUgraphExec peer = instantiate(graph);
    REQUIRE(cuGraphNodeSetEnabled(exec, node, 0) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch_ptsz(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == (discount ? 0 : 4 * 128) + 3 * 64);
    reset_limits();
    REQUIRE(cuGraphLaunch(peer, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 4 * 128 + 3 * 64);

    set_params_result = CUDA_ERROR_INVALID_VALUE;
    REQUIRE(cuGraphNodeSetEnabled(exec, node, 1) == CUDA_ERROR_INVALID_VALUE);
    set_params_result = CUDA_SUCCESS;
    CUDA_KERNEL_NODE_PARAMS p = {.gridDimX = 10, .gridDimY = 1, .gridDimZ = 1,
                                 .blockDimX = 32, .blockDimY = 1, .blockDimZ = 1};
    REQUIRE(cuGraphExecKernelNodeSetParams_v2(exec, node, &p) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == (discount ? 0 : 10 * 32) + 3 * 64);
    REQUIRE(cuGraphNodeSetEnabled(exec, node, 2) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 10 * 32 + 3 * 64);

    REQUIRE(cuGraphNodeSetEnabled(exec, node, 0) == CUDA_SUCCESS);
    CUgraphExecUpdateResultInfo info;
    REQUIRE(cuGraphExecUpdate_v2(exec, graph, &info) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 4 * 128 + 3 * 64);
    REQUIRE(cuGraphNodeSetEnabled(exec, node, 0) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == (discount ? 0 : 4 * 128) + 3 * 64);
    REQUIRE(cuGraphExecDestroy(peer) == CUDA_SUCCESS);
    destroy(graph, exec);
    REQUIRE(cuGraphDestroy(child) == CUDA_SUCCESS);
}

static void test_conservative_disables(void) {
    CUgraph graph = make_graph();
    add_kernel(graph, 4, 128);
    CUgraphNode node = (CUgraphNode)serial;
    add_kernel(graph, 3, 64);
    CUgraphExec exec = instantiate(graph);
    CUgraphExecUpdateResultInfo info;
    REQUIRE(cuGraphExecUpdate_v2(exec, graph, &info) == CUDA_SUCCESS);
    REQUIRE(cuGraphNodeSetEnabled(exec, node, 0) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 4 * 128 + 3 * 64);
    destroy(graph, exec);

    graph = make_graph();
    add_kernel(graph, 1, 64);
    device_updatable_node = (CUgraphNode)serial;
    exec = instantiate(graph);
    REQUIRE(cuGraphNodeSetEnabled(exec, device_updatable_node, 0) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 64);
    device_updatable_node = NULL;
    destroy(graph, exec);
}

/** An executable graph updated in place is charged for its new graph; a failed update keeps the old cost. */
static void test_exec_update(void) {
    CUgraph first = make_graph();
    add_kernel(first, 4, 64);
    CUgraphExec exec = instantiate(first);
    CUgraph second = make_graph();
    add_kernel(second, 16, 64);
    CUgraphExecUpdateResultInfo info;
    REQUIRE(cuGraphExecUpdate_v2(exec, second, &info) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 16 * 64);
    CUgraph third = make_graph();
    add_kernel(third, 8, 32);
    CUgraphExecUpdateResult result;
    CUgraphNode error_node;
    REQUIRE(cuGraphExecUpdate(exec, third, &error_node, &result) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_launches == 1 && limited_threads == 8 * 32);
    /* The driver rejects an update whose node count differs, so the exec keeps its kernel. */
    CUgraph empty = make_graph();
    update_result = CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE;
    REQUIRE(cuGraphExecUpdate_v2(exec, empty, &info) == CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE);
    REQUIRE(cuGraphExecUpdate(exec, empty, &error_node, &result) == CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE);
    update_result = CUDA_SUCCESS;
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_launches == 1 && limited_threads == 8 * 32);
    REQUIRE(cuGraphExecDestroy(exec) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(first) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(second) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(third) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(empty) == CUDA_SUCCESS);
}

/** Changing one kernel node of an exec recharges that node only; failed or unknown changes keep the cost. */
static void test_exec_kernel_set_params(void) {
    CUgraph child = make_graph();
    add_kernel(child, 2, 32);
    CUgraph graph = make_graph();
    add_kernel(graph, 4, 128);
    CUgraphNode resized = (CUgraphNode)serial;
    add_kernel(graph, 3, 64);
    add_child(graph, child);
    CUgraphExec exec = instantiate(graph);

    CUDA_KERNEL_NODE_PARAMS p = {.gridDimX = 10, .gridDimY = 2, .gridDimZ = 1,
                                 .blockDimX = 32, .blockDimY = 1, .blockDimZ = 1};
    REQUIRE(cuGraphExecKernelNodeSetParams_v2(exec, resized, &p) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 20 * 32 + 3 * 64 + 2 * 32);

    CUDA_KERNEL_NODE_PARAMS_v1 legacy = {.gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
                                         .blockDimX = 16, .blockDimY = 1, .blockDimZ = 1};
    REQUIRE(cuGraphExecKernelNodeSetParams(exec, resized, &legacy) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 16 + 3 * 64 + 2 * 32);

    CUgraphNodeParams generic = {0};
    generic.type = CU_GRAPH_NODE_TYPE_KERNEL;
    generic.kernel.gridDimX = 5; generic.kernel.gridDimY = 1; generic.kernel.gridDimZ = 1;
    generic.kernel.blockDimX = 64; generic.kernel.blockDimY = 1; generic.kernel.blockDimZ = 1;
    REQUIRE(cuGraphExecNodeSetParams(exec, resized, &generic) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 5 * 64 + 3 * 64 + 2 * 32);

    set_params_result = CUDA_ERROR_INVALID_VALUE;
    p.gridDimX = 1000;
    REQUIRE(cuGraphExecKernelNodeSetParams_v2(exec, resized, &p) == CUDA_ERROR_INVALID_VALUE);
    set_params_result = CUDA_SUCCESS;
    REQUIRE(cuGraphExecKernelNodeSetParams_v2(exec, (CUgraphNode)7, &p) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 5 * 64 + 3 * 64 + 2 * 32);
    destroy(graph, exec);
    REQUIRE(cuGraphDestroy(child) == CUDA_SUCCESS);
}

/** After a whole-graph update, setters still name nodes of the instantiation graph and recharge the updated cost. */
static void test_set_params_after_update(void) {
    CUgraph first = make_graph();
    add_kernel(first, 1, 64);
    CUgraphNode a = (CUgraphNode)serial;
    add_kernel(first, 2, 64);
    CUgraphNode b = (CUgraphNode)serial;
    CUgraphExec exec = instantiate(first);
    CUgraph second = make_graph();
    add_kernel(second, 4, 64);
    add_kernel(second, 8, 64);
    CUgraphExecUpdateResultInfo info;
    REQUIRE(cuGraphExecUpdate_v2(exec, second, &info) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 4 * 64 + 8 * 64);

    CUDA_KERNEL_NODE_PARAMS p = {.gridDimX = 64, .gridDimY = 1, .gridDimZ = 1,
                                 .blockDimX = 64, .blockDimY = 1, .blockDimZ = 1};
    REQUIRE(cuGraphExecKernelNodeSetParams_v2(exec, a, &p) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 64 * 64 + 8 * 64);

    CUgraph third = make_graph();
    add_kernel(third, 3, 64);
    add_kernel(third, 5, 64);
    REQUIRE(cuGraphExecUpdate_v2(exec, third, &info) == CUDA_SUCCESS);
    REQUIRE(cuGraphExecKernelNodeSetParams_v2(exec, b, &p) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 3 * 64 + 64 * 64);
    REQUIRE(cuGraphExecDestroy(exec) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(first) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(second) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(third) == CUDA_SUCCESS);
}

/** Replacing a child graph of an exec recharges that node with the new child's kernels. */
static void test_exec_child_set_params(void) {
    CUgraph child = make_graph();
    add_kernel(child, 1, 32);
    CUgraph graph = make_graph();
    add_kernel(graph, 4, 64);
    add_child(graph, child);
    CUgraphNode child_node = (CUgraphNode)serial;
    CUgraphExec exec = instantiate(graph);

    CUgraph bigger = make_graph();
    add_kernel(bigger, 16, 256);
    CUgraphNodeParams generic = {0};
    generic.type = CU_GRAPH_NODE_TYPE_GRAPH;
    generic.graph.graph = bigger;
    REQUIRE(cuGraphExecNodeSetParams(exec, child_node, &generic) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 4 * 64 + 16 * 256);

    CUgraph smaller = make_graph();
    add_kernel(smaller, 2, 64);
    REQUIRE(cuGraphExecChildGraphNodeSetParams(exec, child_node, smaller) == CUDA_SUCCESS);
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 4 * 64 + 2 * 64);

    set_params_result = CUDA_ERROR_INVALID_VALUE;
    REQUIRE(cuGraphExecChildGraphNodeSetParams(exec, child_node, bigger) == CUDA_ERROR_INVALID_VALUE);
    REQUIRE(cuGraphExecNodeSetParams(exec, child_node, &generic) == CUDA_ERROR_INVALID_VALUE);
    set_params_result = CUDA_SUCCESS;
    reset_limits();
    REQUIRE(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_threads == 4 * 64 + 2 * 64);
    destroy(graph, exec);
    REQUIRE(cuGraphDestroy(child) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(bigger) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(smaller) == CUDA_SUCCESS);
}

static int native_launches;

static CUresult driver_launch_kernel(CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz,
                                     unsigned int bx, unsigned int by, unsigned int bz, unsigned int shared,
                                     CUstream stream, void **params, void **extra) {
    (void)f; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz;
    (void)shared; (void)stream; (void)params; (void)extra;
    native_launches++;
    return CUDA_SUCCESS;
}

static CUresult driver_launch_ex(const CUlaunchConfig *config, CUfunction f, void **params, void **extra) {
    (void)config; (void)f; (void)params; (void)extra;
    native_launches++;
    return CUDA_SUCCESS;
}

static CUresult driver_launch_cooperative(CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz,
                                          unsigned int bx, unsigned int by, unsigned int bz, unsigned int shared,
                                          CUstream stream, void **params) {
    return driver_launch_kernel(f, gx, gy, gz, bx, by, bz, shared, stream, params, NULL);
}

static void launch_three_kernels(void) {
    CUstream stream = (CUstream)7;
    CUfunction f = (CUfunction)1;
    CUlaunchConfig cfg = {.gridDimX = 4, .gridDimY = 1, .gridDimZ = 1,
                          .blockDimX = 32, .blockDimY = 1, .blockDimZ = 1, .hStream = stream};
    reset_limits();
    native_launches = 0;
    REQUIRE(cuLaunchKernel(f, 4, 1, 1, 32, 1, 1, 0, stream, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(cuLaunchKernelEx(&cfg, f, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(cuLaunchCooperativeKernel(f, 4, 1, 1, 32, 1, 1, 0, stream, NULL) == CUDA_SUCCESS);
    REQUIRE(native_launches == 3);
}

/** Capture must leave the idle timestamp alone, even before host PID discovery. */
static void test_capture_not_charged(void) {
    launch_three_kernels();
    REQUIRE(recorded_launches == 3 && limited_launches == 3 && limited_threads == 3 * 4 * 32);
    capturing = make_graph();
    launch_three_kernels();
    REQUIRE(recorded_launches == 0 && limited_launches == 0);
    pidfound = 0;
    launch_three_kernels();
    REQUIRE(recorded_launches == 0 && limited_launches == 0);
    capturing = NULL;
    launch_three_kernels();
    REQUIRE(recorded_launches == 3 && limited_launches == 0);
    pidfound = 1;

    capture_info_result = CUDA_ERROR_UNKNOWN;
    launch_three_kernels();
    REQUIRE(recorded_launches == 3 && limited_launches == 3);
    capture_info_result = CUDA_SUCCESS;
}

/** A full cost table leaves new graphs uncharged, and destroying an exec still returns. */
static void test_full_table(void) {
    enum { SLOTS = 65536 };
    static CUgraphExec execs[SLOTS];
    CUgraph graph = make_graph();
    add_kernel(graph, 2, 16);
    for (int i = 0; i < SLOTS - 1; i++) execs[i] = instantiate(graph);
    CUgraphExec overflow = instantiate(graph);
    reset_limits();
    REQUIRE(cuGraphLaunch(overflow, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_launches == 0);
    REQUIRE(cuGraphLaunch(execs[0], NULL) == CUDA_SUCCESS);
    REQUIRE(limited_launches == 1 && limited_threads == 2 * 16);
    REQUIRE(cuGraphExecDestroy(execs[0]) == CUDA_SUCCESS);
    CUgraphExec fresh = instantiate(graph);
    reset_limits();
    REQUIRE(cuGraphLaunch(fresh, NULL) == CUDA_SUCCESS);
    REQUIRE(limited_launches == 1 && limited_threads == 2 * 16);
    REQUIRE(cuGraphExecDestroy(fresh) == CUDA_SUCCESS);
    REQUIRE(cuGraphExecDestroy(overflow) == CUDA_SUCCESS);
    for (int i = 1; i < SLOTS - 1; i++) REQUIRE(cuGraphExecDestroy(execs[i]) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(graph) == CUDA_SUCCESS);
}

int main(void) {
    log_utils_init();
    setup_graph_queries();
#define DRIVER(name, fn) cuda_library_entry[CUDA_OVERRIDE_ENUM(name)].fn_ptr = (void *)(fn)
    DRIVER(cuGraphInstantiateWithFlags, driver_instantiate);
    DRIVER(cuGraphInstantiate_v2, driver_instantiate_v2);
    DRIVER(cuGraphLaunch, driver_submit);
    DRIVER(cuGraphUpload, driver_submit);
    DRIVER(cuGraphDestroy, driver_destroy);
    DRIVER(cuGraphExecDestroy, driver_destroy);
    DRIVER(cuGraphNodeSetEnabled, driver_enable);
#ifdef CU_KERNEL_NODE_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE
    DRIVER(cuGraphKernelNodeGetAttribute, driver_attribute);
#endif
    DRIVER(cuGraphExecUpdate_v2, driver_exec_update);
    DRIVER(cuGraphExecUpdate, driver_exec_update_legacy);
    DRIVER(cuGraphExecKernelNodeSetParams_v2, driver_exec_kernel_params);
    DRIVER(cuGraphExecKernelNodeSetParams, driver_exec_kernel_params);
    DRIVER(cuGraphExecNodeSetParams, driver_exec_node_params);
    DRIVER(cuGraphExecChildGraphNodeSetParams, driver_exec_child_params);
    DRIVER(cuStreamGetCaptureInfo_v3, driver_capture);
    DRIVER(cuLaunchKernel, driver_launch_kernel);
    DRIVER(cuLaunchKernelEx, driver_launch_ex);
    DRIVER(cuLaunchCooperativeKernel, driver_launch_cooperative);
    DRIVER(cuGraphAddNode_v2, driver_generic_node);
#undef DRIVER
    pidfound = 1;
    test_launch_charges_kernel_threads();
    test_uncharged_launches();
    test_instantiate_v2_charged();
    test_destroy_keeps_other_costs();
#if CUDA_VERSION >= 12030
    test_conditional_bodies();
    test_conditional_bodies_from_driver();
#endif
    test_kernel_enabled();
    test_conservative_disables();
    test_exec_update();
    test_exec_kernel_set_params();
    test_exec_child_set_params();
    test_set_params_after_update();
    test_capture_not_charged();
    test_full_table();
    printf("graph launch limit: ok\n");
    return 0;
}
