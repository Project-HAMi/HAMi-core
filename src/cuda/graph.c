#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "include/libcuda_hook.h"
#include "include/memory_limit.h"
#include "multiprocess/multiprocess_utilization_watcher.h"
#include "allocator/allocator.h"

extern int pidfound;

static void conditional_forget(CUgraph graph, CUgraphNode node);

CUresult cuGraphCreate(CUgraph *phGraph, unsigned int flags){
	LOG_DEBUG("cuGraphCreate");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphCreate,phGraph,flags);
}

CUresult cuGraphAddKernelNode_v2(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *dependencies, size_t numDependencies, const CUDA_KERNEL_NODE_PARAMS *nodeParams) {
	LOG_DEBUG("cuGraphAddKernelNode_v2");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphAddKernelNode_v2,phGraphNode,hGraph,dependencies,numDependencies,nodeParams);
}

CUresult cuGraphKernelNodeGetParams_v2(CUgraphNode hNode, CUDA_KERNEL_NODE_PARAMS *nodeParams) {
	LOG_DEBUG("cuGraphKernelNodeGetParams_v2");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphKernelNodeGetParams_v2,hNode,nodeParams);
}

CUresult cuGraphKernelNodeSetParams_v2(CUgraphNode hNode, const CUDA_KERNEL_NODE_PARAMS *nodeParams) {
	LOG_DEBUG("cuGraphKernelNodeSetParams_v2");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphKernelNodeSetParams_v2,hNode,nodeParams);
}

CUresult cuGraphAddMemcpyNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *dependencies, size_t numDependencies, const CUDA_MEMCPY3D *copyParams, CUcontext ctx) {
	LOG_DEBUG("cuGraphAddMemcpyNode");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphAddMemcpyNode,phGraphNode,hGraph,dependencies,numDependencies,copyParams,ctx);
}

CUresult cuGraphMemcpyNodeGetParams(CUgraphNode hNode, CUDA_MEMCPY3D *nodeParams) {
	LOG_DEBUG("cuGraphMemcpyNodeGetParams");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphMemcpyNodeGetParams,hNode,nodeParams);
}

CUresult cuGraphMemcpyNodeSetParams(CUgraphNode hNode, const CUDA_MEMCPY3D *nodeParams) {
	LOG_DEBUG("cuGraphMemcpyNodeSetParams");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphMemcpyNodeSetParams,hNode,nodeParams);
}

CUresult cuGraphAddMemsetNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *dependencies, size_t numDependencies, const CUDA_MEMSET_NODE_PARAMS *memsetParams, CUcontext ctx) {
	LOG_DEBUG("cuGraphAddMemsetNode");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphAddMemsetNode,phGraphNode,hGraph,dependencies,numDependencies,memsetParams,ctx);
}

CUresult cuGraphMemsetNodeGetParams(CUgraphNode hNode, CUDA_MEMSET_NODE_PARAMS *nodeParams) {
	LOG_DEBUG("cuGraphMemsetNodeGetParams");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphMemsetNodeGetParams,hNode,nodeParams);
}

CUresult cuGraphMemsetNodeSetParams(CUgraphNode hNode, const CUDA_MEMSET_NODE_PARAMS *nodeParams) {
	LOG_DEBUG("cuGraphMemsetNodeSetParams");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphMemsetNodeSetParams,hNode,nodeParams);
}

CUresult cuGraphAddHostNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *dependencies, size_t numDependencies, const CUDA_HOST_NODE_PARAMS *nodeParams) {
	LOG_DEBUG("cuGraphAddHostNode");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphAddHostNode,phGraphNode,hGraph,dependencies,numDependencies,nodeParams);
}

CUresult cuGraphHostNodeGetParams(CUgraphNode hNode, CUDA_HOST_NODE_PARAMS *nodeParams) {
	LOG_DEBUG("cuGraphHostNodeGetParams");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphHostNodeGetParams,hNode,nodeParams);
}

CUresult cuGraphHostNodeSetParams(CUgraphNode hNode, const CUDA_HOST_NODE_PARAMS *nodeParams) {
	LOG_DEBUG("cuGraphHostNodeSetParams");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphHostNodeSetParams,hNode,nodeParams);
}

CUresult cuGraphAddChildGraphNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *dependencies, size_t numDependencies, CUgraph childGraph) {
	LOG_DEBUG("cuGraphAddChildGraphNode");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphAddChildGraphNode,phGraphNode,hGraph,dependencies,numDependencies,childGraph);
}

CUresult cuGraphChildGraphNodeGetGraph(CUgraphNode hNode, CUgraph *phGraph) {
	LOG_DEBUG("cuGraphChildGraphNodeGetGraph");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphChildGraphNodeGetGraph,hNode,phGraph);
}

CUresult cuGraphAddEmptyNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *dependencies, size_t numDependencies) {
	LOG_DEBUG("cuGraphAddEmptyNode");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphAddEmptyNode,phGraphNode,hGraph,dependencies,numDependencies);
}

CUresult cuGraphAddEventRecordNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *dependencies, size_t numDependencies, CUevent event) {
	LOG_DEBUG("cuGraphAddEventRecordNode");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphAddEventRecordNode,phGraphNode,hGraph,dependencies,numDependencies,event);
}

CUresult cuGraphEventRecordNodeGetEvent(CUgraphNode hNode, CUevent *event_out) {
	LOG_DEBUG("cuGraphEventRecordNodeGetEvent");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphEventRecordNodeGetEvent,hNode,event_out);
}

CUresult cuGraphEventRecordNodeSetEvent(CUgraphNode hNode, CUevent event) {
	LOG_DEBUG("cuGraphEventRecordNodeSetEvent");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphEventRecordNodeSetEvent,hNode,event);
}

CUresult cuGraphAddEventWaitNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *dependencies, size_t numDependencies, CUevent event) {
	LOG_DEBUG("cuGraphAddEventWaitNode");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphAddEventWaitNode,phGraphNode,hGraph,dependencies,numDependencies,event);
}

CUresult cuGraphEventWaitNodeGetEvent(CUgraphNode hNode, CUevent *event_out) {
	LOG_DEBUG("cuGraphEventWaitNodeGetEvent");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphEventWaitNodeGetEvent,hNode,event_out);
}

CUresult cuGraphEventWaitNodeSetEvent(CUgraphNode hNode, CUevent event) {
	LOG_DEBUG("cuGraphEventWaitNodeSetEvent");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphEventWaitNodeSetEvent,hNode,event);
}

CUresult cuGraphAddExternalSemaphoresSignalNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *dependencies, size_t numDependencies, const CUDA_EXT_SEM_SIGNAL_NODE_PARAMS *nodeParams) {
	LOG_DEBUG("cuGraphAddExternalSemaphoresSignalNode");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphAddExternalSemaphoresSignalNode,phGraphNode,hGraph,dependencies,numDependencies,nodeParams);
}

CUresult cuGraphExternalSemaphoresSignalNodeGetParams(CUgraphNode hNode, CUDA_EXT_SEM_SIGNAL_NODE_PARAMS *params_out) {
	LOG_DEBUG("cuGraphExternalSemaphoresSignalNodeGetParams");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphExternalSemaphoresSignalNodeGetParams,hNode,params_out);
}

CUresult cuGraphExternalSemaphoresSignalNodeSetParams(CUgraphNode hNode, const CUDA_EXT_SEM_SIGNAL_NODE_PARAMS *nodeParams) {
	LOG_DEBUG("cuGraphExternalSemaphoresSignalNodeSetParams");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphExternalSemaphoresSignalNodeSetParams,hNode,nodeParams);
}

CUresult cuGraphAddExternalSemaphoresWaitNode(CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *dependencies, size_t numDependencies, const CUDA_EXT_SEM_WAIT_NODE_PARAMS *nodeParams) {
	LOG_DEBUG("cuGraphAddExternalSemaphoresWaitNode");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphAddExternalSemaphoresWaitNode,phGraphNode,hGraph,dependencies,numDependencies,nodeParams);
}

CUresult cuGraphExternalSemaphoresWaitNodeGetParams(CUgraphNode hNode, CUDA_EXT_SEM_WAIT_NODE_PARAMS *params_out) {
	LOG_DEBUG("cuGraphExternalSemaphoresWaitNodeGetParams");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphExternalSemaphoresWaitNodeGetParams,hNode,params_out);
}

CUresult cuGraphExternalSemaphoresWaitNodeSetParams(CUgraphNode hNode, const CUDA_EXT_SEM_WAIT_NODE_PARAMS *nodeParams) {
	LOG_DEBUG("cuGraphExternalSemaphoresWaitNodeSetParams");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphExternalSemaphoresWaitNodeSetParams,hNode,nodeParams);
}

CUresult cuGraphExecExternalSemaphoresSignalNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode, const CUDA_EXT_SEM_SIGNAL_NODE_PARAMS *nodeParams) {
	LOG_DEBUG("cuGraphExecExternalSemaphoresSignalNodeSetParams");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphExecExternalSemaphoresSignalNodeSetParams,hGraphExec,hNode,nodeParams);
}

CUresult cuGraphExecExternalSemaphoresWaitNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode, const CUDA_EXT_SEM_WAIT_NODE_PARAMS *nodeParams) {
	LOG_DEBUG("cuGraphExecExternalSemaphoresWaitNodeSetParams");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphExecExternalSemaphoresWaitNodeSetParams,hGraphExec,hNode,nodeParams);
}

CUresult cuGraphClone(CUgraph *phGraphClone, CUgraph originalGraph) {
	LOG_DEBUG("cuGraphClone");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphClone,phGraphClone,originalGraph);
}

CUresult cuGraphNodeFindInClone(CUgraphNode *phNode, CUgraphNode hOriginalNode, CUgraph hClonedGraph) {
	LOG_DEBUG("cuGraphNodeFindInClone");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphNodeFindInClone,phNode,hOriginalNode,hClonedGraph);
}

CUresult cuGraphNodeGetType(CUgraphNode hNode, CUgraphNodeType *type) {
	LOG_DEBUG("cuGraphNodeGetType");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphNodeGetType,hNode,type);
}

CUresult cuGraphGetNodes(CUgraph hGraph, CUgraphNode *nodes, size_t *numNodes){
	LOG_DEBUG("cuGraphGetNodes");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphGetNodes,hGraph,nodes,numNodes);
}

CUresult cuGraphGetRootNodes(CUgraph hGraph, CUgraphNode *rootNodes, size_t *numRootNodes) {
	LOG_DEBUG("cuGraphGetRootNodes");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphGetRootNodes,hGraph,rootNodes,numRootNodes);
}

#if CUDA_VERSION < 13000
CUresult cuGraphGetEdges(CUgraph hGraph, CUgraphNode *from, CUgraphNode *to, size_t *numEdges) {
	LOG_DEBUG("cuGraphGetEdges");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphGetEdges,hGraph,from,to,numEdges);
}
#endif

CUresult cuGraphGetEdges_v2(CUgraph hGraph, CUgraphNode *from, CUgraphNode *to, CUgraphEdgeData *edgeData,
                            size_t *numEdges) {
    LOG_DEBUG("cuGraphGetEdges_v2");
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphGetEdges_v2, hGraph, from, to, edgeData, numEdges);
}

#if CUDA_VERSION < 13000
CUresult cuGraphNodeGetDependencies(CUgraphNode hNode, CUgraphNode *dependencies, size_t *numDependencies) {
	LOG_DEBUG("cuGraphNodeGetDependencies");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphNodeGetDependencies,hNode,dependencies,numDependencies);
}
#endif

CUresult cuGraphNodeGetDependencies_v2(CUgraphNode hNode, CUgraphNode *dependencies, CUgraphEdgeData *edgeData,
                                       size_t *numDependencies) {
    LOG_DEBUG("cuGraphNodeGetDependencies_v2");
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphNodeGetDependencies_v2, hNode, dependencies, edgeData,
                              numDependencies);
}

#if CUDA_VERSION < 13000
CUresult cuGraphNodeGetDependentNodes(CUgraphNode hNode, CUgraphNode *dependentNodes, size_t *numDependentNodes) {
	LOG_DEBUG("cuGraphNodeGetDependentNodes");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphNodeGetDependentNodes,hNode,dependentNodes,numDependentNodes);
}
#endif

CUresult cuGraphNodeGetDependentNodes_v2(CUgraphNode hNode, CUgraphNode *dependentNodes, CUgraphEdgeData *edgeData,
                                         size_t *numDependentNodes) {
    LOG_DEBUG("cuGraphNodeGetDependentNodes_v2");
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphNodeGetDependentNodes_v2, hNode, dependentNodes, edgeData,
                              numDependentNodes);
}

#if CUDA_VERSION < 13000
CUresult cuGraphAddDependencies(CUgraph hGraph, const CUgraphNode *from, const CUgraphNode *to, size_t numDependencies) {
	LOG_DEBUG("cuGraphAddDependencies");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphAddDependencies,hGraph,from,to,numDependencies);
}
#endif

CUresult cuGraphAddDependencies_v2(CUgraph hGraph, const CUgraphNode *from, const CUgraphNode *to,
                                   const CUgraphEdgeData *edgeData, size_t numDependencies) {
    LOG_DEBUG("cuGraphAddDependencies_v2");
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphAddDependencies_v2, hGraph, from, to, edgeData,
                              numDependencies);
}

#if CUDA_VERSION < 13000
CUresult cuGraphRemoveDependencies(CUgraph hGraph, const CUgraphNode *from, const CUgraphNode *to, size_t numDependencies) {
	LOG_DEBUG("cuGraphRemoveDependencies");
	return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGraphRemoveDependencies,hGraph,from,to,numDependencies);
}
#endif

CUresult cuGraphRemoveDependencies_v2(CUgraph hGraph, const CUgraphNode *from, const CUgraphNode *to,
                                      const CUgraphEdgeData *edgeData, size_t numDependencies) {
    LOG_DEBUG("cuGraphRemoveDependencies_v2");
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphRemoveDependencies_v2, hGraph, from, to, edgeData,
                              numDependencies);
}

CUresult cuGraphDestroyNode(CUgraphNode hNode) {
    LOG_DEBUG("cuGraphDestroyNode");
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphDestroyNode, hNode);
    if (res == CUDA_SUCCESS) conditional_forget(NULL, hNode);
    return res;
}

/* A graph replay never passes through cuLaunchKernel, so its kernels would skip
 * rate_limiter and a graph-heavy process could run far above CUDA_DEVICE_SM_LIMIT.
 * Each executable graph is charged, at every launch, the summed threads
 * (grid x block) of the kernel nodes it was instantiated from: the unit
 * cuLaunchKernel is charged per kernel. Costs live in an open-addressing table
 * keyed by CUgraphExec; deletion shifts entries back so lookups stay short.
 * The cost of each top-level kernel and child-graph node is kept too, because
 * cuGraphExec*NodeSetParams changes one node of the exec without a new graph. */
#define LAUNCH_COST_SLOTS 65536  /* power of two */
#define LAUNCH_COST_MAX_DEPTH 8  /* child-graph nesting followed when summing */

typedef struct {
    CUgraphNode node;
    int64_t threads;
    size_t seq;  /* position among the listed nodes in cuGraphGetNodes order */
    int disabled;
    int device_updatable;
} node_cost;

typedef struct {
    node_cost *items;  /* sorted by node */
    size_t len, cap;
    int64_t rest;        /* conditional bodies */
    CUgraphNode sole_kernel;  /* unambiguous across updates only when there is one top-level kernel */
    int updated;
} graph_cost;

typedef struct {
    CUgraphExec exec;
    int64_t threads;
    graph_cost cost;
} launch_cost_slot;

static launch_cost_slot launch_costs[LAUNCH_COST_SLOTS];
static pthread_mutex_t launch_cost_mutex = PTHREAD_MUTEX_INITIALIZER;
static size_t launch_cost_used;
static int launch_cost_full_logged;

static size_t launch_cost_home(CUgraphExec exec) {
    uint64_t x = (uint64_t)(uintptr_t)exec;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (size_t)(x & (LAUNCH_COST_SLOTS - 1));
}

static int64_t saturating_add(int64_t a, int64_t b) {
    return a > INT64_MAX - b ? INT64_MAX : a + b;
}

static int64_t kernel_threads(unsigned int gx, unsigned int gy, unsigned int gz,
                              unsigned int bx, unsigned int by, unsigned int bz) {
    int64_t grid = (int64_t)gx * gy * gz;
    int64_t block = (int64_t)bx * by * bz;
    return (block != 0 && grid > INT64_MAX / block) ? INT64_MAX : grid * block;
}

static int64_t graph_cost_total(const graph_cost *c) {
    int64_t total = c->rest;
    for (size_t i = 0; i < c->len; i++) {
        if (!c->items[i].disabled) total = saturating_add(total, c->items[i].threads);
    }
    return total;
}

static int node_cost_cmp(const void *a, const void *b) {
    uintptr_t x = (uintptr_t)((const node_cost *)a)->node, y = (uintptr_t)((const node_cost *)b)->node;
    return x < y ? -1 : x > y;
}

/** Keep a node's cost; without memory the node is folded into rest and cannot be changed later. */
static void graph_cost_add(graph_cost *c, CUgraphNode node, int64_t threads, int device_updatable) {
    if (c->len == c->cap) {
        size_t grown = c->cap ? c->cap * 2 : 16;
        node_cost *items = realloc(c->items, grown * sizeof(*items));
        if (items == NULL) {
            c->rest = saturating_add(c->rest, threads);
            return;
        }
        c->items = items;
        c->cap = grown;
    }
    c->items[c->len].node = node;
    c->items[c->len].threads = threads;
    c->items[c->len].seq = c->len;
    c->items[c->len].disabled = 0;
    c->items[c->len].device_updatable = device_updatable;
    c->len++;
}

/* Body graphs of conditional nodes. Drivers before 13.2 hand them out only when the node is
 * created (cuGraphAddNode), so they are remembered here for launch costs. */
typedef struct conditional_body {
    CUgraphNode node;
    CUgraph parent;
    CUgraph *bodies;
    unsigned int size;
    struct conditional_body *next;
} conditional_body;

static conditional_body *conditional_bodies;
static pthread_mutex_t conditional_mutex = PTHREAD_MUTEX_INITIALIZER;

/** Remember the body graphs of a conditional node created in parent. */
void graph_conditional_added(CUgraphNode node, CUgraph parent, const CUgraph *bodies, unsigned int size) {
    if (node == NULL || bodies == NULL || size == 0) return;
    conditional_body *c = calloc(1, sizeof(*c));
    if (c == NULL) return;
    c->bodies = malloc(size * sizeof(*c->bodies));
    if (c->bodies == NULL) {
        free(c);
        return;
    }
    memcpy(c->bodies, bodies, size * sizeof(*c->bodies));
    c->node = node;
    c->parent = parent;
    c->size = size;
    pthread_mutex_lock(&conditional_mutex);
    c->next = conditional_bodies;
    conditional_bodies = c;
    pthread_mutex_unlock(&conditional_mutex);
}

/** Unlink c, queue its body graphs (their own conditionals go too) and free it. */
static void conditional_unlink(conditional_body **p, CUgraph **queue, size_t *len, size_t *cap) {
    conditional_body *c = *p;
    *p = c->next;
    for (unsigned int i = 0; i < c->size; i++) {
        if (*len == *cap) {
            size_t grown = *cap ? *cap * 2 : 16;
            CUgraph *q = realloc(*queue, grown * sizeof(**queue));
            if (q == NULL) break;
            *queue = q;
            *cap = grown;
        }
        (*queue)[(*len)++] = c->bodies[i];
    }
    free(c->bodies);
    free(c);
}

/** Forget the conditional nodes of a destroyed graph, or one destroyed node, and everything nested. */
static void conditional_forget(CUgraph graph, CUgraphNode node) {
    CUgraph *queue = NULL;
    size_t len = 0, cap = 0;
    pthread_mutex_lock(&conditional_mutex);
    for (conditional_body **p = &conditional_bodies; *p != NULL;) {
        if ((graph != NULL && (*p)->parent == graph) || (node != NULL && (*p)->node == node))
            conditional_unlink(p, &queue, &len, &cap);
        else
            p = &(*p)->next;
    }
    for (size_t i = 0; i < len; i++) {
        CUgraph body = queue[i];
        for (conditional_body **p = &conditional_bodies; *p != NULL;) {
            if ((*p)->parent == body)
                conditional_unlink(p, &queue, &len, &cap);
            else
                p = &(*p)->next;
        }
    }
    pthread_mutex_unlock(&conditional_mutex);
    /* The driver accepts memory nodes in a body, so their charge goes with the body. */
    for (size_t i = 0; i < len; i++) graph_release(queue[i]);
    free(queue);
}

/** Largest launch cost among a conditional node's bodies; IF and SWITCH run at most one body.
 * A WHILE node reruns its body until the condition is false. The number of runs is not
 * known at launch, so only one is charged and loops are undercharged. */
static int64_t graph_kernel_threads(CUgraph graph, int depth, graph_cost *top);

/** A copy of a conditional node's body graphs, to free; their number in *size. */
static CUgraph *conditional_graphs(CUgraphNode node, unsigned int *size) {
    CUgraph *bodies = NULL;
    *size = 0;
#if CUDA_VERSION >= 12030
    /* Drivers from 13.2 report a conditional node's bodies, so the list is only needed before that. */
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuGraphNodeGetParams) != NULL) {
        CUgraphNodeParams p;
        memset(&p, 0, sizeof(p));
        if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphNodeGetParams, node, &p) == CUDA_SUCCESS &&
            p.type == CU_GRAPH_NODE_TYPE_CONDITIONAL && p.conditional.phGraph_out != NULL) {
            bodies = malloc(p.conditional.size * sizeof(*bodies));
            if (bodies != NULL) {
                memcpy(bodies, p.conditional.phGraph_out, p.conditional.size * sizeof(*bodies));
                *size = p.conditional.size;
            }
            return bodies;
        }
    }
#endif
    pthread_mutex_lock(&conditional_mutex);
    for (conditional_body *c = conditional_bodies; c != NULL; c = c->next) {
        if (c->node != node) continue;
        bodies = malloc(c->size * sizeof(*bodies));
        if (bodies != NULL) {
            memcpy(bodies, c->bodies, c->size * sizeof(*bodies));
            *size = c->size;
        }
        break;
    }
    pthread_mutex_unlock(&conditional_mutex);
    return bodies;
}

static int64_t conditional_threads(CUgraphNode node, int depth) {
    unsigned int size;
    CUgraph *bodies = conditional_graphs(node, &size);
    int64_t most = 0;
    for (unsigned int i = 0; i < size; i++) {
        int64_t threads = graph_kernel_threads(bodies[i], depth + 1, NULL);
        if (threads > most) most = threads;
    }
    free(bodies);
    return most;
}

/* A device-side re-enable is invisible to cuGraphNodeGetEnabled. */
static int kernel_can_enable_itself(CUgraphNode node) {
#ifdef CU_KERNEL_NODE_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE
    CUkernelNodeAttrValue value;
    return CUDA_FIND_ENTRY(cuda_library_entry, cuGraphKernelNodeGetAttribute) == NULL ||
           CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphKernelNodeGetAttribute, node,
                              CU_KERNEL_NODE_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE, &value) != CUDA_SUCCESS ||
           value.deviceUpdatableKernelNode.deviceUpdatable;
#else
    /* A newer runtime driver can still run device-updatable kernels. */
    return 1;
#endif
}

/** Sum grid x block over the kernel nodes of a graph and its child graphs.
 * With top, the graph's own kernel and child-graph nodes are listed there one by one and the rest summed. */
static int64_t graph_kernel_threads(CUgraph graph, int depth, graph_cost *top) {
    size_t count = 0;
    if (depth > LAUNCH_COST_MAX_DEPTH) return 0;
    /* A driver without the node queries leaves the graph uncharged, as before. */
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuGraphGetNodes) == NULL ||
        CUDA_FIND_ENTRY(cuda_library_entry, cuGraphNodeGetType) == NULL ||
        CUDA_FIND_ENTRY(cuda_library_entry, cuGraphKernelNodeGetParams_v2) == NULL ||
        CUDA_FIND_ENTRY(cuda_library_entry, cuGraphChildGraphNodeGetGraph) == NULL)
        return 0;
    if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphGetNodes, graph, NULL, &count) != CUDA_SUCCESS)
        return 0;
    if (count == 0) return 0;
    CUgraphNode *nodes = malloc(count * sizeof(*nodes));
    if (nodes == NULL) return 0;
    size_t kernel_count = 0;
    int64_t total = 0;
    if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphGetNodes, graph, nodes, &count) == CUDA_SUCCESS) {
        for (size_t i = 0; i < count; i++) {
            CUgraphNodeType type;
            if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphNodeGetType, nodes[i], &type) != CUDA_SUCCESS) {
                kernel_count++;  /* an unidentified node might also be a kernel */
                continue;
            }
            if (type == CU_GRAPH_NODE_TYPE_KERNEL) {
                kernel_count++;
                CUDA_KERNEL_NODE_PARAMS p;
                if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphKernelNodeGetParams_v2, nodes[i], &p) !=
                    CUDA_SUCCESS)
                    continue;
                int64_t threads = kernel_threads(p.gridDimX, p.gridDimY, p.gridDimZ,
                                                 p.blockDimX, p.blockDimY, p.blockDimZ);
                total = saturating_add(total, threads);
                if (top != NULL) {
                    top->sole_kernel = nodes[i];
                    graph_cost_add(top, nodes[i], threads, kernel_can_enable_itself(nodes[i]));
                }
                continue;
#if CUDA_VERSION >= 12030
            } else if (type == CU_GRAPH_NODE_TYPE_CONDITIONAL) {
                int64_t threads = conditional_threads(nodes[i], depth);
                total = saturating_add(total, threads);
                if (top != NULL) top->rest = saturating_add(top->rest, threads);
#endif
            } else if (type == CU_GRAPH_NODE_TYPE_GRAPH) {
                CUgraph child;
                if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphChildGraphNodeGetGraph, nodes[i], &child) ==
                    CUDA_SUCCESS) {
                    int64_t threads = graph_kernel_threads(child, depth + 1, NULL);
                    total = saturating_add(total, threads);
                    if (top != NULL) graph_cost_add(top, nodes[i], threads, 0);
                }
            }
        }
    }
    free(nodes);
    if (top != NULL && kernel_count != 1) top->sole_kernel = NULL;
    return total;
}

/** Remember the launch cost of an executable graph, taking ownership of cost; zero is not stored. */
static void launch_cost_put(CUgraphExec exec, int64_t threads, graph_cost cost) {
    if (exec == NULL || threads <= 0) {
        free(cost.items);
        return;
    }
    pthread_mutex_lock(&launch_cost_mutex);
    size_t i = launch_cost_home(exec);
    for (size_t n = 0; n < LAUNCH_COST_SLOTS; n++, i = (i + 1) & (LAUNCH_COST_SLOTS - 1)) {
        /* Keep one slot empty so every probe, including the shift in launch_cost_drop, ends. */
        if (launch_costs[i].exec == NULL && launch_cost_used >= LAUNCH_COST_SLOTS - 1) break;
        if (launch_costs[i].exec == NULL || launch_costs[i].exec == exec) {
            if (launch_costs[i].exec == NULL) launch_cost_used++;
            free(launch_costs[i].cost.items);
            launch_costs[i].exec = exec;
            launch_costs[i].threads = threads;
            launch_costs[i].cost = cost;
            pthread_mutex_unlock(&launch_cost_mutex);
            return;
        }
    }
    if (!launch_cost_full_logged) {
        launch_cost_full_logged = 1;
        LOG_WARN("graph launch cost table full: graphs instantiated from now on are not rate limited");
    }
    pthread_mutex_unlock(&launch_cost_mutex);
    free(cost.items);
}

/** Launch cost of an executable graph, or 0 when none was recorded. */
static int64_t launch_cost_get(CUgraphExec exec) {
    int64_t threads = 0;
    pthread_mutex_lock(&launch_cost_mutex);
    size_t i = launch_cost_home(exec);
    for (size_t n = 0; n < LAUNCH_COST_SLOTS && launch_costs[i].exec != NULL;
         n++, i = (i + 1) & (LAUNCH_COST_SLOTS - 1)) {
        if (launch_costs[i].exec == exec) {
            threads = launch_costs[i].threads;
            break;
        }
    }
    pthread_mutex_unlock(&launch_cost_mutex);
    return threads;
}

/** Forget an executable graph, shifting later entries back to keep probe chains intact. */
static void launch_cost_drop(CUgraphExec exec) {
    pthread_mutex_lock(&launch_cost_mutex);
    size_t i = launch_cost_home(exec);
    size_t n = 0;
    for (; n < LAUNCH_COST_SLOTS && launch_costs[i].exec != NULL; n++, i = (i + 1) & (LAUNCH_COST_SLOTS - 1)) {
        if (launch_costs[i].exec == exec) break;
    }
    if (n == LAUNCH_COST_SLOTS || launch_costs[i].exec == NULL) {
        pthread_mutex_unlock(&launch_cost_mutex);
        return;
    }
    free(launch_costs[i].cost.items);
    size_t hole = i;
    for (size_t j = (hole + 1) & (LAUNCH_COST_SLOTS - 1); launch_costs[j].exec != NULL;
         j = (j + 1) & (LAUNCH_COST_SLOTS - 1)) {
        size_t home = launch_cost_home(launch_costs[j].exec);
        /* Move j into the hole unless its home lies cyclically in (hole, j]. */
        if (((j - home) & (LAUNCH_COST_SLOTS - 1)) >= ((j - hole) & (LAUNCH_COST_SLOTS - 1))) {
            launch_costs[hole] = launch_costs[j];
            hole = j;
        }
    }
    launch_costs[hole].exec = NULL;
    launch_costs[hole].threads = 0;
    launch_costs[hole].cost = (graph_cost){0};
    launch_cost_used--;
    pthread_mutex_unlock(&launch_cost_mutex);
}

/** After cuGraphExecUpdate, key the new costs by the nodes exec was instantiated with.
 * cuGraphExec*NodeSetParams keeps taking those nodes, not the ones of the update graph.
 * Nodes are paired by their position in cuGraphGetNodes, which matches the driver when both
 * graphs add their nodes in the same order. The driver pairs by edges, so if the order
 * differs the total stays right, but a later setter may replace another node's cost. */
static void launch_cost_keep_nodes(CUgraphExec exec, graph_cost *cost) {
    CUgraphNode new_kernel = cost->sole_kernel;
    cost->sole_kernel = NULL;
    pthread_mutex_lock(&launch_cost_mutex);
    size_t i = launch_cost_home(exec);
    for (size_t n = 0; n < LAUNCH_COST_SLOTS && launch_costs[i].exec != NULL;
         n++, i = (i + 1) & (LAUNCH_COST_SLOTS - 1)) {
        if (launch_costs[i].exec != exec) continue;
        const graph_cost *old = &launch_costs[i].cost;
        if (old->len == cost->len) {
            /* New items are still in enumeration order. */
            for (size_t j = 0; j < old->len; j++) {
                const node_cost *original = &old->items[j];
                node_cost *item = &cost->items[original->seq];
                if (item->node == new_kernel && original->node == old->sole_kernel)
                    cost->sole_kernel = original->node;
                item->node = original->node;
            }
        }
        break;
    }
    pthread_mutex_unlock(&launch_cost_mutex);
}

/** Store a new launch cost for exec, or forget it when the graph has no kernels. */
static void launch_cost_record(CUgraphExec exec, CUgraph graph, int updated) {
    graph_cost cost = {.updated = updated};
    int64_t threads = graph_kernel_threads(graph, 0, &cost);
    if (updated) launch_cost_keep_nodes(exec, &cost);
    if (threads > 0) {
        if (cost.len > 1) qsort(cost.items, cost.len, sizeof(*cost.items), node_cost_cmp);
        launch_cost_put(exec, threads, cost);
    } else {
        free(cost.items);
        launch_cost_drop(exec);
    }
}

/** Update either the launch size or the enabled state of a tracked node. */
static void launch_cost_update_node(CUgraphExec exec, CUgraphNode node, int64_t threads, const unsigned int *enabled) {
    pthread_mutex_lock(&launch_cost_mutex);
    size_t i = launch_cost_home(exec);
    for (size_t n = 0; n < LAUNCH_COST_SLOTS && launch_costs[i].exec != NULL;
         n++, i = (i + 1) & (LAUNCH_COST_SLOTS - 1)) {
        if (launch_costs[i].exec != exec) continue;
        graph_cost *c = &launch_costs[i].cost;
        node_cost key = {.node = node};
        node_cost *k = c->len ? bsearch(&key, c->items, c->len, sizeof(*c->items), node_cost_cmp) : NULL;
        if (k != NULL) {
            int64_t before = k->disabled ? 0 : k->threads;
            int64_t total = launch_costs[i].threads;
            if (enabled != NULL) {
                k->disabled = *enabled == 0 && !k->device_updatable &&
                              (!c->updated || node == c->sole_kernel);
            } else k->threads = threads;
            if (total == INT64_MAX)
                launch_costs[i].threads = graph_cost_total(c);
            else
                launch_costs[i].threads = saturating_add(total - before, k->disabled ? 0 : k->threads);
        }
        break;
    }
    pthread_mutex_unlock(&launch_cost_mutex);
}

static void launch_cost_set_node(CUgraphExec exec, CUgraphNode node, int64_t threads) {
    launch_cost_update_node(exec, node, threads, NULL);
}

/** Commit executable-graph tracking on success or discard it after native failure. */
static CUresult track_exec(CUresult res, graph_exec_state *state, CUgraph graph, CUgraphExec *phGraphExec) {
    if (res == CUDA_SUCCESS) {
        graph_exec_commit(state, *phGraphExec);
        launch_cost_record(*phGraphExec, graph, 0);
    } else {
        graph_exec_discard(state);
    }
    return res;
}

/* A kernel node's kernel: since CUDA 12, a library kernel in kern when func is NULL. */
#if CUDA_VERSION >= 12000
#define NODE_KERNEL(p) ((p)->func != NULL ? (p)->func : (CUfunction)(p)->kern)
#else
#define NODE_KERNEL(p) ((p)->func)
#endif

/* Stack reservations of one graph call, one per context its kernels run in. */
#define GRAPH_STACK_CTXS 8
typedef struct {
    int n;
    CUcontext ctx[GRAPH_STACK_CTXS];
    CUfunction f[GRAPH_STACK_CTXS];   /* the kernel needing the most local memory there */
    int local[GRAPH_STACK_CTXS];
    launch_stack_raise_t raise[GRAPH_STACK_CTXS];
} graph_stack_raise_t;

/* A kernel node's context: since CUDA 12 it can name one, else the current one. */
static CUcontext node_context(CUcontext ctx) {
    if (ctx == NULL && (CUDA_FIND_ENTRY(cuda_library_entry, cuCtxGetCurrent) == NULL ||
                        CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetCurrent, &ctx) != CUDA_SUCCESS))
        return NULL;
    return ctx;
}
#if CUDA_VERSION >= 12000
#define NODE_CONTEXT(p) node_context((p)->ctx)
#else
#define NODE_CONTEXT(p) node_context(NULL)
#endif

static void stack_need(graph_stack_raise_t *r, CUfunction f, CUcontext ctx) {
    int i = 0;
    while (i < r->n && r->ctx[i] != ctx) i++;
    if (ctx == NULL || i == GRAPH_STACK_CTXS) return;
    int local = launch_local_size(f, ctx);
    if (i == r->n) {
        if (local <= 0) return;
        r->n++;
        r->ctx[i] = ctx;
        r->local[i] = 0;
    }
    if (local > r->local[i]) {
        r->local[i] = local;
        r->f[i] = f;
    }
}

/** Per context, the kernel of graph, its child graphs or conditional bodies that needs the most local memory. */
static void graph_stack_kernels(CUgraph graph, int depth, graph_stack_raise_t *r) {
    size_t count = 0;
    if (depth > LAUNCH_COST_MAX_DEPTH ||
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphGetNodes, graph, NULL, &count) != CUDA_SUCCESS ||
        count == 0)
        return;
    CUgraphNode *nodes = malloc(count * sizeof(*nodes));
    if (nodes == NULL) return;
    if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphGetNodes, graph, nodes, &count) == CUDA_SUCCESS) {
        for (size_t i = 0; i < count; i++) {
            CUgraphNodeType type;
            CUDA_KERNEL_NODE_PARAMS p;
            CUgraph child;
            if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphNodeGetType, nodes[i], &type) != CUDA_SUCCESS)
                continue;
            if (type == CU_GRAPH_NODE_TYPE_KERNEL) {
                if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphKernelNodeGetParams_v2, nodes[i], &p) ==
                    CUDA_SUCCESS)
                    stack_need(r, NODE_KERNEL(&p), NODE_CONTEXT(&p));
#if CUDA_VERSION >= 12030
            } else if (type == CU_GRAPH_NODE_TYPE_CONDITIONAL) {
                unsigned int size;
                CUgraph *bodies = conditional_graphs(nodes[i], &size);
                for (unsigned int b = 0; b < size; b++) graph_stack_kernels(bodies[b], depth + 1, r);
                free(bodies);
#endif
            } else if (type == CU_GRAPH_NODE_TYPE_GRAPH &&
                       CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphChildGraphNodeGetGraph, nodes[i],
                                          &child) == CUDA_SUCCESS) {
                graph_stack_kernels(child, depth + 1, r);
            }
        }
    }
    free(nodes);
}

/** Keep or roll back the reservations after the native call returned res. */
static CUresult graph_finish_stack(const graph_stack_raise_t *r, CUresult res) {
    for (int i = 0; i < r->n; i++) launch_finish_local_memory(&r->raise[i], res);
    return res;
}

/** Reserve the gathered kernels' stack, each in its context; none stays if one is refused. */
static CUresult reserve_stack_needs(graph_stack_raise_t *r) {
    int n = r->n;
    for (r->n = 0; r->n < n; r->n++) {
        CUresult res = launch_reserve_local_memory_in(r->f[r->n], r->ctx[r->n], &r->raise[r->n]);
        if (res != CUDA_SUCCESS) return graph_finish_stack(r, res);
    }
    return CUDA_SUCCESS;
}

/** The driver raises the stack for a graph's kernels when it instantiates the graph:
 * raise it first, charged, as a direct launch of the largest of them in each context would. */
static CUresult graph_reserve_stack(CUgraph graph, graph_stack_raise_t *r) {
    r->n = 0;
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuGraphGetNodes) == NULL ||
        CUDA_FIND_ENTRY(cuda_library_entry, cuGraphNodeGetType) == NULL ||
        CUDA_FIND_ENTRY(cuda_library_entry, cuGraphKernelNodeGetParams_v2) == NULL ||
        CUDA_FIND_ENTRY(cuda_library_entry, cuGraphChildGraphNodeGetGraph) == NULL)
        return CUDA_SUCCESS;
    graph_stack_kernels(graph, 0, r);
    return reserve_stack_needs(r);
}

/** The same for one kernel set on an instantiated graph. */
static CUresult node_reserve_stack(CUfunction f, CUcontext ctx, graph_stack_raise_t *r) {
    r->n = 0;
    if (f != NULL) stack_need(r, f, ctx);
    return reserve_stack_needs(r);
}

/** Prepare graph-accounting state before native graph instantiation. */
static CUresult instantiate_graph(cuda_sym_t instantiate, CUgraphExec *phGraphExec, CUgraph hGraph,
                                  CUgraphNode *phErrorNode, char *logBuffer, size_t bufferSize) {
    if (instantiate == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    graph_exec_state *state;
    graph_stack_raise_t raise;
    CUresult res = graph_reserve_stack(hGraph, &raise);
    if (res != CUDA_SUCCESS) return res;
    module_graph_enter_whole_load();
    res = graph_exec_prepare(hGraph, &state);
    if (res != CUDA_SUCCESS) {
        module_graph_leave();
        return graph_finish_stack(&raise, res);
    }
    res = instantiate(phGraphExec, hGraph, phErrorNode, logBuffer, bufferSize);
    res = track_exec(res, state, hGraph, phGraphExec);
    module_graph_leave();
    return graph_finish_stack(&raise, res);
}

CUresult cuGraphInstantiate(CUgraphExec *phGraphExec, CUgraph hGraph, CUgraphNode *phErrorNode,
                            char *logBuffer, size_t bufferSize) {
    return instantiate_graph((cuda_sym_t)CUDA_FIND_ENTRY(cuda_library_entry, cuGraphInstantiate),
                             phGraphExec, hGraph, phErrorNode, logBuffer, bufferSize);
}

/* CUDA 11 headers map cuGraphInstantiate to this export. */
CUresult cuGraphInstantiate_v2(CUgraphExec *phGraphExec, CUgraph hGraph, CUgraphNode *phErrorNode,
                               char *logBuffer, size_t bufferSize) {
    return instantiate_graph((cuda_sym_t)CUDA_FIND_ENTRY(cuda_library_entry, cuGraphInstantiate_v2),
                             phGraphExec, hGraph, phErrorNode, logBuffer, bufferSize);
}

/** Prepare graph-accounting state before instantiating a graph with flags. */
CUresult cuGraphInstantiateWithFlags(CUgraphExec *phGraphExec, CUgraph hGraph, unsigned long long flags) {
    LOG_DEBUG("cuGraphInstantiateWithFlags");
    graph_exec_state *state;
    graph_stack_raise_t raise;
    CUresult res = graph_reserve_stack(hGraph, &raise);
    if (res != CUDA_SUCCESS) return res;
    module_graph_enter_whole_load();
    res = graph_exec_prepare(hGraph, &state);
    if (res != CUDA_SUCCESS) {
        module_graph_leave();
        return graph_finish_stack(&raise, res);
    }
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphInstantiateWithFlags, phGraphExec,
                                      hGraph, flags);
    res = track_exec(res, state, hGraph, phGraphExec);
    module_graph_leave();
    return graph_finish_stack(&raise, res);
}

/** Instantiate a graph with parameters and reserve quota for any requested upload. */
static CUresult instantiate_with_params(cuda_sym_t instantiate, CUgraphExec *exec, CUgraph graph,
                                        CUDA_GRAPH_INSTANTIATE_PARAMS *params, int per_thread) {
    if (instantiate == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    graph_exec_state *state;
    graph_stack_raise_t raise;
    CUresult res = graph_reserve_stack(graph, &raise);
    if (res != CUDA_SUCCESS) return res;
    module_graph_enter_whole_load();
    res = graph_exec_prepare(graph, &state);
    if (res != CUDA_SUCCESS) {
        module_graph_leave();
        return graph_finish_stack(&raise, res);
    }
    int upload = params != NULL && (params->flags & CUDA_GRAPH_INSTANTIATE_FLAG_UPLOAD);
    CUstream stream = upload ? params->hUploadStream : NULL;
    if (per_thread && stream == NULL) stream = CU_STREAM_PER_THREAD;
    if (upload) {
        res = graph_exec_reserve(state, stream, 1);
        if (res != CUDA_SUCCESS) {
            graph_exec_discard(state);
            module_graph_leave();
            return graph_finish_stack(&raise, res);
        }
    }
    res = instantiate(exec, graph, params);
    if (upload) graph_exec_end(state, stream, res);
    res = track_exec(res, state, graph, exec);
    module_graph_leave();
    return graph_finish_stack(&raise, res);
}

CUresult cuGraphInstantiateWithParams(CUgraphExec *exec, CUgraph graph,
                                      CUDA_GRAPH_INSTANTIATE_PARAMS *params) {
    return instantiate_with_params((cuda_sym_t)CUDA_FIND_ENTRY(cuda_library_entry,
        cuGraphInstantiateWithParams), exec, graph, params, 0);
}


/** Reserve graph quota before native launch or upload and finalize the submission. */
static CUresult submit_graph(cuda_sym_t submit, CUgraphExec exec, CUstream stream, int per_thread, int upload) {
    graph_exec_state *state;
    CUstream accounting_stream = per_thread && stream == NULL ? CU_STREAM_PER_THREAD : stream;
    if (!upload) {
        /* Charge the whole graph to the launch stream's device, even for
         * graphs with nodes on several devices. */
        ENSURE_RUNNING();
        pre_launch_kernel();
        if (pidfound == 1) {
            int64_t threads = launch_cost_get(exec);
            if (threads > 0) rate_limiter(threads, 1, accounting_stream);
        }
    }
    /* An upload places memory in no pool. */
    module_graph_enter_whole_load();
    CUresult res = graph_exec_begin(exec, accounting_stream, upload, &state);
    if (res != CUDA_SUCCESS) {
        module_graph_leave();
        return res;
    }
    res = submit(exec, stream);
    graph_exec_end(state, accounting_stream, res);
    module_graph_leave();
    return res;
}

CUresult cuGraphUpload(CUgraphExec hGraphExec, CUstream hStream) {
    return submit_graph((cuda_sym_t)CUDA_FIND_ENTRY(cuda_library_entry, cuGraphUpload), hGraphExec, hStream, 0, 1);
}


CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream) {
    return submit_graph((cuda_sym_t)CUDA_FIND_ENTRY(cuda_library_entry, cuGraphLaunch), hGraphExec, hStream, 0, 0);
}

/* Pools cannot be read during a global capture. */
static void capture_begin_enter(CUstreamCaptureMode mode) {
    if (mode == CU_STREAM_CAPTURE_MODE_GLOBAL) {
        module_graph_enter_whole_load();
    }
    pthread_mutex_lock(&mutex);
}

static void capture_begin_leave(CUstreamCaptureMode mode) {
    pthread_mutex_unlock(&mutex);
    if (mode == CU_STREAM_CAPTURE_MODE_GLOBAL) {
        module_graph_leave();
    }
}

/** Preserve the original one-argument capture ABI while protecting allocation admission. */
CUresult cuStreamBeginCapture(CUstream stream) {
    uint64_t token;
    capture_begin_enter(CU_STREAM_CAPTURE_MODE_GLOBAL);
    CUresult res = graph_capture_prepare(stream, CU_STREAM_CAPTURE_MODE_GLOBAL, &token);
    if (res == CUDA_SUCCESS) {
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuStreamBeginCapture, stream);
        graph_capture_started(token, res);
    }
    capture_begin_leave(CU_STREAM_CAPTURE_MODE_GLOBAL);
    return res;
}

/** Begin an original-ABI capture with per-thread default-stream semantics. */
CUresult cuStreamBeginCapture_ptsz(CUstream stream) {
    return cuStreamBeginCapture(stream == NULL ? CU_STREAM_PER_THREAD : stream);
}


/** Register capture protection before starting the native stream capture. */
static CUresult begin_capture(cuda_sym_t begin, CUstream stream, CUstreamCaptureMode mode, int per_thread) {
    capture_begin_enter(mode);
    uint64_t token;
    CUstream accounting_stream = per_thread && stream == NULL ? CU_STREAM_PER_THREAD : stream;
    CUresult res = graph_capture_prepare(accounting_stream, mode, &token);
    if (res != CUDA_SUCCESS) {
        capture_begin_leave(mode);
        return res;
    }
    res = begin(stream, mode);
    graph_capture_started(token, res);
    capture_begin_leave(mode);
    return res;
}

CUresult cuStreamBeginCapture_v2(CUstream stream, CUstreamCaptureMode mode) {
    return begin_capture((cuda_sym_t)CUDA_FIND_ENTRY(cuda_library_entry, cuStreamBeginCapture_v2), stream, mode, 0);
}

/** Track a capture into an existing graph like any other capture, so its end settles the charges. */
CUresult cuStreamBeginCaptureToGraph(CUstream stream, CUgraph graph, const CUgraphNode *deps,
                                     const CUgraphEdgeData *data, size_t count, CUstreamCaptureMode mode) {
    capture_begin_enter(mode);
    uint64_t token;
    CUresult res = graph_capture_prepare(stream, mode, &token);
    if (res == CUDA_SUCCESS) {
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuStreamBeginCaptureToGraph, stream, graph, deps, data,
                                 count, mode);
        graph_capture_started(token, res);
    }
    capture_begin_leave(mode);
    return res;
}


/** Release capture protection and finalize charges once native capture terminates. */
static CUresult end_capture(cuda_sym_t end, CUstream stream, CUgraph *graph, int per_thread) {
    module_graph_enter();
    pthread_mutex_lock(&mutex);
    CUstream accounting_stream = per_thread && stream == NULL ? CU_STREAM_PER_THREAD : stream;
    cuuint64_t id;
    uint64_t token;
    CUresult lookup = graph_capture_resolve(accounting_stream, &id, &token);
    if (lookup != CUDA_SUCCESS) {
        pthread_mutex_unlock(&mutex);
        module_graph_leave();
        return lookup;
    }
    CUresult res = end(stream, graph);
    CUstreamCaptureStatus cap;
    cuuint64_t current_id;
    CUgraph current_graph;
    /* An invalidated capture terminates even if its follow-up status query fails. */
    int ended = res == CUDA_SUCCESS || res == CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    if (!ended && graph_capture_info(accounting_stream, &cap, &current_id, &current_graph) == CUDA_SUCCESS)
        ended = cap == CU_STREAM_CAPTURE_STATUS_NONE || (id != 0 && current_id != 0 && id != current_id);
    if (ended) {
        graph_capture_finish(token);
        graph_capture_end(id, res == CUDA_SUCCESS && graph != NULL ? *graph : NULL);
    }
    pthread_mutex_unlock(&mutex);
    module_graph_leave();
    return res;
}

CUresult cuStreamEndCapture(CUstream stream, CUgraph *graph) {
    return end_capture((cuda_sym_t)CUDA_FIND_ENTRY(cuda_library_entry, cuStreamEndCapture), stream, graph, 0);
}


CUresult cuGraphExecDestroy(CUgraphExec hGraphExec) {
	LOG_DEBUG("cuGraphExecDestroy");
    /* Frees the graph's upload, which no pool reports. */
    module_graph_enter_whole_load();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphExecDestroy, hGraphExec);
    if (res == CUDA_SUCCESS) {
        graph_exec_destroyed(hGraphExec);
        launch_cost_drop(hGraphExec);
    }
    module_graph_leave();
    return res;
}

/** Prepare allocation accounting for the graph an executable graph is updated from. */
static CUresult exec_update_begin(CUgraph graph, graph_exec_state **state) {
    module_graph_enter_whole_load();
    CUresult res = graph_exec_prepare(graph, state);
    if (res != CUDA_SUCCESS) module_graph_leave();
    return res;
}

/* After an update the executable graph runs the memory nodes of the new graph,
 * so its accounting moves to them; launches still pending keep their charge. */
static CUresult exec_update_end(CUresult res, CUgraphExec exec, CUgraph graph, graph_exec_state *state) {
    if (res == CUDA_SUCCESS) {
        graph_exec_updated(state, exec);
        launch_cost_record(exec, graph, 1);
    } else {
        graph_exec_discard(state);
    }
    module_graph_leave();
    return res;
}

/** Recharge an executable graph after its topology or parameters were replaced. */
CUresult cuGraphExecUpdate_v2(CUgraphExec hGraphExec, CUgraph hGraph, CUgraphExecUpdateResultInfo *resultInfo) {
    LOG_DEBUG("cuGraphExecUpdate_v2");
    /* Drivers before 12.0 only export the legacy signature, which takes different arguments. */
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuGraphExecUpdate_v2) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    graph_exec_state *state;
    graph_stack_raise_t raise;
    CUresult res = graph_reserve_stack(hGraph, &raise);
    if (res != CUDA_SUCCESS) return res;
    res = exec_update_begin(hGraph, &state);
    if (res != CUDA_SUCCESS) return graph_finish_stack(&raise, res);
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphExecUpdate_v2, hGraphExec, hGraph, resultInfo);
    return graph_finish_stack(&raise, exec_update_end(res, hGraphExec, hGraph, state));
}

/** Recharge an executable graph updated through the pre-12.0 signature. */
CUresult cuGraphExecUpdate(CUgraphExec hGraphExec, CUgraph hGraph, CUgraphNode *hErrorNode_out,
                           CUgraphExecUpdateResult *updateResult_out) {
    LOG_DEBUG("cuGraphExecUpdate");
    graph_exec_state *state;
    graph_stack_raise_t raise;
    CUresult res = graph_reserve_stack(hGraph, &raise);
    if (res != CUDA_SUCCESS) return res;
    res = exec_update_begin(hGraph, &state);
    if (res != CUDA_SUCCESS) return graph_finish_stack(&raise, res);
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphExecUpdate, hGraphExec, hGraph, hErrorNode_out,
                             updateResult_out);
    return graph_finish_stack(&raise, exec_update_end(res, hGraphExec, hGraph, state));
}

/** Disabled kernel nodes have no launch cost until the application enables them again. */
CUresult cuGraphNodeSetEnabled(CUgraphExec hGraphExec, CUgraphNode hNode, unsigned int isEnabled) {
    LOG_DEBUG("cuGraphNodeSetEnabled");
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuGraphNodeSetEnabled) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphNodeSetEnabled, hGraphExec, hNode, isEnabled);
    if (res == CUDA_SUCCESS) launch_cost_update_node(hGraphExec, hNode, 0, &isEnabled);
    return res;
}

/** Recharge one kernel node of an executable graph after its launch size changed. */
CUresult cuGraphExecKernelNodeSetParams_v2(CUgraphExec hGraphExec, CUgraphNode hNode,
                                           const CUDA_KERNEL_NODE_PARAMS *nodeParams) {
    LOG_DEBUG("cuGraphExecKernelNodeSetParams_v2");
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuGraphExecKernelNodeSetParams_v2) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    /* The driver raises the stack for the new kernel here. */
    graph_stack_raise_t raise;
    CUresult res = nodeParams != NULL ? node_reserve_stack(NODE_KERNEL(nodeParams), NODE_CONTEXT(nodeParams), &raise)
                                      : node_reserve_stack(NULL, NULL, &raise);
    if (res != CUDA_SUCCESS) return res;
    res = graph_finish_stack(&raise, CUDA_OVERRIDE_CALL(cuda_library_entry,
        cuGraphExecKernelNodeSetParams_v2, hGraphExec, hNode, nodeParams));
    if (res == CUDA_SUCCESS)
        launch_cost_set_node(hGraphExec, hNode, kernel_threads(nodeParams->gridDimX, nodeParams->gridDimY,
            nodeParams->gridDimZ, nodeParams->blockDimX, nodeParams->blockDimY, nodeParams->blockDimZ));
    return res;
}

/** Recharge one kernel node through the pre-12.0 signature. */
CUresult cuGraphExecKernelNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode,
                                        const CUDA_KERNEL_NODE_PARAMS_v1 *nodeParams) {
    LOG_DEBUG("cuGraphExecKernelNodeSetParams");
    graph_stack_raise_t raise;
    CUresult res = node_reserve_stack(nodeParams != NULL ? nodeParams->func : NULL, node_context(NULL), &raise);
    if (res != CUDA_SUCCESS) return res;
    res = graph_finish_stack(&raise, CUDA_OVERRIDE_CALL(cuda_library_entry,
        cuGraphExecKernelNodeSetParams, hGraphExec, hNode, nodeParams));
    if (res == CUDA_SUCCESS)
        launch_cost_set_node(hGraphExec, hNode, kernel_threads(nodeParams->gridDimX, nodeParams->gridDimY,
            nodeParams->gridDimZ, nodeParams->blockDimX, nodeParams->blockDimY, nodeParams->blockDimZ));
    return res;
}

/** Recharge a kernel or child-graph node changed through the generic node setter. */
CUresult cuGraphExecNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode, CUgraphNodeParams *nodeParams) {
    LOG_DEBUG("cuGraphExecNodeSetParams");
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuGraphExecNodeSetParams) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    graph_stack_raise_t raise;
    int kernel = nodeParams != NULL && nodeParams->type == CU_GRAPH_NODE_TYPE_KERNEL;
    CUresult res = nodeParams != NULL && nodeParams->type == CU_GRAPH_NODE_TYPE_GRAPH
        ? graph_reserve_stack(nodeParams->graph.graph, &raise)
        : kernel ? node_reserve_stack(NODE_KERNEL(&nodeParams->kernel), NODE_CONTEXT(&nodeParams->kernel), &raise)
                 : node_reserve_stack(NULL, NULL, &raise);
    if (res != CUDA_SUCCESS) return res;
    res = graph_finish_stack(&raise, CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphExecNodeSetParams,
                                                                hGraphExec, hNode, nodeParams));
    if (res != CUDA_SUCCESS) return res;
    if (nodeParams->type == CU_GRAPH_NODE_TYPE_KERNEL) {
        const CUDA_KERNEL_NODE_PARAMS_v3 *k = &nodeParams->kernel;
        launch_cost_set_node(hGraphExec, hNode, kernel_threads(k->gridDimX, k->gridDimY, k->gridDimZ,
                                                               k->blockDimX, k->blockDimY, k->blockDimZ));
    } else if (nodeParams->type == CU_GRAPH_NODE_TYPE_GRAPH) {
        launch_cost_set_node(hGraphExec, hNode, graph_kernel_threads(nodeParams->graph.graph, 1, NULL));
    }
    return res;
}

/** Recharge a child-graph node whose graph was replaced. */
CUresult cuGraphExecChildGraphNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode, CUgraph childGraph) {
    LOG_DEBUG("cuGraphExecChildGraphNodeSetParams");
    graph_stack_raise_t raise;
    CUresult res = graph_reserve_stack(childGraph, &raise);
    if (res != CUDA_SUCCESS) return res;
    res = graph_finish_stack(&raise, CUDA_OVERRIDE_CALL(cuda_library_entry,
        cuGraphExecChildGraphNodeSetParams, hGraphExec, hNode, childGraph));
    if (res == CUDA_SUCCESS) launch_cost_set_node(hGraphExec, hNode, graph_kernel_threads(childGraph, 1, NULL));
    return res;
}

CUresult cuGraphDestroy(CUgraph hGraph) {
    LOG_DEBUG("cuGraphDestroy");
    module_graph_enter();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphDestroy, hGraph);
    if (res == CUDA_SUCCESS) {
        graph_release(hGraph);
        conditional_forget(hGraph, NULL);
    }
    module_graph_leave();
    return res;
}

/** Trim supported native graph pools and refresh retained-pool accounting on success. */
CUresult cuDeviceGraphMemTrim(CUdevice device) {
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGraphMemTrim) == NULL)
        return CUDA_ERROR_NOT_SUPPORTED;
    memory_op_enter();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGraphMemTrim, device);
    if (res == CUDA_SUCCESS) graph_pool_trimmed();
    memory_op_leave();
    return res;
}

/** Launch through the accounting hook with per-thread NULL-stream semantics. */
CUresult cuGraphLaunch_ptsz(CUgraphExec exec, CUstream stream) {
    return cuGraphLaunch(exec, stream == NULL ? CU_STREAM_PER_THREAD : stream);
}


/** Upload through the accounting hook with per-thread NULL-stream semantics. */
CUresult cuGraphUpload_ptsz(CUgraphExec exec, CUstream stream) {
    return cuGraphUpload(exec, stream == NULL ? CU_STREAM_PER_THREAD : stream);
}


/** Begin capture with per-thread NULL-stream semantics. */
CUresult cuStreamBeginCapture_v2_ptsz(CUstream stream, CUstreamCaptureMode mode) {
    return cuStreamBeginCapture_v2(stream == NULL ? CU_STREAM_PER_THREAD : stream, mode);
}

/** Begin a capture into an existing graph with per-thread NULL-stream semantics. */
CUresult cuStreamBeginCaptureToGraph_ptsz(CUstream stream, CUgraph graph, const CUgraphNode *deps,
                                          const CUgraphEdgeData *data, size_t count, CUstreamCaptureMode mode) {
    return cuStreamBeginCaptureToGraph(stream == NULL ? CU_STREAM_PER_THREAD : stream, graph, deps, data,
                                       count, mode);
}


/** End capture with per-thread NULL-stream semantics. */
CUresult cuStreamEndCapture_ptsz(CUstream stream, CUgraph *graph) {
    return cuStreamEndCapture(stream == NULL ? CU_STREAM_PER_THREAD : stream, graph);
}


/** Reserve per-thread upload demand before native parameter-based instantiation. */
CUresult cuGraphInstantiateWithParams_ptsz(CUgraphExec *exec, CUgraph graph,
                                          CUDA_GRAPH_INSTANTIATE_PARAMS *params) {
    return instantiate_with_params((cuda_sym_t)CUDA_FIND_ENTRY(cuda_library_entry,
        cuGraphInstantiateWithParams_ptsz), exec, graph, params, 1);
}
