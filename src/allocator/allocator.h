#include <stdio.h>
#include <cuda.h>
#include <assert.h>
#include <memory.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <errno.h>
#include <stdint.h>
#include <stdlib.h>

struct allocated_device_memory_struct{
    CUdeviceptr address;
    size_t length;
    CUdevice dev;
    /* The context whose teardown frees it, and its generation. NULL when
     * teardown does not free it (VMM handles, stream-ordered memory). */
    CUcontext ctx;
    cuuint64_t ctx_id;
    CUmemoryPool pool;
};
typedef struct allocated_device_memory_struct allocated_device_memory;

struct allocated_list_entry_struct{
    allocated_device_memory *entry;
    struct allocated_list_entry_struct *next,*prev;
    /* Next entry in the same address index bucket, oldest first. */
    struct allocated_list_entry_struct *bucket_next;
    /* Nonzero only while cuMemFree is outside the allocator lock. */
    uint64_t free_id;
};
typedef struct allocated_list_entry_struct allocated_list_entry;

struct allocated_list_struct{
    allocated_list_entry *head;
    allocated_list_entry *tail;
    size_t length;
    size_t limit;
    /* Address index over every entry, so a free does not walk the list.
     * NULL until the first LIST_ADD, or while it cannot be allocated: lookups
     * then walk the list. bucket_count is a power of two. */
    allocated_list_entry **buckets;
    size_t bucket_count;
};
typedef struct allocated_list_struct allocated_list;

/*
 * The driver packs device allocations of up to 1 MiB together, but gives a
 * larger one whole 2 MiB pages of its own: 1 MiB + 1 byte takes 2 MiB and
 * 4 MiB + 1 byte takes 6 MiB. device_alloc_charge is what such an
 * allocation takes, so that is what counts against the limit.
 */
#define DEVICE_PAGE_SIZE ((size_t)2 << 20)
#define DEVICE_PAGE_MIN_ALLOC ((size_t)1 << 20)

static inline size_t device_alloc_charge(size_t size) {
    if (size <= DEVICE_PAGE_MIN_ALLOC || size > SIZE_MAX - (DEVICE_PAGE_SIZE - 1)) {
        return size;
    }
    return (size + DEVICE_PAGE_SIZE - 1) & ~(DEVICE_PAGE_SIZE - 1);
}

#define ALLOCATED_LIST_MIN_BUCKETS 64

static inline size_t allocated_list_bucket(size_t bucket_count, CUdeviceptr address) {
    uint64_t h = address;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h & (bucket_count - 1);
}

/* Rebuilds the index with at least `want` buckets. Entries keep list order in
 * each bucket. Returns 0 on success; on failure the old index is kept. */
static inline int allocated_list_index_rebuild(allocated_list *list, size_t want) {
    size_t count = ALLOCATED_LIST_MIN_BUCKETS;
    allocated_list_entry **buckets;
    allocated_list_entry *e;

    while (count < want) {
        count <<= 1;
    }
    buckets = calloc(count, sizeof(*buckets));
    if (buckets == NULL) {
        return -1;
    }
    /* Walk from the tail and push to the front: oldest first per bucket. */
    for (e = list->tail; e != NULL; e = e->prev) {
        size_t b = allocated_list_bucket(count, e->entry->address);
        e->bucket_next = buckets[b];
        buckets[b] = e;
    }
    free(list->buckets);
    list->buckets = buckets;
    list->bucket_count = count;
    return 0;
}

/* Indexes e, already linked at the tail of list. */
static inline void allocated_list_index_add(allocated_list *list, allocated_list_entry *e) {
    allocated_list_entry **slot;

    e->bucket_next = NULL;
    if (list->buckets == NULL || list->length > list->bucket_count) {
        if (allocated_list_index_rebuild(list, list->length) == 0) {
            return;
        }
        if (list->buckets == NULL) {
            /* No index: lookups walk the list. */
            return;
        }
    }
    slot = &list->buckets[allocated_list_bucket(list->bucket_count, e->entry->address)];
    while (*slot != NULL) {
        slot = &(*slot)->bucket_next;
    }
    *slot = e;
}

static inline void allocated_list_index_remove(allocated_list *list, allocated_list_entry *e) {
    allocated_list_entry **slot;

    if (list->buckets == NULL) {
        return;
    }
    slot = &list->buckets[allocated_list_bucket(list->bucket_count, e->entry->address)];
    while (*slot != NULL && *slot != e) {
        slot = &(*slot)->bucket_next;
    }
    if (*slot == e) {
        *slot = e->bucket_next;
    }
    e->bucket_next = NULL;
}

static inline allocated_list_entry *allocated_list_find_by_free_id(
    allocated_list *list, CUdeviceptr address, uint64_t free_id) {
    allocated_list_entry *e;

    if (list->buckets == NULL) {
        for (e = list->head; e != NULL; e = e->next) {
            if (e->entry->address == address && e->free_id == free_id) {
                return e;
            }
        }
        return NULL;
    }
    for (e = list->buckets[allocated_list_bucket(list->bucket_count, address)];
         e != NULL; e = e->bucket_next) {
        if (e->entry->address == address && e->free_id == free_id) {
            return e;
        }
    }
    return NULL;
}

/* The oldest entry for this address that is not already being freed. */
static inline allocated_list_entry *allocated_list_find(allocated_list *list, CUdeviceptr address) {
    return allocated_list_find_by_free_id(list, address, 0);
}

extern allocated_list *device_overallocated;
extern allocated_list *device_allocasync;
extern pthread_mutex_t mutex;

#define LIST_INIT(list) {   \
    list->head=NULL;         \
    list->tail=NULL;         \
    list->length=0;          \
    list->limit=0;           \
    list->buckets = NULL;    \
    list->bucket_count = 0;  \
    }

#define QUIT_WITH_ERROR(__message) {    \
    LOG_ERROR("%s\n",#__message);  \
    return -1;                          \
}

#define LIST_REMOVE(list,val) {             \
    allocated_list_index_remove(list, val); \
    if (val->prev!=NULL)                    \
        val->prev->next=val->next;          \
    if (val->next!=NULL)                    \
        val->next->prev=val->prev;          \
    if (val == list->tail)                  \
        list->tail = val->prev;             \
    if (val == list->head)                  \
        list->head = val->next;             \
    free(val->entry);                       \
    free(val);                              \
    list->length--;                         \
}   

#define INIT_ALLOCATED_LIST_ENTRY(__list_entry, __address, __size, __dev) {    \
    __list_entry = malloc(sizeof(allocated_list_entry));                       \
    if (__list_entry == NULL) QUIT_WITH_ERROR("malloc failed");                \
    __list_entry->entry = malloc(sizeof(allocated_device_memory));             \
    if (__list_entry->entry == NULL) {                                         \
        free(__list_entry);                                                    \
        __list_entry = NULL;                                                   \
        QUIT_WITH_ERROR("malloc failed");                                      \
    }                                                                          \
    __list_entry->entry->address=__address;                                    \
    __list_entry->entry->length=__size;                                        \
    __list_entry->entry->dev = __dev;                                          \
    __list_entry->entry->ctx = NULL;                                           \
    __list_entry->entry->ctx_id = 0;                                           \
    __list_entry->entry->pool = NULL;                                          \
    __list_entry->next=NULL;                                                   \
    __list_entry->prev=NULL;                                                   \
    __list_entry->bucket_next = NULL;                                          \
    __list_entry->free_id = 0;                                                 \
}

#define LIST_ADD(list,__entry) { \
    if (list->head == NULL) {    \
        list->head = __entry;    \
        list->tail = __entry;    \
        list->length=1;          \
    }else{                      \
        __entry->prev = list->tail; \
        list->tail->next=__entry;   \
        list->tail = __entry;       \
        list->length++;             \
    }                               \
    allocated_list_index_add(list, __entry); \
}                                   


// Checks if oom
int oom_check(const int dev,size_t addon);

/* Cross-process check-and-reserve under lock_shrreg.
 * Returns 0 on success, CUDA_ERROR_OUT_OF_MEMORY if the limit would be exceeded.
 * On success, size is already accounted in shared usage; call
 * release_device_memory() if the subsequent CUDA alloc fails. */
int reserve_device_memory(CUdevice dev, size_t size);
void release_device_memory(CUdevice dev, size_t size);
CUresult reserve_module_memory(CUdevice dev, size_t size);
void release_module_memory(CUdevice dev, size_t size);
void memory_op_enter(void);
void memory_op_leave(void);
/* Called by reserve_device_memory() after a failed check, before retrying. */
void allocator_set_reclaim_hook(void (*hook)(void));
void memory_sampling_enter(void);
void memory_sampling_leave(void);
void module_graph_enter(void);
void module_graph_leave(void);
void module_graph_enter_whole_load(void);
void module_graph_enter_launch(void);
void module_graph_quiesce_enter(void);
void module_graph_quiesce_leave(void);
/* Returns whether a launch was in the driver since the last call. */
int module_graph_build(int on);
void module_graph_load_open(int open);
int pool_memory_snapshot(CUdevice dev, int64_t *backing, int64_t *charged);
void allocator_no_cancel_enter(void);
void allocator_no_cancel_leave(void);

void module_load_lock(void);
void module_load_unlock(void);
CUresult module_admit_loaded(CUmodule handle, CUcontext ctx, cuuint64_t ctx_id,
                             CUdevice dev, size_t size);
/* A record for module_charge_resident, reserved before the driver places
 * anything so the charge can always be refunded. */
void *module_record_reserve(void);
void module_record_discard(void *record);
/* Charge memory the driver has already placed, even past the limit.
 * Consumes record. */
void module_charge_resident(CUmodule handle, CUcontext ctx, cuuint64_t ctx_id,
                            CUdevice dev, size_t size, void *record);
/* Admit an eager library load, which the driver places in every context of
 * the device: the charge is split among them (src/allocator/allocator.c). */
CUresult module_admit_library_load(CUmodule handle, CUcontext ctx, cuuint64_t ctx_id,
                                   CUdevice dev, size_t size);
CUresult module_charge_library_resident(CUmodule handle, CUcontext ctx, cuuint64_t ctx_id,
                                        CUdevice dev, size_t size);
void module_release_unloaded(CUmodule handle);
/* A placement whose post-call sample failed, charged by the next sample on
 * its device; resolve returns what it charged (src/allocator/allocator.c). */
void module_pending_set(CUdevice dev, CUmodule handle, const void *kernel, CUcontext ctx,
                        cuuint64_t ctx_id, int every_context, int64_t before, void *record);
size_t module_pending_resolve(CUdevice dev, int64_t now);
/* Whether the driver loads modules eagerly (src/cuda/event.c). */
int module_eager_loading(void);
typedef struct {
    CUdevice dev;
    CUcontext ctx;
    cuuint64_t id;
} module_live_ctx_t;
size_t module_live_contexts(CUdevice skip, module_live_ctx_t *out, size_t max);
/* Eager libraries are placed in contexts created after them too. */
int module_context_reserve(CUdevice dev, void **records);
void module_context_unreserve(void *records);
void module_context_placed(CUcontext ctx, cuuint64_t id, CUdevice dev, void *records);
/* CUlibrary kernels: first use per context is when lazy loading places them. */
int module_kernel_register(const void *kernel, const void *library);
int module_kernels_tracked(void);
uint64_t module_kernel_generation(void);
int module_kernel_unused(const void *kernel, CUcontext ctx, const void **library);
void module_kernel_mark_used(const void *kernel, CUcontext ctx);
void module_kernel_mark_pending(const void *kernel, CUcontext ctx);
void module_library_unloaded(const void *library);
/* Around a graph instantiate or exec destroy: charge what the device holds
 * for executable graphs (src/cuda/event.c). */
void graph_memory_begin(void);
int graph_memory_end(CUresult res, CUgraphExec exec);
/* Runs call; if it is the first use of a library kernel in the current
 * context, charges what the driver places for it (src/cuda/event.c). */
CUresult module_kernel_first_use(const void *kernel, CUstream stream,
                                 CUresult (*call)(void *), void *arg);
/* Before a launch, raises the stack limit to what the kernel needs through
 * cuCtxSetLimit, so the local memory the driver would add is charged
 * (src/cuda/event.c). A launch the driver refuses before it touches the
 * stack (geo past the device or kernel limits) is left to the driver. raise
 * records a raise, so launch_finish_local_memory can put the old limit back
 * when the launch fails. */
typedef struct {
    unsigned int grid[3];
    unsigned int block[3];
    unsigned int shared;  /* dynamic shared memory, bytes */
    int cooperative;      /* cuLaunchCooperativeKernel */
    /* cuLaunchKernelEx attributes, read only when a raise is checked */
    const CUlaunchAttribute *attrs;
    unsigned int num_attrs;
} launch_geometry_t;
typedef struct {
    int raised;          /* the limit was raised for this launch */
    size_t old_stack;    /* the limit before the raise */
    size_t new_stack;    /* the limit after it */
    CUcontext ctx;       /* the launch context */
    uint64_t limit_gen;  /* stack limit changes seen right after the raise */
    int64_t estimated;   /* charged without a limit change (another capture) */
    int64_t charged;     /* what the raise was charged, refunded on rollback */
    cuuint64_t ctx_id;
    CUdevice dev;
    int pending;         /* holds a use of the context's pending stack growth */
} launch_stack_raise_t;
CUresult launch_reserve_local_memory(CUfunction f, CUstream stream, const launch_geometry_t *geo,
                                     launch_stack_raise_t *raise);
CUresult launch_finish_local_memory(const launch_stack_raise_t *raise, CUresult res);
void module_context_created(CUcontext ctx, CUdevice dev);
/* Charge (delta > 0) or refund (delta < 0) device memory that a context
 * limit holds; context teardown refunds what is left. force charges even
 * over quota, for memory the driver already holds and cannot give back. */
CUresult module_adjust_limit_reserve(CUcontext ctx, cuuint64_t ctx_id,
                                     CUdevice dev, int64_t delta, int force);
/* The same for the malloc heap limit. A refund of either takes only what
 * that kind of limit was charged. */
CUresult module_adjust_heap_reserve(CUcontext ctx, cuuint64_t ctx_id,
                                    CUdevice dev, int64_t delta, int force);
/* The same for executable graphs: a refund takes only what graphs were charged. */
CUresult module_adjust_graph_reserve(CUcontext ctx, cuuint64_t ctx_id, CUdevice dev, int64_t delta);
/* Make sure a context has a limit entry before its limit changes, so its
 * charge always has an owner; -1 if it cannot be allocated. */
int module_prepare_limit_entry(CUcontext ctx, cuuint64_t ctx_id, CUdevice dev);
/* What a context was charged for raising the malloc heap that the driver has
 * not backed yet (kept on its limit reservation, dropped with the context). */
size_t module_heap_unbacked(CUcontext ctx, cuuint64_t ctx_id, CUdevice dev);
void module_heap_unbacked_set(CUcontext ctx, cuuint64_t ctx_id, CUdevice dev, size_t heap);
/* When the heap limit could not be read after a change, the limit the
 * context's heap charge was made for: 1 and *limit set if so, else 0. */
int module_heap_charged_limit(CUcontext ctx, cuuint64_t ctx_id, CUdevice dev,
                              size_t *limit);
void module_heap_charged_limit_set(CUcontext ctx, cuuint64_t ctx_id, CUdevice dev,
                                   int unread, size_t limit);
/* Refund a context's whole limit charge after a change that could not be
 * measured: its limits are then uncharged, as without limit accounting. */
/* Bracket a context teardown, so a limit measurement that overlaps one is
 * treated as unmeasured instead of counting the freed memory as its own. */
void module_teardown_begin(void);
void module_teardown_end(void);
uint64_t module_teardown_snapshot(void);
void module_context_destroyed(CUcontext ctx, cuuint64_t id);
void module_primary_context(CUdevice dev, CUcontext ctx);
void module_primary_context_released(CUdevice dev, int reset);
/* CUDA array teardown with their context (src/cuda/memory.c). */
void array_context_destroyed(CUcontext ctx, cuuint64_t id);
void array_primary_context(CUdevice dev, CUcontext ctx);
void array_primary_context_released(CUdevice dev, int reset);
/* Reserve graph demand before native mutation and retain charges for graph/exec
 * lifetimes and persistent outputs until their pointers are freed. */
typedef struct graph_charge_entry graph_charge_entry;
int graph_alloc_begin(CUgraph graph, CUdevice dev, size_t size, cuuint64_t capid, int capturing,
                      graph_charge_entry **out);
void graph_alloc_end(graph_charge_entry *entry, CUdeviceptr ptr, CUresult result);
void graph_mark_free(CUgraph graph, CUdeviceptr ptr);
void graph_conditional_added(CUgraphNode node, CUgraph parent, const CUgraph *bodies, unsigned int size);
void graph_release(CUgraph graph);
typedef struct graph_exec_state graph_exec_state;
int graph_exec_prepare(CUgraph graph, graph_exec_state **out);
int graph_child_begin(CUgraph parent, CUgraph child);
void graph_child_end(CUgraph parent, CUgraph child, CUresult result);
void graph_exec_commit(graph_exec_state *state, CUgraphExec exec);
void graph_exec_discard(graph_exec_state *state);
void graph_exec_updated(graph_exec_state *state, CUgraphExec exec);
void graph_exec_destroyed(CUgraphExec exec);
int graph_exec_reserve(graph_exec_state *state, CUstream stream, int upload);
int graph_exec_begin(CUgraphExec exec, CUstream stream, int upload, graph_exec_state **out);
void graph_exec_end(graph_exec_state *state, CUstream stream, CUresult result);
cuuint64_t graph_context_id(CUcontext ctx);
void graph_context_prepare_destroy(CUcontext ctx, cuuint64_t id);
void graph_context_destroyed(CUcontext ctx, cuuint64_t id);
void graph_primary_context(CUdevice dev, CUcontext ctx);
void graph_primary_context_prepare_release(CUdevice dev);
void graph_primary_context_released(CUdevice dev, int reset);
CUresult graph_stream_destroy(CUstream stream);
uint64_t graph_sync_begin(void);
void graph_synchronized(CUcontext ctx, CUstream stream, int whole_context,
                        uint64_t submitted);
void graph_pool_trimmed(void);
CUresult graph_capture_info(CUstream hStream, CUstreamCaptureStatus *cap, cuuint64_t *id, CUgraph *graph);
int graph_capture_prepare(CUstream stream, CUstreamCaptureMode mode, uint64_t *token);
void graph_capture_started(uint64_t token, CUresult result);
uint64_t graph_capture_token(CUstream stream, cuuint64_t *id);
CUresult graph_capture_resolve(CUstream stream, cuuint64_t *id, uint64_t *token);
void graph_capture_finish(uint64_t token);
int graph_capture_in_progress(void);
cuuint64_t graph_capture_id_of(CUgraph graph);
void graph_capture_end(cuuint64_t capid, CUgraph graph);

int graph_record(CUgraph graph, CUdevice dev, size_t size, CUdeviceptr ptr, cuuint64_t capid);

// Allocate and free device memory
int allocate_raw(CUdeviceptr *dptr, size_t size);
int free_raw(CUdeviceptr dptr);
int add_chunk_only(CUdeviceptr address, size_t size, CUdevice dev);
/* Like add_chunk_only, for memory that the current context's teardown frees
 * (cuMemAllocPitch, cuMemAllocManaged). */
int add_context_chunk_only(CUdeviceptr address, size_t size, CUdevice dev);
int remove_chunk_only(CUdeviceptr address);
/* Context teardown frees cuMemAlloc, pitch and managed memory without cuMemFree. */
void chunk_context_destroyed(CUcontext ctx, cuuint64_t id);
void chunk_primary_context(CUdevice dev, CUcontext ctx);
void chunk_primary_context_released(CUdevice dev, int reset);
int chunk_green_context(CUcontext ctx, cuuint64_t id, CUdevice dev);
/* Replaces a live green context by the primary context that owns its memory. */
void memory_owner_context(CUcontext *ctx, cuuint64_t *id);
void chunk_green_context_destroyed(CUcontext ctx, cuuint64_t id);

/* VMM accounting: the charge from cuMemCreate is dropped only after the
 * handle is fully released and all of its mappings are unmapped. */
typedef struct vmm_handle_entry vmm_handle_entry;
/* Prepare after quota reservation. Pass NULL to vmm_create_end on driver
 * failure to discard the private records and refund the reservation. */
vmm_handle_entry *vmm_create_begin(size_t bytes, CUdevice dev);
void vmm_create_end(vmm_handle_entry *pending, const CUmemGenericAllocationHandle *handle);
void vmm_handle_exported(CUmemGenericAllocationHandle handle, int fd);
int vmm_import_begin(int fd, vmm_handle_entry **out);
void vmm_import_end(vmm_handle_entry *pending, CUmemGenericAllocationHandle handle, int imported);
void vmm_handle_retained(CUmemGenericAllocationHandle handle);
void vmm_handle_released(CUmemGenericAllocationHandle handle);
typedef struct vmm_map_entry vmm_map_entry;
int vmm_map_begin(CUmemGenericAllocationHandle handle, vmm_map_entry **out);
void vmm_map_end(vmm_map_entry *m, CUdeviceptr ptr, int mapped);
void vmm_unmapped(CUdeviceptr ptr, size_t size);
CUresult resolve_stream_device(CUstream stream, CUdevice *dev);
int allocate_async_raw(CUdeviceptr *dptr, size_t size, CUstream hStream);
int allocate_from_pool_async_raw(CUdeviceptr *dptr, size_t size, CUmemoryPool pool, CUstream hStream);
CUresult set_device_mem_pool_raw(CUdevice dev, CUmemoryPool pool);
CUresult destroy_mem_pool_raw(CUmemoryPool pool);
int free_raw_async(CUdeviceptr dptr, CUstream hStream);
typedef struct mem_pool_device_entry mem_pool_device_entry;
mem_pool_device_entry *mem_pool_prepare_device(CUdevice dev);
mem_pool_device_entry *mem_pool_prepare_host(void);
void mem_pool_commit_device(mem_pool_device_entry *entry, CUmemoryPool pool);
void mem_pool_forget(CUmemoryPool pool);
void async_pool_limit_forget(CUmemoryPool pool);
/* Refunds what a pool released by a trim or a lower release threshold. */
void async_pool_limit_trimmed(CUmemoryPool pool);
/* Refunds freed pool memory the driver released at a synchronization. */
void async_pool_limit_synced(void);

// Checks memory type
int check_memory_type(CUdeviceptr address);

