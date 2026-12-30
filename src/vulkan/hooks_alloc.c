#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <string.h>
#include <signal.h>
#include <time.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/syscall.h>
#include <linux/kcmp.h>

#include "vulkan/dispatch.h"
#include "vulkan/budget.h"
#include "vulkan/physdev_index.h"
#include "vulkan/reclaim.h"

static int hami_vk_trace_enabled_local(void) {
    /* Hooks run on many threads; read and fill the cache atomically so the
     * first concurrent calls are not a data race. getenv() is idempotent. */
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v < 0) {
        const char *e = getenv("HAMI_VK_TRACE");
        v = (e && e[0] == '1') ? 1 : 0;
        __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    }
    return v;
}
#define HAMI_TRACE(fmt, ...) do {                                              \
    if (hami_vk_trace_enabled_local()) {                                        \
        fprintf(stderr, "HAMI_VK_TRACE: " fmt "\n", ##__VA_ARGS__);             \
        fflush(stderr);                                                         \
    }                                                                           \
} while (0)

/* One physical allocation. It can have several holders: the allocation that
 * created it, imports of an OPAQUE_FD exported from it in this process, and
 * every exported fd the application still has open. Its charges are released
 * only when the last holder goes. In a device group it is charged on every
 * GPU it occupies. */
typedef struct payload {
    size_t size;
    uint32_t ndev;
    int dev_idx[HAMI_VK_MAX_GROUP];  /* CUDA ordinals charged */
    int holders;
} payload_t;

typedef struct mem_entry {
    VkDevice device;
    VkDeviceMemory handle;
    payload_t *payload;
    struct mem_entry *next;
} mem_entry_t;

/* An fd that vkGetMemoryFdKHR returned to the application (OPAQUE_FD or
 * DMA_BUF). The fd is registered in the layer's epoll instance under `id`.
 * The kernel drops that registration when the last fd of the open file is
 * closed, in this process or any other that received it, and not before:
 * a dup, a dup2 to another number or an fd passed to a child keeps it. Each
 * entry holds the payload once until its registration is gone. */
typedef struct fd_entry {
    int app_fd;   /* the number the export was registered under */
    uint64_t id;
    payload_t *payload;
    struct fd_entry *next;
} fd_entry_t;

static mem_entry_t *g_mem_head = NULL;
static fd_entry_t *g_fd_head = NULL;
static pthread_mutex_t g_mem_lock = PTHREAD_MUTEX_INITIALIZER;
/* The epoll instance that holds the exported fds, created on the first
 * export. It also holds a private eventfd under g_sentinel_id: every epoll
 * instance has the same inode, so the sentinel is what tells ours from one
 * the application opened under the same number after closing ours. Once
 * that happens (g_ep_lost) the number is never used again: every hold
 * stays and charged exports fail. */
static int g_ep = -1;
static int g_sentinel = -1;
static uint64_t g_sentinel_id;
static int g_ep_lost = 0;
static uint32_t g_next_id = 0;
/* Set once kcmp fails for a reason other than a closed fd (EPERM under the
 * default Docker or Kubernetes RuntimeDefault seccomp profile, ENOSYS). */
static int g_kcmp_broken = 0;

#ifdef HAMI_VK_ALLOC_TESTING
typedef int (*thread_create_fn)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
static thread_create_fn g_thread_create = pthread_create;
static int g_reclaim_period_ms = 1000;
static void (*g_locked_hook)(void) = NULL;

void hami_vk_alloc_test_set_reclaim_thread(thread_create_fn create, int period_ms) {
    g_thread_create = create;
    g_reclaim_period_ms = period_ms;
}

/* Called by prune_closed_fds while it holds g_mem_lock. */
void hami_vk_alloc_test_set_locked_hook(void (*hook)(void)) {
    g_locked_hook = hook;
}

static void locked_hook(void) {
    if (g_locked_hook) g_locked_hook();
}
#else
#define g_thread_create pthread_create
#define g_reclaim_period_ms 1000

static inline void locked_hook(void) {}
#endif

#ifndef F_DUPFD_QUERY
#define F_DUPFD_QUERY (1024 + 3)  /* Linux 6.10: are two fds the same open file? */
#endif

/* One registration listed in /proc/self/fdinfo of the epoll fd. */
typedef struct {
    uint64_t id;
    int tfd;
} reg_t;

static int cmp_reg(const void *a, const void *b) {
    uint64_t x = ((const reg_t *)a)->id, y = ((const reg_t *)b)->id;
    return (x > y) - (x < y);
}

/* g_mem_lock held. Reads the registrations of the epoll instance `ep`
 * names, sorted by id, and checks that it holds the sentinel. The kernel
 * prints all of them in one pass under the epoll lock, so the list is a
 * single snapshot: an fd moved with dup2 while it is read cannot be missed.
 * Returns the count, or -1 with errno set when it cannot be read or is not
 * our instance (EBADF); the caller then keeps every charge. */
static ssize_t read_registrations(int ep, reg_t **out) {
    *out = NULL;
    char path[64];
    snprintf(path, sizeof path, "/proc/self/fdinfo/%d", ep);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    size_t cap = 4096, len = 0;
    char *buf = malloc(cap + 1);
    ssize_t n = buf ? 1 : -1;
    while (buf && (n = read(fd, buf + len, cap - len)) > 0) {
        len += (size_t)n;
        if (len == cap) {
            char *bigger = realloc(buf, cap * 2 + 1);
            if (!bigger) { n = -1; break; }
            buf = bigger;
            cap *= 2;
        }
    }
    int read_errno = errno;
    close(fd);
    if (n < 0) {
        free(buf);
        errno = buf ? read_errno : ENOMEM;
        return -1;
    }
    buf[len] = '\0';
    size_t count = 0, max = 0;
    for (char *p = buf; (p = strstr(p, "tfd:")) != NULL; p += 4) max++;
    reg_t *regs = malloc((max ? max : 1) * sizeof(*regs));
    if (!regs) {
        free(buf);
        errno = ENOMEM;
        return -1;
    }
    size_t parsed = 0;
    int sentinel = 0;
    for (char *p = buf; (p = strstr(p, "tfd:")) != NULL; p += 4) {
        int tfd;
        unsigned int events;
        unsigned long long data;
        if (sscanf(p, "tfd: %d events: %x data: %llx", &tfd, &events, &data) != 3) break;
        parsed++;
        if (data == g_sentinel_id && tfd == g_sentinel) {
            sentinel = 1;
            continue;
        }
        regs[count].id = data;
        regs[count].tfd = tfd;
        count++;
    }
    free(buf);
    if (parsed != max || !sentinel) {
        /* A line we could not parse, or not our instance: do not guess. */
        if (!sentinel && !g_ep_lost) {
            g_ep_lost = 1;
            fprintf(stderr, "HAMi Vulkan layer: its epoll fd %d was closed by the application; exported "
                            "memory stays charged and new charged exports fail\n", g_ep);
        }
        free(regs);
        errno = sentinel ? EINVAL : EBADF;
        return -1;
    }
    qsort(regs, count, sizeof(*regs), cmp_reg);
    *out = regs;
    return (ssize_t)count;
}

/* g_mem_lock held. Creates the epoll instance and its sentinel on first
 * use. 0 on success, an errno value otherwise. */
static int create_epoll_locked(void) {
    int ep = epoll_create1(EPOLL_CLOEXEC);
    int sentinel = ep >= 0 ? eventfd(0, EFD_CLOEXEC) : -1;
    int err = ep < 0 || sentinel < 0 ? errno : 0;
    struct epoll_event ev = { 0 };
    ev.data.u64 = (uint64_t)(uint32_t)getpid() << 32;  /* export ids never have 0 low bits */
    if (!err && epoll_ctl(ep, EPOLL_CTL_ADD, sentinel, &ev) != 0) err = errno;
    if (err) {
        if (sentinel >= 0) close(sentinel);
        if (ep >= 0) close(ep);
        return err;
    }
    g_ep = ep;
    g_sentinel = sentinel;
    g_sentinel_id = ev.data.u64;
    return 0;
}

/* g_mem_lock held. A private duplicate of the layer's epoll fd whose own
 * fdinfo holds the sentinel, and the registrations read from it (*regs,
 * *n). One operation makes all its epoll_ctl calls through this fd and
 * closes it: the application closing or replacing g_ep meanwhile cannot
 * redirect them to another instance. With `create`, the instance is
 * created on first use. -1 with errno set when there is none to use. */
static int acquire_ep_locked(int create, reg_t **regs, ssize_t *n) {
    *regs = NULL;
    *n = -1;
    if (g_ep_lost) {
        errno = EBADF;
        return -1;
    }
    if (g_ep < 0) {
        int err = create ? create_epoll_locked() : ENOENT;
        if (err) {
            errno = err;
            return -1;
        }
    }
    int ep = fcntl(g_ep, F_DUPFD_CLOEXEC, 0);
    if (ep < 0) {
        if (errno == EBADF && !g_ep_lost) {
            g_ep_lost = 1;
            fprintf(stderr, "HAMi Vulkan layer: its epoll fd %d was closed by the application; exported "
                            "memory stays charged and new charged exports fail\n", g_ep);
        }
        return -1;
    }
    *n = read_registrations(ep, regs);
    if (*n < 0) {
        int e = errno;
        close(ep);
        errno = e;
        return -1;
    }
    return ep;
}

static int registered(const reg_t *regs, size_t n, uint64_t id) {
    reg_t key = { id, 0 };
    return bsearch(&key, regs, n, sizeof(*regs), cmp_reg) != NULL;
}

static void warn_unresolved_once(void) {
    static int warned = 0;
    if (__atomic_exchange_n(&warned, 1, __ATOMIC_RELAXED)) return;
    fprintf(stderr, "HAMi Vulkan layer: the GPU of a vkAllocateMemory call is not "
                    "resolved yet (NVML or CUDA not ready); failing the allocation "
                    "instead of leaving it uncharged\n");
}

/* How an allocation obtains its memory. */
enum { ALLOC_NEW = 0, ALLOC_IMPORT_OPAQUE_FD, ALLOC_IMPORT_OTHER };

static int import_kind(const VkMemoryAllocateInfo *info, int *fd) {
    for (const VkBaseInStructure *s = (const VkBaseInStructure *)info->pNext; s; s = s->pNext) {
        switch (s->sType) {
        case VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR: {
            const VkImportMemoryFdInfoKHR *i = (const VkImportMemoryFdInfoKHR *)s;
            if (i->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT) {
                *fd = i->fd;
                return ALLOC_IMPORT_OPAQUE_FD;
            }
            break;  /* a dma-buf or other fd from elsewhere is charged like new memory */
        }
        case VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT:
            if (((const VkImportMemoryHostPointerInfoEXT *)s)->handleType != 0) return ALLOC_IMPORT_OTHER;
            break;
        case VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR:
        case VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID:
            return ALLOC_IMPORT_OTHER;
        default:
            break;
        }
    }
    return ALLOC_NEW;
}

/* The members of the device group an allocation occupies, as a bit mask over
 * d->group (device indices). Without VK_MEMORY_ALLOCATE_DEVICE_MASK_BIT a
 * multi-instance heap takes every member and any other heap only device
 * index 0. With an explicit deviceMask only those members are used, unless
 * the group does not support subset allocation: then a multi-instance heap
 * may take memory on every member, so every member is charged. */
/* Every GPU of the group, whatever the memory type or device mask: a
 * device mask or a single-instance heap can leave a member unused, but
 * charging all of them never lets the pod go past its limit. */
static uint32_t allocation_mask(const hami_device_dispatch_t *d) {
    return d->group_count >= 32 ? ~0u : ((1u << d->group_count) - 1u);
}

static void release_charges(const payload_t *p) {
    for (uint32_t i = 0; i < p->ndev; i++) hami_budget_release(p->dev_idx[i], p->size);
}

/* Drops one holder; on the last one releases the charges and the payload.
 * Called inside the memory-op gate, without g_mem_lock. */
static void put_payload(payload_t *p) {
    pthread_mutex_lock(&g_mem_lock);
    int last = --p->holders == 0;
    pthread_mutex_unlock(&g_mem_lock);
    if (!last) return;
    release_charges(p);
    free(p);
}

/* Drops the holder of every exported fd whose epoll registration is gone:
 * the last fd of that open file has been closed. Whenever the registrations
 * cannot be read, every hold stays and is checked again next time. Runs
 * inside the memory-op gate. */
static void prune_closed_fds(void) {
    fd_entry_t *gone = NULL;
    pthread_mutex_lock(&g_mem_lock);
    locked_hook();
    reg_t *regs = NULL;
    ssize_t n = -1;
    int ep = g_fd_head ? acquire_ep_locked(0, &regs, &n) : -1;
    if (ep >= 0) close(ep);
    if (n >= 0) {
        fd_entry_t **pp = &g_fd_head;
        while (*pp) {
            if (registered(regs, (size_t)n, (*pp)->id)) {
                pp = &(*pp)->next;
            } else {
                fd_entry_t *f = *pp;
                *pp = f->next;
                f->next = gone;
                gone = f;
            }
        }
    }
    pthread_mutex_unlock(&g_mem_lock);
    free(regs);
    while (gone) {
        fd_entry_t *f = gone;
        gone = f->next;
        HAMI_TRACE("prune_closed_fds: export %d is closed, drops its hold on %zu bytes", f->app_fd, f->payload->size);
        put_payload(f->payload);
        free(f);
    }
}

/* Registered with HAMi-core: a CUDA or Vulkan reservation that fails its
 * limit check first releases exports the application has closed, so it does
 * not need another Vulkan call in this process to get the quota back. The
 * reclaim thread runs it too. */
static void reclaim_closed_exports(void) {
    hami_budget_op_enter();
    prune_closed_fds();
    hami_budget_op_leave();
}

/* Set once HAMi-core has the reclaim hook. Registration is retried on every
 * charged export until it succeeds: without the hook a closed export could
 * keep its charge and make a later CUDA reservation fail. */
static int g_reclaim_ready = 0;
static pthread_mutex_t g_reclaim_lock = PTHREAD_MUTEX_INITIALIZER;

static int ensure_reclaim_hook(void) {
    if (__atomic_load_n(&g_reclaim_ready, __ATOMIC_ACQUIRE)) return 1;
    pthread_mutex_lock(&g_reclaim_lock);
    int ok = __atomic_load_n(&g_reclaim_ready, __ATOMIC_RELAXED) ||
             hami_vk_register_reclaim(reclaim_closed_exports) == 0;
    if (ok) __atomic_store_n(&g_reclaim_ready, 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_reclaim_lock);
    return ok;
}

static int g_thread_started = 0;
static int g_stop_registered = 0;
/* Held by the reclaim thread for each pass. */
static pthread_mutex_t g_stop_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_stopped = 0;
static __thread int t_reclaimer = 0;

/* Releases closed exports about once a second while any is tracked, so
 * another process of the pod gets the quota back even when this process
 * makes no further memory call. */
static void *reclaim_thread(void *arg) {
    (void)arg;
    t_reclaimer = 1;
    sigset_t all;
    sigfillset(&all);
    pthread_sigmask(SIG_BLOCK, &all, NULL);  /* signals go to the application's threads */
    const struct timespec period = { g_reclaim_period_ms / 1000, (g_reclaim_period_ms % 1000) * 1000000L };
    for (;;) {
        nanosleep(&period, NULL);
        pthread_mutex_lock(&g_mem_lock);
        int any = g_fd_head != NULL;
        pthread_mutex_unlock(&g_mem_lock);
        if (!any) continue;
        /* The gate before g_stop_lock: the gate can wait for a sampler that
         * calls exit, and exit then waits for g_stop_lock. */
        hami_budget_op_enter();
        pthread_mutex_lock(&g_stop_lock);
        int stopped = g_stopped;
        if (!stopped) prune_closed_fds();
        pthread_mutex_unlock(&g_stop_lock);
        hami_budget_op_leave();
        if (stopped) return NULL;
    }
    return NULL;
}

/* atexit handler. Waits for a pass in progress and stops the thread, so
 * HAMi-core's exit cleanup and the pass do not both release the shared
 * lock. Skipped on the reclaim thread itself (lock_shrreg can call exit). */
static void stop_reclaim_thread(void) {
    if (t_reclaimer) return;
    pthread_mutex_lock(&g_stop_lock);
    g_stopped = 1;
    pthread_mutex_unlock(&g_stop_lock);
}

/* Started by the first tracked export; a failed start is retried by the
 * next one. */
static void start_reclaim_thread(void) {
    if (__atomic_exchange_n(&g_thread_started, 1, __ATOMIC_ACQ_REL)) return;
    /* A charged export has initialized HAMi-core, so its exit handler is
     * already registered and runs after this one. */
    if (!g_stop_registered) g_stop_registered = atexit(stop_reclaim_thread) == 0;
    if (!g_stop_registered) {
        __atomic_store_n(&g_thread_started, 0, __ATOMIC_RELEASE);
        HAMI_TRACE("start_reclaim_thread: cannot register the exit handler, retried on the next export");
        return;
    }
    pthread_t th;
    int err = g_thread_create(&th, NULL, reclaim_thread, NULL);
    if (err != 0) {
        __atomic_store_n(&g_thread_started, 0, __ATOMIC_RELEASE);
        HAMI_TRACE("start_reclaim_thread: cannot start (%d), retried on the next export", err);
        return;
    }
    pthread_detach(th);
}

/* A forked child has no reclaim thread and does not own the parent's
 * Vulkan objects. It gets fresh locks and no records; their charges belong
 * to the parent and are not released here. */
static void alloc_after_fork_child(void) {
    pthread_mutex_init(&g_mem_lock, NULL);
    pthread_mutex_init(&g_reclaim_lock, NULL);
    pthread_mutex_init(&g_stop_lock, NULL);
    g_mem_head = NULL;
    g_fd_head = NULL;
    __atomic_store_n(&g_thread_started, 0, __ATOMIC_RELAXED);
}

static void alloc_register_atfork(void) {
    pthread_atfork(NULL, NULL, alloc_after_fork_child);
}

static pthread_once_t g_atfork_once = PTHREAD_ONCE_INIT;

/* g_mem_lock held. The record of `mem` on `device`, or NULL. Non-dispatchable
 * handles are only unique per device, so the device is matched too. */
static mem_entry_t *find_mem_locked(VkDevice device, VkDeviceMemory mem) {
    mem_entry_t *m = g_mem_head;
    while (m && (m->handle != mem || m->device != device)) m = m->next;
    return m;
}

/* g_mem_lock held. 1 when the open file at `tfd` is registered in `ep`
 * under `tfd` with `id`, 0 when not, -1 when it cannot be told. Setting
 * the registration to the values it already has succeeds only for a
 * registered (file, number) pair and changes nothing, unlike adding and
 * deleting a probe, which could delete a live registration if the
 * application moved it back meanwhile. */
static int registered_at(int ep, int tfd, uint64_t id) {
    struct epoll_event ev = { 0 };
    ev.data.u64 = id;
    if (epoll_ctl(ep, EPOLL_CTL_MOD, tfd, &ev) == 0) return 1;
    return errno == ENOENT || errno == EBADF ? 0 : -1;
}

/* g_mem_lock held. 1 when `fd` is the open file registered in `ep` under
 * `tfd` with `id` (the only registration under that number), 0 when not,
 * -1 when it cannot be told. The registered number itself is checked
 * directly. For another number, kcmp(KCMP_EPOLL_TFD) compares with the
 * registered file even when the application has closed `tfd`;
 * F_DUPFD_QUERY (Linux 6.10) compares with the file now at `tfd`, which
 * must then be the registered one before and after. Without both there is
 * no safe comparison: an open file is never matched by its status flags,
 * which would mean changing the application's file. */
static int is_registered_file(int ep, int fd, int tfd, uint64_t id) {
    if (fd == tfd) return registered_at(ep, fd, id);
    if (!__atomic_load_n(&g_kcmp_broken, __ATOMIC_RELAXED)) {
        struct kcmp_epoll_slot slot = { (uint32_t)ep, (uint32_t)tfd, 0 };
        long r = syscall(SYS_kcmp, getpid(), getpid(), KCMP_EPOLL_TFD, fd, (unsigned long)&slot);
        if (r == 0) return 1;
        if (r > 0) return 0;
        if (errno == EBADF || errno == ENOENT) return 0;
        __atomic_store_n(&g_kcmp_broken, 1, __ATOMIC_RELAXED);  /* EPERM under seccomp, ENOSYS */
    }
    int q = fcntl(fd, F_DUPFD_QUERY, tfd);
    if (q < 0) return errno == EBADF ? 0 : -1;
    if (q == 0) return 0;
    int at = registered_at(ep, tfd, id);
    if (at != 1) return at;
    return fcntl(fd, F_DUPFD_QUERY, tfd) == 1 ? 1 : -1;
}

static int cmp_int(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

/* 1 when exactly one of the sorted `tfds` equals `tfd`. */
static int unique_tfd(const int *tfds, size_t n, int tfd) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (tfds[mid] < tfd) lo = mid + 1; else hi = mid;
    }
    return lo < n && tfds[lo] == tfd && (lo + 1 == n || tfds[lo + 1] != tfd);
}

/* g_mem_lock held. The payload whose export is the open file `fd` names,
 * with a holder reference taken for the import; NULL when none or when it
 * cannot be told: the import is then charged on its own, which can count
 * one payload twice but never less. The application may import the very fd
 * the export returned, a dup of it, or a number it moved it to; an export
 * whose number has more than one live registration is never matched. */
static payload_t *claim_exported_payload_locked(int fd) {
    if (fd < 0 || !g_fd_head) return NULL;
    reg_t *regs = NULL;
    ssize_t n = -1;
    int ep = acquire_ep_locked(0, &regs, &n);
    if (ep < 0) return NULL;
    int *tfds = n > 0 ? malloc((size_t)n * sizeof(int)) : NULL;
    payload_t *p = NULL;
    if (tfds) {
        for (ssize_t i = 0; i < n; i++) tfds[i] = regs[i].tfd;
        qsort(tfds, (size_t)n, sizeof(int), cmp_int);
        for (fd_entry_t *f = g_fd_head; f && !p; f = f->next) {
            if (registered(regs, (size_t)n, f->id) && unique_tfd(tfds, (size_t)n, f->app_fd) &&
                is_registered_file(ep, fd, f->app_fd, f->id) == 1) {
                p = f->payload;
            }
        }
    }
    free(tfds);
    free(regs);
    close(ep);
    if (p) p->holders++;
    return p;
}

VKAPI_ATTR VkResult VKAPI_CALL
hami_vkAllocateMemory(VkDevice device, const VkMemoryAllocateInfo *pInfo,
                      const VkAllocationCallbacks *pAlloc, VkDeviceMemory *pMem) {
    HAMI_TRACE("hami_vkAllocateMemory device=%p size=%" PRIu64,
               (void *)device, (uint64_t)pInfo->allocationSize);
    hami_device_dispatch_t d;
    if (hami_device_snapshot(device, &d) != 0 || !d.AllocateMemory) {
        HAMI_TRACE("hami_vkAllocateMemory: device dispatch missing -> VK_ERROR_INITIALIZATION_FAILED");
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    pthread_once(&g_atfork_once, alloc_register_atfork);

    /* Allocate the tracking records first: once the driver has handed out
     * memory, every allocation must be tracked so vkFreeMemory releases it. */
    mem_entry_t *e = calloc(1, sizeof(*e));
    payload_t *fresh = calloc(1, sizeof(*fresh));
    if (!e || !fresh) {
        free(e);
        free(fresh);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }

    /* Everything below runs inside HAMi-core's memory-op gate, like
     * cuMemAlloc, so CUDA module-load sampling cannot count it twice. */
    hami_budget_op_enter();
    prune_closed_fds();

    int fd = -1;
    int kind = import_kind(pInfo, &fd);
    payload_t *shared = NULL;
    if (kind == ALLOC_IMPORT_OPAQUE_FD) {
        /* Share a charge only with a provably identical export. */
        pthread_mutex_lock(&g_mem_lock);
        shared = claim_exported_payload_locked(fd);
        pthread_mutex_unlock(&g_mem_lock);
    }

    /* System-RAM memory types are not GPU memory, and host-pointer or
     * platform imports are memory that exists elsewhere: leave them
     * uncharged. Otherwise charge every GPU of the group the allocation
     * occupies; roll all of them back if one does not fit. */
    uint32_t type = pInfo->memoryTypeIndex;
    int vram = type >= 32 || ((d.vram_type_mask >> type) & 1u);
    int charge = !shared && vram && kind != ALLOC_IMPORT_OTHER;
    uint32_t mask = charge ? allocation_mask(&d) : 0;
    HAMI_TRACE("hami_vkAllocateMemory: memoryTypeIndex=%u vram=%d import=%d shared=%d mask=0x%x",
               type, vram, kind, shared != NULL, mask);
    fresh->size = pInfo->allocationSize;
    for (uint32_t i = 0; i < d.group_count && i < HAMI_VK_MAX_GROUP; i++) {
        if (!(mask & (1u << i))) continue;
        int idx = hami_vk_physdev_index(d.group[i]);
        int fail = 0;
        if (idx == HAMI_VK_TRANSIENT) {
            /* An allocation made now would never be charged, even after the
             * device resolves later, so it could take memory past the limit. */
            warn_unresolved_once();
            fail = 1;
        } else if (idx >= 0 && !hami_budget_reserve(idx, pInfo->allocationSize)) {
            HAMI_TRACE("hami_vkAllocateMemory: budget reserve REJECTED idx=%d size=%" PRIu64,
                       idx, (uint64_t)pInfo->allocationSize);
            fail = 1;
        } else if (idx >= 0) {
            fresh->dev_idx[fresh->ndev++] = idx;
        }
        if (fail) {
            release_charges(fresh);
            hami_budget_op_leave();
            free(e);
            free(fresh);
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
    }

    VkResult r = d.AllocateMemory(device, pInfo, pAlloc, pMem);
    if (r != VK_SUCCESS) {
        release_charges(fresh);
        if (shared) put_payload(shared);
        hami_budget_op_leave();
        free(e);
        free(fresh);
        return r;
    }

    payload_t *p = shared;
    if (!p) {
        p = fresh;
        fresh = NULL;
        p->holders = 1;
    }
    e->device = device;
    e->handle = *pMem;
    e->payload = p;

    pthread_mutex_lock(&g_mem_lock);
    e->next = g_mem_head;
    g_mem_head = e;
    pthread_mutex_unlock(&g_mem_lock);
    hami_budget_op_leave();
    free(fresh);
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hami_vkGetMemoryFdKHR(VkDevice device, const VkMemoryGetFdInfoKHR *pGetFdInfo, int *pFd) {
    hami_device_dispatch_t d;
    if (hami_device_snapshot(device, &d) != 0 || !d.GetMemoryFdKHR) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    /* Drop the duplicates of exports the application has already closed, so
     * exporting the same memory again and again does not pile them up. */
    hami_budget_op_enter();
    prune_closed_fds();
    hami_budget_op_leave();
    VkResult r = d.GetMemoryFdKHR(device, pGetFdInfo, pFd);
    if (r != VK_SUCCESS || *pFd < 0) return r;
    if (pGetFdInfo->handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT &&
        pGetFdInfo->handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT) {
        return r;
    }
    /* Memory without a HAMi charge (host memory, a GPU HAMi does not track)
     * is exported exactly as the driver returned it. */
    pthread_mutex_lock(&g_mem_lock);
    mem_entry_t *m = find_mem_locked(device, pGetFdInfo->memory);
    int charged = m && m->payload->ndev > 0;
    pthread_mutex_unlock(&g_mem_lock);
    if (!charged) return r;

    /* An open exported fd keeps the payload alive, so it holds the charge
     * too: register it in the epoll instance and add one holder. If that is
     * not possible, or the reclaim hook cannot be registered, the hold could
     * never be released, so fail the export instead; the allocation keeps
     * its own hold and the application can retry the export. */
    if (!ensure_reclaim_hook()) {
        close(*pFd);
        *pFd = -1;
        HAMI_TRACE("hami_vkGetMemoryFdKHR: no reclaim hook, failing the export");
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    fd_entry_t *f = calloc(1, sizeof(*f));
    int err = f ? 0 : ENOMEM;
    int tracked = 0;
    pthread_mutex_lock(&g_mem_lock);
    m = find_mem_locked(device, pGetFdInfo->memory);  /* it may have been freed meanwhile */
    if (f && m) {
        reg_t *regs = NULL;
        ssize_t n = -1;
        int ep = acquire_ep_locked(1, &regs, &n);
        free(regs);
        if (ep < 0) err = errno ? errno : EBADF;
        /* Unique also in a forked child that shares this epoll instance;
         * the low 32 bits are never 0, the sentinel's. */
        if (++g_next_id == 0) ++g_next_id;
        f->id = ((uint64_t)(uint32_t)getpid() << 32) | g_next_id;
        struct epoll_event ev = { 0 };
        ev.data.u64 = f->id;
        if (!err && epoll_ctl(ep, EPOLL_CTL_ADD, *pFd, &ev) != 0) err = errno;
        if (ep >= 0) close(ep);
        if (!err) {
            m->payload->holders++;  /* released by prune_closed_fds */
            f->app_fd = *pFd;
            f->payload = m->payload;
            f->next = g_fd_head;
            g_fd_head = f;
            f = NULL;
            tracked = 1;
        }
    }
    pthread_mutex_unlock(&g_mem_lock);
    free(f);
    if (err) {
        close(*pFd);
        *pFd = -1;
        HAMI_TRACE("hami_vkGetMemoryFdKHR: cannot track the export (errno %d), failing it", err);
        return err == EMFILE || err == ENFILE || err == ENOSPC ? VK_ERROR_TOO_MANY_OBJECTS
                                                                : VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    if (tracked) start_reclaim_thread();
    HAMI_TRACE("hami_vkGetMemoryFdKHR: memory exported as fd %d (tracked=%d)", *pFd, tracked);
    return r;
}

VKAPI_ATTR void VKAPI_CALL
hami_vkFreeMemory(VkDevice device, VkDeviceMemory mem, const VkAllocationCallbacks *pAlloc) {
    /* Same gate as the allocation, around the record removal, the driver
     * free and the release, as cuMemFree does. Detach the record before the
     * driver frees the handle: right after FreeMemory another thread may get
     * the same handle value back from vkAllocateMemory and insert its own
     * record. Non-dispatchable handles are only unique per device, so match
     * the device too. */
    hami_budget_op_enter();
    prune_closed_fds();
    mem_entry_t *victim = NULL;
    pthread_mutex_lock(&g_mem_lock);
    mem_entry_t **pp = &g_mem_head;
    while (*pp && ((*pp)->handle != mem || (*pp)->device != device)) pp = &(*pp)->next;
    if (*pp) {
        victim = *pp;
        *pp = victim->next;
    }
    pthread_mutex_unlock(&g_mem_lock);

    hami_device_dispatch_t d;
    if (hami_device_snapshot(device, &d) == 0 && d.FreeMemory) {
        d.FreeMemory(device, mem, pAlloc);
    }

    if (victim) {
        put_payload(victim->payload);
        free(victim);
    }
    hami_budget_op_leave();
}

/* Drops the holders recorded for `device` when it is destroyed. The spec
 * requires an application to free its memory first, but one that does not
 * must not leave the pod's counter charged. Exported fds that are still
 * open keep their own hold until they are closed. */
void hami_vk_release_device_memory(VkDevice device) {
    hami_budget_op_enter();
    mem_entry_t *left = NULL;
    pthread_mutex_lock(&g_mem_lock);
    mem_entry_t **pp = &g_mem_head;
    while (*pp) {
        if ((*pp)->device == device) {
            mem_entry_t *e = *pp;
            *pp = e->next;
            e->next = left;
            left = e;
        } else {
            pp = &(*pp)->next;
        }
    }
    pthread_mutex_unlock(&g_mem_lock);
    while (left) {
        mem_entry_t *e = left;
        left = e->next;
        HAMI_TRACE("hami_vk_release_device_memory: device=%p drops a holder of %zu bytes left unfreed",
                   (void *)device, e->payload->size);
        put_payload(e->payload);
        free(e);
    }
    prune_closed_fds();
    hami_budget_op_leave();
}

/* Called when the application destroys its last Vulkan instance. The
 * layer stays mapped (it pinned itself when it registered the reclaim
 * hook), so only exports the application has already closed are released
 * here; an fd that is still open keeps its payload alive in the driver and
 * keeps holding the charge until it is closed. */
void hami_vk_prune_closed_exports(void) {
    reclaim_closed_exports();
}
