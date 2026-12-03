#ifndef _GNU_SOURCE
#define _GNU_SOURCE  /* dladdr */
#endif
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <dirent.h>
#include <dlfcn.h>
#include <link.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <linux/kcmp.h>

#include "vulkan/dispatch.h"
#include "vulkan/budget.h"
#include "vulkan/physdev_index.h"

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

#ifndef F_DUPFD_QUERY
#define F_DUPFD_QUERY (1024 + 3)  /* Linux 6.10: are two fds the same open file? */
#endif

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
 * DMA_BUF). The layer keeps its own duplicate, which pins the open file, so
 * it can tell whether the application still holds that open file. Each entry
 * holds the payload once. */
typedef struct fd_entry {
    int app_fd;
    int dup;
    payload_t *payload;
    struct fd_entry *next;
} fd_entry_t;

static mem_entry_t *g_mem_head = NULL;
static fd_entry_t *g_fd_head = NULL;
static pthread_mutex_t g_mem_lock = PTHREAD_MUTEX_INITIALIZER;
/* Set once kcmp fails for a reason other than a closed fd (EPERM under the
 * default Docker or Kubernetes RuntimeDefault seccomp profile, ENOSYS), and
 * once F_DUPFD_QUERY turns out to be unsupported (kernels before 6.10). */
static int g_kcmp_broken = 0;
static int g_dupfd_query_broken = 0;

/* Last resort when neither kcmp nor F_DUPFD_QUERY is available:
 * O_NONBLOCK is a file status flag shared by every fd of one open file.
 * Toggle it on our dup, see whether fd `a` sees the change, then flip back
 * only that bit. Exported NVIDIA fds are not used for I/O by applications,
 * so a concurrent change of this flag by the application is not expected.
 * Called with g_mem_lock held, so no two checks toggle at once. */
static int same_open_file_by_flags(int a, int dup) {
    int fa = fcntl(a, F_GETFL);
    if (fa < 0) return errno == EBADF ? 0 : -1;
    int fd_ = fcntl(dup, F_GETFL);
    if (fd_ < 0) return -1;
    if ((fa ^ fd_) & O_NONBLOCK) return 0;  /* different flags: different files */
    if (fcntl(dup, F_SETFL, fd_ ^ O_NONBLOCK) < 0) return -1;
    int fa2 = fcntl(a, F_GETFL);
    int cur = fcntl(dup, F_GETFL);
    if (cur >= 0 && ((cur ^ fd_) & O_NONBLOCK)) fcntl(dup, F_SETFL, cur ^ O_NONBLOCK);
    if (fa2 < 0) return -1;
    return ((fa2 ^ fa) & O_NONBLOCK) ? 1 : 0;
}

/* 1 when fd `a` is the same open file as our `dup`, 0 when it is not (or
 * `a` is closed), -1 when it cannot be told. Callers keep a charge on -1, so
 * nothing is under-charged. g_mem_lock held. */
static int same_open_file(int a, int dup) {
    if (fcntl(a, F_GETFD) < 0 && errno == EBADF) return 0;
    if (!__atomic_load_n(&g_kcmp_broken, __ATOMIC_RELAXED)) {
        int64_t r = syscall(SYS_kcmp, getpid(), getpid(), KCMP_FILE, a, dup);
        if (r == 0) return 1;
        if (r > 0 || errno == EBADF) return 0;
        if (!__atomic_exchange_n(&g_kcmp_broken, 1, __ATOMIC_RELAXED)) {
            fprintf(stderr, "HAMi Vulkan layer: kcmp is not available (errno %d); exported fds "
                            "are compared with F_DUPFD_QUERY or their file status flags instead\n", errno);
        }
    }
    if (!__atomic_load_n(&g_dupfd_query_broken, __ATOMIC_RELAXED)) {
        int q = fcntl(a, F_DUPFD_QUERY, dup);
        if (q >= 0) return q ? 1 : 0;
        if (errno == EBADF) return 0;
        __atomic_store_n(&g_dupfd_query_broken, 1, __ATOMIC_RELAXED);
    }
    return same_open_file_by_flags(a, dup);
}

/* g_mem_lock held. Another fd of this process that is the same open file as
 * `dup` (the application dup()ed the exported fd and closed the original):
 * its number, -1 when the scan completed without one, or -2 when the scan
 * could not complete or a comparison could not tell. The layer's own dups
 * are skipped. */
static int find_other_app_fd(int dup) {
    DIR *dir = opendir("/proc/self/fd");
    if (!dir) return -2;
    int found = -1, unsure = 0;
    struct dirent *de;
    errno = 0;
    while (found < 0 && (de = readdir(dir)) != NULL) {
        if (de->d_name[0] >= '0' && de->d_name[0] <= '9') {
            int fd = atoi(de->d_name);
            int ours = fd == dirfd(dir);
            for (fd_entry_t *f = g_fd_head; f && !ours; f = f->next) ours = f->dup == fd;
            if (!ours) {
                int s = same_open_file(fd, dup);
                if (s == 1) found = fd;
                else if (s < 0) unsure = 1;
            }
        }
        errno = 0;
    }
    if (found < 0 && errno != 0) unsure = 1;  /* readdir failed */
    closedir(dir);
    if (found >= 0) return found;
    return unsure ? -2 : -1;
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

/* Drops the holder of every exported fd the application no longer has open:
 * its fd is closed or now names another file, and a complete scan finds no
 * other fd of the process that is that open file. Whenever it cannot be
 * told, the hold stays and is checked again next time. Runs inside the
 * memory-op gate. */
static void prune_closed_fds(void) {
    fd_entry_t *gone = NULL;
    pthread_mutex_lock(&g_mem_lock);
    fd_entry_t **pp = &g_fd_head;
    while (*pp) {
        int other;
        if (same_open_file((*pp)->app_fd, (*pp)->dup) != 0) {
            pp = &(*pp)->next;  /* still open, or cannot tell */
        } else if ((other = find_other_app_fd((*pp)->dup)) != -1) {
            if (other >= 0) (*pp)->app_fd = other;  /* the application kept a dup */
            pp = &(*pp)->next;
        } else {
            fd_entry_t *f = *pp;
            *pp = f->next;
            f->next = gone;
            gone = f;
        }
    }
    pthread_mutex_unlock(&g_mem_lock);
    while (gone) {
        fd_entry_t *f = gone;
        gone = f->next;
        HAMI_TRACE("prune_closed_fds: fd %d is closed, drops its hold on %zu bytes", f->app_fd, f->payload->size);
        close(f->dup);
        put_payload(f->payload);
        free(f);
    }
}

/* Registered with HAMi-core: a CUDA or Vulkan reservation that fails its
 * limit check first releases exports the application has closed, so it does
 * not need another Vulkan call in this process to get the quota back. */
static void reclaim_closed_exports(void) {
    hami_budget_op_enter();
    prune_closed_fds();
    hami_budget_op_leave();
}

struct in_main_arg {
    uintptr_t addr;
    int found;
};

/* dl_iterate_phdr reports the main program first: is arg->addr inside one
 * of its loadable segments? Works for PIE and non-PIE programs alike. */
static int addr_in_main_program(struct dl_phdr_info *info, size_t size, void *arg) {
    (void)size;
    struct in_main_arg *a = arg;
    for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
        if (ph->p_type != PT_LOAD) continue;
        uintptr_t lo = (uintptr_t)info->dlpi_addr + (uintptr_t)ph->p_vaddr;
        if (a->addr >= lo && a->addr < lo + (uintptr_t)ph->p_memsz) a->found = 1;
    }
    return 1;
}

static pthread_once_t g_reclaim_once = PTHREAD_ONCE_INIT;
static void register_reclaim(void) {
    /* HAMi-core keeps calling the hook after a Vulkan instance is gone, so
     * the layer library must stay mapped for the life of the process. */
    Dl_info info;
    struct in_main_arg in_main = { (uintptr_t)reclaim_closed_exports, 0 };
    dl_iterate_phdr(addr_in_main_program, &in_main);
    if (dladdr((void *)reclaim_closed_exports, &info) == 0 || !info.dli_fname) {
        HAMI_TRACE("register_reclaim: cannot locate the layer library, no reclaim hook");
        return;
    }
    /* Linked into the program itself (unit tests): it is never unloaded. */
    if (!in_main.found && !dlopen(info.dli_fname, RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE)) {
        HAMI_TRACE("register_reclaim: cannot pin the layer library, no reclaim hook");
        return;
    }
    hami_budget_set_reclaim_hook(reclaim_closed_exports);
}

/* g_mem_lock held. The payload whose exported fd is the same open file as
 * `fd`, with a holder reference taken for the import; NULL when none (an fd
 * from elsewhere, or no way to tell). */
static payload_t *claim_exported_payload_locked(int fd) {
    for (fd_entry_t *f = g_fd_head; f; f = f->next) {
        if (same_open_file(fd, f->dup) == 1) {
            f->payload->holders++;
            return f->payload;
        }
    }
    return NULL;
}

VKAPI_ATTR VkResult VKAPI_CALL
hami_vkAllocateMemory(VkDevice device, const VkMemoryAllocateInfo *pInfo,
                      const VkAllocationCallbacks *pAlloc, VkDeviceMemory *pMem) {
    HAMI_TRACE("hami_vkAllocateMemory device=%p size=%" PRIu64,
               (void *)device, (uint64_t)pInfo->allocationSize);
    hami_device_dispatch_t *d = hami_device_lookup(device);
    if (!d || !d->AllocateMemory) {
        HAMI_TRACE("hami_vkAllocateMemory: device dispatch missing -> VK_ERROR_INITIALIZATION_FAILED");
        return VK_ERROR_INITIALIZATION_FAILED;
    }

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
    int vram = type >= 32 || ((d->vram_type_mask >> type) & 1u);
    int charge = !shared && vram && kind != ALLOC_IMPORT_OTHER;
    uint32_t mask = charge ? allocation_mask(d) : 0;
    HAMI_TRACE("hami_vkAllocateMemory: memoryTypeIndex=%u vram=%d import=%d shared=%d mask=0x%x",
               type, vram, kind, shared != NULL, mask);
    fresh->size = pInfo->allocationSize;
    for (uint32_t i = 0; i < d->group_count && i < HAMI_VK_MAX_GROUP; i++) {
        if (!(mask & (1u << i))) continue;
        int idx = hami_vk_physdev_index(d->group[i]);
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

    VkResult r = d->AllocateMemory(device, pInfo, pAlloc, pMem);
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
    hami_device_dispatch_t *d = hami_device_lookup(device);
    if (!d || !d->GetMemoryFdKHR) return VK_ERROR_INITIALIZATION_FAILED;
    /* Drop the duplicates of exports the application has already closed, so
     * exporting the same memory again and again does not pile them up. */
    hami_budget_op_enter();
    prune_closed_fds();
    hami_budget_op_leave();
    VkResult r = d->GetMemoryFdKHR(device, pGetFdInfo, pFd);
    if (r != VK_SUCCESS || *pFd < 0) return r;
    if (pGetFdInfo->handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT &&
        pGetFdInfo->handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT) {
        return r;
    }
    pthread_once(&g_reclaim_once, register_reclaim);

    /* An open exported fd keeps the payload alive, so it holds the charge
     * too: keep our own duplicate of it and add one holder. If that is not
     * possible the hold could never be released, so fail the export instead;
     * the application can retry it. */
    int dup = fcntl(*pFd, F_DUPFD_CLOEXEC, 0);
    int dup_errno = errno;
    fd_entry_t *f = dup >= 0 ? calloc(1, sizeof(*f)) : NULL;
    if (!f) {
        if (dup >= 0) close(dup);
        close(*pFd);
        *pFd = -1;
        HAMI_TRACE("hami_vkGetMemoryFdKHR: cannot track the export, failing it");
        return dup < 0 && (dup_errno == EMFILE || dup_errno == ENFILE)
                   ? VK_ERROR_TOO_MANY_OBJECTS : VK_ERROR_OUT_OF_HOST_MEMORY;
    }

    pthread_mutex_lock(&g_mem_lock);
    mem_entry_t *m = g_mem_head;
    while (m && (m->handle != pGetFdInfo->memory || m->device != device)) m = m->next;
    if (m) {
        m->payload->holders++;  /* released by prune_closed_fds */
        f->app_fd = *pFd;
        f->dup = dup;
        f->payload = m->payload;
        f->next = g_fd_head;
        g_fd_head = f;
        f = NULL;
        dup = -1;
    }
    pthread_mutex_unlock(&g_mem_lock);
    free(f);
    if (dup >= 0) close(dup);  /* memory the layer does not track */
    HAMI_TRACE("hami_vkGetMemoryFdKHR: memory exported as fd %d (tracked=%d)", *pFd, m != NULL);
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

    hami_device_dispatch_t *d = hami_device_lookup(device);
    if (d && d->FreeMemory) d->FreeMemory(device, mem, pAlloc);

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
