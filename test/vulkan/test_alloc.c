#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <unistd.h>
#include <sys/resource.h>
#include <pthread.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <linux/kcmp.h>
#include <vulkan/vulkan.h>

#include "../../src/vulkan/dispatch.h"

/* Fails the test with a nonzero exit instead of assert(), so the checks
 * stay live when the test is built with NDEBUG. */
#define CHECK(cond, msg)                          \
    do {                                          \
        if (!(cond)) {                            \
            fprintf(stderr, "FAIL: %s\n", (msg)); \
            exit(1);                              \
        }                                         \
    } while (0)

/* Budget stubs; the real ones in src/vulkan/budget.c ask HAMi-core. */
static size_t g_used = 0;
static const size_t BUDGET = 1ull << 30; /* 1 GiB */

size_t hami_budget_of(int dev) { (void)dev; return BUDGET; }
/* Memory-op gate stubs: reserve and release must run inside the gate, and
 * every enter must be matched by one leave. */
static __thread int g_gate_depth = 0;  /* per thread, like the real gate */
/* While set, entering the gate waits, as it does while a sampler holds it. */
static int g_sampling = 0;
static int g_gate_waiters = 0;
void hami_budget_op_enter(void) {
    if (g_gate_depth == 0 && __atomic_load_n(&g_sampling, __ATOMIC_SEQ_CST)) {
        __atomic_add_fetch(&g_gate_waiters, 1, __ATOMIC_SEQ_CST);
        while (__atomic_load_n(&g_sampling, __ATOMIC_SEQ_CST)) usleep(1000);
        __atomic_sub_fetch(&g_gate_waiters, 1, __ATOMIC_SEQ_CST);
    }
    g_gate_depth++;
}
void hami_budget_op_leave(void) { g_gate_depth--; }

/* Each GPU has its own 1 GiB limit; g_used is the sum over GPUs. */
static size_t g_used_dev[2] = { 0, 0 };
int hami_budget_reserve(int dev, size_t size) {
    CHECK(g_gate_depth > 0, "reserve runs inside the memory-op gate");
    CHECK(dev >= 0 && dev < 2, "reserve on a known GPU");
    if (__atomic_load_n(&g_used_dev[dev], __ATOMIC_ACQUIRE) + size > BUDGET) {
        return 0;
    }
    __atomic_add_fetch(&g_used_dev[dev], size, __ATOMIC_ACQ_REL);
    __atomic_add_fetch(&g_used, size, __ATOMIC_ACQ_REL);
    return 1;
}
void hami_budget_release(int dev, size_t size) {
    CHECK(g_gate_depth > 0, "release runs inside the memory-op gate");
    /* The reclaim thread can release while the test thread reads. */
    __atomic_sub_fetch(&g_used_dev[dev], size, __ATOMIC_ACQ_REL);
    __atomic_sub_fetch(&g_used, size, __ATOMIC_ACQ_REL);
}

/* Reclaim hook stub: keeps what the layer registers, so a test can call it
 * the way a failed CUDA reservation would. */
static void (*g_reclaim_hook)(void) = NULL;
void hami_budget_set_reclaim_hook(void (*hook)(void)) { g_reclaim_hook = hook; }

/* Stands in for src/vulkan/reclaim.c: fails while g_pin_fails is set, as
 * when the layer library cannot be pinned. */
static int g_pin_fails = 0;
static int g_pin_calls = 0;
int hami_vk_register_reclaim(void (*hook)(void)) {
    g_pin_calls++;
    if (g_pin_fails) return -1;
    hami_budget_set_reclaim_hook(hook);
    return 0;
}

/* Stub the NVML UUID resolver: GPU 1 for the second group member, otherwise
 * device 0 unless a test changes it. */
#define PHYS_GPU1 ((VkPhysicalDevice)0x22)
static int g_index = 0;
int hami_vk_physdev_index(VkPhysicalDevice p) { return p == PHYS_GPU1 ? 1 : g_index; }

static int g_driver_allocs = 0;
static VkResult VKAPI_CALL fake_alloc(VkDevice d, const VkMemoryAllocateInfo *i,
                                      const VkAllocationCallbacks *a, VkDeviceMemory *m) {
    (void)d;
    /* A successful OPAQUE_FD import takes ownership of the fd. */
    for (const VkBaseInStructure *s = (const VkBaseInStructure *)i->pNext; s; s = s->pNext) {
        if (s->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR) {
            close(((const VkImportMemoryFdInfoKHR *)s)->fd);
        }
    }
    static uintptr_t next_handle = 0x1000;
    g_driver_allocs++;
    (void)a;
    *m = (VkDeviceMemory)(next_handle++);
    return VK_SUCCESS;
}
static void VKAPI_CALL fake_free(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks *a) {
    (void)d;
    (void)m;
    (void)a;
}

extern VKAPI_ATTR VkResult VKAPI_CALL
hami_vkAllocateMemory(VkDevice, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*, VkDeviceMemory*);
extern VKAPI_ATTR void VKAPI_CALL
hami_vkFreeMemory(VkDevice, VkDeviceMemory, const VkAllocationCallbacks*);
extern VKAPI_ATTR VkResult VKAPI_CALL
hami_vkGetMemoryFdKHR(VkDevice, const VkMemoryGetFdInfoKHR*, int*);
void hami_vk_release_device_memory(VkDevice device);
void hami_vk_prune_closed_exports(void);

typedef int (*thread_create_fn)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
void hami_vk_alloc_test_set_reclaim_thread(thread_create_fn create, int period_ms);
void hami_vk_alloc_test_set_locked_hook(void (*hook)(void));

/* Most checks need a charge to stay until an explicit call, so no reclaim
 * thread starts unless a test asks for one. */
static int no_thread(pthread_t *t, const pthread_attr_t *a, void *(*fn)(void *), void *arg) {
    (void)t;
    (void)a;
    (void)fn;
    (void)arg;
    return EAGAIN;
}

/* Fails the first start, then starts the thread. */
static int g_create_calls = 0;
static int create_after_one_failure(pthread_t *t, const pthread_attr_t *a, void *(*fn)(void *), void *arg) {
    if (g_create_calls++ == 0) return EAGAIN;
    return pthread_create(t, a, fn, arg);
}

static size_t used_now(void) { return __atomic_load_n(&g_used, __ATOMIC_ACQUIRE); }

static void check_child(pid_t pid, const char *msg) {
    int status = 0;
    CHECK(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0, msg);
}

/* Every export is a new open file that supports poll, like the driver's
 * (/dev/nvidiactl for OPAQUE_FD, a dma-buf file for DMA_BUF). */
static VkResult VKAPI_CALL fake_get_fd(VkDevice d, const VkMemoryGetFdInfoKHR *i, int *fd) {
    (void)d;
    (void)i;
    *fd = eventfd(0, EFD_CLOEXEC);
    return *fd >= 0 ? VK_SUCCESS : VK_ERROR_TOO_MANY_OBJECTS;
}

static int count_open_fds(void) {
    int n = 0;
    DIR *dir = opendir("/proc/self/fd");
    if (!dir) return -1;
    while (readdir(dir) != NULL) n++;
    closedir(dir);
    return n;
}

#ifndef F_DUPFD_QUERY
#define F_DUPFD_QUERY (1024 + 3)
#endif

/* Can the layer tell that two fds are the same open file: kcmp, or
 * F_DUPFD_QUERY (Linux 6.10) when kcmp is denied? */
static int same_file_check_available(void) {
    int a = eventfd(0, EFD_CLOEXEC), b = dup(a);
    long r = syscall(SYS_kcmp, getpid(), getpid(), KCMP_FILE, a, b);
    int q = fcntl(a, F_DUPFD_QUERY, b);
    close(a);
    close(b);
    return r == 0 || q == 1;
}

/* When set, the next EPOLL_CTL_ADD first puts a new epoll instance under
 * this fd number, as an application thread could between the layer's
 * check of its instance and its use. */
static int g_swap_epoll_fd = -1;
int epoll_ctl(int epfd, int op, int fd, struct epoll_event *ev) {
    if (op == EPOLL_CTL_ADD && g_swap_epoll_fd >= 0) {
        int fresh = (int)syscall(SYS_epoll_create1, EPOLL_CLOEXEC);
        CHECK(fresh >= 0 && dup2(fresh, g_swap_epoll_fd) == g_swap_epoll_fd, "swap the epoll fd");
        close(fresh);
        g_swap_epoll_fd = -1;
    }
    return (int)syscall(SYS_epoll_ctl, epfd, op, fd, ev);
}

/* kcmp works here, so the layer can compare with a registered file. */
static int kcmp_epoll_available(void) {
    int a = eventfd(0, EFD_CLOEXEC), b = dup(a);
    long r = syscall(SYS_kcmp, getpid(), getpid(), KCMP_FILE, a, b);
    close(a);
    close(b);
    return r == 0;
}

/* The layer's epoll fd: the only eventpoll in this test process. */
static int find_epoll_fd(void) {
    DIR *dir = opendir("/proc/self/fd");
    int found = -1;
    struct dirent *de;
    while (dir && (de = readdir(dir)) != NULL) {
        char path[300], link[64] = { 0 };
        snprintf(path, sizeof path, "/proc/self/fd/%s", de->d_name);
        if (readlink(path, link, sizeof link - 1) > 0 && strcmp(link, "anon_inode:[eventpoll]") == 0) {
            found = atoi(de->d_name);
        }
    }
    if (dir) closedir(dir);
    return found;
}

/* Moves the only fd of an open file back and forth between two numbers
 * until told to stop; m->fd is the number it ends on. */
struct mover {
    int fd;
    int other;
    int stop;
    int failed;   /* dup2 failed: the worker stopped early */
    long moves;
};
static void *move_fd(void *arg) {
    struct mover *m = arg;
    while (!__atomic_load_n(&m->stop, __ATOMIC_RELAXED)) {
        if (dup2(m->fd, m->other) != m->other) {
            __atomic_store_n(&m->failed, 1, __ATOMIC_RELAXED);
            break;
        }
        close(m->fd);
        __atomic_add_fetch(&m->moves, 1, __ATOMIC_RELAXED);
        int t = m->fd;
        m->fd = m->other;
        m->other = t;
    }
    return NULL;
}

/* The exported-fd cases. The budget is 1 GiB; info asks for 512 MiB. */
static void run_fd_cases(VkDevice dev, hami_device_dispatch_t *d,
                         const VkMemoryAllocateInfo *info, const char *mode) {
    d->GetMemoryFdKHR = fake_get_fd;
    VkMemoryGetFdInfoKHR gi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkImportMemoryFdInfoKHR imp = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkMemoryAllocateInfo imported = *info;
    imported.pNext = &imp;
    VkMemoryAllocateInfo big = *info;
    big.allocationSize = 768ull << 20;
    VkDeviceMemory a, b, c;
    int fd;
    CHECK(g_used == 0, "start with nothing charged");

    /* Import, then free the exporter: one charge, held by the import. */
    CHECK(hami_vkAllocateMemory(dev, info, NULL, &a) == VK_SUCCESS, "A: 512 MiB");
    gi.memory = a;
    CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &fd) == VK_SUCCESS, "export A");
    imp.fd = fd;
    CHECK(hami_vkAllocateMemory(dev, &imported, NULL, &b) == VK_SUCCESS, "B: import of A");
    CHECK(g_used == (512ull << 20), "the import shares A's charge, no double count");
    hami_vkFreeMemory(dev, a, NULL);
    CHECK(g_used == (512ull << 20), "freeing the exporter keeps the charge while B holds it");
    CHECK(hami_vkAllocateMemory(dev, &big, NULL, &c) == VK_ERROR_OUT_OF_DEVICE_MEMORY,
          "512 MiB held by B + 768 MiB exceeds 1 GiB");
    hami_vkFreeMemory(dev, b, NULL);
    CHECK(g_used == 0, "freeing the last holder releases the charge");
    printf("ok (%s): an import shares its exporter's charge until the last holder is freed\n", mode);

    /* The application keeps the exported fd and imports a dup of it (a
     * successful import takes ownership of its fd). With kcmp or
     * F_DUPFD_QUERY the layer knows it is the same payload; without both
     * the import is charged on its own, twice, but never less. */
    CHECK(hami_vkAllocateMemory(dev, info, NULL, &a) == VK_SUCCESS, "A: 512 MiB");
    gi.memory = a;
    CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &fd) == VK_SUCCESS, "export A");
    imp.fd = dup(fd);
    CHECK(hami_vkAllocateMemory(dev, &imported, NULL, &b) == VK_SUCCESS, "B: import of a dup of A's fd");
    if (same_file_check_available()) {
        CHECK(g_used == (512ull << 20), "with kcmp or F_DUPFD_QUERY, the import of a dup shares A's charge");
    } else {
        CHECK(g_used == (1024ull << 20), "without kcmp and F_DUPFD_QUERY, the import of a dup is charged on its own");
    }
    close(fd);
    hami_vkFreeMemory(dev, a, NULL);
    hami_vkFreeMemory(dev, b, NULL);
    CHECK(g_used == 0, "nothing left charged");
    printf("ok (%s): an import of a dup of an export %s\n", mode,
           same_file_check_available() ? "shares its charge" : "is charged on its own (no kcmp, no F_DUPFD_QUERY)");

    /* The application moves the export to another number with dup2, closes
     * the original and imports the moved fd. Only kcmp compares with the
     * registered file itself; F_DUPFD_QUERY needs the original number, which
     * is closed, so without kcmp the import is charged on its own. */
    CHECK(hami_vkAllocateMemory(dev, info, NULL, &a) == VK_SUCCESS, "A: 512 MiB");
    gi.memory = a;
    CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &fd) == VK_SUCCESS, "export A");
    int moved = fcntl(fd, F_DUPFD_CLOEXEC, fd + 10);
    CHECK(moved > fd, "move A's fd to a higher number");
    close(fd);
    imp.fd = moved;
    CHECK(hami_vkAllocateMemory(dev, &imported, NULL, &b) == VK_SUCCESS, "B: import of the moved fd");
    if (kcmp_epoll_available()) {
        CHECK(g_used == (512ull << 20), "with kcmp, the import of a moved fd shares A's charge");
    } else {
        CHECK(g_used == (1024ull << 20), "without kcmp, the import of a moved fd is charged on its own");
    }
    hami_vkFreeMemory(dev, a, NULL);
    hami_vkFreeMemory(dev, b, NULL);
    CHECK(g_used == 0, "nothing left charged");
    printf("ok (%s): an import of an export moved with dup2 %s\n", mode,
           kcmp_epoll_available() ? "shares its charge" : "is charged on its own (no kcmp)");

    /* Exporter freed while its fd is open: the fd keeps the charge until it
     * is closed. */
    CHECK(hami_vkAllocateMemory(dev, info, NULL, &a) == VK_SUCCESS, "A: 512 MiB");
    gi.memory = a;
    CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &fd) == VK_SUCCESS, "export A, keep the fd open");
    hami_vkFreeMemory(dev, a, NULL);
    CHECK(g_used == (512ull << 20), "the open fd keeps A charged after A is freed");
    CHECK(hami_vkAllocateMemory(dev, &big, NULL, &c) == VK_ERROR_OUT_OF_DEVICE_MEMORY,
          "512 MiB held by the open fd + 768 MiB exceeds 1 GiB");
    close(fd);
    CHECK(hami_vkAllocateMemory(dev, &big, NULL, &c) == VK_SUCCESS,
          "after the fd is closed the charge is released and 768 MiB fits");
    hami_vkFreeMemory(dev, c, NULL);
    CHECK(g_used == 0, "nothing left charged");
    printf("ok (%s): an open exported fd holds the charge until it is closed\n", mode);

    /* The application dup()s the exported fd and closes the original: the
     * dup still holds the payload, so the charge follows it. */
    CHECK(hami_vkAllocateMemory(dev, info, NULL, &a) == VK_SUCCESS, "A: 512 MiB");
    gi.memory = a;
    CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &fd) == VK_SUCCESS, "export A");
    int kept = dup(fd);
    close(fd);
    hami_vkFreeMemory(dev, a, NULL);
    CHECK(g_used == (512ull << 20), "the application's dup keeps A charged after the original is closed");
    close(kept);
    CHECK(hami_vkAllocateMemory(dev, &big, NULL, &c) == VK_SUCCESS, "released once the dup is closed too");
    hami_vkFreeMemory(dev, c, NULL);
    CHECK(g_used == 0, "nothing left charged");
    printf("ok (%s): a dup of the exported fd keeps the charge until it is closed\n", mode);

    /* A different payload arrives under the number of a closed exported fd:
     * it is not that export, so it is charged on its own. */
    CHECK(hami_vkAllocateMemory(dev, info, NULL, &a) == VK_SUCCESS, "A: 512 MiB");
    gi.memory = a;
    CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &fd) == VK_SUCCESS, "export A");
    close(fd);
    int other = eventfd(0, EFD_CLOEXEC);
    CHECK(other >= 0, "open another file");
    if (other != fd) {
        CHECK(dup2(other, fd) == fd, "another file now has A's old fd number");
        close(other);
    }
    imp.fd = fd;
    CHECK(hami_vkAllocateMemory(dev, &imported, NULL, &b) == VK_SUCCESS, "import under the reused number");
    CHECK(g_used == (1024ull << 20), "the different payload is charged on its own");
    hami_vkFreeMemory(dev, b, NULL);
    hami_vkFreeMemory(dev, a, NULL);
    CHECK(g_used == 0, "both released");
    printf("ok (%s): a different payload under a reused fd number is charged on its own\n", mode);

    /* Export, close, free, repeated: a long-running interop application must
     * not run into a false out-of-memory. */
    for (int i = 0; i < 4; i++) {
        CHECK(hami_vkAllocateMemory(dev, info, NULL, &a) == VK_SUCCESS, "repeated export never hits a false OOM");
        gi.memory = a;
        CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &fd) == VK_SUCCESS, "export");
        close(fd);
        hami_vkFreeMemory(dev, a, NULL);
    }
    CHECK(hami_vkAllocateMemory(dev, &big, NULL, &c) == VK_SUCCESS, "768 MiB still fits after 4 rounds");
    hami_vkFreeMemory(dev, c, NULL);
    CHECK(g_used == 0, "nothing left charged after the rounds");
    printf("ok (%s): export, close and free four times does not leak the charge\n", mode);

    /* Exporting the same live allocation again and again, closing each fd:
     * the layer's duplicates of closed exports must not pile up. */
    CHECK(hami_vkAllocateMemory(dev, info, NULL, &a) == VK_SUCCESS, "A: 512 MiB, kept alive");
    gi.memory = a;
    int before = count_open_fds();
    for (int i = 0; i < 64; i++) {
        CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &fd) == VK_SUCCESS, "export again");
        close(fd);
    }
    int after = count_open_fds();
    CHECK(before > 0 && after == before, "closed exports leave no fds behind");
    hami_vkFreeMemory(dev, a, NULL);
    CHECK(g_used == 0, "nothing left charged");
    printf("ok (%s): exporting a live allocation 64 times leaves no fds behind\n", mode);

    /* A DMA-BUF export holds the payload just like an OPAQUE_FD one. */
    CHECK(hami_vkAllocateMemory(dev, info, NULL, &a) == VK_SUCCESS, "A: 512 MiB");
    gi.memory = a;
    gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &fd) == VK_SUCCESS, "export A as a dma-buf");
    gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    hami_vkFreeMemory(dev, a, NULL);
    CHECK(g_used == (512ull << 20), "the open dma-buf fd keeps A charged");
    close(fd);
    CHECK(hami_vkAllocateMemory(dev, &big, NULL, &c) == VK_SUCCESS, "released after the dma-buf fd is closed");
    hami_vkFreeMemory(dev, c, NULL);
    CHECK(g_used == 0, "nothing left charged");
    printf("ok (%s): a dma-buf export holds the charge until its fd is closed\n", mode);

    /* The application closes its last exported fd and then uses only CUDA:
     * the reclaim hook a failed CUDA reservation calls releases the charge
     * without another Vulkan call. */
    CHECK(hami_vkAllocateMemory(dev, info, NULL, &a) == VK_SUCCESS, "A: 512 MiB");
    gi.memory = a;
    CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &fd) == VK_SUCCESS, "export A");
    hami_vkFreeMemory(dev, a, NULL);
    close(fd);
    CHECK(g_used == (512ull << 20), "still charged: no Vulkan call has run since the fd was closed");
    CHECK(g_reclaim_hook != NULL, "the layer registered a reclaim hook");
    g_reclaim_hook();
    CHECK(g_used == 0, "the reclaim hook released the closed export");
    printf("ok (%s): a failed CUDA reservation can reclaim a closed export\n", mode);

    /* Destroying the last Vulkan instance does not end an export the
     * application still holds open: the driver keeps its payload alive, so
     * the charge stays until the fd is closed. A closed one is released. */
    CHECK(hami_vkAllocateMemory(dev, info, NULL, &a) == VK_SUCCESS, "A: 512 MiB");
    gi.memory = a;
    CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &fd) == VK_SUCCESS, "export A");
    hami_vkFreeMemory(dev, a, NULL);
    CHECK(g_used == (512ull << 20), "the open fd keeps A charged");
    hami_vk_prune_closed_exports();
    CHECK(g_used == (512ull << 20), "destroying the last instance keeps the open export charged");
    close(fd);
    hami_vk_prune_closed_exports();
    CHECK(g_used == 0, "destroying the last instance releases a closed export");
    printf("ok (%s): the last vkDestroyInstance keeps open exports charged and releases closed ones\n", mode);

    /* dup2 to a lower number, then close the original: the payload is
     * still open under the new number, so it stays charged. */
    int low = eventfd(0, EFD_CLOEXEC);  /* holds a number below the export */
    CHECK(hami_vkAllocateMemory(dev, info, NULL, &a) == VK_SUCCESS, "A: 512 MiB");
    gi.memory = a;
    CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &fd) == VK_SUCCESS, "export A");
    hami_vkFreeMemory(dev, a, NULL);
    CHECK(low >= 0 && low < fd, "a lower fd number");
    close(low);
    CHECK(dup2(fd, low) == low, "dup2 the export to the lower number");
    close(fd);
    hami_vk_prune_closed_exports();
    CHECK(g_used == (512ull << 20), "the export moved by dup2 keeps its charge");
    close(low);
    hami_vk_prune_closed_exports();
    CHECK(g_used == 0, "released once the moved fd is closed");
    printf("ok (%s): an export moved to another number with dup2 keeps its charge\n", mode);

    /* Another thread keeps moving the only fd of an export between a low
     * and a high number with dup2 and close while the layer checks it: the
     * payload is open the whole time, so no check may drop the charge. */
    CHECK(hami_vkAllocateMemory(dev, info, NULL, &a) == VK_SUCCESS, "A: 512 MiB");
    gi.memory = a;
    CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &fd) == VK_SUCCESS, "export A");
    hami_vkFreeMemory(dev, a, NULL);
    /* Many other open fds between the two numbers make a scan of
     * /proc/self/fd slow enough for the move to land in the middle of it. */
    int busy[300], nbusy = 0;
    while (nbusy < 300 && (busy[nbusy] = eventfd(0, EFD_CLOEXEC)) >= 0) nbusy++;
    /* Both numbers sit above the busy fds and above anything the layer
     * opens, below the fd limit, so only the moving export uses them. */
    struct rlimit nofile;
    CHECK(getrlimit(RLIMIT_NOFILE, &nofile) == 0 && nofile.rlim_cur > (rlim_t)nbusy + 64,
          "room above the busy fds");
    int hi = nofile.rlim_cur > 1000 ? 900 : (int)nofile.rlim_cur - 8;
    int lo = (nbusy + 16 + hi) / 2;
    CHECK(dup2(fd, lo) == lo, "move the export to the low number");
    close(fd);
    struct mover m = { lo, hi, 0, 0, 0 };
    pthread_t th;
    CHECK(pthread_create(&th, NULL, move_fd, &m) == 0, "start the dup2 thread");
    int dropped = 0;
    while (!dropped && !__atomic_load_n(&m.failed, __ATOMIC_RELAXED) &&
           __atomic_load_n(&m.moves, __ATOMIC_RELAXED) < 200000) {
        hami_vk_prune_closed_exports();
        dropped = g_used != (512ull << 20);
    }
    __atomic_store_n(&m.stop, 1, __ATOMIC_RELAXED);
    pthread_join(th, NULL);
    while (nbusy > 0) close(busy[--nbusy]);
    CHECK(!m.failed, "the dup2 thread kept moving the export");
    CHECK(!dropped, "a concurrent dup2 never drops the charge of an open export");
    close(m.fd);
    hami_vk_prune_closed_exports();
    CHECK(g_used == 0, "released once the last fd is closed");
    printf("ok (%s): a concurrent dup2 never drops the charge of an open export\n", mode);
}

/* The application frees A while its exported fd is open, closes the fd and
 * makes no further Vulkan call. The reclaim thread releases the charge. Run
 * in a child so the thread does not run during the other tests. The first
 * export cannot start the thread; the second export starts it. */
static void run_reclaim_thread_case(VkDevice dev, const VkMemoryAllocateInfo *info) {
    fflush(stdout);
    pid_t pid = fork();
    CHECK(pid >= 0, "fork");
    if (pid == 0) {
        hami_vk_alloc_test_set_reclaim_thread(create_after_one_failure, 20);
        size_t base = used_now();
        VkMemoryGetFdInfoKHR gi = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
        };
        VkDeviceMemory a;
        int fd1 = -1, fd2 = -1;
        CHECK(hami_vkAllocateMemory(dev, info, NULL, &a) == VK_SUCCESS, "A: 512 MiB");
        gi.memory = a;
        CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &fd1) == VK_SUCCESS, "the export succeeds when the thread cannot start");
        CHECK(g_create_calls == 1, "the first export tried to start the thread");
        CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &fd2) == VK_SUCCESS, "second export of A");
        CHECK(g_create_calls == 2, "the second export started the thread");
        hami_vkFreeMemory(dev, a, NULL);
        CHECK(used_now() == base + (512ull << 20), "the open fds keep A charged");
        close(fd1);
        close(fd2);
        for (int i = 0; i < 200 && used_now() != base; i++) usleep(10000);
        CHECK(used_now() == base, "the reclaim thread released the closed exports");
        _exit(0);
    }
    check_child(pid, "reclaim thread case");
    printf("ok: the reclaim thread releases a closed export, and a failed start is retried\n");
}

static int real_create(pthread_t *t, const pthread_attr_t *a, void *(*fn)(void *), void *arg) {
    return pthread_create(t, a, fn, arg);
}

static int g_in_pass = 0;
static int g_slow_done = 0;
static int g_last_fd = -1;
static int g_exit_case = 0;
static int g_armed = 0;

/* Once armed, the next pass takes 200 ms. */
static void slow_pass(void) {
    if (!__atomic_load_n(&g_armed, __ATOMIC_SEQ_CST)) return;
    if (__atomic_exchange_n(&g_slow_done, 1, __ATOMIC_ACQ_REL)) return;
    __atomic_store_n(&g_in_pass, 1, __ATOMIC_SEQ_CST);
    usleep(200000);
    __atomic_store_n(&g_in_pass, 0, __ATOMIC_SEQ_CST);
}

/* Stands in for HAMi-core's exit handler: registered at the start of main,
 * before any export, so it runs after the layer's. */
static void core_exit_handler(void) {
    if (!g_exit_case) return;
    if (__atomic_load_n(&g_in_pass, __ATOMIC_SEQ_CST)) _exit(3);
    size_t held = used_now();
    close(g_last_fd);
    usleep(100000);
    _exit(used_now() == held ? 0 : 4);
}

/* exit() while the reclaim thread is in a pass: the pass ends before
 * HAMi-core's exit handler runs, and no pass starts after it. */
static void run_exit_case(VkDevice dev, const VkMemoryAllocateInfo *info) {
    fflush(stdout);
    pid_t pid = fork();
    CHECK(pid >= 0, "fork");
    if (pid == 0) {
        hami_vk_alloc_test_set_reclaim_thread(real_create, 20);
        hami_vk_alloc_test_set_locked_hook(slow_pass);  /* before the thread starts */
        VkMemoryGetFdInfoKHR gi = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
        };
        VkDeviceMemory a;
        int fd = -1;
        CHECK(hami_vkAllocateMemory(dev, info, NULL, &a) == VK_SUCCESS, "A: 512 MiB");
        gi.memory = a;
        CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &fd) == VK_SUCCESS, "export A");
        CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &g_last_fd) == VK_SUCCESS, "export A again");
        hami_vkFreeMemory(dev, a, NULL);
        close(fd);
        __atomic_store_n(&g_armed, 1, __ATOMIC_SEQ_CST);  /* this thread makes no further call */
        for (int i = 0; i < 200 && !__atomic_load_n(&g_in_pass, __ATOMIC_SEQ_CST); i++) usleep(10000);
        CHECK(__atomic_load_n(&g_in_pass, __ATOMIC_SEQ_CST), "the reclaim thread is in a pass");
        g_exit_case = 1;  /* only now: a failed check above must keep its status */
        exit(0);
    }
    int status = 0;
    CHECK(waitpid(pid, &status, 0) == pid && WIFEXITED(status), "exit case child");
    CHECK(WEXITSTATUS(status) != 3, "exit waits for the pass in progress");
    CHECK(WEXITSTATUS(status) != 4, "no pass runs after exit stopped the thread");
    CHECK(WEXITSTATUS(status) == 0, "exit case child");
    printf("ok: exit waits for a reclaim pass in progress and stops the thread\n");
}

/* exit() from a sampler while the reclaim thread waits for the gate: exit
 * must not wait for that thread. */
static void run_exit_gate_case(VkDevice dev, const VkMemoryAllocateInfo *info) {
    fflush(stdout);
    pid_t pid = fork();
    CHECK(pid >= 0, "fork");
    if (pid == 0) {
        hami_vk_alloc_test_set_reclaim_thread(real_create, 20);
        VkMemoryGetFdInfoKHR gi = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
        };
        VkDeviceMemory a;
        CHECK(hami_vkAllocateMemory(dev, info, NULL, &a) == VK_SUCCESS, "A: 512 MiB");
        gi.memory = a;
        CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &g_last_fd) == VK_SUCCESS, "export A");
        __atomic_store_n(&g_sampling, 1, __ATOMIC_SEQ_CST);
        for (int i = 0; i < 200 && !__atomic_load_n(&g_gate_waiters, __ATOMIC_SEQ_CST); i++) usleep(10000);
        CHECK(__atomic_load_n(&g_gate_waiters, __ATOMIC_SEQ_CST) == 1, "the reclaim thread waits for the gate");
        alarm(5);  /* a deadlock in exit ends the child with SIGALRM */
        g_exit_case = 1;
        exit(0);
    }
    int status = 0;
    CHECK(waitpid(pid, &status, 0) == pid, "exit gate case child");
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0, "exit does not wait for a reclaim thread blocked at the gate");
    printf("ok: exit does not wait for a reclaim thread blocked at the gate\n");
}

static int g_locked_pipe[2];
static int g_release_pipe[2];

static void block_while_locked(void) {
    char c = 1;
    CHECK(write(g_locked_pipe[1], &c, 1) == 1, "report the lock is held");
    CHECK(read(g_release_pipe[0], &c, 1) == 1, "wait for the release");
}

static void *prune_in_thread(void *arg) {
    (void)arg;
    hami_vk_prune_closed_exports();
    return NULL;
}

/* fork() while another thread holds the layer's lock, as the reclaim thread
 * can: the child must not deadlock, and must not release the parent's
 * charges. */
static void run_fork_case(VkDevice dev, const VkMemoryAllocateInfo *info) {
    size_t base = used_now();
    VkMemoryGetFdInfoKHR gi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
    };
    VkDeviceMemory a;
    int fd = -1;
    CHECK(hami_vkAllocateMemory(dev, info, NULL, &a) == VK_SUCCESS, "A: 512 MiB");
    gi.memory = a;
    CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &fd) == VK_SUCCESS, "export A");
    hami_vkFreeMemory(dev, a, NULL);
    close(fd);
    CHECK(used_now() == base + (512ull << 20), "the closed export is not released yet");

    CHECK(pipe(g_locked_pipe) == 0 && pipe(g_release_pipe) == 0, "pipes");
    hami_vk_alloc_test_set_locked_hook(block_while_locked);
    pthread_t t;
    CHECK(pthread_create(&t, NULL, prune_in_thread, NULL) == 0, "start the pruning thread");
    char c;
    CHECK(read(g_locked_pipe[0], &c, 1) == 1, "the other thread holds the lock");
    fflush(stdout);
    pid_t pid = fork();
    CHECK(pid >= 0, "fork");
    if (pid == 0) {
        alarm(5);  /* a deadlock ends the child with SIGALRM */
        hami_vk_alloc_test_set_locked_hook(NULL);
        hami_vk_prune_closed_exports();
        CHECK(used_now() == base + (512ull << 20), "the child does not release the parent's charge");
        VkDeviceMemory b;
        CHECK(hami_vkAllocateMemory(dev, info, NULL, &b) == VK_SUCCESS, "the child allocates");
        hami_vkFreeMemory(dev, b, NULL);
        CHECK(used_now() == base + (512ull << 20), "the child's own allocation is released");
        _exit(0);
    }
    CHECK(write(g_release_pipe[1], &c, 1) == 1, "release the other thread");
    CHECK(pthread_join(t, NULL) == 0, "join the pruning thread");
    hami_vk_alloc_test_set_locked_hook(NULL);
    check_child(pid, "the child did not deadlock and kept the parent's charge");
    CHECK(used_now() == base, "the parent's own pass released the closed export");
    close(g_locked_pipe[0]);
    close(g_locked_pipe[1]);
    close(g_release_pipe[0]);
    close(g_release_pipe[1]);
    printf("ok: a child forked while the lock is held does not deadlock or release the parent's charges\n");
}

int main(void) {
    hami_vk_alloc_test_set_reclaim_thread(no_thread, 1000);
    CHECK(atexit(core_exit_handler) == 0, "register the stand-in exit handler");
    /* A dispatchable handle points at its dispatch key, read on registration. */
    static void *dev_obj[1] = {(void *)0x1};
    VkDevice dev = (VkDevice)dev_obj;
    hami_device_dispatch_t *d = hami_device_register(dev, (VkPhysicalDevice)0x2, NULL);
    d->AllocateMemory = fake_alloc;
    d->FreeMemory = fake_free;

    VkMemoryAllocateInfo info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = (512ull << 20)
    };
    VkDeviceMemory m1, m2, m3;

    CHECK(hami_vkAllocateMemory(dev, &info, NULL, &m1) == VK_SUCCESS, "first 512 MiB fits");
    CHECK(hami_vkAllocateMemory(dev, &info, NULL, &m2) == VK_SUCCESS, "second 512 MiB fits");
    CHECK(hami_vkAllocateMemory(dev, &info, NULL, &m3) == VK_ERROR_OUT_OF_DEVICE_MEMORY, "third 512 MiB exceeds 1 GiB");

    hami_vkFreeMemory(dev, m1, NULL);
    CHECK(hami_vkAllocateMemory(dev, &info, NULL, &m3) == VK_SUCCESS, "fits again after a free");
    printf("ok: allocate/free budget enforced\n");

    /* The budget is full now. A memory type in a host (system RAM) heap is
     * not GPU memory, so it is allocated without a charge. */
    d->vram_type_mask = 0x1;  /* only type 0 is VRAM */
    VkMemoryAllocateInfo host = info;
    host.memoryTypeIndex = 1;
    size_t full = g_used;
    VkDeviceMemory mh;
    CHECK(hami_vkAllocateMemory(dev, &host, NULL, &mh) == VK_SUCCESS, "host-memory type is not limited");
    CHECK(g_used == full, "host-memory type is not charged");
    CHECK(hami_vkAllocateMemory(dev, &info, NULL, &m1) == VK_ERROR_OUT_OF_DEVICE_MEMORY, "VRAM type is still limited");
    hami_vkFreeMemory(dev, mh, NULL);
    CHECK(g_used == full, "freeing the host-memory allocation releases nothing");
    d->vram_type_mask = ~0u;
    printf("ok: host-memory types are not charged\n");

    /* Not resolvable yet: the allocation fails before the driver is called,
     * because it could never be charged once the device resolves. */
    int before = g_driver_allocs;
    size_t used = g_used;
    g_index = -2;  /* HAMI_VK_TRANSIENT */
    CHECK(hami_vkAllocateMemory(dev, &info, NULL, &m1) == VK_ERROR_OUT_OF_DEVICE_MEMORY, "unresolved device fails");
    CHECK(g_driver_allocs == before && g_used == used, "unresolved device: no driver call, no charge");
    /* A device HAMi does not track is allocated without a charge. */
    g_index = -1;  /* HAMI_VK_NO_MATCH */
    CHECK(hami_vkAllocateMemory(dev, &info, NULL, &m1) == VK_SUCCESS, "untracked device allocates");
    CHECK(g_driver_allocs == before + 1 && g_used == used, "untracked device is not charged");
    printf("ok: unresolved device fails, untracked device is not charged\n");
    g_index = 0;

    /* Destroying the device releases what the application left unfreed. */
    hami_vk_release_device_memory(dev);
    CHECK(g_used == 0, "device destroy releases every charge it still held");
    printf("ok: charges left unfreed are released on device destroy\n");

    /* A device group spanning GPU 0 and GPU 1: every allocation is charged
     * on both GPUs, whatever its device mask or memory type, and both are
     * rolled back if one does not fit. */
    static void *gdev_obj[1] = {(void *)0x3};
    VkDevice gdev = (VkDevice)gdev_obj;
    hami_device_dispatch_t *gd = hami_device_register(gdev, (VkPhysicalDevice)0x2, NULL);
    gd->AllocateMemory = fake_alloc;
    gd->FreeMemory = fake_free;
    gd->group_count = 2;
    gd->group[1] = PHYS_GPU1;
    VkMemoryAllocateFlagsInfo fl = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_MASK_BIT,
        .deviceMask = 0x2,
    };
    VkMemoryAllocateInfo small = info;
    small.allocationSize = 256ull << 20;
    VkMemoryAllocateInfo on_gpu1 = small;
    on_gpu1.pNext = &fl;
    VkDeviceMemory g1, g2, g3;
    CHECK(hami_vkAllocateMemory(gdev, &info, NULL, &g1) == VK_SUCCESS, "512 MiB on the group");
    CHECK(g_used_dev[0] == (512ull << 20) && g_used_dev[1] == (512ull << 20), "charged on GPU 0 and GPU 1");
    CHECK(hami_vkAllocateMemory(gdev, &on_gpu1, NULL, &g2) == VK_SUCCESS, "256 MiB, deviceMask GPU 1");
    CHECK(g_used_dev[0] == (768ull << 20) && g_used_dev[1] == (768ull << 20),
          "a device mask still charges every member");
    hami_vkFreeMemory(gdev, g2, NULL);
    VkMemoryAllocateInfo other_type = small;
    other_type.memoryTypeIndex = 1;
    CHECK(hami_vkAllocateMemory(gdev, &other_type, NULL, &g2) == VK_SUCCESS, "256 MiB from memory type 1");
    CHECK(g_used_dev[0] == (768ull << 20) && g_used_dev[1] == (768ull << 20),
          "any memory type charges every member");
    hami_vkFreeMemory(gdev, g2, NULL);
    /* Another process of the pod has taken 512 MiB on GPU 1 only. */
    g_used_dev[1] += 512ull << 20;
    CHECK(hami_vkAllocateMemory(gdev, &info, NULL, &g3) == VK_ERROR_OUT_OF_DEVICE_MEMORY,
          "GPU 1 is full, so the group allocation is refused");
    CHECK(g_used_dev[0] == (512ull << 20), "the GPU 0 reservation of the refused allocation was rolled back");
    g_used_dev[1] -= 512ull << 20;
    hami_vkFreeMemory(gdev, g1, NULL);
    CHECK(g_used == 0 && g_used_dev[0] == 0 && g_used_dev[1] == 0, "group allocations released on both GPUs");
    printf("ok: a device-group allocation is charged on every GPU, with rollback\n");

    d->GetMemoryFdKHR = fake_get_fd;
    VkMemoryGetFdInfoKHR gi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    int efd = 7;
    /* Memory without a HAMi charge is exported as the driver returned it:
     * the layer adds no tracking, so it needs no fd of its own even when
     * none is left (this is the first export, before the layer has any). */
    struct rlimit old_lim, lim;
    CHECK(getrlimit(RLIMIT_NOFILE, &old_lim) == 0, "getrlimit");
    lim = old_lim;
    lim.rlim_cur = 64;
    CHECK(setrlimit(RLIMIT_NOFILE, &lim) == 0, "lower the fd limit");
    int filler[64], nfill = 0, x;
    g_index = -1;  /* HAMI_VK_NO_MATCH: a GPU HAMi does not track */
    CHECK(hami_vkAllocateMemory(dev, &info, NULL, &m1) == VK_SUCCESS, "uncharged allocation");
    g_index = 0;
    while (nfill < 64 && (x = open("/dev/null", O_RDONLY)) >= 0) filler[nfill++] = x;
    CHECK(nfill > 0 && errno == EMFILE, "fill the fd table");
    close(filler[--nfill]);  /* exactly one fd left: the driver's */
    gi.memory = m1;
    CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &efd) == VK_SUCCESS && efd >= 0,
          "an uncharged export succeeds with no fd left for a duplicate");
    close(efd);
    while (nfill > 0) close(filler[--nfill]);
    CHECK(setrlimit(RLIMIT_NOFILE, &old_lim) == 0, "restore the fd limit");
    hami_vkFreeMemory(dev, m1, NULL);
    CHECK(g_used == 0, "nothing left charged");
    printf("ok: an uncharged export is returned unchanged even with no fd left\n");

    /* The reclaim hook cannot be registered yet (the layer library cannot
     * be pinned): a charged export fails without leaking an fd, the
     * allocation keeps its charge, and the next export registers it. */
    CHECK(hami_vkAllocateMemory(dev, &info, NULL, &m1) == VK_SUCCESS, "512 MiB to export");
    gi.memory = m1;
    int fds_before = count_open_fds();
    g_pin_fails = 1;
    CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &efd) == VK_ERROR_OUT_OF_HOST_MEMORY,
          "a charged export fails while the reclaim hook cannot be registered");
    CHECK(efd == -1 && count_open_fds() == fds_before, "the failed export leaks no fd");
    CHECK(g_reclaim_hook == NULL && g_used == (512ull << 20), "no hook yet, the allocation keeps its charge");
    g_pin_fails = 0;
    CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &efd) == VK_SUCCESS && efd >= 0,
          "the next export registers the hook and succeeds");
    CHECK(g_reclaim_hook != NULL && g_pin_calls == 2, "registration was retried");
    int efd2 = -1;
    CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &efd2) == VK_SUCCESS && g_pin_calls == 2,
          "a registered hook is not registered again");
    close(efd);
    close(efd2);
    hami_vkFreeMemory(dev, m1, NULL);
    hami_vk_prune_closed_exports();
    CHECK(g_used == 0, "nothing left charged");
    printf("ok: a charged export fails until the reclaim hook is registered, then registers it\n");

    run_reclaim_thread_case(dev, &info);
    run_exit_case(dev, &info);
    run_exit_gate_case(dev, &info);
    run_fork_case(dev, &info);

    run_fd_cases(dev, d, &info, "epoll");

    /* The application closes the layer's epoll fd and puts its own epoll
     * instance under the same number, right between the layer's check of
     * the instance and its EPOLL_CTL_ADD for an export (epoll_ctl below
     * makes the swap at that call). Every epoll instance has the same inode;
     * the layer must still never register in the application's instance,
     * keep every hold, and fail charged exports from then on. */
    CHECK(hami_vkAllocateMemory(dev, &info, NULL, &m1) == VK_SUCCESS, "A: 512 MiB");
    gi.memory = m1;
    CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &efd) == VK_SUCCESS, "export A");
    hami_vkFreeMemory(dev, m1, NULL);
    int ep = find_epoll_fd();
    CHECK(ep >= 0, "found the layer's epoll fd");
    CHECK(hami_vkAllocateMemory(dev, &info, NULL, &m1) == VK_SUCCESS, "B: 512 MiB");
    gi.memory = m1;
    efd2 = -1;
    g_swap_epoll_fd = ep;
    VkResult swapped = hami_vkGetMemoryFdKHR(dev, &gi, &efd2);
    CHECK(g_swap_epoll_fd == -1, "the epoll fd was swapped during the export");
    int app_ev = eventfd(0, EFD_CLOEXEC);
    struct epoll_event app_reg = { .events = EPOLLIN, .data.u64 = 0x1234 };
    CHECK(epoll_ctl(ep, EPOLL_CTL_ADD, app_ev, &app_reg) == 0, "the application registers its own fd");
    char path[64], buf[512] = { 0 };
    snprintf(path, sizeof path, "/proc/self/fdinfo/%d", ep);
    FILE *fi = fopen(path, "r");
    size_t nread = fi ? fread(buf, 1, sizeof buf - 1, fi) : 0;
    if (fi) fclose(fi);
    buf[nread] = 0;
    char *first = strstr(buf, "tfd:");
    CHECK(first != NULL && strstr(first + 4, "tfd:") == NULL,
          "the layer registered nothing in the application's epoll instance");
    hami_vk_prune_closed_exports();
    CHECK(g_used == (1024ull << 20), "A's open export and B keep their charges");
    if (swapped == VK_SUCCESS) close(efd2);
    efd2 = -1;
    CHECK(hami_vkGetMemoryFdKHR(dev, &gi, &efd2) != VK_SUCCESS && efd2 == -1,
          "a charged export fails once the layer lost its epoll instance");
    hami_vkFreeMemory(dev, m1, NULL);
    close(app_ev);
    close(ep);
    close(efd);
    printf("ok: an epoll fd replaced during an export keeps every hold and fails charged exports\n");

    CHECK(g_gate_depth == 0, "every memory-op gate enter has a matching leave");
    printf("ok: memory-op gate balanced\n");
    return 0;
}
