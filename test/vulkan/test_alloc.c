#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <unistd.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <linux/filter.h>
#include <linux/kcmp.h>
#include <linux/seccomp.h>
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
static int g_gate_depth = 0;
void hami_budget_op_enter(void) { g_gate_depth++; }
void hami_budget_op_leave(void) { g_gate_depth--; }

/* Each GPU has its own 1 GiB limit; g_used is the sum over GPUs. */
static size_t g_used_dev[2] = { 0, 0 };
int hami_budget_reserve(int dev, size_t size) {
    CHECK(g_gate_depth > 0, "reserve runs inside the memory-op gate");
    CHECK(dev >= 0 && dev < 2, "reserve on a known GPU");
    if (g_used_dev[dev] + size > BUDGET) {
        return 0;
    }
    g_used_dev[dev] += size;
    g_used += size;
    return 1;
}
void hami_budget_release(int dev, size_t size) {
    CHECK(g_gate_depth > 0, "release runs inside the memory-op gate");
    g_used_dev[dev] -= size;
    g_used -= size;
}

/* Reclaim hook stub: keeps what the layer registers, so a test can call it
 * the way a failed CUDA reservation would. */
static void (*g_reclaim_hook)(void) = NULL;
void hami_budget_set_reclaim_hook(void (*hook)(void)) { g_reclaim_hook = hook; }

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

/* Every export is a new open file, like the driver's. */
static VkResult VKAPI_CALL fake_get_fd(VkDevice d, const VkMemoryGetFdInfoKHR *i, int *fd) {
    (void)d;
    (void)i;
    *fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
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

static int kcmp_available(void) {
    int a = open("/dev/null", O_RDONLY), b = dup(a);
    int64_t r = syscall(SYS_kcmp, getpid(), getpid(), KCMP_FILE, a, b);
    close(a);
    close(b);
    return r == 0;
}

#ifndef F_DUPFD_QUERY
#define F_DUPFD_QUERY (1024 + 3)
#endif

/* The default Docker seccomp profile denies kcmp without CAP_SYS_PTRACE;
 * this filter does the same for the current process. With also_query it
 * also fails fcntl(F_DUPFD_QUERY), as a kernel before 6.10 does, so the
 * layer falls back to its file status flag check. */
static int deny_kcmp(int also_query) {
    struct sock_filter f[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_kcmp, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_fcntl, 0, 3),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[1])),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, F_DUPFD_QUERY, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EINVAL & SECCOMP_RET_DATA)),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    if (!also_query) f[3] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
    struct sock_fprog prog = { (uint16_t)(sizeof(f) / sizeof(f[0])), f };
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) return -1;
    return prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog);
}

/* The exported-fd cases, run once with kcmp and once with kcmp denied (where
 * the layer compares open files through their O_NONBLOCK status flag). The
 * budget is 1 GiB; info asks for 512 MiB. */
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
    int other = open("/dev/zero", O_RDONLY);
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
    CHECK(count_open_fds() <= before + 1, "no duplicates of closed exports pile up");
    hami_vkFreeMemory(dev, a, NULL);
    CHECK(g_used == 0, "nothing left charged");
    printf("ok (%s): exporting a live allocation 64 times does not pile up duplicates\n", mode);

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
}

int main(void) {
    VkDevice dev = (VkDevice)0x1;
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
    VkDevice gdev = (VkDevice)0x3;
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

    if (kcmp_available()) {
        run_fd_cases(dev, d, &info, "kcmp");
    } else {
        printf("skip: kcmp is not available here; the child below covers the fd cases\n");
    }

    /* Without kcmp (EPERM, as under the default Docker and Kubernetes
     * RuntimeDefault seccomp profiles) the same cases must hold: once with
     * F_DUPFD_QUERY where the kernel has it, once with only the file status
     * flag check left. */
    for (int also_query = 0; also_query <= 1; also_query++) {
        fflush(stdout);
        pid_t child = fork();
        if (child == 0) {
            CHECK(deny_kcmp(also_query) == 0, "install a seccomp filter that denies kcmp");
            run_fd_cases(dev, d, &info, also_query ? "kcmp and F_DUPFD_QUERY denied" : "kcmp denied");
            CHECK(g_gate_depth == 0, "every memory-op gate enter has a matching leave in the child");
            fflush(stdout);
            _exit(0);
        }
        int status = 0;
        CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
              "the kcmp-denied child passed");
    }

    CHECK(g_gate_depth == 0, "every memory-op gate enter has a matching leave");
    printf("ok: memory-op gate balanced\n");
    return 0;
}
