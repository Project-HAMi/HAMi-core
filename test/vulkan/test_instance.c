#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include "vulkan/dispatch.h"

/* Fails the test with a nonzero exit instead of assert(), so the checks
 * stay live when the test is built with NDEBUG. */
#define CHECK(cond, msg)                          \
    do {                                          \
        if (!(cond)) {                            \
            fprintf(stderr, "FAIL: %s\n", (msg)); \
            exit(1);                              \
        }                                         \
    } while (0)

/* The test links with -Wl,--wrap=malloc, so malloc calls made by layer.c
 * and dispatch.c come here; libc's own allocations are not affected. */
void *__real_malloc(size_t size);
static int g_fail_next_malloc = 0;
void *__wrap_malloc(size_t size) {
    if (g_fail_next_malloc) {
        g_fail_next_malloc = 0;
        return NULL;
    }
    return __real_malloc(size);
}

/* Hooks from the other layer sources; vkCreateInstance never calls them. */
VKAPI_ATTR VkResult VKAPI_CALL hami_vkAllocateMemory(VkDevice d, const VkMemoryAllocateInfo *i,
                                                     const VkAllocationCallbacks *a, VkDeviceMemory *m) {
    (void)d; (void)i; (void)a; (void)m;
    return VK_ERROR_INITIALIZATION_FAILED;
}
VKAPI_ATTR void VKAPI_CALL hami_vkFreeMemory(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks *a) {
    (void)d; (void)m; (void)a;
}
VKAPI_ATTR VkResult VKAPI_CALL hami_vkGetMemoryFdKHR(VkDevice d, const VkMemoryGetFdInfoKHR *i, int *fd) {
    (void)d; (void)i; (void)fd;
    return VK_ERROR_INITIALIZATION_FAILED;
}
VKAPI_ATTR void VKAPI_CALL hami_vkGetPhysicalDeviceMemoryProperties(VkPhysicalDevice p,
                                                                    VkPhysicalDeviceMemoryProperties *o) {
    (void)p; (void)o;
}
VKAPI_ATTR void VKAPI_CALL hami_vkGetPhysicalDeviceMemoryProperties2(VkPhysicalDevice p,
                                                                     VkPhysicalDeviceMemoryProperties2 *o) {
    (void)p; (void)o;
}
static int g_prune_calls = 0;
static int g_release_dev_calls = 0;
void hami_vk_prune_closed_exports(void) { g_prune_calls++; }
void hami_vk_release_device_memory(VkDevice d) {
    (void)d;
    g_release_dev_calls++;
}

/* A dispatchable handle starts with the loader's dispatch table pointer. */
typedef struct { void *loader_table; } fake_handle_t;
static int table;
static fake_handle_t inst = {&table};
static int churn_table;
static fake_handle_t inst_churn = {&churn_table};
static int fork_table;
static fake_handle_t inst_fork = {&fork_table};
#define DEV_CHURN ((VkDevice)0x4321)

static atomic_int g_churn_stop = 0;
static atomic_int g_churn_cycles = 0;
static atomic_int g_atfork_in_progress = 0;
static atomic_int g_atfork_release = 0;
static atomic_int g_lock_held = 0;
static atomic_int g_prepare_entered = 0;
static atomic_int g_lock_released = 0;
static int g_atfork_fail_calls = 0;

static int fail_atfork_enomem(void) {
    g_atfork_fail_calls++;
    return ENOMEM;
}

static int block_atfork_then_fail(void) {
    atomic_store(&g_atfork_in_progress, 1);
    while (!atomic_load(&g_atfork_release)) {
        sched_yield();
    }
    return ENOMEM;
}

static void *register_during_fork(void *arg) {
    (void)arg;
    CHECK(hami_instance_register((VkInstance)&inst_fork, next_gipa) == NULL,
          "parent register fails after injected ENOMEM");
    return NULL;
}

static void on_prepare_enter(void) {
    atomic_store(&g_prepare_entered, 1);
}

static void hold_lock_for_fork(void) {
    atomic_store(&g_lock_held, 1);
    while (!atomic_load(&g_prepare_entered)) {
        sched_yield();
    }
    atomic_store(&g_lock_released, 1);
}

static int g_create_calls = 0;
static uint32_t g_seen_count = 0;
static const char *g_seen_last = NULL;

static VKAPI_ATTR VkResult VKAPI_CALL next_create(const VkInstanceCreateInfo *ci,
                                                  const VkAllocationCallbacks *a, VkInstance *out) {
    (void)a;
    g_create_calls++;
    g_seen_count = ci->enabledExtensionCount;
    g_seen_last = g_seen_count ? ci->ppEnabledExtensionNames[g_seen_count - 1] : NULL;
    *out = (VkInstance)&inst;
    return VK_SUCCESS;
}

static int g_destroy_calls = 0;
static VKAPI_ATTR void VKAPI_CALL next_destroy(VkInstance i, const VkAllocationCallbacks *a) {
    (void)a;
    CHECK(i == (VkInstance)&inst, "the created instance is destroyed");
    g_destroy_calls++;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL next_gipa(VkInstance i, const char *name) {
    (void)i;
    if (strcmp(name, "vkCreateInstance") == 0) return (PFN_vkVoidFunction)next_create;
    if (strcmp(name, "vkDestroyInstance") == 0) return (PFN_vkVoidFunction)next_destroy;
    return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL next_gipa_no_create(VkInstance i, const char *name) {
    (void)i;
    (void)name;
    return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL next_gipa_no_destroy(VkInstance i, const char *name) {
    (void)i;
    if (strcmp(name, "vkCreateInstance") == 0) return (PFN_vkVoidFunction)next_create;
    return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL dummy_gdpa(VkDevice d, const char *name) {
    (void)d;
    (void)name;
    return NULL;
}

static void *churn_registry(void *arg) {
    (void)arg;
    while (!atomic_load(&g_churn_stop)) {
        hami_instance_register((VkInstance)&inst_churn, next_gipa);
        hami_device_register(DEV_CHURN, (VkPhysicalDevice)&inst_churn, dummy_gdpa);
        hami_device_unregister(DEV_CHURN);
        hami_instance_unregister((VkInstance)&inst_churn);
        atomic_fetch_add(&g_churn_cycles, 1);
    }
    return NULL;
}

static void *contend_snapshot(void *arg) {
    (void)arg;
    hami_instance_dispatch_t snap;
    CHECK(hami_instance_snapshot((VkInstance)&inst_fork, &snap) == 0,
          "background snapshot succeeds");
    return NULL;
}

/* Exported by layer.c. */
VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(
    VkNegotiateLayerInterface *pVersionStruct);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char *pName);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device, const char *pName);

/* Calls the layer's vkCreateInstance the way the loader does, for a
 * Vulkan 1.0 application that enables only
 * VK_KHR_external_memory_capabilities, so the layer has to add
 * VK_KHR_get_physical_device_properties2. */
static VkResult create(VkInstance *out) {
    VkLayerInstanceLink link = {0};
    link.pfnNextGetInstanceProcAddr = next_gipa;
    VkLayerInstanceCreateInfo chain = {0};
    chain.sType = VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO;
    chain.function = VK_LAYER_LINK_INFO;
    chain.u.pLayerInfo = &link;
    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_0;
    const char *exts[] = {"VK_KHR_external_memory_capabilities"};
    VkInstanceCreateInfo ci = {0};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pNext = &chain;
    ci.pApplicationInfo = &app;
    ci.enabledExtensionCount = 1;
    ci.ppEnabledExtensionNames = exts;
    PFN_vkCreateInstance hook = (PFN_vkCreateInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
    CHECK(hook != NULL, "layer resolves vkCreateInstance");
    return hook(&ci, NULL, out);
}

int main(void) {
    /* A failed pthread_atfork() must prevent publishing registry entries and
     * leave initialization retriable once resources recover. */
    hami_instance_dispatch_t early_snap;
    hami_device_dispatch_t early_dev_snap;
    hami_dispatch_test_set_atfork_hook(fail_atfork_enomem);
    CHECK(hami_instance_register((VkInstance)&inst, next_gipa) == NULL,
          "hami_instance_register fails when pthread_atfork fails");
    CHECK(hami_instance_snapshot((VkInstance)&inst, &early_snap) == -1,
          "failed atfork leaves instance registry empty");
    CHECK(hami_device_register(DEV_CHURN, (VkPhysicalDevice)&inst, dummy_gdpa) == NULL,
          "hami_device_register fails when pthread_atfork fails");
    CHECK(hami_device_snapshot(DEV_CHURN, &early_dev_snap) == -1,
          "failed atfork leaves device registry empty");
    CHECK(g_atfork_fail_calls == 2,
          "each register attempt retried pthread_atfork after failure");
    hami_dispatch_test_set_atfork_hook(NULL);
    printf("ok: failed pthread_atfork rejects registration and stays retriable\n");

    /* If fork() interrupts an in-progress pthread_atfork() registration in the
     * parent before any handler exists, the child must recover and register
     * without blocking on inherited parent state. */
    atomic_store(&g_atfork_in_progress, 0);
    atomic_store(&g_atfork_release, 0);
    hami_dispatch_test_set_atfork_hook(block_atfork_then_fail);
    pthread_t init_tid;
    CHECK(pthread_create(&init_tid, NULL, register_during_fork, NULL) == 0,
          "start interrupted-init worker thread");
    while (!atomic_load(&g_atfork_in_progress)) {
        sched_yield();
    }
    fflush(stdout);
    pid_t init_child = fork();
    CHECK(init_child >= 0, "fork during in-progress atfork init succeeds");
    if (init_child == 0) {
        alarm(2);
        hami_dispatch_test_set_atfork_hook(NULL);
        hami_instance_dispatch_t child_snap;
        int ok = hami_instance_register((VkInstance)&inst_fork, next_gipa) != NULL &&
                 hami_instance_snapshot((VkInstance)&inst_fork, &child_snap) == 0 &&
                 child_snap.next_gipa == next_gipa;
        hami_instance_unregister((VkInstance)&inst_fork);
        _exit(ok ? 0 : 1);
    }
    int init_status = 0;
    pid_t init_waited;
    do {
        init_waited = waitpid(init_child, &init_status, 0);
    } while (init_waited < 0 && errno == EINTR);
    atomic_store(&g_atfork_release, 1);
    CHECK(pthread_join(init_tid, NULL) == 0, "join interrupted-init worker thread");
    hami_dispatch_test_set_atfork_hook(NULL);
    CHECK(init_waited == init_child, "waitpid returns interrupted-init child");
    CHECK(WIFEXITED(init_status) && WEXITSTATUS(init_status) == 0,
          "child recovers and installs atfork handlers after interrupted init");
    printf("ok: child recovers when fork interrupts atfork registration\n");

    /* The extension list cannot be allocated: the layer must fail the
     * call and must not create the instance below it without the
     * extension, since the heap could then not be clamped. */
    VkInstance out = VK_NULL_HANDLE;
    g_fail_next_malloc = 1;
    VkResult r = create(&out);
    CHECK(g_fail_next_malloc == 0, "the layer asked for memory for the extension list");
    CHECK(r == VK_ERROR_OUT_OF_HOST_MEMORY, "failed allocation returns VK_ERROR_OUT_OF_HOST_MEMORY");
    CHECK(g_create_calls == 0, "no instance is created below the layer");
    printf("ok: a failed extension list allocation fails vkCreateInstance\n");

    /* Normal case: the layer appends the extension and creates the instance. */
    r = create(&out);
    CHECK(r == VK_SUCCESS, "vkCreateInstance succeeds");
    CHECK(g_create_calls == 1, "the instance is created once");
    CHECK(g_seen_count == 2, "one extension is added");
    CHECK(g_seen_last && strcmp(g_seen_last, "VK_KHR_get_physical_device_properties2") == 0,
          "VK_KHR_get_physical_device_properties2 is added");
    PFN_vkDestroyInstance destroy = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(out, "vkDestroyInstance");
    CHECK(destroy != NULL, "layer resolves vkDestroyInstance");
    destroy(out, NULL);
    CHECK(g_destroy_calls == 1, "vkDestroyInstance reaches the driver");
    printf("ok: a Vulkan 1.0 instance gets VK_KHR_get_physical_device_properties2\n");

    /* NULL negotiation struct and NULL proc names must return cleanly. */
    CHECK(vkNegotiateLoaderLayerInterfaceVersion(NULL) == VK_ERROR_INITIALIZATION_FAILED,
          "negotiate(NULL) fails cleanly");
    CHECK(vkGetInstanceProcAddr(VK_NULL_HANDLE, NULL) == NULL,
          "vkGetInstanceProcAddr(NULL, NULL) returns NULL");
    CHECK(vkGetDeviceProcAddr(VK_NULL_HANDLE, NULL) == NULL,
          "vkGetDeviceProcAddr(NULL, NULL) returns NULL");

    /* vkCreateInstance NULL argument and missing-next-proc guards. */
    PFN_vkCreateInstance create_hook =
        (PFN_vkCreateInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
    CHECK(create_hook != NULL, "layer resolves vkCreateInstance");
    CHECK(create_hook(NULL, NULL, &out) == VK_ERROR_INITIALIZATION_FAILED,
          "vkCreateInstance(NULL createInfo) fails cleanly");

    VkLayerInstanceLink null_link = {0};
    VkLayerInstanceCreateInfo null_chain = {0};
    null_chain.sType = VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO;
    null_chain.function = VK_LAYER_LINK_INFO;
    null_chain.u.pLayerInfo = &null_link;
    VkInstanceCreateInfo bad_ci = {0};
    bad_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    bad_ci.pNext = &null_chain;
    CHECK(create_hook(&bad_ci, NULL, NULL) == VK_ERROR_INITIALIZATION_FAILED,
          "vkCreateInstance(NULL out) fails cleanly");
    CHECK(create_hook(&bad_ci, NULL, &out) == VK_ERROR_INITIALIZATION_FAILED,
          "vkCreateInstance with null next_gipa fails cleanly");

    null_link.pfnNextGetInstanceProcAddr = next_gipa_no_create;
    null_chain.u.pLayerInfo = &null_link;
    CHECK(create_hook(&bad_ci, NULL, &out) == VK_ERROR_INITIALIZATION_FAILED,
          "vkCreateInstance with unresolved next vkCreateInstance fails cleanly");

    null_link.pfnNextGetInstanceProcAddr = next_gipa;
    null_chain.u.pLayerInfo = &null_link;
    bad_ci.enabledExtensionCount = 1;
    bad_ci.ppEnabledExtensionNames = NULL;
    CHECK(create_hook(&bad_ci, NULL, &out) == VK_ERROR_INITIALIZATION_FAILED,
          "vkCreateInstance with NULL extension list fails cleanly");

    /* Destroying VK_NULL_HANDLE must be a no-op per Vulkan spec. */
    int prune_before = g_prune_calls;
    destroy(VK_NULL_HANDLE, NULL);
    CHECK(g_prune_calls == prune_before, "vkDestroyInstance(VK_NULL_HANDLE) is a no-op");

    /* Destroying an instance whose next layer omitted vkDestroyInstance must not crash. */
    VkLayerInstanceLink nodestroy_link = {0};
    nodestroy_link.pfnNextGetInstanceProcAddr = next_gipa_no_destroy;
    VkLayerInstanceCreateInfo nodestroy_chain = {0};
    nodestroy_chain.sType = VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO;
    nodestroy_chain.function = VK_LAYER_LINK_INFO;
    nodestroy_chain.u.pLayerInfo = &nodestroy_link;
    VkApplicationInfo app11 = {0};
    app11.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app11.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ci11 = {0};
    ci11.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci11.pNext = &nodestroy_chain;
    ci11.pApplicationInfo = &app11;
    CHECK(create_hook(&ci11, NULL, &out) == VK_SUCCESS,
          "vkCreateInstance succeeds when next vkDestroyInstance is NULL");
    destroy(out, NULL);
    CHECK(g_prune_calls == prune_before + 1,
          "vkDestroyInstance still unregisters and prunes when next DestroyInstance is NULL");

    /* vkCreateDevice NULL guards and vkDestroyDevice(VK_NULL_HANDLE) no-op. */
    PFN_vkCreateDevice create_dev =
        (PFN_vkCreateDevice)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateDevice");
    CHECK(create_dev != NULL, "layer resolves vkCreateDevice");
    VkDevice dev_out = VK_NULL_HANDLE;
    CHECK(create_dev(VK_NULL_HANDLE, NULL, NULL, &dev_out) == VK_ERROR_INITIALIZATION_FAILED,
          "vkCreateDevice(NULL createInfo) fails cleanly");

    VkLayerDeviceLink dev_link = {0};
    VkLayerDeviceCreateInfo dev_chain = {0};
    dev_chain.sType = VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO;
    dev_chain.function = VK_LAYER_LINK_INFO;
    dev_chain.u.pLayerInfo = &dev_link;
    VkDeviceCreateInfo dev_ci = {0};
    dev_ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_ci.pNext = &dev_chain;
    CHECK(create_dev(VK_NULL_HANDLE, &dev_ci, NULL, NULL) == VK_ERROR_INITIALIZATION_FAILED,
          "vkCreateDevice(NULL out) fails cleanly");
    dev_link.pfnNextGetInstanceProcAddr = next_gipa;
    dev_link.pfnNextGetDeviceProcAddr = NULL;
    dev_chain.u.pLayerInfo = &dev_link;
    CHECK(create_dev(VK_NULL_HANDLE, &dev_ci, NULL, &dev_out) == VK_ERROR_INITIALIZATION_FAILED,
          "vkCreateDevice with null next_gdpa fails cleanly");
    dev_link.pfnNextGetInstanceProcAddr = NULL;
    dev_link.pfnNextGetDeviceProcAddr = dummy_gdpa;
    dev_chain.u.pLayerInfo = &dev_link;
    CHECK(create_dev(VK_NULL_HANDLE, &dev_ci, NULL, &dev_out) == VK_ERROR_INITIALIZATION_FAILED,
          "vkCreateDevice with null next_gipa fails cleanly");

    PFN_vkDestroyDevice destroy_dev =
        (PFN_vkDestroyDevice)vkGetDeviceProcAddr(VK_NULL_HANDLE, "vkDestroyDevice");
    CHECK(destroy_dev != NULL, "layer resolves vkDestroyDevice");
    int release_before = g_release_dev_calls;
    destroy_dev(VK_NULL_HANDLE, NULL);
    CHECK(g_release_dev_calls == release_before, "vkDestroyDevice(VK_NULL_HANDLE) is a no-op");
    printf("ok: Vulkan layer entry points guard NULL pointers and VK_NULL_HANDLE\n");

    /* Snapshot NULL-argument guards. */
    hami_instance_dispatch_t inst_snap;
    hami_device_dispatch_t dev_snap;
    CHECK(hami_instance_snapshot(VK_NULL_HANDLE, &inst_snap) == -1,
          "hami_instance_snapshot rejects VK_NULL_HANDLE");
    CHECK(hami_instance_snapshot((VkInstance)&inst, NULL) == -1,
          "hami_instance_snapshot rejects NULL out");
    CHECK(hami_instance_snapshot_for((VkPhysicalDevice)&inst, NULL) == -1,
          "hami_instance_snapshot_for rejects NULL out");
    CHECK(hami_device_snapshot(VK_NULL_HANDLE, &dev_snap) == -1,
          "hami_device_snapshot rejects VK_NULL_HANDLE");
    CHECK(hami_device_snapshot(DEV_CHURN, NULL) == -1,
          "hami_device_snapshot rejects NULL out");

    /* Concurrent register/unregister churn while proc-addr hooks look up
     * snapshots must not crash or read freed entries. */
    pthread_t churn_tid;
    CHECK(pthread_create(&churn_tid, NULL, churn_registry, NULL) == 0,
          "start registry churn thread");
    int probes = 0;
    while (probes < 5000 || atomic_load(&g_churn_cycles) < 100) {
        (void)vkGetInstanceProcAddr((VkInstance)&inst_churn, "vkUnknownProc");
        (void)vkGetDeviceProcAddr(DEV_CHURN, "vkUnknownProc");
        probes++;
        if (probes >= 5000) {
            sched_yield();
        }
    }
    atomic_store(&g_churn_stop, 1);
    CHECK(pthread_join(churn_tid, NULL) == 0, "join registry churn thread");
    printf("ok: dispatch snapshots survive concurrent register/unregister churn\n");

    /* Deterministically hold g_lock on a worker thread until
     * dispatch_fork_prepare() signals entry, so the prepare handler is
     * guaranteed to contend with the worker and wait for release before fork
     * completes. */
    CHECK(hami_instance_register((VkInstance)&inst_fork, next_gipa) != NULL,
          "register instance for fork test");
    for (int i = 0; i < 2; i++) {
        atomic_store(&g_lock_held, 0);
        atomic_store(&g_prepare_entered, 0);
        atomic_store(&g_lock_released, 0);
        hami_dispatch_test_set_lock_hold_hook(hold_lock_for_fork);
        hami_dispatch_test_set_prepare_hook(on_prepare_enter);
        pthread_t fork_tid;
        CHECK(pthread_create(&fork_tid, NULL, contend_snapshot, NULL) == 0,
              "start fork contention thread");
        while (!atomic_load(&g_lock_held)) {
            sched_yield();
        }
        fflush(stdout);
        pid_t pid = fork();
        CHECK(pid >= 0, "fork succeeds");
        if (pid == 0) {
            alarm(2);
            hami_dispatch_test_set_lock_hold_hook(NULL);
            hami_dispatch_test_set_prepare_hook(NULL);
            hami_instance_dispatch_t child_snap;
            int ok = atomic_load(&g_prepare_entered) == 1 &&
                     atomic_load(&g_lock_released) == 1 &&
                     hami_instance_snapshot((VkInstance)&inst_fork, &child_snap) == 0 &&
                     child_snap.next_gipa == next_gipa &&
                     child_snap.next == NULL;
            _exit(ok ? 0 : 1);
        }
        CHECK(atomic_load(&g_prepare_entered) == 1,
              "dispatch_fork_prepare ran before fork");
        int status = 0;
        pid_t waited;
        do {
            waited = waitpid(pid, &status, 0);
        } while (waited < 0 && errno == EINTR);
        CHECK(waited == pid, "waitpid returns child");
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0,
              "child acquires dispatch snapshot after fork without deadlock");
        CHECK(pthread_join(fork_tid, NULL) == 0, "join fork contention thread");
        hami_dispatch_test_set_lock_hold_hook(NULL);
        hami_dispatch_test_set_prepare_hook(NULL);
    }
    hami_instance_unregister((VkInstance)&inst_fork);
    printf("ok: dispatch registry stays unlocked and consistent across fork()\n");
    return 0;
}
