#include "vulkan/layer.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "vulkan/dispatch.h"
#include "vulkan/physdev_index.h"
#include "include/hami_core_export.h"

/* Debug trace gated by HAMI_VK_TRACE=1.
 * Used to localize where the dispatch chain breaks; safe to leave in
 * because it's behind a runtime flag. */
#define HAMI_VK_TRACE_ENV "HAMI_VK_TRACE"
static int hami_vk_trace_enabled(void) {
    /* Hooks run on many threads; read and fill the cache atomically so the
     * first concurrent calls are not a data race. getenv() is idempotent. */
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v < 0) {
        const char *e = getenv(HAMI_VK_TRACE_ENV);
        v = (e && e[0] == '1') ? 1 : 0;
        __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    }
    return v;
}
#define HAMI_TRACE(fmt, ...) do {                                              \
    if (hami_vk_trace_enabled()) {                                              \
        fprintf(stderr, "HAMI_VK_TRACE: " fmt "\n", ##__VA_ARGS__);             \
        fflush(stderr);                                                         \
    }                                                                           \
} while (0)

/* Cached next-layer GetInstanceProcAddr from the first vkCreateInstance
 * call. Used as a fallback when GIPA is invoked with an unknown instance
 * handle (loader probes during init, or instance handles wrapped by an
 * upper layer that we haven't seen): we still need to return a valid
 * pointer so the loader/driver doesn't dereference NULL. */
static PFN_vkGetInstanceProcAddr g_first_next_gipa = NULL;
static PFN_vkGetDeviceProcAddr   g_first_next_gdpa = NULL;

/* vkCreateInstance and vkCreateDevice may run concurrently on different
 * threads, so the one-time initialization of these globals and the reads
 * in the proc-address hooks are done with atomics to avoid a data race.
 * The first writer wins; later writers leave the stored pointer intact. */
static void set_first_gipa(PFN_vkGetInstanceProcAddr p) {
    PFN_vkGetInstanceProcAddr expected = NULL;
    __atomic_compare_exchange_n(&g_first_next_gipa, &expected, p, 0,
                                __ATOMIC_RELEASE, __ATOMIC_RELAXED);
}
static void set_first_gdpa(PFN_vkGetDeviceProcAddr p) {
    PFN_vkGetDeviceProcAddr expected = NULL;
    __atomic_compare_exchange_n(&g_first_next_gdpa, &expected, p, 0,
                                __ATOMIC_RELEASE, __ATOMIC_RELAXED);
}

/* Next-layer GIPA for a vkCreateInstance in progress on this thread. The
 * downstream next_create() can call back into our GIPA with the not-yet-
 * registered instance; routing that through this, rather than the first
 * instance's cached GIPA, keeps a later instance on its own chain. */
static __thread PFN_vkGetInstanceProcAddr t_pending_next_gipa = NULL;

static VkLayerInstanceCreateInfo *find_chain_info(const VkInstanceCreateInfo *pCreateInfo,
                                                  VkLayerFunction func) {
    const VkLayerInstanceCreateInfo *ci = pCreateInfo->pNext;
    while (ci) {
        if (ci->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && ci->function == func) {
            return (VkLayerInstanceCreateInfo *)ci;
        }
        ci = (const VkLayerInstanceCreateInfo *)ci->pNext;
    }
    return NULL;
}

static VkLayerDeviceCreateInfo *find_dev_chain_info(const VkDeviceCreateInfo *pCreateInfo,
                                                    VkLayerFunction func) {
    const VkLayerDeviceCreateInfo *ci = pCreateInfo->pNext;
    while (ci) {
        if (ci->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && ci->function == func) {
            return (VkLayerDeviceCreateInfo *)ci;
        }
        ci = (const VkLayerDeviceCreateInfo *)ci->pNext;
    }
    return NULL;
}

#define HAMI_PROPS2_EXT "VK_KHR_get_physical_device_properties2"

#define HAMI_EXTMEM_CAPS_EXT "VK_KHR_external_memory_capabilities"

static int is_vulkan_1_0(const VkInstanceCreateInfo *ci) {
    uint32_t api = (ci->pApplicationInfo && ci->pApplicationInfo->apiVersion)
                       ? ci->pApplicationInfo->apiVersion
                       : VK_API_VERSION_1_0;
    return api < VK_API_VERSION_1_1;
}

static int ext_enabled(const VkInstanceCreateInfo *ci, const char *name) {
    if (!ci->ppEnabledExtensionNames) {
        return 0;
    }
    for (uint32_t i = 0; i < ci->enabledExtensionCount; i++) {
        if (ci->ppEnabledExtensionNames[i] &&
            strcmp(ci->ppEnabledExtensionNames[i], name) == 0) {
            return 1;
        }
    }
    return 0;
}

/* Whether the layers and drivers below advertise instance extension `name`.
 * Enabling one they do not advertise would make instance creation fail. */
static int ext_available(PFN_vkGetInstanceProcAddr next_gipa, const char *name) {
    /* Ask the loader the application uses: it lists the extensions of every
     * driver and implicit layer. The next element is only a fallback, since
     * inside vkCreateInstance it may return nothing for a null instance, or
     * a layer's own enumerator that rejects a null layer name. If neither
     * works, the extension is not enabled. */
    PFN_vkEnumerateInstanceExtensionProperties enumerate =
        (PFN_vkEnumerateInstanceExtensionProperties)dlsym(
            RTLD_DEFAULT, "vkEnumerateInstanceExtensionProperties");
    if (!enumerate) {
        enumerate = (PFN_vkEnumerateInstanceExtensionProperties)next_gipa(
            VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties");
    }
    /* The list can grow between the count and the fill (VK_INCOMPLETE);
     * count again a few times rather than miss the extension. */
    int found = 0;
    for (int attempt = 0; enumerate && attempt < 3 && !found; attempt++) {
        uint32_t n = 0;
        VkResult rc = enumerate(NULL, &n, NULL);
        HAMI_TRACE("ext_available(%s): enumerate=%p rc=%d count=%u", name, (void *)enumerate, rc, n);
        if (rc != VK_SUCCESS || n == 0) return 0;
        VkExtensionProperties *props = malloc(n * sizeof(*props));
        if (!props) return 0;
        VkResult r = enumerate(NULL, &n, props);
        for (uint32_t i = 0; (r == VK_SUCCESS || r == VK_INCOMPLETE) && i < n && !found; i++) {
            found = strcmp(props[i].extensionName, name) == 0;
        }
        free(props);
        if (r != VK_INCOMPLETE) break;
    }
    return found;
}

static VKAPI_ATTR VkResult VKAPI_CALL
hami_vkCreateInstance(const VkInstanceCreateInfo *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkInstance *pInstance) {
    HAMI_TRACE("hami_vkCreateInstance entered");
    if (!pCreateInfo || !pInstance ||
        (pCreateInfo->enabledExtensionCount > 0 && !pCreateInfo->ppEnabledExtensionNames)) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkLayerInstanceCreateInfo *chain = find_chain_info(pCreateInfo, VK_LAYER_LINK_INFO);
    if (!chain || !chain->u.pLayerInfo) {
        HAMI_TRACE("hami_vkCreateInstance: no VK_LAYER_LINK_INFO chain -> returning VK_ERROR_INITIALIZATION_FAILED");
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    if (!next_gipa) {
        HAMI_TRACE("hami_vkCreateInstance: null next_gipa -> returning VK_ERROR_INITIALIZATION_FAILED");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    PFN_vkCreateInstance next_create =
        (PFN_vkCreateInstance)next_gipa(VK_NULL_HANDLE, "vkCreateInstance");
    HAMI_TRACE("hami_vkCreateInstance: next_create=%p", (void *)next_create);
    if (!next_create) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    /* The device mapping (physdev_index.c) reads each GPU's deviceUUID with
     * vkGetPhysicalDeviceProperties2 and VkPhysicalDeviceIDProperties. On a
     * Vulkan 1.0 instance those are valid only with
     * VK_KHR_get_physical_device_properties2 and
     * VK_KHR_external_memory_capabilities, so enable whichever of them the
     * application did not, below the application; the second one only when
     * it is advertised. The loader implements the first for every driver,
     * and the application's own view does not change. */
    VkInstanceCreateInfo ci = *pCreateInfo;
    const char *extra[2];
    uint32_t n_extra = 0;
    if (is_vulkan_1_0(pCreateInfo)) {
        if (!ext_enabled(pCreateInfo, HAMI_PROPS2_EXT)) extra[n_extra++] = HAMI_PROPS2_EXT;
        if (!ext_enabled(pCreateInfo, HAMI_EXTMEM_CAPS_EXT) &&
            ext_available(next_gipa, HAMI_EXTMEM_CAPS_EXT)) {
            extra[n_extra++] = HAMI_EXTMEM_CAPS_EXT;
        }
    }
    const char **exts = NULL;
    if (n_extra > 0) {
        uint32_t n = pCreateInfo->enabledExtensionCount;
        if (n > UINT32_MAX - n_extra || (size_t)n + n_extra > SIZE_MAX / sizeof(*exts)) {
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        exts = malloc(((size_t)n + n_extra) * sizeof(*exts));
        if (!exts) {
            /* Without these extensions the heap cannot be clamped to the pod
             * limit, so fail rather than create the instance without them. */
            HAMI_TRACE("hami_vkCreateInstance: no memory for the extension list");
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        for (uint32_t i = 0; i < n; i++) exts[i] = pCreateInfo->ppEnabledExtensionNames[i];
        for (uint32_t i = 0; i < n_extra; i++) {
            exts[n + i] = extra[i];
            HAMI_TRACE("hami_vkCreateInstance: Vulkan 1.0 instance, enabling %s", extra[i]);
        }
        ci.enabledExtensionCount = n + n_extra;
        ci.ppEnabledExtensionNames = exts;
    }
    /* Cache the next-layer gipa before calling next_create: some drivers
     * (NVIDIA) trigger our GIPA from within next_create() to look up
     * vkGetPhysicalDevice* entry points on a fresh, not-yet-registered
     * instance, and we need to forward those lookups instead of returning
     * NULL. */
    set_first_gipa(next_gipa);
    t_pending_next_gipa = next_gipa;
    VkResult r = next_create(&ci, pAllocator, pInstance);
    t_pending_next_gipa = NULL;
    free(exts);
    if (r != VK_SUCCESS) {
        HAMI_TRACE("hami_vkCreateInstance: next_create failed r=%d", r);
        return r;
    }

    hami_instance_dispatch_t *d = hami_instance_register(*pInstance, next_gipa);
    if (!d) {
        /* Without a dispatch record the layer cannot forward calls for this
         * instance, including its destruction, so undo the creation. */
        PFN_vkDestroyInstance destroy =
            (PFN_vkDestroyInstance)next_gipa(*pInstance, "vkDestroyInstance");
        if (destroy) destroy(*pInstance, pAllocator);
        *pInstance = VK_NULL_HANDLE;
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    HAMI_TRACE("hami_vkCreateInstance: registered instance=%p dispatch=%p",
               (void *)*pInstance, (void *)d);
    return VK_SUCCESS;
}

/* Implemented in hooks_alloc.c. */
void hami_vk_prune_closed_exports(void);

static VKAPI_ATTR void VKAPI_CALL
hami_vkDestroyInstance(VkInstance instance, const VkAllocationCallbacks *pAllocator) {
    if (instance == VK_NULL_HANDLE) {
        return;
    }
    hami_instance_dispatch_t d;
    if (hami_instance_snapshot(instance, &d) == 0 && d.DestroyInstance) {
        d.DestroyInstance(instance, pAllocator);
    }
    if (hami_instance_unregister(instance) == 0) {
        hami_vk_prune_closed_exports();
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL
hami_vkCreateDevice(VkPhysicalDevice physicalDevice,
                    const VkDeviceCreateInfo *pCreateInfo,
                    const VkAllocationCallbacks *pAllocator,
                    VkDevice *pDevice) {
    if (!pCreateInfo || !pDevice) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkLayerDeviceCreateInfo *chain = find_dev_chain_info(pCreateInfo, VK_LAYER_LINK_INFO);
    if (!chain || !chain->u.pLayerInfo) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr   next_gdpa = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    if (!next_gipa || !next_gdpa) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    /* Resolve vkCreateDevice through the instance that owns this physical
     * device. VK_NULL_HANDLE works only on the loader terminator; an
     * intervening layer's vkGetInstanceProcAddr may return NULL for a
     * non-global command when the instance is null. */
    hami_instance_dispatch_t owner;
    if (hami_instance_snapshot_for(physicalDevice, &owner) != 0)
        return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkCreateDevice next_create =
        (PFN_vkCreateDevice)next_gipa(owner.handle, "vkCreateDevice");
    if (!next_create) return VK_ERROR_INITIALIZATION_FAILED;

    set_first_gipa(next_gipa);
    set_first_gdpa(next_gdpa);
    /* Finds the host PID the SM limit needs. Cancellation stays off until the
     * device is registered and returned, so a cancel cannot lose the device. */
    int cuda_dev = hami_vk_physdev_index(physicalDevice);
    int cancel_state;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &cancel_state);
    if (cuda_dev >= 0) hami_core_vk_create_device_begin(cuda_dev);
    VkResult r = next_create(physicalDevice, pCreateInfo, pAllocator, pDevice);
    if (cuda_dev >= 0) hami_core_vk_create_device_end(cuda_dev, r == VK_SUCCESS);
    if (r != VK_SUCCESS) {
        pthread_setcancelstate(cancel_state, NULL);
        return r;
    }

    hami_device_dispatch_t *d = hami_device_register(*pDevice, physicalDevice, next_gdpa);
    if (!d) {
        PFN_vkDestroyDevice destroy =
            (PFN_vkDestroyDevice)next_gdpa(*pDevice, "vkDestroyDevice");
        if (destroy) destroy(*pDevice, pAllocator);
        *pDevice = VK_NULL_HANDLE;
        pthread_setcancelstate(cancel_state, NULL);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    d->cuda_dev = cuda_dev;
    /* Only memory types backed by a device-local heap count toward the pod
     * limit, the same as cuMemAlloc; a host-memory type is system RAM. The
     * device is not handed to the application yet, so no allocation can
     * read the mask before it is set. */
    if (owner.GetPhysicalDeviceMemoryProperties) {
        VkPhysicalDeviceMemoryProperties mp;
        owner.GetPhysicalDeviceMemoryProperties(physicalDevice, &mp);
        uint32_t mask = 0;
        for (uint32_t i = 0; i < mp.memoryTypeCount && i < 32; i++) {
            uint32_t heap = mp.memoryTypes[i].heapIndex;
            if (heap >= mp.memoryHeapCount) continue;
            if (mp.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) mask |= 1u << i;
        }
        d->vram_type_mask = mask;
        HAMI_TRACE("hami_vkCreateDevice: device=%p vram_type_mask=0x%x", (void *)*pDevice, mask);
    }
    /* A device group spans several GPUs; an allocation is charged on every
     * member. The list is used only when it names the creating
     * physical device, which shows its handles are the ones the layer sees. */
    for (const VkBaseInStructure *s = (const VkBaseInStructure *)pCreateInfo->pNext; s; s = s->pNext) {
        if (s->sType != VK_STRUCTURE_TYPE_DEVICE_GROUP_DEVICE_CREATE_INFO) continue;
        const VkDeviceGroupDeviceCreateInfo *g = (const VkDeviceGroupDeviceCreateInfo *)s;
        if (!g->pPhysicalDevices) {
            break;
        }
        int names_creator = 0;
        for (uint32_t i = 0; i < g->physicalDeviceCount; i++) {
            if (g->pPhysicalDevices[i] == physicalDevice) names_creator = 1;
        }
        if (names_creator && g->physicalDeviceCount > 1) {
            uint32_t n = g->physicalDeviceCount < HAMI_VK_MAX_GROUP ? g->physicalDeviceCount : HAMI_VK_MAX_GROUP;
            for (uint32_t i = 0; i < n; i++) d->group[i] = g->pPhysicalDevices[i];
            d->group_count = n;
            HAMI_TRACE("hami_vkCreateDevice: device=%p spans a group of %u GPUs", (void *)*pDevice, n);
        }
        break;
    }
    pthread_setcancelstate(cancel_state, NULL);
    return VK_SUCCESS;
}

/* Implemented in hooks_alloc.c. */
void hami_vk_release_device_memory(VkDevice device);

static VKAPI_ATTR void VKAPI_CALL
hami_vkDestroyDevice(VkDevice device, const VkAllocationCallbacks *pAllocator) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    hami_device_dispatch_t d;
    if (hami_device_snapshot(device, &d) == 0 && d.DestroyDevice) {
        d.DestroyDevice(device, pAllocator);
    }
    /* The driver has freed everything the device still held; release the
     * charges of allocations the application did not free itself. */
    hami_vk_release_device_memory(device);
    hami_device_unregister(device);
}

/* Implemented in hooks_memory.c and hooks_alloc.c. */
VKAPI_ATTR void VKAPI_CALL hami_vkGetPhysicalDeviceMemoryProperties(
    VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
VKAPI_ATTR void VKAPI_CALL hami_vkGetPhysicalDeviceMemoryProperties2(
    VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2*);
VKAPI_ATTR VkResult VKAPI_CALL hami_vkAllocateMemory(
    VkDevice, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*, VkDeviceMemory*);
VKAPI_ATTR void VKAPI_CALL hami_vkFreeMemory(
    VkDevice, VkDeviceMemory, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL hami_vkGetMemoryFdKHR(
    VkDevice, const VkMemoryGetFdInfoKHR*, int*);
/* Implemented in hooks_submit.c. */
VKAPI_ATTR VkResult VKAPI_CALL hami_vkQueueSubmit(
    VkQueue, uint32_t, const VkSubmitInfo*, VkFence);
VKAPI_ATTR VkResult VKAPI_CALL hami_vkQueueSubmit2(
    VkQueue, uint32_t, const VkSubmitInfo2*, VkFence);

/* Vulkan layer name advertised in /etc/vulkan/implicit_layer.d/hami.json. */
#define HAMI_LAYER_NAME "VK_LAYER_HAMI_vgpu"

/* The loader and some applications query these through the layer's
 * GetInstanceProcAddr, often with a NULL instance during initialization,
 * so they must resolve to a function rather than NULL. The layer adds no
 * extensions of its own. Device extension queries for anything other than
 * this layer are forwarded, because the driver validates the extensions
 * that vkCreateDevice enables against that list. */

static VKAPI_ATTR VkResult VKAPI_CALL
hami_vkEnumerateInstanceExtensionProperties(const char *pLayerName,
                                            uint32_t *pPropertyCount,
                                            VkExtensionProperties *pProperties) {
    /* The loader aggregates instance extensions from the ICDs and layers
     * itself and routes a query here only for this layer's own name; it
     * contributes none. Any other name, or NULL, is not ours to answer. */
    (void)pProperties;
    if (pLayerName != NULL && strcmp(pLayerName, HAMI_LAYER_NAME) == 0) {
        if (pPropertyCount) *pPropertyCount = 0;
        return VK_SUCCESS;
    }
    return VK_ERROR_LAYER_NOT_PRESENT;
}

static VKAPI_ATTR VkResult VKAPI_CALL
hami_vkEnumerateInstanceLayerProperties(uint32_t *pPropertyCount,
                                        VkLayerProperties *pProperties) {
    /* The layer interface requires this to enumerate this layer, and only
     * this layer. Report a single VK_LAYER_HAMI_vgpu entry, the required
     * count when pProperties is NULL, and VK_INCOMPLETE when the caller's
     * array has no capacity. */
    if (!pPropertyCount) return VK_SUCCESS;
    if (pProperties == NULL) {
        *pPropertyCount = 1;
        return VK_SUCCESS;
    }
    if (*pPropertyCount == 0) return VK_INCOMPLETE;
    VkLayerProperties *layer = &pProperties[0];
    memset(layer, 0, sizeof(*layer));
    strncpy(layer->layerName, HAMI_LAYER_NAME, sizeof(layer->layerName) - 1);
    layer->specVersion = VK_MAKE_VERSION(1, 3, 0);
    layer->implementationVersion = 1;
    strncpy(layer->description, "HAMi Vulkan vGPU limiter",
            sizeof(layer->description) - 1);
    *pPropertyCount = 1;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
hami_vkEnumerateDeviceExtensionProperties(VkPhysicalDevice physicalDevice,
                                          const char *pLayerName,
                                          uint32_t *pPropertyCount,
                                          VkExtensionProperties *pProperties) {
    /* Own-name: zero own device extensions. */
    if (pLayerName != NULL && strcmp(pLayerName, HAMI_LAYER_NAME) == 0) {
        if (pPropertyCount) *pPropertyCount = 0;
        (void)pProperties;
        return VK_SUCCESS;
    }
    /* For NULL or other names we MUST forward to the next layer/ICD,
     * otherwise the NVIDIA driver's vkCreateDevice fails extension
     * validation ("ERROR_LAYER_NOT_PRESENT" propagated up the chain). */
    hami_instance_dispatch_t d;
    if (hami_instance_snapshot_for(physicalDevice, &d) == 0 && d.EnumerateDeviceExtensionProperties) {
        return d.EnumerateDeviceExtensionProperties(
            physicalDevice, pLayerName, pPropertyCount, pProperties);
    }
    /* Loader probing before any instance was created: spec allows zero. */
    if (pPropertyCount) *pPropertyCount = 0;
    (void)pProperties;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
hami_vkEnumerateDeviceLayerProperties(VkPhysicalDevice physicalDevice,
                                      uint32_t *pPropertyCount,
                                      VkLayerProperties *pProperties) {
    /* Deprecated since Vulkan 1.0.13; forward when possible, else 0. */
    hami_instance_dispatch_t d;
    if (hami_instance_snapshot_for(physicalDevice, &d) == 0 && d.EnumerateDeviceLayerProperties) {
        return d.EnumerateDeviceLayerProperties(
            physicalDevice, pPropertyCount, pProperties);
    }
    (void)physicalDevice;
    (void)pProperties;
    if (pPropertyCount) *pPropertyCount = 0;
    return VK_SUCCESS;
}

#define HAMI_HOOK(name) do {                                                       \
    if (strcmp(pName, "vk" #name) == 0) {                                          \
        return (PFN_vkVoidFunction)hami_vk##name;                                  \
    }                                                                              \
} while (0)

/* Same hook function, matched against the KHR-suffixed alias. The
 * `*2KHR` names are the original extension form (VK_KHR_get_physical_
 * device_properties2) that many engines still query through
 * vkGetInstanceProcAddr even though Vulkan 1.1 promoted them to core.
 * Without this alias, the loader returns the next layer's pointer for
 * the KHR name and our hook is bypassed — observed in Carbonite/Kit
 * where vkGetPhysicalDeviceMemoryProperties2KHR was reading the
 * unclamped 45 GiB heap and 32 GiB budget straight from the ICD. */
#define HAMI_HOOK_KHR_ALIAS(name) do {                                             \
    if (strcmp(pName, "vk" #name "KHR") == 0) {                                    \
        return (PFN_vkVoidFunction)hami_vk##name;                                  \
    }                                                                              \
} while (0)

static PFN_vkVoidFunction next_instance_proc(VkInstance instance, const char *pName);

PFN_vkVoidFunction VKAPI_CALL
hami_vkGetInstanceProcAddr(VkInstance instance, const char *pName) {
    if (!pName) {
        return NULL;
    }
    HAMI_TRACE("hami_vkGetInstanceProcAddr instance=%p name=%s", (void *)instance, pName);
    HAMI_HOOK(CreateInstance);
    HAMI_HOOK(DestroyInstance);
    HAMI_HOOK(CreateDevice);
    HAMI_HOOK(DestroyDevice);
    HAMI_HOOK(GetDeviceProcAddr);
    HAMI_HOOK(GetInstanceProcAddr);
    HAMI_HOOK(GetPhysicalDeviceMemoryProperties);
    HAMI_HOOK(GetPhysicalDeviceMemoryProperties2);
    HAMI_HOOK_KHR_ALIAS(GetPhysicalDeviceMemoryProperties2);
    /* Device commands can also be looked up through vkGetInstanceProcAddr;
     * return the accounting hooks there too so that path cannot bypass the
     * limit or leave a reservation unreleased. */
    HAMI_HOOK(AllocateMemory);
    HAMI_HOOK(FreeMemory);
    HAMI_HOOK(QueueSubmit);
    /* Only when the next layer has it. */
    if (strcmp(pName, "vkQueueSubmit2") == 0 || strcmp(pName, "vkQueueSubmit2KHR") == 0) {
        return next_instance_proc(instance, pName) ? (PFN_vkVoidFunction)hami_vkQueueSubmit2 : NULL;
    }
    /* Spec-required global entry points that the loader queries with
     * instance=NULL during layer initialization. Returning NULL here
     * caused libcarb.graphics-vulkan to SegFault while assembling the
     * enabled extension list. */
    HAMI_HOOK(EnumerateInstanceExtensionProperties);
    HAMI_HOOK(EnumerateInstanceLayerProperties);
    HAMI_HOOK(EnumerateDeviceExtensionProperties);
    HAMI_HOOK(EnumerateDeviceLayerProperties);
    return next_instance_proc(instance, pName);
}

/* What the next layer returns for pName on instance. */
static PFN_vkVoidFunction next_instance_proc(VkInstance instance, const char *pName) {
    hami_instance_dispatch_t d;
    if (hami_instance_snapshot(instance, &d) == 0) {
        return d.next_gipa ? d.next_gipa(instance, pName) : NULL;
    }
    /* A vkCreateInstance in progress on this thread: route callbacks for
     * the not-yet-registered instance through that call's own next_gipa. */
    if (t_pending_next_gipa) return t_pending_next_gipa(instance, pName);
    /* Unknown VkInstance handle: NVIDIA driver and Carbonite occasionally
     * probe through our GIPA with handles we haven't registered (e.g.,
     * during vkCreateInstance before our register call returns, or with
     * an upper-layer-wrapped handle). Returning NULL would SegFault the
     * caller. Forward to the first cached next-layer gipa instead — it
     * was set the first time vkCreateInstance ran and is a valid pointer
     * into the next layer / driver. */
    PFN_vkGetInstanceProcAddr first_gipa =
        __atomic_load_n(&g_first_next_gipa, __ATOMIC_ACQUIRE);
    if (first_gipa) {
        HAMI_TRACE("hami_vkGetInstanceProcAddr: instance %p not registered,"
                   " forwarding via cached gipa", (void *)instance);
        return first_gipa(instance, pName);
    }
    /* Pre-CreateInstance loader bootstrap: the only case where the spec
     * allows us to return NULL for instance entry points (the loader
     * still resolves the global Enumerate* hooks via the same GIPA, but
     * those are matched above by HAMI_HOOK before this fall-through). */
    HAMI_TRACE("hami_vkGetInstanceProcAddr: instance %p not registered AND no cached gipa, returning NULL",
               (void *)instance);
    return NULL;
}

PFN_vkVoidFunction VKAPI_CALL
hami_vkGetDeviceProcAddr(VkDevice device, const char *pName) {
    if (!pName) {
        return NULL;
    }
    HAMI_HOOK(DestroyDevice);
    HAMI_HOOK(GetDeviceProcAddr);
    HAMI_HOOK(AllocateMemory);
    HAMI_HOOK(FreeMemory);

    HAMI_HOOK(QueueSubmit);

    hami_device_dispatch_t d;
    int found = hami_device_snapshot(device, &d) == 0;
    /* Each name only when the next layer has it: vkQueueSubmit2KHR needs VK_KHR_synchronization2 even on 1.3. */
    if (found && (strcmp(pName, "vkQueueSubmit2") == 0 || strcmp(pName, "vkQueueSubmit2KHR") == 0)) {
        return d.next_gdpa && d.next_gdpa(device, pName) ? (PFN_vkVoidFunction)hami_vkQueueSubmit2 : NULL;
    }
    /* Only when the device enabled VK_KHR_external_memory_fd; otherwise the
     * command must stay unavailable. */
    if (found && d.GetMemoryFdKHR && strcmp(pName, "vkGetMemoryFdKHR") == 0) {
        return (PFN_vkVoidFunction)hami_vkGetMemoryFdKHR;
    }
    if (found) {
        return d.next_gdpa ? d.next_gdpa(device, pName) : NULL;
    }
    PFN_vkGetDeviceProcAddr first_gdpa =
        __atomic_load_n(&g_first_next_gdpa, __ATOMIC_ACQUIRE);
    if (first_gdpa) {
        return first_gdpa(device, pName);
    }
    return NULL;
}

/* The Vulkan loader looks up these three entry points by their canonical
 * (un-prefixed) names. Some build environments compile this TU with
 * -fvisibility=hidden, in which case the upstream VK_LAYER_EXPORT macro
 * (which can fall back to empty on older Vulkan-Headers) does not produce
 * an exported symbol. Force default visibility here regardless of the
 * compile flags so that dlsym from the loader sees them. */
#define HAMI_LAYER_EXPORT __attribute__((visibility("default")))

HAMI_LAYER_EXPORT VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *pVersionStruct) {
    HAMI_TRACE("vkNegotiateLoaderLayerInterfaceVersion entered (version=%u)",
               pVersionStruct ? pVersionStruct->loaderLayerInterfaceVersion : 0);
    if (!pVersionStruct ||
        pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) {
        HAMI_TRACE("vkNegotiate: invalid struct -> VK_ERROR_INITIALIZATION_FAILED");
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    if (pVersionStruct->loaderLayerInterfaceVersion > 2) {
        pVersionStruct->loaderLayerInterfaceVersion = 2;
    }

    pVersionStruct->pfnGetInstanceProcAddr = hami_vkGetInstanceProcAddr;
    pVersionStruct->pfnGetDeviceProcAddr   = hami_vkGetDeviceProcAddr;
    pVersionStruct->pfnGetPhysicalDeviceProcAddr = NULL;
    HAMI_TRACE("vkNegotiate: success (version=%u)",
               pVersionStruct->loaderLayerInterfaceVersion);
    return VK_SUCCESS;
}

/* Fallback wrappers for loader interface version 1: the loader resolves the
 * canonical names directly when the manifest does not advertise interface v2.
 * Both forms must coexist so the layer works regardless of which path the
 * loader picks. */
HAMI_LAYER_EXPORT PFN_vkVoidFunction VKAPI_CALL
vkGetInstanceProcAddr(VkInstance instance, const char *pName) {
    return hami_vkGetInstanceProcAddr(instance, pName);
}

HAMI_LAYER_EXPORT PFN_vkVoidFunction VKAPI_CALL
vkGetDeviceProcAddr(VkDevice device, const char *pName) {
    return hami_vkGetDeviceProcAddr(device, pName);
}
