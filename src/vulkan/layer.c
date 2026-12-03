#include "vulkan/layer.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "vulkan/dispatch.h"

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

/* True for a Vulkan 1.0 instance that did not enable
 * VK_KHR_get_physical_device_properties2 itself. */
static int needs_props2_ext(const VkInstanceCreateInfo *ci) {
    uint32_t api = (ci->pApplicationInfo && ci->pApplicationInfo->apiVersion)
                       ? ci->pApplicationInfo->apiVersion
                       : VK_API_VERSION_1_0;
    if (api >= VK_API_VERSION_1_1) return 0;
    for (uint32_t i = 0; i < ci->enabledExtensionCount; i++) {
        if (strcmp(ci->ppEnabledExtensionNames[i], HAMI_PROPS2_EXT) == 0) return 0;
    }
    return 1;
}

static VKAPI_ATTR VkResult VKAPI_CALL
hami_vkCreateInstance(const VkInstanceCreateInfo *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkInstance *pInstance) {
    HAMI_TRACE("hami_vkCreateInstance entered");
    VkLayerInstanceCreateInfo *chain = find_chain_info(pCreateInfo, VK_LAYER_LINK_INFO);
    if (!chain || !chain->u.pLayerInfo) {
        HAMI_TRACE("hami_vkCreateInstance: no VK_LAYER_LINK_INFO chain -> returning VK_ERROR_INITIALIZATION_FAILED");
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    /* Cache the next-layer gipa before calling next_create: some drivers
     * (NVIDIA) trigger our GIPA from within next_create() to look up
     * vkGetPhysicalDevice* entry points on a fresh, not-yet-registered
     * instance, and we need to forward those lookups instead of returning
     * NULL. */
    set_first_gipa(next_gipa);

    PFN_vkCreateInstance next_create =
        (PFN_vkCreateInstance)next_gipa(VK_NULL_HANDLE, "vkCreateInstance");
    HAMI_TRACE("hami_vkCreateInstance: next_create=%p", (void *)next_create);
    /* The device mapping (physdev_index.c) reads each GPU's deviceUUID with
     * vkGetPhysicalDeviceProperties2. A Vulkan 1.0 instance may call it only
     * with VK_KHR_get_physical_device_properties2 enabled, so enable that
     * extension below the application when it did not. The loader implements
     * it for every driver, and the application's own view does not change. */
    VkInstanceCreateInfo ci = *pCreateInfo;
    const char **exts = NULL;
    if (needs_props2_ext(pCreateInfo)) {
        uint32_t n = pCreateInfo->enabledExtensionCount;
        exts = malloc((n + 1) * sizeof(*exts));
        if (exts) {
            for (uint32_t i = 0; i < n; i++) exts[i] = pCreateInfo->ppEnabledExtensionNames[i];
            exts[n] = HAMI_PROPS2_EXT;
            ci.enabledExtensionCount = n + 1;
            ci.ppEnabledExtensionNames = exts;
            HAMI_TRACE("hami_vkCreateInstance: Vulkan 1.0 instance, enabling " HAMI_PROPS2_EXT);
        }
    }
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

static VKAPI_ATTR void VKAPI_CALL
hami_vkDestroyInstance(VkInstance instance, const VkAllocationCallbacks *pAllocator) {
    hami_instance_dispatch_t *d = hami_instance_lookup(instance);
    if (d) d->DestroyInstance(instance, pAllocator);
    hami_instance_unregister(instance);
}

static VKAPI_ATTR VkResult VKAPI_CALL
hami_vkCreateDevice(VkPhysicalDevice physicalDevice,
                    const VkDeviceCreateInfo *pCreateInfo,
                    const VkAllocationCallbacks *pAllocator,
                    VkDevice *pDevice) {
    VkLayerDeviceCreateInfo *chain = find_dev_chain_info(pCreateInfo, VK_LAYER_LINK_INFO);
    if (!chain || !chain->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr   next_gdpa = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    set_first_gipa(next_gipa);
    set_first_gdpa(next_gdpa);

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
    VkResult r = next_create(physicalDevice, pCreateInfo, pAllocator, pDevice);
    if (r != VK_SUCCESS) return r;

    hami_device_dispatch_t *d = hami_device_register(*pDevice, next_gdpa);
    if (!d) {
        PFN_vkDestroyDevice destroy =
            (PFN_vkDestroyDevice)next_gdpa(*pDevice, "vkDestroyDevice");
        if (destroy) destroy(*pDevice, pAllocator);
        *pDevice = VK_NULL_HANDLE;
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
hami_vkDestroyDevice(VkDevice device, const VkAllocationCallbacks *pAllocator) {
    hami_device_dispatch_t *d = hami_device_lookup(device);
    if (d) d->DestroyDevice(device, pAllocator);
    hami_device_unregister(device);
}

/* Implemented in hooks_memory.c. */
VKAPI_ATTR void VKAPI_CALL hami_vkGetPhysicalDeviceMemoryProperties(
    VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
VKAPI_ATTR void VKAPI_CALL hami_vkGetPhysicalDeviceMemoryProperties2(
    VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2*);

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

PFN_vkVoidFunction VKAPI_CALL
hami_vkGetInstanceProcAddr(VkInstance instance, const char *pName) {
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
    /* Spec-required global entry points that the loader queries with
     * instance=NULL during layer initialization. Returning NULL here
     * caused libcarb.graphics-vulkan to SegFault while assembling the
     * enabled extension list. */
    HAMI_HOOK(EnumerateInstanceExtensionProperties);
    HAMI_HOOK(EnumerateInstanceLayerProperties);
    HAMI_HOOK(EnumerateDeviceExtensionProperties);
    HAMI_HOOK(EnumerateDeviceLayerProperties);

    hami_instance_dispatch_t *d = hami_instance_lookup(instance);
    if (d) return d->next_gipa(instance, pName);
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
    HAMI_HOOK(DestroyDevice);
    HAMI_HOOK(GetDeviceProcAddr);

    hami_device_dispatch_t *d = hami_device_lookup(device);
    if (d) return d->next_gdpa(device, pName);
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
    if (pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) {
        HAMI_TRACE("vkNegotiate: sType mismatch -> VK_ERROR_INITIALIZATION_FAILED");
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
