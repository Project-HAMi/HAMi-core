#include "vulkan/dispatch.h"
#include "vulkan/physdev_index.h"

#include <sched.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static hami_instance_dispatch_t *g_inst_head = NULL;
static hami_device_dispatch_t   *g_dev_head  = NULL;

/* PID-owned leaf lock (0 = unlocked, >0 = PID holding the lock).
 * Avoids pthread_atfork() registration failures and prepare-handler lock
 * ordering issues: if a parent thread holds the lock during fork(), a child
 * sees an owner PID different from its own and takes over cleanly. All list
 * mutations inside the lock are single atomic pointer updates, so the lists
 * stay well-formed at every instruction boundary. */
static uint32_t g_lock_owner = 0;

#ifdef HAMI_VK_DISPATCH_TESTING
static void (*g_test_lock_hold_hook)(void) = NULL;

void hami_dispatch_test_set_lock_hold_hook(void (*hook)(void)) {
    g_test_lock_hold_hook = hook;
}
#endif

static void dispatch_lock(void) {
    uint32_t self = (uint32_t)getpid();
    if (self == 0) {
        self = 1;
    }
    for (;;) {
        uint32_t cur = __atomic_load_n(&g_lock_owner, __ATOMIC_ACQUIRE);
        if (cur == self) {
            sched_yield();
            continue;
        }
        if (__atomic_compare_exchange_n(&g_lock_owner, &cur, self, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            return;
        }
    }
}

static void dispatch_unlock(void) {
    __atomic_store_n(&g_lock_owner, 0, __ATOMIC_RELEASE);
}

static void *resolve(PFN_vkGetInstanceProcAddr gipa, VkInstance inst, const char *name) {
    if (!gipa) {
        return NULL;  /* unit-test path: caller fills fn pointers manually */
    }
    return (void *)gipa(inst, name);
}

hami_instance_dispatch_t *hami_instance_register(VkInstance inst, PFN_vkGetInstanceProcAddr gipa) {
    hami_instance_dispatch_t *d = calloc(1, sizeof(*d));
    if (!d) return NULL;
    d->handle = inst;
    d->key = hami_dispatch_key(inst);
    d->next_gipa = gipa;
    d->DestroyInstance =
        (PFN_vkDestroyInstance)resolve(gipa, inst, "vkDestroyInstance");
    d->GetPhysicalDeviceMemoryProperties =
        (PFN_vkGetPhysicalDeviceMemoryProperties)resolve(gipa, inst, "vkGetPhysicalDeviceMemoryProperties");
    d->GetPhysicalDeviceMemoryProperties2 =
        (PFN_vkGetPhysicalDeviceMemoryProperties2)resolve(gipa, inst, "vkGetPhysicalDeviceMemoryProperties2");
    if (!d->GetPhysicalDeviceMemoryProperties2) {
        /* A Vulkan 1.0 instance that enables
         * VK_KHR_get_physical_device_properties2 may expose only the KHR
         * name; the hook serves both names. */
        d->GetPhysicalDeviceMemoryProperties2 = (PFN_vkGetPhysicalDeviceMemoryProperties2)
            resolve(gipa, inst, "vkGetPhysicalDeviceMemoryProperties2KHR");
    }
    d->EnumerateDeviceExtensionProperties =
        (PFN_vkEnumerateDeviceExtensionProperties)resolve(gipa, inst, "vkEnumerateDeviceExtensionProperties");
    d->EnumerateDeviceLayerProperties =
        (PFN_vkEnumerateDeviceLayerProperties)resolve(gipa, inst, "vkEnumerateDeviceLayerProperties");

    dispatch_lock();
    d->next = g_inst_head;
    __atomic_store_n(&g_inst_head, d, __ATOMIC_RELEASE);
    dispatch_unlock();
    return d;
}

int hami_instance_snapshot_for(VkPhysicalDevice phys, hami_instance_dispatch_t *out) {
    void *key = hami_dispatch_key(phys);
    int found = -1;
    if (!key || !out) return -1;
    dispatch_lock();
    for (hami_instance_dispatch_t *p = g_inst_head; p; p = p->next) {
        if (p->key == key) {
            *out = *p;
            out->next = NULL;
            found = 0;
            break;
        }
    }
    dispatch_unlock();
    return found;
}

int hami_instance_snapshot(VkInstance inst, hami_instance_dispatch_t *out) {
    int found = -1;
    if (!inst || !out) return -1;
    dispatch_lock();
#ifdef HAMI_VK_DISPATCH_TESTING
    if (g_test_lock_hold_hook) {
        g_test_lock_hold_hook();
    }
#endif
    for (hami_instance_dispatch_t *p = g_inst_head; p; p = p->next) {
        if (p->handle == inst) {
            *out = *p;
            out->next = NULL;
            found = 0;
            break;
        }
    }
    dispatch_unlock();
    return found;
}

int hami_instance_unregister(VkInstance inst) {
    int left = 0;
    hami_instance_dispatch_t *victim = NULL;
    dispatch_lock();
    hami_instance_dispatch_t **pp = &g_inst_head;
    while (*pp && (*pp)->handle != inst) pp = &(*pp)->next;
    if (*pp) {
        victim = *pp;
        __atomic_store_n(pp, victim->next, __ATOMIC_RELEASE);
    }
    for (hami_instance_dispatch_t *p = g_inst_head; p; p = p->next) left++;
    dispatch_unlock();
    free(victim);
    return left;
}

static void *resolve_dev(PFN_vkGetDeviceProcAddr gdpa, VkDevice dev, const char *name) {
    if (!gdpa) {
        return NULL;  /* unit-test path: caller fills fn pointers manually */
    }
    return (void *)gdpa(dev, name);
}

hami_device_dispatch_t *hami_device_register(VkDevice dev, VkPhysicalDevice phys, PFN_vkGetDeviceProcAddr gdpa) {
    hami_device_dispatch_t *d = calloc(1, sizeof(*d));
    if (!d) return NULL;
    d->handle = dev;
    d->key = hami_dispatch_key(dev);
    d->physical = phys;
    d->group_count = 1;
    d->group[0] = phys;
    d->vram_type_mask = ~0u;  /* charge every type until CreateDevice narrows it */
    d->next_gdpa = gdpa;
    d->DestroyDevice = (PFN_vkDestroyDevice)resolve_dev(gdpa, dev, "vkDestroyDevice");
    d->AllocateMemory = (PFN_vkAllocateMemory)resolve_dev(gdpa, dev, "vkAllocateMemory");
    d->FreeMemory = (PFN_vkFreeMemory)resolve_dev(gdpa, dev, "vkFreeMemory");
    d->GetMemoryFdKHR = (PFN_vkGetMemoryFdKHR)resolve_dev(gdpa, dev, "vkGetMemoryFdKHR");
    d->QueueSubmit = (PFN_vkQueueSubmit)resolve_dev(gdpa, dev, "vkQueueSubmit");
    d->QueueSubmit2 = (PFN_vkQueueSubmit2)resolve_dev(gdpa, dev, "vkQueueSubmit2");
    if (!d->QueueSubmit2) {
        d->QueueSubmit2 = (PFN_vkQueueSubmit2)resolve_dev(gdpa, dev, "vkQueueSubmit2KHR");
    }
    d->cuda_dev = -1;

    dispatch_lock();
    d->next = g_dev_head;
    __atomic_store_n(&g_dev_head, d, __ATOMIC_RELEASE);
    dispatch_unlock();
    return d;
}

int hami_device_snapshot(VkDevice dev, hami_device_dispatch_t *out) {
    int found = -1;
    if (!dev || !out) return -1;
    dispatch_lock();
    for (hami_device_dispatch_t *p = g_dev_head; p; p = p->next) {
        if (p->handle == dev) {
            *out = *p;
            out->next = NULL;
            found = 0;
            break;
        }
    }
    dispatch_unlock();
    return found;
}

int hami_device_snapshot_for_queue(VkQueue queue, hami_device_dispatch_t *out) {
    void *key = hami_dispatch_key(queue);
    int found = -1;
    if (!key) return -1;
    dispatch_lock();
    for (hami_device_dispatch_t *p = g_dev_head; p; p = p->next) {
        if (p->key == key) {
            *out = *p;
            out->next = NULL;
            found = 0;
            break;
        }
    }
    dispatch_unlock();
    return found;
}

int hami_device_on_cuda_dev(int cuda_dev) {
    int found = 0;
    dispatch_lock();
    for (hami_device_dispatch_t *p = g_dev_head; p && !found; p = p->next) found = p->cuda_dev == cuda_dev;
    dispatch_unlock();
    return found;
}

int hami_device_resolve_cuda_dev(VkDevice dev, int cuda_dev) {
    int replaced = 0;
    dispatch_lock();
    for (hami_device_dispatch_t *p = g_dev_head; p; p = p->next) {
        if (p->handle == dev) {
            if (p->cuda_dev == HAMI_VK_TRANSIENT) {
                p->cuda_dev = cuda_dev;
                replaced = 1;
            }
            break;
        }
    }
    dispatch_unlock();
    return replaced;
}

void hami_device_unregister(VkDevice dev) {
    hami_device_dispatch_t *victim = NULL;
    dispatch_lock();
    hami_device_dispatch_t **pp = &g_dev_head;
    while (*pp && (*pp)->handle != dev) pp = &(*pp)->next;
    if (*pp) {
        victim = *pp;
        __atomic_store_n(pp, victim->next, __ATOMIC_RELEASE);
    }
    dispatch_unlock();
    free(victim);
}
