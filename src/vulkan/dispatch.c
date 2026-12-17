#include "vulkan/dispatch.h"

#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static hami_instance_dispatch_t *g_inst_head = NULL;
static hami_device_dispatch_t   *g_dev_head  = NULL;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
/* 0: unregistered, >0: PID currently calling pthread_atfork(), -1: registered.
 * Recording the owning PID instead of holding a mutex lets a forked child
 * recognize an interrupted parent registration (state > 0 && state != getpid())
 * and take over without blocking on an orphaned lock. */
static int64_t g_atfork_state = 0;

#ifdef HAMI_VK_DISPATCH_TESTING
static int (*g_test_atfork_hook)(void) = NULL;
static void (*g_test_lock_hold_hook)(void) = NULL;
static void (*g_test_prepare_hook)(void) = NULL;

void hami_dispatch_test_set_atfork_hook(int (*hook)(void)) {
    g_test_atfork_hook = hook;
}

void hami_dispatch_test_set_lock_hold_hook(void (*hook)(void)) {
    g_test_lock_hold_hook = hook;
}

void hami_dispatch_test_set_prepare_hook(void (*hook)(void)) {
    g_test_prepare_hook = hook;
}
#endif

/* Lock across fork() so the child never inherits a locked mutex or a
 * half-updated list. g_lock is a leaf lock (no allocations or callbacks
 * while held), so acquiring it in prepare cannot invert lock order. */
static void dispatch_fork_prepare(void) {
#ifdef HAMI_VK_DISPATCH_TESTING
    if (g_test_prepare_hook) {
        g_test_prepare_hook();
    }
#endif
    pthread_mutex_lock(&g_lock);
}

static void dispatch_fork_parent(void) {
    pthread_mutex_unlock(&g_lock);
}

static void dispatch_fork_child(void) {
    /* If this handler ran, pthread_atfork() already succeeded in the parent,
     * even if fork() raced before the parent stored -1. */
    __atomic_store_n(&g_atfork_state, -1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_lock);
}

/* Installs the fork handlers before any entry is published to the registry.
 * A failed pthread_atfork() resets g_atfork_state to 0 so later calls retry,
 * and a fork() before installation never strands a child on an init mutex. */
static int dispatch_ensure_atfork(void) {
    if (__atomic_load_n(&g_atfork_state, __ATOMIC_ACQUIRE) < 0) {
        return 0;
    }
    int64_t self = (int64_t)getpid();
    for (;;) {
        int64_t cur = __atomic_load_n(&g_atfork_state, __ATOMIC_ACQUIRE);
        if (cur < 0) {
            return 0;
        }
        if (cur == self) {
            sched_yield();
            continue;
        }
        if (__atomic_compare_exchange_n(&g_atfork_state, &cur, self, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            int rc;
#ifdef HAMI_VK_DISPATCH_TESTING
            if (g_test_atfork_hook) {
                rc = g_test_atfork_hook();
            } else {
                rc = pthread_atfork(dispatch_fork_prepare,
                                    dispatch_fork_parent,
                                    dispatch_fork_child);
            }
#else
            rc = pthread_atfork(dispatch_fork_prepare,
                                dispatch_fork_parent,
                                dispatch_fork_child);
#endif
            if (rc == 0) {
                __atomic_store_n(&g_atfork_state, -1, __ATOMIC_RELEASE);
                return 0;
            }
            __atomic_store_n(&g_atfork_state, 0, __ATOMIC_RELEASE);
            return rc;
        }
    }
}

static void *resolve(PFN_vkGetInstanceProcAddr gipa, VkInstance inst, const char *name) {
    if (!gipa) {
        return NULL;  /* unit-test path: caller fills fn pointers manually */
    }
    return (void *)gipa(inst, name);
}

hami_instance_dispatch_t *hami_instance_register(VkInstance inst, PFN_vkGetInstanceProcAddr gipa) {
    if (dispatch_ensure_atfork() != 0) return NULL;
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

    pthread_mutex_lock(&g_lock);
    d->next = g_inst_head;
    g_inst_head = d;
    pthread_mutex_unlock(&g_lock);
    return d;
}

int hami_instance_snapshot_for(VkPhysicalDevice phys, hami_instance_dispatch_t *out) {
    void *key = hami_dispatch_key(phys);
    int found = -1;
    if (!key || !out) return -1;
    if (__atomic_load_n(&g_atfork_state, __ATOMIC_ACQUIRE) >= 0) return -1;
    pthread_mutex_lock(&g_lock);
    for (hami_instance_dispatch_t *p = g_inst_head; p; p = p->next) {
        if (p->key == key) {
            *out = *p;
            out->next = NULL;
            found = 0;
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);
    return found;
}

int hami_instance_snapshot(VkInstance inst, hami_instance_dispatch_t *out) {
    int found = -1;
    if (!inst || !out) return -1;
    if (__atomic_load_n(&g_atfork_state, __ATOMIC_ACQUIRE) >= 0) return -1;
    pthread_mutex_lock(&g_lock);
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
    pthread_mutex_unlock(&g_lock);
    return found;
}

int hami_instance_unregister(VkInstance inst) {
    int left = 0;
    hami_instance_dispatch_t *victim = NULL;
    if (__atomic_load_n(&g_atfork_state, __ATOMIC_ACQUIRE) >= 0) return 0;
    pthread_mutex_lock(&g_lock);
    hami_instance_dispatch_t **pp = &g_inst_head;
    while (*pp && (*pp)->handle != inst) pp = &(*pp)->next;
    if (*pp) {
        victim = *pp;
        *pp = victim->next;
    }
    for (hami_instance_dispatch_t *p = g_inst_head; p; p = p->next) left++;
    pthread_mutex_unlock(&g_lock);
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
    if (dispatch_ensure_atfork() != 0) return NULL;
    hami_device_dispatch_t *d = calloc(1, sizeof(*d));
    if (!d) return NULL;
    d->handle = dev;
    d->physical = phys;
    d->group_count = 1;
    d->group[0] = phys;
    d->vram_type_mask = ~0u;  /* charge every type until CreateDevice narrows it */
    d->next_gdpa = gdpa;
    d->DestroyDevice = (PFN_vkDestroyDevice)resolve_dev(gdpa, dev, "vkDestroyDevice");
    d->AllocateMemory = (PFN_vkAllocateMemory)resolve_dev(gdpa, dev, "vkAllocateMemory");
    d->FreeMemory = (PFN_vkFreeMemory)resolve_dev(gdpa, dev, "vkFreeMemory");
    d->GetMemoryFdKHR = (PFN_vkGetMemoryFdKHR)resolve_dev(gdpa, dev, "vkGetMemoryFdKHR");

    pthread_mutex_lock(&g_lock);
    d->next = g_dev_head;
    g_dev_head = d;
    pthread_mutex_unlock(&g_lock);
    return d;
}

int hami_device_snapshot(VkDevice dev, hami_device_dispatch_t *out) {
    int found = -1;
    if (!dev || !out) return -1;
    if (__atomic_load_n(&g_atfork_state, __ATOMIC_ACQUIRE) >= 0) return -1;
    pthread_mutex_lock(&g_lock);
    for (hami_device_dispatch_t *p = g_dev_head; p; p = p->next) {
        if (p->handle == dev) {
            *out = *p;
            out->next = NULL;
            found = 0;
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);
    return found;
}

void hami_device_unregister(VkDevice dev) {
    hami_device_dispatch_t *victim = NULL;
    if (__atomic_load_n(&g_atfork_state, __ATOMIC_ACQUIRE) >= 0) return;
    pthread_mutex_lock(&g_lock);
    hami_device_dispatch_t **pp = &g_dev_head;
    while (*pp && (*pp)->handle != dev) pp = &(*pp)->next;
    if (*pp) {
        victim = *pp;
        *pp = victim->next;
    }
    pthread_mutex_unlock(&g_lock);
    free(victim);
}
