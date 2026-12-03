#include "vulkan/budget.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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

#include "include/hami_core_export.h"

int hami_budget_reserve(int dev, size_t size) {
    /* One locked check-and-add, the same path cuMemAlloc takes, so two
     * concurrent allocations cannot both pass the limit. An unlimited
     * device (limit 0) still gets its usage counted for the monitor. */
    int rc = hami_core_reserve_memory(dev, size);
    HAMI_TRACE("budget_reserve dev=%d size=%zu -> %s", dev, size, rc == 0 ? "OK" : "REJECTED");
    return rc == 0;
}

void hami_budget_release(int dev, size_t size) {
    hami_core_release_memory(dev, size);
}

void hami_budget_op_enter(void) {
    hami_core_memory_op_enter();
}

void hami_budget_op_leave(void) {
    hami_core_memory_op_leave();
}

void hami_budget_set_reclaim_hook(void (*hook)(void)) {
    hami_core_set_reclaim_hook(hook);
}

uint64_t hami_budget_used_by_others(int dev) {
    uint64_t pod = 0, self = 0;
    hami_core_get_memory_usage(dev, &pod, &self);
    return pod > self ? pod - self : 0;
}

size_t hami_budget_of(int dev) {
    uint64_t v = hami_core_get_memory_limit(dev);
    HAMI_TRACE("budget_of dev=%d -> limit=%" PRIu64, dev, (uint64_t)v);
    return (size_t)v;
}
