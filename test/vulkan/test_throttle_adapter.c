#include <assert.h>
#include <stdio.h>

#include "../../src/vulkan/throttle_adapter.h"

/* Adapter-only test: stub the HAMi-core bridge (src/hami_core_export.c)
 * that the adapter calls, so this links without libvgpu.so. */
static int g_calls = 0;
static int g_last_dev = -100;
void hami_core_throttle(int dev) {
    g_calls++;
    g_last_dev = dev;
}

int main(void) {
    hami_vulkan_throttle(1);
    assert(g_calls == 1 && g_last_dev == 1);
    hami_vulkan_throttle(-1);
    assert(g_calls == 2 && g_last_dev == -1);
    printf("ok: adapter forwards each submission to hami_core_throttle\n");
    return 0;
}
