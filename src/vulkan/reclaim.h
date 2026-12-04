#ifndef SRC_VULKAN_RECLAIM_H_
#define SRC_VULKAN_RECLAIM_H_

/* Pins the layer library in memory and hands `hook` to HAMi-core, which
 * calls it when a CUDA or Vulkan reservation fails its limit check.
 * Returns 0 on success and -1 when the library cannot be pinned; the hook
 * is not registered then, and the caller may try again later. */
int hami_vk_register_reclaim(void (*hook)(void));

#endif  // SRC_VULKAN_RECLAIM_H_
