#ifndef SRC_VULKAN_THROTTLE_ADAPTER_H_
#define SRC_VULKAN_THROTTLE_ADAPTER_H_

/* Consume one "compute unit" token from the HAMi-core SM rate limiter of
 * CUDA device `dev` (from hami_vk_physdev_index; -1 when unresolved).
 * When the HAMi SM limit is 0 or >= 100 (unlimited), this is a no-op
 * inherited from the underlying rate_limiter. Call once per Vulkan
 * vkQueueSubmit/vkQueueSubmit2 before forwarding to the next layer. */
void hami_vulkan_throttle(int dev);

#endif  // SRC_VULKAN_THROTTLE_ADAPTER_H_
