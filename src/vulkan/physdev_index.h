#ifndef SRC_VULKAN_PHYSDEV_INDEX_H_
#define SRC_VULKAN_PHYSDEV_INDEX_H_

#include <vulkan/vulkan.h>

/* Results of hami_vk_physdev_index other than a CUDA ordinal.
 * HAMI_VK_NO_MATCH: not a GPU HAMi tracks; cached.
 * HAMI_VK_TRANSIENT: not resolvable yet (NVML or CUDA not ready, owning
 * instance unknown); not cached. */
#define HAMI_VK_NO_MATCH  (-1)
#define HAMI_VK_TRANSIENT (-2)

/* Resolve the CUDA device ordinal that HAMi-core indexes limits and usage
 * by, for a VkPhysicalDevice. The Vulkan deviceUUID (from
 * VK_KHR_get_physical_device_properties2) is matched against each NVML
 * device UUID, and the NVML index is then mapped to the CUDA ordinal.
 * Returns HAMI_VK_NO_MATCH when the device is not one HAMi tracks (e.g., a
 * software rasterizer); callers apply no limit to it. Returns
 * HAMI_VK_TRANSIENT when the answer is not known yet; that result is not
 * cached and the next call retries. Callers that charge usage must not
 * treat it as "no limit", see hami_vkAllocateMemory. */
int hami_vk_physdev_index(VkPhysicalDevice p);

#endif  // SRC_VULKAN_PHYSDEV_INDEX_H_
