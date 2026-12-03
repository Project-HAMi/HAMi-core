#ifndef SRC_VULKAN_BUDGET_H_
#define SRC_VULKAN_BUDGET_H_
#include <stddef.h>

/* `dev` is a CUDA device ordinal (see hami_vk_physdev_index). */

/* Current per-device budget in bytes. Returns 0 when unlimited. */
size_t hami_budget_of(int dev);

#endif  // SRC_VULKAN_BUDGET_H_
