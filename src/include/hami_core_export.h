/* libvgpu/src/include/hami_core_export.h */
#ifndef SRC_INCLUDE_HAMI_CORE_EXPORT_H_
#define SRC_INCLUDE_HAMI_CORE_EXPORT_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* HAMi-core <-> libvgpu_vk.so contract.
 * These are the only HAMi-core symbols libvgpu_vk.so depends on.
 * libvgpu.so MUST export them with default visibility; libvgpu_vk.so
 * picks them up via DT_NEEDED link at dlopen() time.
 * Every `dev` below is a CUDA device ordinal. */

/* Runs HAMi-core's cuInit path (shared region, device maps) until it
 * succeeds once. Vulkan-only processes never call cuInit themselves.
 * Returns 0 once initialized, -1 while cuInit keeps failing. */
int hami_core_init(void);

/* Checks the limit and records `size` bytes on `dev` as one operation
 * under the shared-region lock. Returns 0 on success, non-zero when the
 * reservation would exceed the limit. */
int hami_core_reserve_memory(int dev, size_t size);

/* Releases `size` bytes reserved by hami_core_reserve_memory. */
void hami_core_release_memory(int dev, size_t size);

/* Returns the partition byte-limit for device `dev`, or 0 = unlimited. */
uint64_t hami_core_get_memory_limit(int dev);

/* Maps an NVML device index to the CUDA ordinal of this process.
 * Returns -1 when the device is not visible to CUDA (for example hidden by
 * CUDA_VISIBLE_DEVICES), and -2 when the answer is not known yet because
 * HAMi-core is not initialized or NVML failed. */
int hami_core_nvml_to_cuda(unsigned int nvml_index);

#ifdef __cplusplus
}
#endif

#endif  // SRC_INCLUDE_HAMI_CORE_EXPORT_H_
