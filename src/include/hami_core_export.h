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
 * Returns 0 once initialized, -2 when the process has no CUDA device (final;
 * cuInit is not called again), and -1 while cuInit keeps failing. */
int hami_core_init(void);

/* Checks the limit and records `size` bytes on `dev`. Each check-and-add
 * runs atomically under the shared-region lock; the call may reclaim cached
 * memory first, and after a failed check it may reclaim and retry once.
 * Returns 0 on success, non-zero when the reservation would exceed the
 * limit. */
int hami_core_reserve_memory(int dev, size_t size);

/* Releases `size` bytes reserved by hami_core_reserve_memory. */
void hami_core_release_memory(int dev, size_t size);

/* Bytes currently charged on device `dev` by all processes of the pod
 * (*pod_total) and by this process (*self_total). */
void hami_core_get_memory_usage(int dev, uint64_t *pod_total, uint64_t *self_total);

/* Registers a function that releases charges nobody holds any more. A
 * reservation that fails its limit check calls it once and checks again,
 * for CUDA and Vulkan alike. */
void hami_core_set_reclaim_hook(void (*hook)(void));

/* Brackets a reserve, driver call and release sequence, as the cuMemAlloc
 * hooks do, so HAMi-core's memory sampling around module loads waits for it
 * and never sees a reservation whose driver allocation is still in flight.
 * Calls nest per thread; every enter needs exactly one leave. */
void hami_core_memory_op_enter(void);
void hami_core_memory_op_leave(void);

/* Returns the partition byte-limit for device `dev`, or 0 = unlimited. */
uint64_t hami_core_get_memory_limit(int dev);

/* Maps an NVML device index to the CUDA ordinal of this process.
 * Returns -1 when the device is not visible to CUDA (for example hidden by
 * CUDA_VISIBLE_DEVICES, or no CUDA device at all), and -2 when the answer is
 * not known yet because HAMi-core is not initialized or a driver query
 * failed. */
int hami_core_nvml_to_cuda(unsigned int nvml_index);

/* Maps a raw 16-byte GPU UUID (as Vulkan's VkPhysicalDeviceIDProperties
 * deviceUUID reports it) to this process's CUDA ordinal, through HAMi-core's
 * NVML device table. Returns -1 when no device matches or it is hidden from
 * CUDA, and -2 when the answer is not known yet. */
int hami_core_cuda_index_for_uuid(const uint8_t uuid[16]);

/* Number of NVML devices HAMi-core sees, or -2 when not known yet. The
 * Vulkan layer uses it for its single-GPU zero-UUID fallback. */
int hami_core_device_count(void);

/* Bracket the layer's call down to vkCreateDevice for a physical device that
 * maps to CUDA ordinal `dev`. Until the host PID is known, the PID that
 * appears in NVML's process list for that GPU in between is taken as this
 * process's host PID, which the SM limit needs. `created` is non-zero when
 * vkCreateDevice succeeded. Every _begin needs exactly one _end on the same
 * thread; calls for different devices are serialized. */
void hami_core_vk_create_device_begin(int dev);
void hami_core_vk_create_device_end(int dev, int created);

/* Microseconds to wait before a vkQueueSubmit on CUDA ordinal `dev`, so the
 * pod stays near CUDA_DEVICE_SM_LIMIT. 0 when the device has no SM limit. */
uint32_t hami_core_vk_submit_delay_us(int dev);

/* For a device whose GPU was resolved only after vkCreateDevice, to CUDA
 * ordinal `dev`: the process is listed by then, so only our own PID can be
 * taken as the host PID. Starts the utilization watcher. */
void hami_core_vk_device_resolved(int dev);

#ifdef __cplusplus
}
#endif

#endif  // SRC_INCLUDE_HAMI_CORE_EXPORT_H_
