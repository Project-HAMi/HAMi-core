#include <cuda.h>
#include <stdint.h>
#include <time.h>

#define CAS(ptr, old, new) __sync_bool_compare_and_swap((ptr), (old), (new))

#define MILLISEC (1000UL * 1000UL)

#define TIME_TICK (10)

static const struct timespec g_cycle = {
    .tv_sec = 0,
    .tv_nsec = TIME_TICK * MILLISEC,
};

static const struct timespec g_wait = {
    .tv_sec = 0,
    .tv_nsec = 120 * MILLISEC,
};

static const struct timespec g_idle_wait = {
    .tv_sec = 1,
    .tv_nsec = 0,
};


void rate_limiter(int64_t grids, int64_t blocks, CUstream stream);
void init_utilization_watcher();
/* Microseconds the Vulkan layer waits before a submit on CUDA device `device_id`. */
uint32_t vk_submit_delay_us(int device_id);
/* Called by the watcher, at most once a second, while the host PID is unknown. */
void watcher_set_hostpid_retry(void (*retry)(void));
void* utilization_watcher();
