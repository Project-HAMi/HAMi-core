#include <sys/mman.h>
#include <sys/types.h>
#include <sys/time.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <semaphore.h>
#include <unistd.h>
#include <time.h>
#include <signal.h>

#include <cuda.h>
#include "include/nvml_prefix.h"
#include <nvml.h>

#include "allocator/allocator.h"
#include "multiprocess/multiprocess_memory_limit.h"
#include "multiprocess/multiprocess_utilization_watcher.h"
#include "include/log_utils.h"
#include "include/nvml_processes_utilization_subset.h"


static int g_sm_num[CUDA_DEVICE_MAX_COUNT];
static int g_max_thread_per_sm[CUDA_DEVICE_MAX_COUNT];
static volatile int64_t g_cur_cuda_cores[CUDA_DEVICE_MAX_COUNT] = {0};
static volatile int64_t g_total_cuda_cores[CUDA_DEVICE_MAX_COUNT] = {0};
static int64_t g_base_cuda_cores[CUDA_DEVICE_MAX_COUNT] = {0};

#define BUCKET_GROW_DEBT_TICKS 3
#define BUCKET_SHRINK_WINDOW_TICKS 25
static int g_debt_ticks[CUDA_DEVICE_MAX_COUNT];
static int64_t g_debt_balance[CUDA_DEVICE_MAX_COUNT];
static int g_window_ticks[CUDA_DEVICE_MAX_COUNT];
static int64_t g_window_peak_used[CUDA_DEVICE_MAX_COUNT];
static int64_t g_after_refill[CUDA_DEVICE_MAX_COUNT];
extern int pidfound;
extern int env_utilization_switch;
int cuda_to_nvml_map_array[CUDA_DEVICE_MAX_COUNT];

/* Limit CUDA launches are charged against, 0 until the device has token capacity. */
static int cached_sm_limit[CUDA_DEVICE_MAX_COUNT] = {0};
/* Limit from the shared region; the Vulkan delay needs no token capacity. */
static int g_sm_limit[CUDA_DEVICE_MAX_COUNT];
/* The watcher refreshes the switch. */
static _Atomic int cached_util_switch;
/* Chosen at init, before the watcher thread starts. */
static struct timespec watcher_interval;
/* Set once started or found unnecessary, by the CUDA path or the Vulkan layer. */
static int watcher_started = 0;

/* No watcher runs after a failed start; let a later caller try again. */
static void watcher_start_failed(void) {
  __atomic_store_n(&watcher_started, 0, __ATOMIC_RELEASE);
}

/* Per-device wait before vkQueueSubmit, set by the watcher from pod SM utilization.
 * 1 s holds a 10% limit for submits of up to about 110 ms. */
#define VK_SUBMIT_DELAY_MAX_US 1000000
static volatile uint32_t g_vk_submit_delay_us[CUDA_DEVICE_MAX_COUNT] = {0};
static volatile int g_vk_active[CUDA_DEVICE_MAX_COUNT] = {0};

/* Asked to find the host PID again while it is unknown (the Vulkan layer). */
static void (*g_hostpid_retry)(void);

void watcher_set_hostpid_retry(void (*retry)(void)) {
  __atomic_store_n(&g_hostpid_retry, retry, __ATOMIC_RELEASE);
}

/* At most once a second: a retry may ask the broker, which can take 500 ms. */
static void retry_host_pid(void) {
  static struct timespec last;
  struct timespec now;
  void (*retry)(void) = __atomic_load_n(&g_hostpid_retry, __ATOMIC_ACQUIRE);
  if (!retry || clock_gettime(CLOCK_MONOTONIC, &now) != 0) return;
  if (last.tv_sec != 0 && now.tv_sec - last.tv_sec < 1) return;
  last = now;
  retry();
}

void rate_limiter(int64_t grids, int64_t blocks, CUstream stream) {
  CUdevice device_id;
  /* An explicit stream can be valid even without a current context. */
  if (resolve_stream_device(stream, &device_id) != CUDA_SUCCESS ||
      device_id < 0 || device_id >= CUDA_DEVICE_MAX_COUNT) {
      return;
  }

  int64_t before_cuda_cores = 0;
  int64_t after_cuda_cores = 0;
  /* Charge by thread count: grid count alone barely charges kernels with few,
   * long-running blocks (large GEMMs), so the bucket never runs dry. */
  int64_t kernel_size = (blocks != 0 && grids > INT64_MAX / blocks)
                            ? INT64_MAX
                            : grids * blocks;

  /* Fast exit using cached values — no shared memory access needed */
  int limit = __atomic_load_n(&cached_sm_limit[device_id], __ATOMIC_ACQUIRE);
  if (limit >= 100 || limit == 0) {
      return;
  }

  /* Publish activity to vGPUmonitor even when the switch is off, or it can
   * never turn the switch back on. CAS so a concurrent -1 is not overwritten. */
  for (;;) {
      int rk = get_recent_kernel();
      if (rk < 0) {
          /* GPU_CORE_UTILIZATION_POLICY=disable never throttles, not even
           * with vGPUmonitor's priority pause. */
          if (env_utilization_switch == 2) return;
          sleep(1);
          continue;
      }
      if (rk == 2 || cas_recent_kernel(rk, 2)) break;
  }

  do {
CHECK:
      /* The watcher can stop or disable throttling while a launch waits. */
      if (!atomic_load_explicit(&cached_util_switch, memory_order_relaxed)) {
          return;
      }
      before_cuda_cores = g_cur_cuda_cores[device_id];
      if (before_cuda_cores < 0) {
        /* Keep publishing activity while waiting for tokens, or the monitor
         * decays recent_kernel to 0 mid-wait. Never overwrite a negative. */
        int rk = get_recent_kernel();
        if (rk >= 0 && rk != 2) cas_recent_kernel(rk, 2);
        nanosleep(&g_cycle, NULL);
        goto CHECK;
      }
      after_cuda_cores = before_cuda_cores - kernel_size;
      int64_t total_cuda_cores = g_total_cuda_cores[device_id];
      if (total_cuda_cores > 0 && after_cuda_cores < -total_cuda_cores) {
        after_cuda_cores = -total_cuda_cores;
      }
  } while (!CAS(&g_cur_cuda_cores[device_id], before_cuda_cores, after_cuda_cores));
}

/* One step toward the limit per watcher tick, larger when far from it. */
static uint32_t vk_delay_step(int up_limit, int user_current, uint32_t cur) {
  int diff = abs(up_limit - user_current) < 5 ? 5 : abs(up_limit - user_current);
  /* Gain scales with the delay and stays low: NVML averages 1 s, the watcher ticks every 120 ms. */
  int64_t step = ((int64_t)cur + 5000) * diff / 512;
  int64_t next = user_current > up_limit ? (int64_t)cur + step : (int64_t)cur - step;
  if (next < 0) next = 0;
  if (next > VK_SUBMIT_DELAY_MAX_US) next = VK_SUBMIT_DELAY_MAX_US;
  return (uint32_t)next;
}

uint32_t vk_submit_delay_us(int device_id) {
  if (device_id < 0 || device_id >= CUDA_DEVICE_MAX_COUNT) return 0;
  int limit = __atomic_load_n(&g_sm_limit[device_id], __ATOMIC_RELAXED);
  if (limit <= 0 || limit >= 100) return 0;
  if (!__atomic_load_n(&g_vk_active[device_id], __ATOMIC_RELAXED))
    __atomic_store_n(&g_vk_active[device_id], 1, __ATOMIC_RELAXED);
  /* Publish activity to vGPUmonitor as rate_limiter does. */
  int rk = get_recent_kernel();
  if (rk >= 0 && rk != 2) cas_recent_kernel(rk, 2);
  if (!atomic_load_explicit(&cached_util_switch, memory_order_relaxed)) return 0;
  return __atomic_load_n(&g_vk_submit_delay_us[device_id], __ATOMIC_RELAXED);
}

static void change_token(int64_t delta, int device_id) {
  int64_t cuda_cores_before = 0, cuda_cores_after = 0, used;
  int64_t total_cuda_cores = g_total_cuda_cores[device_id];

  LOG_DEBUG("device %d: delta: %ld, curr: %ld", device_id, delta, g_cur_cuda_cores[device_id]);
  do {
    cuda_cores_before = g_cur_cuda_cores[device_id];
    cuda_cores_after = cuda_cores_before + delta;

    if (cuda_cores_after > total_cuda_cores) {
      cuda_cores_after = total_cuda_cores;
    }
    if (total_cuda_cores > 0 && cuda_cores_after < -total_cuda_cores) {
      cuda_cores_after = -total_cuda_cores;
    }
  } while (!CAS(&g_cur_cuda_cores[device_id], cuda_cores_before, cuda_cores_after));

  used = g_after_refill[device_id] - cuda_cores_before;
  if (used > g_window_peak_used[device_id]) g_window_peak_used[device_id] = used;
  g_after_refill[device_id] = cuda_cores_after;
}

static int64_t delta(int up_limit, int user_current, int64_t share, int device_id) {
  int utilization_diff =
      abs(up_limit - user_current) < 5 ? 5 : abs(up_limit - user_current);
  /* Scale the step with the current bucket: once it has been doubled for big
   * kernels, a step sized for the initial bucket cannot pull share back down
   * and the limiter stops throttling. */
  int64_t increment = g_total_cuda_cores[device_id] * (int64_t)utilization_diff / 1024;

  /* Accelerate cuda cores allocation when utilization vary widely */
  if (utilization_diff > up_limit / 2) {
    increment = increment * utilization_diff * 2 / (up_limit + 1);
  }

  if (user_current <= up_limit) {
    share = (share + increment) > g_total_cuda_cores[device_id]
            ? g_total_cuda_cores[device_id]
            : (share + increment);
  } else {
    share = (share - increment) < 0 ? 0 : (share - increment);
  }

  return share;
}

unsigned int nvml_to_cuda_map(unsigned int nvmldev) {
    unsigned int devcount;
    nvmlReturn_t status = nvmlDeviceGetCount_v2(&devcount);
    if (status != NVML_SUCCESS) {
        LOG_WARN("NVML error in nvml_to_cuda_map: %d", status);
        return ~0u;
    }
    if (devcount > CUDA_DEVICE_MAX_COUNT) {
        devcount = CUDA_DEVICE_MAX_COUNT;
    }
    for (unsigned int i = 0; i < devcount; i++) {
        if (cuda_to_nvml_map(i) == nvmldev) {
            return i;
        }
    }
    return ~0u;
}

unsigned int cuda_to_nvml_map(unsigned int cudadev){
    if (cudadev >= CUDA_DEVICE_MAX_COUNT) {
        LOG_ERROR("Illegal cuda device id: %u", cudadev);
        return CUDA_DEVICE_MAX_COUNT;
    }
    return cuda_to_nvml_map_array[cudadev];
}

static nvmlReturn_t get_process_utilization_samples(
    nvmlDevice_t device,
    uint64_t last_seen,
    nvmlProcessUtilizationSample_t *out,
    unsigned int *out_count) {
  unsigned int processes_num = *out_count;
  nvmlReturn_t res = nvmlDeviceGetProcessUtilization(
      device, out, &processes_num, last_seen);
  int i;

  if (res == NVML_SUCCESS) {
    *out_count = processes_num;
    return NVML_SUCCESS;
  }
  if (res != NVML_ERROR_NOT_SUPPORTED) {
    return res;
  }

  nvmlProcessUtilizationInfo_v1_t local_samples[SHARED_REGION_MAX_PROCESS_NUM];
  nvmlProcessesUtilizationInfo_v1_t info;
  info.version = nvmlProcessesUtilizationInfo_v1;
  info.processSamplesCount = 0;
  info.lastSeenTimeStamp = last_seen;
  info.procUtilArray = NULL;

  res = nvmlDeviceGetProcessesUtilizationInfo(
      device, (nvmlProcessesUtilizationInfo_t *)&info);
  if (res == NVML_ERROR_INSUFFICIENT_SIZE) {
    info.procUtilArray = local_samples;
    info.processSamplesCount = SHARED_REGION_MAX_PROCESS_NUM;
    res = nvmlDeviceGetProcessesUtilizationInfo(
        device, (nvmlProcessesUtilizationInfo_t *)&info);
  }
  if (res == NVML_ERROR_NOT_FOUND) {
    *out_count = 0;
    return NVML_SUCCESS;
  }
  if (res != NVML_SUCCESS) {
    return res;
  }

  if (info.processSamplesCount > SHARED_REGION_MAX_PROCESS_NUM) {
    info.processSamplesCount = SHARED_REGION_MAX_PROCESS_NUM;
  }
  for (i = 0; i < (int)info.processSamplesCount; i++) {
    out[i].pid = local_samples[i].pid;
    out[i].timeStamp = local_samples[i].timeStamp;
    out[i].smUtil = local_samples[i].smUtil;
    out[i].memUtil = local_samples[i].memUtil;
    out[i].encUtil = local_samples[i].encUtil;
    out[i].decUtil = local_samples[i].decUtil;
  }
  *out_count = info.processSamplesCount;
  return NVML_SUCCESS;
}

/* Sized once, so after that only the watcher changes a device's token capacity. */
static int g_sized[CUDA_DEVICE_MAX_COUNT];
static pthread_mutex_t g_size_lock = PTHREAD_MUTEX_INITIALIZER;

/* Token capacity of one device; 0 while CUDA cannot answer for it. */
static int size_device(unsigned int dev) {
    CUdevice cu_dev;
    int sm_num = 0, max_threads = 0, sized, cancel_state;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &cancel_state);
    pthread_mutex_lock(&g_size_lock);
    if (!g_sized[dev] && cuDeviceGet(&cu_dev, (int)dev) == CUDA_SUCCESS &&
        cuDeviceGetAttribute(&sm_num, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cu_dev) == CUDA_SUCCESS &&
        cuDeviceGetAttribute(&max_threads, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, cu_dev) ==
            CUDA_SUCCESS) {
        g_sm_num[dev] = sm_num;
        g_max_thread_per_sm[dev] = max_threads;
        g_total_cuda_cores[dev] = (int64_t)max_threads * sm_num * FACTOR;
        g_base_cuda_cores[dev] = g_total_cuda_cores[dev];
        LOG_INFO("setspec: device %u sm_num=%d max_threads_per_sm=%d total_cores=%ld FACTOR=%d",
                 dev, sm_num, max_threads, g_total_cuda_cores[dev], FACTOR);
        __atomic_store_n(&g_sized[dev], g_total_cuda_cores[dev] > 0, __ATOMIC_RELEASE);
    }
    sized = g_sized[dev];
    pthread_mutex_unlock(&g_size_lock);
    pthread_setcancelstate(cancel_state, NULL);
    return sized;
}

int setspec() {
    unsigned int device_count;

    CHECK_NVML_API(nvmlInit());
    CHECK_NVML_API(nvmlDeviceGetCount(&device_count));

    /* One device CUDA cannot size leaves the others sized. */
    for (unsigned int dev = 0; dev < device_count && dev < CUDA_DEVICE_MAX_COUNT; dev++) {
        if (!size_device(dev)) LOG_WARN("setspec: device %u not sized", dev);
    }
    return 0;
}

/* Whether the watcher limits `dev` this tick; a device without capacity is sized first. */
static int device_limited(unsigned int dev) {
    int limit = g_sm_limit[dev];
    if (limit <= 0 || limit >= 100) return 0;
    if (cached_sm_limit[dev] == 0 && size_device(dev)) {
        __atomic_store_n(&cached_sm_limit[dev], limit, __ATOMIC_RELEASE);  /* launch threads read it unlocked */
    }
    return 1;
}

#define UTIL_UNAVAILABLE (-1)

static void set_bucket(unsigned int dev, int64_t total, int64_t *share) {
    LOG_INFO("device %u: token bucket %ld -> %ld", dev, g_total_cuda_cores[dev], total);
    g_total_cuda_cores[dev] = total;
    if (*share > total) *share = total;
}

static void grow_bucket(unsigned int dev, int64_t *share) {
    int64_t total = g_total_cuda_cores[dev];
    int64_t balance = g_cur_cuda_cores[dev];

    if (*share != total || balance >= 0) {
        g_debt_ticks[dev] = 0;
        return;
    }
    /* Debt left by one oversized launch is smaller at every tick than it has
     * been before, so those ticks do not count toward growth. Demand the
     * bucket cannot cover keeps falling back to an earlier depth. */
    if (g_debt_ticks[dev] > 0 && balance > g_debt_balance[dev]) {
        g_debt_balance[dev] = balance;
        g_debt_ticks[dev]--;
    } else if (g_debt_ticks[dev] == 0) {
        g_debt_balance[dev] = balance;
    }
    /* The bound keeps total * utilization_diff in delta() within int64_t. */
    if (++g_debt_ticks[dev] >= BUCKET_GROW_DEBT_TICKS && total <= INT64_MAX / 200) {
        set_bucket(dev, total * 2, share);
        *share = total * 2;
    }
}

static void shrink_bucket(unsigned int dev, int64_t *share) {
    int64_t total = g_total_cuda_cores[dev];
    int64_t base = g_base_cuda_cores[dev];
    int64_t peak = g_window_peak_used[dev];

    if (++g_window_ticks[dev] < BUCKET_SHRINK_WINDOW_TICKS) return;
    g_window_ticks[dev] = 0;
    g_window_peak_used[dev] = 0;
    while (peak > 0 && base > 0 && total / 2 >= base && peak < total / 4) {
        total /= 2;
    }
    if (total != g_total_cuda_cores[dev]) {
        set_bucket(dev, total, share);
        change_token(0, dev);
    }
}

/* One tick for a limited device: CUDA tokens once it has capacity, the Vulkan delay always. */
static void limit_device(unsigned int dev, int util, int64_t *share) {
    int limit = g_sm_limit[dev];
    int sized = cached_sm_limit[dev] != 0;

    if (util == UTIL_UNAVAILABLE) {
        if (!sized) return;
        if (*share != g_total_cuda_cores[dev] || g_cur_cuda_cores[dev] >= 0) g_debt_ticks[dev] = 0;
        if (*share > 0) {
            change_token(*share, dev);
        } else {
            /* Launches wait while the balance is negative. Repay at most one
             * startup step per tick, stopping at zero so no credits accrue. */
            int64_t balance = g_cur_cuda_cores[dev];
            if (balance < 0) {
                int64_t step = delta(limit, 0, 0, dev);
                if (step == 0) step = 1;
                change_token(balance < -step ? step : -balance, dev);
            }
        }
        return;
    }

    if (sized) grow_bucket(dev, share);
    if (util < 0 || util > 100) return;
    if (sized) {
        *share = delta(limit, util, *share, dev);
        change_token(*share, dev);
        shrink_bucket(dev, share);
    }
    if (__atomic_load_n(&g_vk_active[dev], __ATOMIC_RELAXED)) {
        uint32_t d = vk_delay_step(limit, util, __atomic_load_n(&g_vk_submit_delay_us[dev], __ATOMIC_RELAXED));
        __atomic_store_n(&g_vk_submit_delay_us[dev], d, __ATOMIC_RELAXED);
        LOG_INFO("device %u: vulkan submit delay %u us", dev, d);
    }
}

int get_used_gpu_utilization(int *userutil,int *sysprocnum) {
    struct timeval cur;
    size_t microsec;

    int i;
    unsigned int infcount;
    nvmlProcessInfo_v1_t infos[SHARED_REGION_MAX_PROCESS_NUM];

    unsigned int nvmlCounts;
    for (i = 0; i < CUDA_DEVICE_MAX_COUNT; i++) userutil[i] = UTIL_UNAVAILABLE;
    /* The v2 count and handles: the same NVML index space as the UUID
     * table and nvml_to_cuda_map.  The legacy calls skip devices without
     * permission, so they would number later GPUs differently. */
    CHECK_NVML_API(nvmlDeviceGetCount_v2(&nvmlCounts));

    int devi,cudadev;
    for (devi=0;devi<nvmlCounts;devi++){
      uint64_t sum=0;
      infcount = SHARED_REGION_MAX_PROCESS_NUM;
      shrreg_proc_slot_t *proc;
      cudadev = nvml_to_cuda_map((unsigned int)(devi));
      if (cudadev<0)
        continue;
      nvmlDevice_t device;
      nvmlReturn_t status = nvmlDeviceGetHandleByIndex_v2(devi, &device);
      if (status != NVML_SUCCESS) {
        LOG_WARN("Cannot get NVML handle for device %d: %d", devi, status);
        continue;
      }

      // OPTIMIZATION: Do slow NVML queries WITHOUT holding lock
      // This prevents blocking memory allocation operations

      //Get Memory for container
      nvmlReturn_t res = nvmlDeviceGetComputeRunningProcesses(device,&infcount,infos);

      // Get SM util for container
      gettimeofday(&cur, NULL);
      microsec = (cur.tv_sec - 1) * 1000UL * 1000UL + cur.tv_usec;
      nvmlProcessUtilizationSample_t processes_sample[SHARED_REGION_MAX_PROCESS_NUM];
      unsigned int processes_num = SHARED_REGION_MAX_PROCESS_NUM;
      nvmlReturn_t res2 = get_process_utilization_samples(
          device, microsec, processes_sample, &processes_num);

      // Now acquire lock only for the brief period needed to update shared memory
      lock_shrreg();

      shared_region_t *region = region_info.shared_region;
      int proc_num = region != NULL
          ? atomic_load_explicit(&region->proc_num, memory_order_acquire) : 0;
      if (proc_num < 0 || proc_num > SHARED_REGION_MAX_PROCESS_NUM) {
        proc_num = 0;
      }

      if (res == NVML_SUCCESS && cudadev >= 0 && cudadev < CUDA_DEVICE_MAX_COUNT) {
        uint64_t mem[SHARED_REGION_MAX_PROCESS_NUM] = {0};
        for (i = 0; i < (int)infcount && i < SHARED_REGION_MAX_PROCESS_NUM; i++) {
          if (infos[i].pid == 0 || infos[i].pid > (unsigned int)INT32_MAX) {
            continue;
          }
          proc = find_proc_by_hostpid((int)infos[i].pid);
          if (proc != NULL && region != NULL) {
            ptrdiff_t idx = proc - region->procs;
            if (idx >= 0 && idx < proc_num) {
              mem[idx] = infos[i].usedGpuMemory;
            }
          }
        }
        for (i = 0; i < proc_num; i++) {
          atomic_store_explicit(&region->procs[i].monitorused[cudadev],
                                mem[i], memory_order_relaxed);
        }
      }

      if ((res2 == NVML_SUCCESS || res2 == NVML_ERROR_NOT_FOUND) &&
          devi >= 0 && devi < CUDA_DEVICE_MAX_COUNT) {
        uint64_t sm[SHARED_REGION_MAX_PROCESS_NUM] = {0};
        if (res2 == NVML_SUCCESS) {
          for (i = 0; i < (int)processes_num && i < SHARED_REGION_MAX_PROCESS_NUM; i++) {
            if (processes_sample[i].pid == 0 ||
                processes_sample[i].pid > (unsigned int)INT32_MAX) {
              continue;
            }
            proc = find_proc_by_hostpid((int)processes_sample[i].pid);
            if (proc != NULL) {
              sum += processes_sample[i].smUtil;
              if (region != NULL) {
                ptrdiff_t idx = proc - region->procs;
                if (idx >= 0 && idx < proc_num) {
                  sm[idx] = processes_sample[i].smUtil;
                }
              }
            }
          }
        }
        for (i = 0; i < proc_num; i++) {
          // device_util[] is NVML indexed like uuids[] and used[]
          atomic_store_explicit(&region->procs[i].device_util[devi].sm_util,
                                sm[i], memory_order_relaxed);
        }
      }

      unlock_shrreg();

      if (res2 == NVML_SUCCESS || res2 == NVML_ERROR_NOT_FOUND) {
          userutil[cudadev] = sum;
      }
    }
    return 0;
}

/*
 * The limiter only needs 120 ms ticks on a device with a core limit from 1 to 99.
 * Otherwise the watcher only refreshes sm_util and monitorused and retries the
 * host pid lookup, so once a second is enough.
 */
static void choose_watcher_interval(const int *limits, unsigned int count, struct timespec *out) {
    unsigned int dev;

    for (dev = 0; dev < count; dev++) {
        if (limits[dev] > 0 && limits[dev] < 100) {
            *out = g_wait;
            return;
        }
    }
    *out = g_idle_wait;
}

void* utilization_watcher() {
    nvmlInit();
    int userutil[CUDA_DEVICE_MAX_COUNT];
    int sysprocnum;

    unsigned int device_count;
    if (nvmlDeviceGetCount(&device_count) != NVML_SUCCESS) {
        cached_util_switch = 0;
        LOG_WARN("Cannot query devices in utilization watcher, disabling throttling");
        watcher_start_failed();
        return NULL;
    }

    int64_t share[CUDA_DEVICE_MAX_COUNT] = {0};

    ensure_initialized();

    while (1){
        nanosleep(&watcher_interval, NULL);
        if (pidfound==0) {
          update_host_pid();
          if (pidfound == 0)
            retry_host_pid();
          if (pidfound==0)
            continue;
        }
        cached_util_switch = get_utilization_switch();
        LOG_INFO("init_utilization_watcher: util_switch=%d", cached_util_switch);
        get_used_gpu_utilization(userutil,&sysprocnum);

        // Calculate independently for each device
        for (unsigned int dev = 0; dev < device_count && dev < CUDA_DEVICE_MAX_COUNT; dev++) {
            if (!device_limited(dev)) {
                continue;
            }
            limit_device(dev, userutil[dev], &share[dev]);

            LOG_INFO("device %d: userutil=%d currentcores=%ld total=%ld limit=%d share=%ld\n",
                     dev, userutil[dev], g_cur_cuda_cores[dev], g_total_cuda_cores[dev],
                     g_sm_limit[dev], share[dev]);
        }
    }
}

/* A forked child has no watcher thread; let it start its own. */
static void watcher_after_fork_child(void) {
    __atomic_store_n(&watcher_started, 0, __ATOMIC_RELAXED);
    pthread_mutex_init(&g_size_lock, NULL);
    for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
        __atomic_store_n(&g_vk_submit_delay_us[dev], 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_vk_active[dev], 0, __ATOMIC_RELAXED);
    }
}

static void watcher_register_atfork(void) {
    pthread_atfork(NULL, NULL, watcher_after_fork_child);
}

void init_utilization_watcher() {
    unsigned int device_count;
    static pthread_once_t atfork_once = PTHREAD_ONCE_INIT;
    pthread_once(&atfork_once, watcher_register_atfork);
    if (__atomic_load_n(&watcher_started, __ATOMIC_ACQUIRE) ||
        __atomic_exchange_n(&watcher_started, 1, __ATOMIC_ACQ_REL)) {
        return;
    }
    if (nvmlDeviceGetCount(&device_count) != NVML_SUCCESS) {
        LOG_WARN("nvmlDeviceGetCount failed");
        watcher_start_failed();
        return;
    }

    setspec();

    // Initialize cached_sm_limit for each device
    int has_limit = 0;
    for (unsigned int dev = 0; dev < device_count && dev < CUDA_DEVICE_MAX_COUNT; dev++) {
        int limit = get_current_device_sm_limit(dev);
        /* A device that setspec could not size cannot repay a token debit yet. */
        int unsized = limit > 0 && limit < 100 && !__atomic_load_n(&g_sized[dev], __ATOMIC_ACQUIRE);
        __atomic_store_n(&g_sm_limit[dev], limit, __ATOMIC_RELAXED);
        __atomic_store_n(&cached_sm_limit[dev], unsized ? 0 : limit, __ATOMIC_RELEASE);
        if (unsized) LOG_WARN("device %u: no token capacity yet, the watcher retries", dev);
        LOG_INFO("device %d: core utilization limit = %d", dev, limit);
        if (limit > 0 && limit <= 100) {
            has_limit = 1;
        }
    }

    pthread_t tid;
    if (has_limit) {
        choose_watcher_interval(g_sm_limit,
                                device_count < CUDA_DEVICE_MAX_COUNT ? device_count : CUDA_DEVICE_MAX_COUNT,
                                &watcher_interval);
        LOG_INFO("utilization watcher polls every %d ms",
                 (int)(watcher_interval.tv_sec * 1000 + watcher_interval.tv_nsec / 1000000));
        /* The watcher sleeps before its first poll. Account for launches
         * during that interval using the current policy. */
        cached_util_switch = get_utilization_switch();
        int err = pthread_create(&tid, NULL, utilization_watcher, NULL);
        if (err != 0) {
            cached_util_switch = 0;
            LOG_WARN("Cannot start utilization watcher (%d), disabling throttling", err);
            watcher_start_failed();
        } else {
            pthread_detach(tid);  /* a watcher that exits is not joined */
        }
    }
}
