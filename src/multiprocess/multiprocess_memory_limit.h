#ifndef __MULTIPROCESS_MEMORY_LIMIT_H__
#define __MULTIPROCESS_MEMORY_LIMIT_H__

#include <sys/mman.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <stdlib.h>
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <semaphore.h>
#include <unistd.h>
#include <time.h>
#include <ctype.h>
#include <stdio.h>
#include <string.h>
#include <cuda.h>
#include <pthread.h>
#include <stdatomic.h>

#include "static_config.h"
#include "include/log_utils.h"


#define MULTIPROCESS_SHARED_REGION_MAGIC_FLAG  19920718
#define MULTIPROCESS_SHARED_REGION_CACHE_ENV   "CUDA_DEVICE_MEMORY_SHARED_CACHE"
#define MULTIPROCESS_SHARED_REGION_CACHE_DEFAULT  "/tmp/cudevshr.cache"
#define MULTIPROCESS_SHARED_REGION_HOOK_PATH_ENV     "CONTAINER_VGPU_MOUNT"
#define MULTIPROCESS_SHARED_REGION_HOOK_PATH_DEFAULT "/usr/local/vgpu"
#define MULTIPROCESS_SHARED_REGION_POD_UID_ENV        "POD_UID"
#define MULTIPROCESS_SHARED_REGION_CONTAINER_NAME_ENV "CONTAINER_NAME"
#define MULTIPROCESS_SHARED_REGION_SLURM_JOB_ID_ENV   "SLURM_JOB_ID"
#define MULTIPROCESS_SHARED_REGION_SLURM_CACHE_FMT    "/tmp/cudevshr.slurm-%s.cache"
#ifndef ENV_OVERRIDE_FILE  /* tests point this at a scratch file */
#define ENV_OVERRIDE_FILE "/overrideEnv"
#endif
#define CUDA_TASK_PRIORITY_ENV "CUDA_TASK_PRIORITY"

#define CUDA_DEVICE_MAX_COUNT 16
#define CUDA_DEVICE_MEMORY_UPDATE_SUCCESS 0

extern int ctx_activate[CUDA_DEVICE_MAX_COUNT];

#define SHARED_REGION_SIZE_MAGIC  sizeof(shared_region_t)
#define SHARED_REGION_MAX_PROCESS_NUM 1024

// macros for debugging
#define SEQ_ACQUIRE_SEMLOCK_OK 3
#define SEQ_UPDATE_OWNER_OK 4
#define SEQ_RESET_OWNER_OK 5
#define SEQ_RELEASE_SEMLOCK_OK 6
#define SEQ_BEFORE_UNLOCK_SHRREG 7

#define SEQ_BEFORE_ACQUIRE_SEMLOCK 10

#ifdef SHRREG_SEQUENCE_POINT_CALLBACK
void SHRREG_SEQUENCE_POINT_CALLBACK(int sequence);
#define SEQ_POINT_MARK(s) SHRREG_SEQUENCE_POINT_CALLBACK(s)
#elif !defined(SEQ_POINT_MARK)
    #define SEQ_POINT_MARK(s)
#endif

#define FACTOR 32

#define MAJOR_VERSION 1
#define MINOR_VERSION 4

typedef struct {
    _Atomic uint64_t context_size;
    _Atomic uint64_t module_size;
    _Atomic uint64_t data_size;
    _Atomic uint64_t offset;
    _Atomic uint64_t total;
    uint64_t unused[3];
} device_memory_t;

typedef struct {
    _Atomic uint64_t dec_util;
    _Atomic uint64_t enc_util;
    _Atomic uint64_t sm_util;
    uint64_t unused[3];
} device_util_t;

typedef struct {
    _Atomic int32_t pid;           // Atomic to detect slot allocation
    _Atomic int32_t hostpid;
    device_memory_t used[CUDA_DEVICE_MAX_COUNT];
    _Atomic uint64_t monitorused[CUDA_DEVICE_MAX_COUNT];
    device_util_t device_util[CUDA_DEVICE_MAX_COUNT];
    _Atomic int32_t status;
    /* The program the process ran at registration (proc_exe_id), in former padding;
     * trusted only while seqlock is at least SLOT_SEQLOCK_BASE. */
    _Atomic uint32_t exe_tag;
    _Atomic uint64_t seqlock;      // Sequence lock for consistent snapshots
    /* Registration identity in former padding; trusted in regions since 1.4. */
    _Atomic uint64_t start_time;
    _Atomic uint64_t start_time_pid;
} shrreg_proc_slot_t;

typedef char uuid[96];

typedef struct {
    _Atomic int32_t initialized_flag;
    uint32_t major_version;
    uint32_t minor_version;
    _Atomic int32_t sm_init_flag;
    _Atomic size_t owner_pid;
    sem_t sem;  // Only for process slot add/remove
    uint64_t device_num;
    uuid uuids[CUDA_DEVICE_MAX_COUNT];
    uint64_t limit[CUDA_DEVICE_MAX_COUNT];
    uint64_t sm_limit[CUDA_DEVICE_MAX_COUNT];
    shrreg_proc_slot_t procs[SHARED_REGION_MAX_PROCESS_NUM];
    _Atomic int proc_num;
    _Atomic int utilization_switch;
    _Atomic int recent_kernel;
    int priority;
    _Atomic uint64_t last_kernel_time;
    sem_t sem_postinit;  // Retained for shared-region layout compatibility
    /* Libraries before 1.3 write one byte here when they attach. */
    uint64_t reserved_tail;
    /* Allocations refused by the memory limit, NVML indexed. Since 1.3. */
    _Atomic uint64_t limit_refusals[CUDA_DEVICE_MAX_COUNT];
} shared_region_t;

typedef struct {
    int32_t pid;
    int fd;
    pthread_once_t init_status;
    shared_region_t* shared_region;
    uint64_t last_kernel_time; // cache for current process
    shrreg_proc_slot_t* my_slot;  // Cached pointer to this process's slot (lock-free access)
} shared_region_info_t;


void ensure_initialized();
int reattach_proc_slot(void);

int is_gpu_core_limit_enabled(void);
int get_current_device_sm_limit(int dev);
uint64_t get_current_device_memory_limit(const int dev);
int set_current_device_memory_limit(const int dev,size_t newlimit);
int set_current_device_sm_limit(int dev, int limit);
int update_host_pid();
int set_host_pid(int hostpid);

uint64_t get_current_device_memory_monitor(const int dev);
uint64_t get_current_device_memory_usage(const int dev);
uint64_t get_current_device_memory_usage_with_self(const int dev, uint64_t *self_usage);
int get_self_device_memory_snapshot(int cudadev, int32_t *hostpid, uint64_t *used_total);
size_t get_gpu_memory_usage(const int dev);
size_t get_limit_from_env(const char* env_name);

// Priority-related
int set_recent_kernel(int value);
int get_recent_kernel();
int cas_recent_kernel(int expected, int desired);
int get_utilization_switch();
int set_env_utilization_switch();

int set_gpu_device_memory_monitor(int32_t pid,int dev,size_t monitor);
int set_gpu_device_sm_utilization(int32_t pid,int dev, unsigned int smUtil);
int init_gpu_device_utilization();
int add_gpu_device_memory_usage(int32_t pid,int dev,size_t usage,int type);
int rm_gpu_device_memory_usage(int32_t pid,int dev,size_t usage,int type);

shrreg_proc_slot_t *find_proc_by_hostpid(int hostpid);
void pre_launch_kernel();

int shrreg_major_version();
int shrreg_minor_version();
int init_device_info();

void lock_shrreg();
void unlock_shrreg();

int lock_postinit();  // Returns 1 on success, 0 on lock error
void unlock_postinit();

//Setspec of the corresponding device
int setspec();

void suspend_all();
void resume_all();
int wait_status_self(int status);
int wait_status_all(int status);
void print_all();

int load_env_from_file(char *filename);
unsigned int nvml_to_cuda_map(unsigned int nvmldev);
unsigned int cuda_to_nvml_map(unsigned int cudadev);

/* Number of NVML devices in the shared-region table, filled on first use.
 * Returns -2 when the shared region is not mapped. */
int shared_region_device_count(void);
/* NVML index of the device whose UUID matches raw_uuid (16 bytes), -1 when
 * none matches, -2 when the table is not available yet. */
int nvml_index_for_device_uuid(const uint8_t raw_uuid[16]);
/* NVML index of a CUDA device, found by its UUID, or -1 when the lookup
 * fails. If NVML is down or cannot find the UUID, the shared table is
 * asked. */
int nvml_index_for_cuda_device(int cudadev);
/* NVML index the shared table lists for raw_uuid, or -1; no NVML call. */
int shared_table_index_for_uuid(const uint8_t raw_uuid[16]);

int clear_proc_slot_nolock(int);
void count_memory_refusal(int cudadev);
#endif  // __MULTIPROCESS_MEMORY_LIMIT_H__
