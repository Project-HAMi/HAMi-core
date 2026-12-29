#include <stdint.h>
#include <time.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>



typedef struct nvmlProcessInfo_st1
{
    unsigned int        pid;
    unsigned long long  usedGpuMemory;
} nvmlProcessInfo_t1;

int mergepid(unsigned int *prev, unsigned int *current, nvmlProcessInfo_t1 *sub, nvmlProcessInfo_t1 *merged);
int getextrapid(unsigned int prev, unsigned int current, nvmlProcessInfo_t1 *pre_pids_on_device, nvmlProcessInfo_t1 *pids_on_device);
unsigned int own_pid_candidates(const nvmlProcessInfo_t1 *before, unsigned int n_before,
                                const nvmlProcessInfo_t1 *during, unsigned int n_during,
                                const nvmlProcessInfo_t1 *after, unsigned int n_after,
                                const unsigned int *known, unsigned int n_known,
                                unsigned int *out, unsigned int max_out);
unsigned int hostpid_retry_seed(const struct timespec *ts, unsigned int pid);

#define HOSTPID_PROBE_MAX 1024  // SHARED_REGION_MAX_PROCESS_NUM
typedef struct {
    nvmlProcessInfo_t1 before[HOSTPID_PROBE_MAX], during[HOSTPID_PROBE_MAX], after[HOSTPID_PROBE_MAX];
    unsigned int n_before, n_during, n_after;
} hostpid_probe_t;
typedef int (*hostpid_probe_fn)(void *ctx, hostpid_probe_t *p);
int find_own_hostpid(hostpid_probe_fn probe, void *ctx, int max_attempts,
                     unsigned int *hostpid, uint64_t *used);

/* A process that already holds a context never shows up as new in NVML, so it
 * finds itself by allocating `marker` bytes and looking for the PID whose usage
 * grew by that much. */
unsigned int pids_grown_by(const nvmlProcessInfo_t1 *before, unsigned int n_before,
                           const nvmlProcessInfo_t1 *during, unsigned int n_during,
                           uint64_t marker, unsigned int *out, unsigned int max_out);
typedef int (*growth_probe_fn)(void *ctx, uint64_t marker, hostpid_probe_t *p);
int find_own_hostpid_by_growth(growth_probe_fn probe, void *ctx, unsigned int *hostpid);

/* Mark a call into a driver's init. During it, dlsym through another
 * library's handle returns that library's real symbol. */
void driver_init_enter(void);
void driver_init_leave(void);
/* Record the handle of a driver library HAMi hooks (libcuda.so.1 or
 * libnvidia-ml.so.1); lookups through it keep returning the hooks. */
void driver_library_opened(void *handle);

//Nvml part utils
int need_cuda_virtualize();
int get_process_gpu_memory(pid_t hostpid, int cudadev, uint64_t *used);
