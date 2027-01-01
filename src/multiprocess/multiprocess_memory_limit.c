#include <sys/mman.h>
#include <sys/types.h>
#include <sys/time.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <ctype.h>
#include <stddef.h>
#include <stdint.h>
#include <inttypes.h>
#include <semaphore.h>
#include <unistd.h>
#include <time.h>
#include <signal.h>
#include <pthread.h>

#include <assert.h>
#include <cuda.h>
#include "include/nvml_prefix.h"
#include <nvml.h>

#include "include/process_utils.h"
#include "include/memory_limit.h"
#include "multiprocess/multiprocess_memory_limit.h"

/* Declared (K&R) in include/libvgpu.h; re-parses CUDA_VISIBLE_DEVICES into the
 * CUDA->NVML map. Declared locally to avoid pulling the full libvgpu header. */
int map_cuda_visible_devices();
extern int nvml_map_reset_pending;   /* src/utils.c */


#ifndef SEM_WAIT_TIME
#define SEM_WAIT_TIME 10
#endif

#ifndef SEM_WAIT_RETRY_TIMES
#define SEM_WAIT_RETRY_TIMES 30
#endif

#define POSTINIT_FILE_LOCK_OFFSET ((off_t)UINT64_C(0x40000000))
#define POSTINIT_FILE_LOCK_INITIAL_RETRY_US 10000U
#define POSTINIT_FILE_LOCK_MAX_RETRY_US 1000000U

_Static_assert(POSTINIT_FILE_LOCK_OFFSET > (off_t)sizeof(shared_region_t),
               "postinit file lock must remain outside the shared region");

int pidfound;

int ctx_activate[CUDA_DEVICE_MAX_COUNT];

static shared_region_info_t region_info = {0, -1, PTHREAD_ONCE_INIT, NULL, 0, NULL};
/* Identity of the file behind region_info.fd. A forked child inherits it and
   uses it to tell whether the inherited fd number still refers to that file. */
static dev_t region_file_dev;
static ino_t region_file_ino;
static atomic_flag postinit_local_lock = ATOMIC_FLAG_INIT;
static _Thread_local int postinit_lock_held;
static _Thread_local int shrreg_lock_held;
/* Threads between lock_shrreg() and the end of unlock_shrreg().  The library
 * destructor waits for them, so _exit does not cut one off halfway. */
static _Atomic int shrreg_busy, shrreg_closing;
static _Thread_local int shrreg_counted, shrreg_cancel;
#define SHRREG_CLOSE_WAIT_MS 1000
/* This process's own charges, so it can register its slot again after a restore. */
static struct {
    _Atomic uint64_t total, context_size, module_size, data_size;
} self_used[CUDA_DEVICE_MAX_COUNT];
/* Set once this process has registered a slot, so a missing slot afterwards
 * means the cache file was replaced and not that the process is still starting. */
static int slot_registered;
int env_utilization_switch;
size_t context_size;
//lock for record kernel time
pthread_mutex_t _kernel_mutex;
int _record_kernel_interval = 1;

// forwards

void do_init_device_memory_limits(uint64_t*, int);
void exit_withlock(int exitcode);
static int init_proc_slot_nolock(void);

// Older libraries sharing the region may compact its slots. my_slot is local
// to each process, so verify that it is still in the active portion of procs
// and still belongs to this PID before using it.
static shrreg_proc_slot_t* get_current_proc_slot(void) {
    shared_region_t* region = region_info.shared_region;
    if (region == NULL) {
        return NULL;
    }

    int32_t current_pid = getpid();
    shrreg_proc_slot_t* slot = region_info.my_slot;
    int proc_num = atomic_load_explicit(&region->proc_num, memory_order_acquire);
    if (proc_num < 0 || proc_num > SHARED_REGION_MAX_PROCESS_NUM) {
        return NULL;
    }

    uintptr_t procs_start = (uintptr_t)&region->procs[0];
    uintptr_t procs_end = procs_start +
                          (sizeof(region->procs[0]) * (size_t)proc_num);
    uintptr_t slot_addr = (uintptr_t)slot;
    if (slot != NULL && slot_addr >= procs_start && slot_addr < procs_end &&
        ((slot_addr - procs_start) % sizeof(region->procs[0]) == 0) &&
        atomic_load_explicit(&slot->pid, memory_order_acquire) == current_pid) {
        return slot;
    }

    for (int i = 0; i < proc_num; i++) {
        int32_t slot_pid = atomic_load_explicit(&region->procs[i].pid,
                                                memory_order_acquire);
        if (slot_pid == current_pid) {
            // Do not rewrite my_slot here: other threads may still be using
            // the stale cache. The validated slot is safe for this operation.
            return &region->procs[i];
        }
    }

    return NULL;
}

/* A release wraps modulo 2^64 like the slot's own atomic_fetch_sub. */
static void self_used_apply(int dev, size_t usage, int type, int release) {
    uint64_t delta = release ? (uint64_t)0 - usage : usage;

    atomic_fetch_add_explicit(&self_used[dev].total, delta, memory_order_relaxed);
    switch (type) {
        case 0:
            atomic_fetch_add_explicit(&self_used[dev].context_size, delta, memory_order_relaxed);
            break;
        case 1:
            atomic_fetch_add_explicit(&self_used[dev].module_size, delta, memory_order_relaxed);
            break;
        case 2:
            atomic_fetch_add_explicit(&self_used[dev].data_size, delta, memory_order_relaxed);
            break;
    }
}

/* True while a slot of this process is anywhere in the table. Past proc_num it
 * is only being moved by a compaction; absent altogether, the cache file was
 * replaced. A compaction copies a slot down and then clears the old place, so
 * scanning from the top cannot miss both. */
static int own_slot_in_table(void) {
    shared_region_t* region = region_info.shared_region;
    int32_t pid = getpid();

    for (int i = SHARED_REGION_MAX_PROCESS_NUM - 1; i >= 0; i--) {
        if (atomic_load_explicit(&region->procs[i].pid, memory_order_acquire) == pid) {
            return 1;
        }
    }
    return 0;
}

/* Region lock held. Registers again, seeded from self_used, and puts back a
 * memory limit the recreated file lost. Does nothing when the slot is there. */
static int reattach_proc_slot_nolock(void) {
    shared_region_t* region = region_info.shared_region;
    if (!slot_registered || region == NULL || region_info.pid != getpid() ||
        get_current_proc_slot() != NULL) {
        return 0;
    }
    LOG_WARN("No slot for pid %d in the shared region, registering again", getpid());
    if (!init_proc_slot_nolock()) {
        LOG_WARN("The shared region is full of live slots, not registering again");
        return 0;
    }
    uint64_t local_limits[CUDA_DEVICE_MAX_COUNT];
    do_init_device_memory_limits(local_limits, CUDA_DEVICE_MAX_COUNT);
    for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
        if (region->limit[dev] == 0 && local_limits[dev] != 0) {
            region->limit[dev] = local_limits[dev];
        }
    }
    return 1;
}

int reattach_proc_slot(void) {
    shared_region_t* region = region_info.shared_region;
    int registered, cancel_state;

    /* Checked before locking: a fork child is turned away anyway and would wait on a lock the parent holds. */
    if (region == NULL || !slot_registered || region_info.pid != getpid()) {
        return 0;
    }
    /* Without the semaphore a zeroed region has, locking it waits for minutes. */
    if (atomic_load_explicit(&region->initialized_flag, memory_order_acquire) !=
        MULTIPROCESS_SHARED_REGION_MAGIC_FLAG) {
        LOG_WARN("The shared region is not initialized yet, not registering again");
        return 0;
    }
    /* A cancel inside the locked section would leave the semaphore held by a live process. */
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &cancel_state);
    lock_shrreg();
    registered = reattach_proc_slot_nolock();
    unlock_shrreg();
    pthread_setcancelstate(cancel_state, NULL);
    return registered;
}

void set_current_gpu_status(int status){
    shrreg_proc_slot_t* slot = get_current_proc_slot();
    if (slot != NULL) {
        atomic_store_explicit(&slot->status, status, memory_order_release);
    }
}

/*
 * Suspend (1 -> 2) and resume (2 -> 1) never touch exit_handler's 0: a
 * SIGUSR2 handled during exit would make the remaining CUDA calls wait in
 * ENSURE_RUNNING for a SIGUSR1 that may never come.
 */
static void swap_current_gpu_status(int32_t from, int32_t to) {
    shrreg_proc_slot_t* slot = get_current_proc_slot();
    if (slot != NULL) {
        atomic_compare_exchange_strong_explicit(&slot->status, &from, to,
                                                memory_order_acq_rel,
                                                memory_order_acquire);
    }
}

void sig_restore_stub(int signo){
    swap_current_gpu_status(2, 1);
}

void sig_swap_stub(int signo){
    struct sigaction resume;
    /* If the program handles SIGUSR1 itself, nothing would end this suspend. */
    if (sigaction(SIGUSR1, NULL, &resume) != 0 || resume.sa_handler != sig_restore_stub) return;
    swap_current_gpu_status(1, 2);
}

static void install_status_handler(int signo, void (*handler)(int)) {
    struct sigaction current;
    /* Keep a handler of the program. An unused signal must get ours, or it ends the process. */
    if (sigaction(signo, NULL, &current) == 0 && current.sa_handler == SIG_DFL)
        signal(signo, handler);
}


/* Grammar: optional space, decimal digits, optional fraction, optional space,
   optional binary K/M/G unit that may be spelled Ki, KB or KiB, optional
   space. Every unit is 1024 based, which is what a bare G has always meant
   here. The SM limit is a percentage instead: bare number, optional %, no
   unit. Returns 0 for anything else rather than guessing. */
static int parse_limit_value(const char *value, int is_sm, size_t *out) {
    const char *p = value;
    char *end = NULL;
    const char *fraction = NULL, *fraction_end = NULL;
    uint64_t digits, scalar = 1, whole, part = 0;
    int has_frac = 0, has_unit = 0;

    while (isspace((unsigned char)*p)) p++;
    /* strtoull accepts a leading minus and wraps it, so require a digit. */
    if (!isdigit((unsigned char)*p)) return 0;

    errno = 0;
    digits = strtoull(p, &end, 10);
    if (end == p || errno == ERANGE) return 0;
    /* An out-of-range override would disable a valid global SM limit. */
    if (is_sm && digits > 100) return 0;

    if (*end == '.') {
        end++;
        if (!isdigit((unsigned char)*end)) return 0;
        has_frac = 1;
        fraction = end;
        for (; isdigit((unsigned char)*end); end++) {
            if (is_sm && digits == 100 && *end != '0') return 0;
        }
        /* Every byte boundary in GiB has a terminating decimal with at
         * most 30 places (GiB = 2^30 bytes). Smaller units need no more.
         * SM limits use only the integer part. */
        fraction_end = is_sm ? fraction :
            fraction + (end - fraction > 30 ? 30 : end - fraction);
    }

    while (isspace((unsigned char)*end)) end++;
    if (is_sm) {
        /* Scaling a percentage by a unit lands it past 100, which the
           utilization guards read as no limit at all. */
        if (*end == '%') end++;
    } else if (*end != '\0') {
        switch (*end) {
            case 'k': case 'K': scalar = UINT64_C(1) << 10; break;
            case 'm': case 'M': scalar = UINT64_C(1) << 20; break;
            case 'g': case 'G': scalar = UINT64_C(1) << 30; break;
            default: return 0;
        }
        has_unit = 1;
        end++;
        if (*end == 'i' || *end == 'I') end++;
        if (*end == 'b' || *end == 'B') end++;
    }
    while (isspace((unsigned char)*end)) end++;
    if (*end != '\0') return 0;
    /* A fraction without a unit has no byte count to round to. */
    if (has_frac && !has_unit && !is_sm) return 0;

    if (digits > (uint64_t)SIZE_MAX / scalar) return 0;
    whole = digits * scalar;
    /* Multiply the decimal fraction by the unit from right to left.
     * Each division carries whole bytes into the next decimal place. */
    while (fraction_end != fraction) {
        unsigned digit = (unsigned)(*--fraction_end - '0');
        part = (digit * scalar + part) / 10;
    }
    if (whole > (uint64_t)SIZE_MAX - part) return 0;
    *out = (size_t)(whole + part);
    return 1;
}

// get device memory from env
size_t get_limit_from_env(const char* env_name) {
    char* env_limit = getenv(env_name);
    if (env_limit == NULL || env_limit[0] == '\0') {
        return 0;
    }
    size_t name_len = strlen(env_name);
    int is_sm = (name_len > 12 && env_name[12] == 'S');
    int is_memory = (name_len > 12 && env_name[12] == 'M');
    size_t value = 0;

    if (!parse_limit_value(env_limit, is_sm, &value)) {
        LOG_ERROR("Ignoring invalid limit: %s=%s", env_name, env_limit);
        return 0;
    }
    if (value == 0) {
        if (is_sm) {
            LOG_INFO("device core util limit set to 0, which means no limit: %s=%s",
                env_name, env_limit);
        } else if (is_memory) {
            LOG_WARN("device memory limit set to 0, which means no limit: %s=%s",
                env_name, env_limit);
        } else {
            LOG_WARN("invalid env name:%s", env_name);
        }
    }
    return value;
}

/* Process-local lock for the UUID slots: held only while a slot is copied
 * in init_device_info() and while slots are read for a lookup, never across
 * an NVML call. g_uuid_table_lock cannot serve here, because
 * ensure_device_uuid_table() holds it across nvmlInit_v2(), whose postInit
 * runs init_device_info(). Writers in other processes sharing the region are
 * not covered. Re-initialized in a fork child. */
static pthread_mutex_t g_uuid_slot_lock = PTHREAD_MUTEX_INITIALIZER;
/* Slots this process has filled from its own NVML query, under
 * g_uuid_slot_lock. Once this process's NVML is up, a lookup trusts only
 * these: a slot it could not query may still hold what an older build wrote
 * with the legacy lookup, which can be another GPU's UUID. Kept across fork:
 * the child sees the same devices at the same indexes. */
static int g_slot_verified[CUDA_DEVICE_MAX_COUNT];
/* The UUID this process stored in each verified slot. A slot stays verified
 * only while the shared bytes still equal it: a process of an older build
 * sharing the cache can rewrite a slot with another GPU's UUID. */
static char g_slot_verified_uuid[CUDA_DEVICE_MAX_COUNT][NVML_DEVICE_UUID_V2_BUFFER_SIZE];

/* Caller holds g_uuid_slot_lock. */
static int slot_verified_locked(unsigned int i) {
    return g_slot_verified[i] &&
           memcmp(region_info.shared_region->uuids[i], g_slot_verified_uuid[i],
                  NVML_DEVICE_UUID_V2_BUFFER_SIZE) == 0;
}
/* Set once this process's own count query has published device_num. Until
 * then, with this process's NVML up, the count may be a stale one from a
 * cache written on another node. Kept across fork, like the slots. */
static int g_count_verified;

int init_device_info() {
    unsigned int i,nvmlDevicesCount;
    CHECK_NVML_API(nvmlDeviceGetCount_v2(&nvmlDevicesCount));
    if (nvmlDevicesCount > CUDA_DEVICE_MAX_COUNT) {
        LOG_WARN("NVML device count %u exceeds CUDA_DEVICE_MAX_COUNT (%d); clamping",
                 nvmlDevicesCount, CUDA_DEVICE_MAX_COUNT);
        nvmlDevicesCount = CUDA_DEVICE_MAX_COUNT;
    }
    nvmlDevice_t dev;
    int filled[CUDA_DEVICE_MAX_COUNT] = {0};
    for(i=0;i<nvmlDevicesCount;i++){
        /* Query into a local buffer and copy only on success. On a per-GPU
         * failure, leave the slot as it is and keep going instead of aborting
         * the whole table: a slot an earlier collection filled (possibly by
         * another process sharing the region) keeps its valid UUID, so a
         * process that already published readiness does not lose the match,
         * and a driver's partial output never reaches the table. A slot that
         * was never filled stays empty, which nvml_index_for_device_uuid
         * reports as "not ready" (transient), so the failing GPU is never
         * cached as untracked while healthy GPUs stay matchable. */
        /* Zeroed: NVML writes only the terminated string, and the whole
         * buffer is copied into the shared cache. */
        char uuid_buf[NVML_DEVICE_UUID_V2_BUFFER_SIZE] = {0};
        /* The v2 lookup: its index space matches nvmlDeviceGetCount_v2 and
         * hami_core_nvml_to_cuda. The legacy v1 lookup skips devices without
         * permission, which would shift every later GPU into the wrong slot. */
        if (nvmlDeviceGetHandleByIndex_v2(i, &dev) == NVML_SUCCESS &&
            nvmlDeviceGetUUID(dev, uuid_buf, sizeof(uuid_buf)) == NVML_SUCCESS) {
            pthread_mutex_lock(&g_uuid_slot_lock);
            memcpy(region_info.shared_region->uuids[i], uuid_buf, sizeof(uuid_buf));
            g_slot_verified[i] = 1;
            memcpy(g_slot_verified_uuid[i], uuid_buf, sizeof(uuid_buf));
            pthread_mutex_unlock(&g_uuid_slot_lock);
            filled[i] = 1;
        }
    }
    /* A slot this pass could not query keeps what it held, but not when that
     * is the UUID another slot now holds: an older build filled the table
     * with the legacy lookup, which skips a device without permission, so its
     * slot for that device can hold the next GPU's UUID. A lookup returns the
     * first match, and that stale slot would win. */
    pthread_mutex_lock(&g_uuid_slot_lock);
    for (i = 0; i < nvmlDevicesCount; i++) {
        if (filled[i]) continue;
        for (unsigned int j = 0; j < nvmlDevicesCount; j++) {
            if (filled[j] &&
                strncmp(region_info.shared_region->uuids[i],
                        region_info.shared_region->uuids[j],
                        NVML_DEVICE_UUID_V2_BUFFER_SIZE) == 0) {
                memset(region_info.shared_region->uuids[i], 0,
                       NVML_DEVICE_UUID_V2_BUFFER_SIZE);
                break;
            }
        }
    }
    pthread_mutex_unlock(&g_uuid_slot_lock);
    /* Publish the full device count. A slot never filled because its GPU
     * failed is reported as "not ready" (transient) by the UUID lookup. */
    region_info.shared_region->device_num = nvmlDevicesCount;
    __atomic_store_n(&g_count_verified, 1, __ATOMIC_RELEASE);
    LOG_INFO("put_device_info finished %d",nvmlDevicesCount);
    return 0;
}


/* Parses an NVML UUID string ("GPU-xxxx-..." or bare hex) into 16 bytes. */
static int parse_device_uuid_str(const char *s, uint8_t out[16]) {
    if (strncmp(s, "GPU-", 4) == 0) s += 4;
    for (int i = 0; i < 16; i++) {
        while (*s == '-') s++;
        if (!s[0] || !s[1]) return -1;
        unsigned int v;
        if (sscanf(s, "%2x", &v) != 1) return -1;
        out[i] = (uint8_t)v;
        s += 2;
    }
    return 0;
}

/* Fills the per-process device UUID table on demand.
 *
 * The readiness gate is process-local (g_nvml_ready), not the shared device_num:
 * another process may have filled the table (device_num != 0) while this process
 * has never initialized its own NVML. Gating on the shared count would skip this
 * process's nvmlInit_v2(), and a later nvmlDeviceGetCount_v2() here would fail
 * with NVML_ERROR_FUNCTION_NOT_FOUND, stranding every lookup at "not ready".
 *
 * g_nvml_ready is set only after NVML is up, the map is restored, and the table
 * is non-empty, so a failed init leaves it 0 and a later call retries (no
 * once-guard, which would record completion after a failure). nvmlInit_v2 is
 * not called again once it has succeeded. init_device_info() is called
 * directly, not through the hook's nvml_postInit once-guard, so a table the
 * hook left empty or partial is recollected.
 *
 * nvml_preInit resets the CUDA->NVML map to identity; map_cuda_visible_devices()
 * restores the reordered CUDA_VISIBLE_DEVICES map, but only when this process's
 * own nvmlInit_v2() fired preInit (the was_empty case) -- otherwise the map is
 * already correct and must not be flipped. Concurrent lookups block on the mutex
 * until g_nvml_ready is set, after the restore, so none reads the identity map.
 * NVML must be loadable here, which holds because the callers run hami_core_init()
 * (cuInit, which loads the NVML override) first. */
static pthread_mutex_t g_uuid_table_lock = PTHREAD_MUTEX_INITIALIZER;
/* Process-local, reset in a fork child (child_reinit_flag). NVML state does not
 * survive fork and is not shared through the region, so the readiness gate must
 * be per-process: the shared device_num may already be non-zero (another process
 * filled the table) while this process has never initialized its own NVML. */
static atomic_int g_nvml_ready = 0;
/* Minimum time between two nvmlInit_v2 attempts while NVML is not up, and
 * between two re-collections while a slot is still empty. A GPU whose query
 * recovers is picked up by a later lookup; the interval keeps a GPU that fails
 * for good from forcing an NVML scan on every lookup. Tests build with 0.
 * Reset in a fork child. */
#ifndef UUID_RECOLLECT_INTERVAL_MS
#define UUID_RECOLLECT_INTERVAL_MS 1000
#endif
static uint64_t g_last_collect_ms = 0;   /* 0: no attempt yet */
static uint64_t g_last_init_ms = 0;      /* last nvmlInit_v2 attempt, 0: none */
/* Set once nvmlInit_v2 has succeeded in this process. A table another process
 * filled can match while this process's NVML is still down, but the caller then
 * needs process-local NVML queries (hami_core_nvml_to_cuda), so readiness also
 * waits for this. Reset in a fork child. */
static int g_local_nvml_ok = 0;

static uint64_t uuid_table_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)ts.tv_nsec / 1000000u;
}

/* True when the table is published and every slot in it parses -- no GPU left
 * an empty slot behind -- and, once this process's NVML is up, every slot has
 * been verified by this process. Caller holds g_uuid_table_lock. */
/* True once the device count can be used: always when this process's NVML is
 * down and it cannot check, otherwise after its own count query. Caller holds
 * g_uuid_table_lock. */
static int uuid_count_usable(void) {
    return !g_local_nvml_ok || __atomic_load_n(&g_count_verified, __ATOMIC_ACQUIRE);
}

static int uuid_table_complete(void) {
    unsigned int n = (unsigned int)region_info.shared_region->device_num;
    if (n == 0 || !uuid_count_usable()) return 0;
    if (n > CUDA_DEVICE_MAX_COUNT) n = CUDA_DEVICE_MAX_COUNT;
    int complete = 1;
    pthread_mutex_lock(&g_uuid_slot_lock);
    for (unsigned int i = 0; i < n; i++) {
        uint8_t bin[16];
        if (parse_device_uuid_str(region_info.shared_region->uuids[i], bin) != 0 ||
            (g_local_nvml_ok && !slot_verified_locked(i))) {
            complete = 0;
            break;
        }
    }
    pthread_mutex_unlock(&g_uuid_slot_lock);
    return complete;
}

/* Index of the first slot holding raw_uuid, or -1. Sets *incomplete when a
 * slot is empty or does not parse, or, once this process's NVML is up, when
 * this process has not verified it: such a slot may hold another GPU's UUID
 * (a legacy table) or a GPU that was replaced, so it neither matches nor
 * rules a match out. Reads under g_uuid_slot_lock. Caller holds
 * g_uuid_table_lock. */
static int scan_uuid_slots(const uint8_t raw_uuid[16], unsigned int n,
                           int *incomplete) {
    int result = -1;
    *incomplete = 0;
    pthread_mutex_lock(&g_uuid_slot_lock);
    for (unsigned int i = 0; i < n; i++) {
        uint8_t bin[16];
        if (parse_device_uuid_str(region_info.shared_region->uuids[i], bin) != 0 ||
            (g_local_nvml_ok && !slot_verified_locked(i))) {
            /* An empty or unparseable entry means a GPU's query failed,
             * leaving the table partial; an unverified one is treated the
             * same until this process's query fills it. */
            *incomplete = 1;
            continue;
        }
        if (memcmp(bin, raw_uuid, 16) == 0) {
            result = (int)i;
            break;
        }
    }
    pthread_mutex_unlock(&g_uuid_slot_lock);
    return result;
}

/* The NVML index the shared table gives a GPU UUID, without asking NVML.
 * For a process whose own NVML lookup failed: the table is the one the
 * other processes sharing the region matched against, so they all charge
 * the GPU to the same slot. -1 when the table does not list it. */
int shared_table_index_for_uuid(const uint8_t raw_uuid[16]) {
    if (region_info.shared_region == NULL) return -1;
    unsigned int n = (unsigned int)region_info.shared_region->device_num;
    if (n > CUDA_DEVICE_MAX_COUNT) n = CUDA_DEVICE_MAX_COUNT;
    int incomplete;
    return scan_uuid_slots(raw_uuid, n, &incomplete);
}

/* Re-collects the table when a GPU's query left a slot empty, at most once per
 * UUID_RECOLLECT_INTERVAL_MS, so a GPU that recovers is picked up later while
 * one that fails for good does not force an NVML scan on every lookup. Only
 * init_device_info() runs here, never nvmlInit_v2. Caller holds
 * g_uuid_table_lock and has seen g_local_nvml_ok set. */
static void recollect_if_incomplete_locked(void) {
    if (uuid_table_complete()) return;
    uint64_t now = uuid_table_now_ms();
    if (g_last_collect_ms != 0 &&
        now - g_last_collect_ms < UUID_RECOLLECT_INTERVAL_MS) return;
    g_last_collect_ms = now ? now : 1;
    init_device_info();
}

static void ensure_device_uuid_table(void) {
    ensure_initialized();
    if (region_info.shared_region == NULL) return;
    if (atomic_load_explicit(&g_nvml_ready, memory_order_acquire)) return;
    pthread_mutex_lock(&g_uuid_table_lock);
    if (!atomic_load_explicit(&g_nvml_ready, memory_order_relaxed)) {
        /* nvmlInit_v2 runs only until it first succeeds in this process; a
         * GPU whose query fails later is handled by re-collecting the table,
         * not by initializing NVML again. Retries of a failed init are spaced
         * by the same interval. */
        uint64_t now = uuid_table_now_ms();
        if (!g_local_nvml_ok &&
            (g_last_init_ms == 0 ||
             now - g_last_init_ms >= UUID_RECOLLECT_INTERVAL_MS)) {
            g_last_init_ms = now ? now : 1;
            if (nvmlInit_v2() == NVML_SUCCESS) g_local_nvml_ok = 1;
        }
        /* nvml_preInit (fired by the first nvmlInit in this process,
         * whether or not that call succeeds) resets the CUDA->NVML map to
         * identity and marks it for restore when CUDA has not built it yet.
         * Rebuild it right away, also when the init just failed: the map comes from CUDA_VISIBLE_DEVICES,
         * not NVML, and a table filled by another process can still match
         * before NVML is up here. When no reset is pending, leave the map
         * alone so threads reading it never see it flip. */
        if (__atomic_load_n(&nvml_map_reset_pending, __ATOMIC_ACQUIRE))
            map_cuda_visible_devices();
        if (g_local_nvml_ok) recollect_if_incomplete_locked();
        /* Ready once this process's NVML is up and the table lists the
         * devices. A slot a failed GPU left empty does not hold readiness
         * back: the other GPUs match, and a lookup that misses while the
         * table is incomplete re-collects it and reports "not ready".
         * Concurrent lookups block on the mutex until here, so none sees the
         * identity map. */
        if (g_local_nvml_ok && region_info.shared_region->device_num != 0)
            atomic_store_explicit(&g_nvml_ready, 1, memory_order_release);
    }
    pthread_mutex_unlock(&g_uuid_table_lock);
}

int shared_region_device_count(void) {
    if (region_info.shared_region == NULL) return -2;
    ensure_device_uuid_table();
    pthread_mutex_lock(&g_uuid_table_lock);
    /* A count this process has not confirmed may come from a cache written
     * on another node; report "not ready" rather than let the caller act on
     * it (the Vulkan layer's single-GPU fallback, for one). */
    if (!uuid_count_usable()) recollect_if_incomplete_locked();
    int count = (int)region_info.shared_region->device_num;
    /* Without local NVML the count cannot be checked at all, so it is never
     * final; NVML init is retried on a later call. */
    if (count == 0 || !g_local_nvml_ok || !uuid_count_usable())
        count = -2;  /* unknown / not ready */
    pthread_mutex_unlock(&g_uuid_table_lock);
    return count;
}

int nvml_index_for_device_uuid(const uint8_t raw_uuid[16]) {
    if (region_info.shared_region == NULL) return -2;
    ensure_device_uuid_table();
    /* Read under the same mutex ensure_device_uuid_table() holds while it
     * re-collects, so a retry in another thread of this process never writes
     * a slot while it is being read here. */
    pthread_mutex_lock(&g_uuid_table_lock);
    int result = -1;
    if (!uuid_count_usable()) recollect_if_incomplete_locked();
    unsigned int n = (unsigned int)region_info.shared_region->device_num;
    if (n == 0 || !uuid_count_usable()) {
        result = -2;
    } else {
        if (n > CUDA_DEVICE_MAX_COUNT) n = CUDA_DEVICE_MAX_COUNT;
        int incomplete = 0;
        result = scan_uuid_slots(raw_uuid, n, &incomplete);
        /* A match from a table this process could not check yet is still
         * used, but a miss is final only once local NVML is up: an
         * unverified table may hold a replaced GPU's UUID. */
        if (result < 0 && (incomplete || !g_local_nvml_ok)) {
            /* The UUID may belong to the GPU whose slot is empty. Reporting a
             * clean miss would let the Vulkan layer cache it as untracked and
             * skip its limit, so re-collect (rate-limited), look once more,
             * and report "not ready" if it still misses. */
            result = -2;
            if (g_local_nvml_ok) {
                recollect_if_incomplete_locked();
                int found = scan_uuid_slots(raw_uuid, n, &incomplete);
                if (found >= 0) result = found;
            }
        }
    }
    pthread_mutex_unlock(&g_uuid_table_lock);
    return result;
}

int load_env_from_file(char *filename) {
    FILE *f=fopen(filename,"r");
    if (f == NULL) {
        int err = errno;  /* a log call may change errno */
        if (err == ENOENT) {
            LOG_INFO("%s not present, using the environment", filename);
        } else {
            LOG_WARN("cannot read %s: %s, using the environment", filename, strerror(err));
        }
        return 0;
    }
    char tmp[10000];
    int lineno = 0;
    size_t tmplen = 0;
    /* A log level the process was started with wins over the file. */
    int keep_log_level = getenv("LIBCUDA_LOG_LEVEL") != NULL;
    while (fgets(tmp, sizeof(tmp), f) != NULL) {
        lineno++;
        tmplen = strlen(tmp);
        while (tmplen > 0 && (tmp[tmplen - 1] == '\n' || tmp[tmplen - 1] == '\r'))
            tmp[--tmplen] = '\0';
        if (tmplen == 0)
            continue;
        /* Skip a bad line instead of stopping, so the lines after it,
           such as the cache path, are still loaded. */
        char *eq = strchr(tmp, '=');
        if (eq == NULL || eq == tmp) {
            LOG_ERROR("%s:%d is not KEY=VALUE, line skipped", filename, lineno);
            continue;
        }
        *eq = '\0';
        if (keep_log_level && strcmp(tmp, "LIBCUDA_LOG_LEVEL") == 0)
            continue;
        setenv(tmp, eq + 1, 1);
        LOG_INFO("SET %s to %s", tmp, eq + 1);
    }
    fclose(f);
    return 0;
}

void do_init_device_memory_limits(uint64_t* arr, int len) {
    size_t fallback_limit = get_limit_from_env(CUDA_DEVICE_MEMORY_LIMIT);
    int i;
    for (i = 0; i < len; ++i) {
        char env_name[CUDA_DEVICE_MEMORY_LIMIT_KEY_LENGTH];
        snprintf(env_name, sizeof(env_name), "%s_%d", CUDA_DEVICE_MEMORY_LIMIT, i);
        size_t cur_limit = get_limit_from_env(env_name);
        if (cur_limit > 0) {
            arr[i] = cur_limit;
        } else if (fallback_limit > 0) {
            arr[i] = fallback_limit;
        } else {
            arr[i] = 0;
        }
    }
}

void do_init_device_sm_limits(uint64_t *arr, int len) {
    size_t fallback_limit = get_limit_from_env(CUDA_DEVICE_SM_LIMIT);
    if (fallback_limit == 0) fallback_limit = 100;
    int i;
    for (i = 0; i < len; ++i) {
        char env_name[CUDA_DEVICE_SM_LIMIT_KEY_LENGTH];
        snprintf(env_name, sizeof(env_name), "%s_%d", CUDA_DEVICE_SM_LIMIT, i);
        size_t cur_limit = get_limit_from_env(env_name);
        if (cur_limit > 0) {
            arr[i] = cur_limit;
        } else if (fallback_limit > 0) {
            arr[i] = fallback_limit;
        } else {
            arr[i] = 0;
        }
    }
}

void pre_launch_kernel() {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME_COARSE, &ts);
    uint64_t now = (uint64_t)ts.tv_sec;

    // Fast path: skip mutex if within recording interval (double-checked)
    if (now - region_info.last_kernel_time < _record_kernel_interval) {
        return;
    }

    pthread_mutex_lock(&_kernel_mutex);
    // Re-check under lock — another thread may have updated
    if (now - region_info.last_kernel_time < _record_kernel_interval) {
        pthread_mutex_unlock(&_kernel_mutex);
        return;
    }
    region_info.last_kernel_time = now;
    pthread_mutex_unlock(&_kernel_mutex);

    LOG_INFO("write last kernel time: %ld", now)
    // Lock-free update using atomic compare-exchange
    uint64_t expected = atomic_load_explicit(&region_info.shared_region->last_kernel_time, memory_order_acquire);
    while (expected < now) {
        if (atomic_compare_exchange_weak_explicit(&region_info.shared_region->last_kernel_time,
                &expected, now, memory_order_release, memory_order_acquire)) {
            break;
        }
    }
}

int shrreg_major_version() {
    return MAJOR_VERSION;
}

int shrreg_minor_version() {
    return MINOR_VERSION;
}


// Lock-free memory monitor aggregation
size_t get_gpu_memory_monitor(const int dev) {
    LOG_DEBUG("get_gpu_memory_monitor dev=%d", dev);
    ensure_initialized();
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        LOG_ERROR("Illegal device id: %d", dev);
        return 0;
    }
    int i=0;
    size_t total=0;

    int proc_num = atomic_load_explicit(&region_info.shared_region->proc_num, memory_order_acquire);
    for (i=0; i < proc_num; i++) {
        uint64_t monitor = atomic_load_explicit(
            &region_info.shared_region->procs[i].monitorused[dev],
            memory_order_relaxed);
        uint64_t used_total = atomic_load_explicit(
            &region_info.shared_region->procs[i].used[dev].total,
            memory_order_relaxed);
        LOG_DEBUG("dev=%d i=%lu,%lu\n", dev, monitor, used_total);
        total+=monitor;
    }
    return total;
}

/* Older writers can retain stale stamps when registering a reused PID. */
static int region_stamps_slots(void) {
    return region_info.shared_region != NULL &&
           region_info.shared_region->minor_version >= 4;
}

static int slot_proc_state(shrreg_proc_slot_t *slot, int32_t pid) {
    int state = proc_alive(pid);
    uint64_t tag;
    uint64_t start;
    uint64_t now;

    if (state != PROC_STATE_ALIVE || !region_stamps_slots()) {
        return state;
    }
    /* A live PID may belong to another process after a container restart. */
    tag = atomic_load_explicit(&slot->start_time_pid, memory_order_acquire);
    if (tag != (uint64_t)pid) {
        return state;
    }
    start = atomic_load_explicit(&slot->start_time, memory_order_relaxed);
    now = proc_start_time(pid);
    /* Ignore a stamp changed by concurrent registration. */
    atomic_thread_fence(memory_order_acquire);
    if (atomic_load_explicit(&slot->start_time_pid, memory_order_relaxed) != tag ||
        atomic_load_explicit(&slot->pid, memory_order_relaxed) != pid) {
        return state;
    }
    if (start == 0 || now == 0) {
        return state;
    }
    return now == start ? PROC_STATE_ALIVE : PROC_STATE_NONALIVE;
}

static int proc_slot_exited(shrreg_proc_slot_t *slot, int32_t pid) {
    if (pid == 0) {
        return 1;
    }
    if (pid == getpid()) {
        return 0;
    }
    return slot_proc_state(slot, pid) == PROC_STATE_NONALIVE;
}

/* Record who registered the slot.  Call before the slot's PID is published. */
static void stamp_proc_slot(shrreg_proc_slot_t *slot, int32_t pid) {
    atomic_store_explicit(&slot->start_time_pid, 0, memory_order_relaxed);
    atomic_thread_fence(memory_order_release);
    atomic_store_explicit(&slot->start_time, proc_start_time(pid), memory_order_relaxed);
    atomic_store_explicit(&slot->start_time_pid, (uint64_t)pid, memory_order_release);
}

// Lock-free memory usage aggregation with seqlock for consistent snapshots
static size_t sum_gpu_memory_usage(const int dev, int skip_exited,
                                   int *exited_seen, uint64_t *self_usage) {
    int i=0;
    size_t total=0;
    int32_t self_pid = self_usage != NULL ? getpid() : 0;

    // Lock-free read with acquire semantics for proc_num
    int proc_num = atomic_load_explicit(&region_info.shared_region->proc_num, memory_order_acquire);

    for (i=0; i < proc_num; i++) {
        shrreg_proc_slot_t* slot = &region_info.shared_region->procs[i];
        uint64_t proc_usage;
        uint64_t seq1, seq2;
        int retry_count = 0;
        int writer_dead = 0;

        // Seqlock read protocol: retry until we get a consistent snapshot
        // CRITICAL: Memory checks require accurate data, cannot use stale reads
        do {
            // Read sequence number (must be even = no write in progress)
            seq1 = atomic_load_explicit(&slot->seqlock, memory_order_acquire);

            // If odd, writer is in progress, back off with exponential delay
            while (seq1 & 1) {
                // Exponential backoff to reduce contention
                if (retry_count < 5) {
                    // First 5 retries: just CPU pause (fast path)
                    #if defined(__x86_64__) || defined(__i386__)
                    __asm__ __volatile__("pause" ::: "memory");
                    #elif defined(__aarch64__)
                    __asm__ __volatile__("yield" ::: "memory");
                    #endif
                } else if (retry_count < 20) {
                    // Next 15 retries: 1μs delay
                    usleep(1);
                } else if (retry_count < 100) {
                    // Next 80 retries: 10μs delay
                    usleep(10);
                } else {
                    // After 100 retries: 100μs delay
                    usleep(100);
                    // Log if we're spinning for a very long time
                    if (retry_count % 100 == 0) {
                        LOG_DEBUG("Seqlock spinning for slot %d, retry %d (writer active)", i, retry_count);
                        // Only the owner writes its slot.  One killed between
                        // its two increments leaves the count odd for good.
                        if (proc_slot_exited(slot, atomic_load_explicit(&slot->pid, memory_order_acquire))) {
                            writer_dead = 1;
                            break;
                        }
                    }
                }

                retry_count++;
                seq1 = atomic_load_explicit(&slot->seqlock, memory_order_acquire);
            }
            if (writer_dead) {
                break;
            }

            // Read the data with acquire semantics
            proc_usage = atomic_load_explicit(&slot->used[dev].total, memory_order_acquire);

            // Memory barrier to prevent reordering
            atomic_thread_fence(memory_order_acquire);

            // Read sequence number again
            seq2 = atomic_load_explicit(&slot->seqlock, memory_order_acquire);

            // If sequence numbers match and still even, read was consistent
        } while (seq1 != seq2);

        if (writer_dead) {
            LOG_WARN("Skip slot %d: its owner died during an update", i);
            if (exited_seen != NULL) {
                *exited_seen = 1;
            }
            continue;
        }

        // Consistent read obtained
        int32_t pid = atomic_load_explicit(&slot->pid, memory_order_acquire);
        int32_t hostpid = atomic_load_explicit(&slot->hostpid, memory_order_relaxed);

        if (skip_exited && proc_slot_exited(slot, pid)) {
            LOG_DEBUG("dev=%d skip exited slot %d pid=%d i=%lu", dev, i, pid, proc_usage);
            if (exited_seen != NULL) {
                *exited_seen = 1;
            }
            continue;
        }

        LOG_INFO("dev=%d pid=%d host pid=%d i=%lu", dev, pid, hostpid, proc_usage);
        total+=proc_usage;
        if (self_usage != NULL && pid == self_pid) {
            *self_usage = proc_usage;
        }
    }

    return total;
}

size_t get_gpu_memory_usage(const int dev) {
    LOG_INFO("get_gpu_memory_usage dev=%d", dev);
    ensure_initialized();
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        LOG_ERROR("Illegal device id: %d", dev);
        return 0;
    }
    return sum_gpu_memory_usage(dev, 0, NULL, NULL);
}

/* Reads this process's slot: its host PID (0 when not known yet) and the
 * bytes it has charged on CUDA device `cudadev`. Returns 0 on success. */
static int read_self_device_slot(int cudadev, int32_t *hostpid, uint64_t *used_total) {
    if (hostpid == NULL || used_total == NULL) {
        return -1;
    }
    int dev = cuda_to_nvml_map(cudadev);
    ensure_initialized();
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        return -1;
    }
    lock_shrreg();
    shrreg_proc_slot_t *slot = get_current_proc_slot();
    if (slot == NULL) {
        unlock_shrreg();
        return -1;
    }
    uint64_t seq1, seq2, total;
    int32_t hpid;
    int retries = 0;
    const int max_retries = 10000;
    do {
        while (1) {
            seq1 = atomic_load_explicit(&slot->seqlock, memory_order_acquire);
            if ((seq1 & 1) == 0) {
                break;
            }
            if (++retries >= max_retries) {
                unlock_shrreg();
                return -1;
            }
            if ((retries & 63) == 0) {
                sched_yield();
            }
        }
        total = atomic_load_explicit(&slot->used[dev].total, memory_order_acquire);
        hpid = atomic_load_explicit(&slot->hostpid, memory_order_acquire);
        atomic_thread_fence(memory_order_acquire);
        seq2 = atomic_load_explicit(&slot->seqlock, memory_order_acquire);
        if (seq1 != seq2 && ++retries >= max_retries) {
            unlock_shrreg();
            return -1;
        }
    } while (seq1 != seq2);
    unlock_shrreg();

    *hostpid = hpid;
    *used_total = total;
    return 0;
}

int get_self_device_memory_snapshot(int cudadev, int32_t *hostpid, uint64_t *used_total) {
    if (hostpid == NULL || used_total == NULL) {
        return -1;
    }
    int32_t hpid = 0;
    uint64_t total = 0;
    if (read_self_device_slot(cudadev, &hpid, &total) != 0 || hpid <= 0) {
        return -1;
    }
    *hostpid = hpid;
    *used_total = total;
    return 0;
}


// Lock-free memory monitor update
int set_gpu_device_memory_monitor(int32_t pid,int dev,size_t monitor){
    int i;
    ensure_initialized();

    int proc_num = atomic_load_explicit(&region_info.shared_region->proc_num, memory_order_acquire);
    for (i=0; i < proc_num; i++) {
        int32_t hostpid = atomic_load_explicit(&region_info.shared_region->procs[i].hostpid, memory_order_acquire);
        if (hostpid == pid) {
            uint64_t used_total = atomic_load_explicit(
                &region_info.shared_region->procs[i].used[dev].total,
                memory_order_relaxed);
            LOG_INFO("set_gpu_device_memory_monitor:%d %d %lu->%lu", pid, dev, used_total, monitor);
            atomic_store_explicit(&region_info.shared_region->procs[i].monitorused[dev], monitor, memory_order_relaxed);
            return 1;
        }
    }
    return 0;
}

// Lock-free SM utilization update
int set_gpu_device_sm_utilization(int32_t pid, int dev, unsigned int smUtil) {
    int i;
    ensure_initialized();

    int proc_num = atomic_load_explicit(&region_info.shared_region->proc_num, memory_order_acquire);
    for (i = 0; i < proc_num; i++) {
        int32_t hostpid = atomic_load_explicit(&region_info.shared_region->procs[i].hostpid, memory_order_acquire);
        if (hostpid == pid) {
            uint64_t old_util = atomic_load_explicit(
                &region_info.shared_region->procs[i].device_util[dev].sm_util,
                memory_order_relaxed);
            LOG_INFO("set_gpu_device_sm_utilization:%d %d %lu->%u", pid, dev, old_util, smUtil);
            atomic_store_explicit(
                &region_info.shared_region->procs[i].device_util[dev].sm_util, smUtil,
                memory_order_relaxed);
            return 1;
        }
    }
    return 0;
}

// Lock-free utilization initialization
int init_gpu_device_utilization(){
    int i,dev;
    ensure_initialized();

    int proc_num = atomic_load_explicit(&region_info.shared_region->proc_num, memory_order_acquire);
    for (i=0; i < proc_num; i++) {
        for (dev=0;dev<CUDA_DEVICE_MAX_COUNT;dev++){
            atomic_store_explicit(
                &region_info.shared_region->procs[i].device_util[dev].sm_util,
                0,
                memory_order_relaxed);
            atomic_store_explicit(&region_info.shared_region->procs[i].monitorused[dev], 0, memory_order_relaxed);
        }
    }
    return 1;
}

// Lock-free memory add using atomics with seqlock for consistent reads
int add_gpu_device_memory_usage(int32_t pid, int cudadev, size_t usage, int type) {
    LOG_INFO("add_gpu_device_memory:%d %d->%d %lu", pid, cudadev, cuda_to_nvml_map(cudadev), usage);

    int dev = cuda_to_nvml_map(cudadev);
    ensure_initialized();
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        LOG_ERROR("Illegal device id: %d (cudadev=%d)", dev, cudadev);
        return -1;
    }

    // Fast path: use the validated cached slot for our own process
    shrreg_proc_slot_t* self_slot = NULL;
    if (pid == getpid()) {
        self_slot = get_current_proc_slot();
        if (self_slot == NULL && !own_slot_in_table() && slot_registered) {
            /* The cache file was replaced: keep the charge for
             * reattach_proc_slot() and report success so nobody retries it. */
            self_used_apply(dev, usage, type, 0);
            return 0;
        }
    }
    if (self_slot != NULL) {
        shrreg_proc_slot_t* slot = self_slot;

        // Seqlock protocol: increment to odd (write in progress)
        atomic_fetch_add_explicit(&slot->seqlock, 1, memory_order_release);

        // Perform updates with release semantics for visibility
        atomic_fetch_add_explicit(&slot->used[dev].total, usage, memory_order_release);
        switch (type) {
            case 0:
                atomic_fetch_add_explicit(&slot->used[dev].context_size, usage, memory_order_release);
                break;
            case 1:
                atomic_fetch_add_explicit(&slot->used[dev].module_size, usage, memory_order_release);
                break;
            case 2:
                atomic_fetch_add_explicit(&slot->used[dev].data_size, usage, memory_order_release);
                break;
        }

        // Seqlock protocol: increment to even (write complete)
        atomic_fetch_add_explicit(&slot->seqlock, 1, memory_order_release);
        self_used_apply(dev, usage, type, 0);

        LOG_INFO("gpu_device_memory_added:%d %d %lu", pid, dev, usage);
        return 0;
    }

    // Slow path: find slot for other process (still lock-free)
    int proc_num = atomic_load_explicit(&region_info.shared_region->proc_num, memory_order_acquire);
    int i;
    for (i=0; i < proc_num; i++) {
        int32_t slot_pid = atomic_load_explicit(&region_info.shared_region->procs[i].pid, memory_order_acquire);
        if (slot_pid == pid) {
            shrreg_proc_slot_t* slot = &region_info.shared_region->procs[i];

            // Seqlock protocol: increment to odd (write in progress)
            atomic_fetch_add_explicit(&slot->seqlock, 1, memory_order_release);

            // Perform updates
            atomic_fetch_add_explicit(&slot->used[dev].total, usage, memory_order_release);
            switch (type) {
                case 0:
                    atomic_fetch_add_explicit(&slot->used[dev].context_size, usage, memory_order_release);
                    break;
                case 1:
                    atomic_fetch_add_explicit(&slot->used[dev].module_size, usage, memory_order_release);
                    break;
                case 2:
                    atomic_fetch_add_explicit(&slot->used[dev].data_size, usage, memory_order_release);
                    break;
            }

            // Seqlock protocol: increment to even (write complete)
            atomic_fetch_add_explicit(&slot->seqlock, 1, memory_order_release);
            if (pid == getpid()) {
                self_used_apply(dev, usage, type, 0);
            }

            LOG_INFO("gpu_device_memory_added:%d %d %lu", pid, dev, usage);
            return 0;
        }
    }

    LOG_WARN("Process slot not found for pid %d", pid);
    return -1;
}

// Lock-free memory remove using atomics with seqlock for consistent reads
int rm_gpu_device_memory_usage(int32_t pid, int cudadev, size_t usage, int type) {
    LOG_INFO("rm_gpu_device_memory:%d %d->%d %d:%lu", pid, cudadev, cuda_to_nvml_map(cudadev), type, usage);
    int dev = cuda_to_nvml_map(cudadev);
    ensure_initialized();
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        LOG_ERROR("Illegal device id: %d (cudadev=%d)", dev, cudadev);
        return -1;
    }

    // Fast path: use the validated cached slot for our own process
    shrreg_proc_slot_t* self_slot = NULL;
    if (pid == getpid()) {
        self_slot = get_current_proc_slot();
        if (self_slot == NULL && !own_slot_in_table() && slot_registered) {
            /* The cache file was replaced: see add_gpu_device_memory_usage(). */
            self_used_apply(dev, usage, type, 1);
            return 0;
        }
    }
    if (self_slot != NULL) {
        shrreg_proc_slot_t* slot = self_slot;

        // Seqlock protocol: increment to odd (write in progress)
        atomic_fetch_add_explicit(&slot->seqlock, 1, memory_order_release);

        // Perform updates with release semantics
        atomic_fetch_sub_explicit(&slot->used[dev].total, usage, memory_order_release);
        switch (type) {
            case 0:
                atomic_fetch_sub_explicit(&slot->used[dev].context_size, usage, memory_order_release);
                break;
            case 1:
                atomic_fetch_sub_explicit(&slot->used[dev].module_size, usage, memory_order_release);
                break;
            case 2:
                atomic_fetch_sub_explicit(&slot->used[dev].data_size, usage, memory_order_release);
                break;
        }

        // Seqlock protocol: increment to even (write complete)
        atomic_fetch_add_explicit(&slot->seqlock, 1, memory_order_release);
        self_used_apply(dev, usage, type, 1);

        uint64_t new_total = atomic_load_explicit(&slot->used[dev].total, memory_order_acquire);
        LOG_INFO("after delete:%lu", new_total);
        return 0;
    }

    // Slow path: find slot for other process (still lock-free)
    int proc_num = atomic_load_explicit(&region_info.shared_region->proc_num, memory_order_acquire);
    int i;
    for (i = 0; i < proc_num; i++) {
        int32_t slot_pid = atomic_load_explicit(&region_info.shared_region->procs[i].pid, memory_order_acquire);
        if (slot_pid == pid) {
            shrreg_proc_slot_t* slot = &region_info.shared_region->procs[i];

            // Seqlock protocol: increment to odd (write in progress)
            atomic_fetch_add_explicit(&slot->seqlock, 1, memory_order_release);

            // Perform updates
            atomic_fetch_sub_explicit(&slot->used[dev].total, usage, memory_order_release);
            switch (type) {
                case 0:
                    atomic_fetch_sub_explicit(&slot->used[dev].context_size, usage, memory_order_release);
                    break;
                case 1:
                    atomic_fetch_sub_explicit(&slot->used[dev].module_size, usage, memory_order_release);
                    break;
                case 2:
                    atomic_fetch_sub_explicit(&slot->used[dev].data_size, usage, memory_order_release);
                    break;
            }

            // Seqlock protocol: increment to even (write complete)
            atomic_fetch_add_explicit(&slot->seqlock, 1, memory_order_release);
            if (pid == getpid()) {
                self_used_apply(dev, usage, type, 1);
            }

            uint64_t new_total = atomic_load_explicit(&slot->used[dev].total, memory_order_acquire);
            LOG_INFO("after delete:%lu", new_total);
            return 0;
        }
    }

    LOG_WARN("Process slot not found for pid %d", pid);
    return -1;
}

void get_timespec(int seconds, struct timespec* spec) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    spec->tv_sec = tv.tv_sec + seconds;
    spec->tv_nsec = 0;
}

/*
 * sem_postinit remains in shared_region_t to preserve its layout, but an
 * unnamed semaphore cannot recover when its holder dies.  Serialize postInit
 * with a POSIX record lock instead: the kernel releases it when the process
 * exits, including on SIGKILL, and does not inherit it across fork.
 *
 * The byte is outside the mapped shared-region layout.  Its fixed offset does
 * not depend on sizeof(shared_region_t), so future layouts address the same
 * byte.  Processes sharing one cache must all use this protocol; a sem-only
 * binary does not participate in the record lock.
 */
static void postinit_file_lock_backoff(unsigned int backoff_us,
                                       uint32_t* jitter_state) {
    struct timespec delay;
    unsigned int minimum_us = backoff_us / 2;
    unsigned int jitter_range_us = backoff_us - minimum_us;

    *jitter_state = *jitter_state * UINT32_C(1103515245) + UINT32_C(12345);
    unsigned int delay_us = minimum_us +
                            *jitter_state % (jitter_range_us + 1);
    delay.tv_sec = delay_us / 1000000U;
    delay.tv_nsec = (long)(delay_us % 1000000U) * 1000L;
    while (nanosleep(&delay, &delay) != 0 && errno == EINTR) {
    }
}

static uint32_t postinit_file_lock_jitter_seed(void) {
    struct timespec now;
    uint32_t seed = (uint32_t)getpid();

    if (clock_gettime(CLOCK_MONOTONIC, &now) == 0) {
        seed ^= (uint32_t)now.tv_sec;
        seed ^= (uint32_t)now.tv_nsec;
    }
    return seed;
}

static int postinit_file_lock(short lock_type) {
    struct flock lock = {
        .l_type = lock_type,
        .l_whence = SEEK_SET,
        .l_start = POSTINIT_FILE_LOCK_OFFSET,
        .l_len = 1,
    };
    int status;

    if (lock_type == F_WRLCK) {
        unsigned int retry_delay_us = POSTINIT_FILE_LOCK_INITIAL_RETRY_US;
        uint32_t retry_jitter = postinit_file_lock_jitter_seed();
        int waiting_logged = 0;

        /*
         * A live owner is never bypassed: skipping host PID detection also
         * skips SM rate limiting for the process.
         *
         * Use nonblocking requests instead of F_SETLKW.  Some NFS lock
         * managers defer grants to blocked requests for tens of seconds
         * after the owner exits even though fresh requests can acquire the
         * released lock immediately.
         */
        for (;;) {
            do {
                status = fcntl(region_info.fd, F_SETLK, &lock);
            } while (status != 0 && errno == EINTR);
            if (status == 0) {
                return 1;
            }
            if (errno != EACCES && errno != EAGAIN) {
                LOG_ERROR("Failed to acquire postinit file lock: errno=%d",
                          errno);
                return 0;
            }
            if (!waiting_logged) {
                LOG_MSG("Waiting for postinit file lock (PID %d)", getpid());
                waiting_logged = 1;
            }
            postinit_file_lock_backoff(retry_delay_us, &retry_jitter);
            if (retry_delay_us < POSTINIT_FILE_LOCK_MAX_RETRY_US / 2) {
                retry_delay_us *= 2;
            } else {
                retry_delay_us = POSTINIT_FILE_LOCK_MAX_RETRY_US;
            }
        }
    } else {
        do {
            status = fcntl(region_info.fd, F_SETLK, &lock);
        } while (status != 0 && errno == EINTR);
    }
    if (status != 0) {
        LOG_ERROR("Failed to %s postinit file lock: errno=%d",
                  lock_type == F_UNLCK ? "release" : "acquire", errno);
        return 0;
    }
    return 1;
}

static void lock_postinit_local(void) {
    while (atomic_flag_test_and_set_explicit(&postinit_local_lock,
                                              memory_order_acquire)) {
        usleep(1000);
    }
}

static void unlock_postinit_local(void) {
    atomic_flag_clear_explicit(&postinit_local_lock, memory_order_release);
}

void exit_withlock(int exitcode) {
    unlock_shrreg();
    exit(exitcode);
}

static int proc_slot_has_usage(shrreg_proc_slot_t* slot) {
    for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
        if (atomic_load_explicit(&slot->used[dev].total, memory_order_relaxed) != 0) {
            return 1;
        }
    }
    return 0;
}

static inline void clear_proc_slot_atomic(shrreg_proc_slot_t* slot) {
    atomic_fetch_add_explicit(&slot->seqlock, 1, memory_order_release); // odd: write in progress
    atomic_store_explicit(&slot->pid, 0, memory_order_release);
    atomic_store_explicit(&slot->hostpid, 0, memory_order_relaxed);
    atomic_store_explicit(&slot->status, 0, memory_order_release);
    atomic_store_explicit(&slot->start_time, 0, memory_order_relaxed);
    atomic_store_explicit(&slot->start_time_pid, 0, memory_order_relaxed);

    for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
        atomic_store_explicit(&slot->used[dev].total, 0, memory_order_relaxed);
        atomic_store_explicit(&slot->used[dev].context_size, 0, memory_order_relaxed);
        atomic_store_explicit(&slot->used[dev].module_size, 0, memory_order_relaxed);
        atomic_store_explicit(&slot->used[dev].data_size, 0, memory_order_relaxed);
        atomic_store_explicit(&slot->used[dev].offset, 0, memory_order_relaxed);
        atomic_store_explicit(&slot->device_util[dev].dec_util, 0, memory_order_relaxed);
        atomic_store_explicit(&slot->device_util[dev].enc_util, 0, memory_order_relaxed);
        atomic_store_explicit(&slot->device_util[dev].sm_util, 0, memory_order_relaxed);
        atomic_store_explicit(&slot->monitorused[dev], 0, memory_order_relaxed);
    }
    atomic_fetch_add_explicit(&slot->seqlock, 1, memory_order_release); // even: write complete
}
void exit_handler() {
    if (region_info.init_status == PTHREAD_ONCE_INIT) {
        return;
    }
    shared_region_t* region = region_info.shared_region;
    if (region == NULL) {
        return;
    }

    /*
     * Identity is the calling process, not the cached parent pid.  After
     * clone()/fork paths that skip pthread_atfork, region_info.pid still
     * belongs to the parent; using it here would drop the parent's slot
     * and sem_post a lock the parent still holds.
     */
    int32_t my_pid = getpid();
    if (region_info.pid != 0 && region_info.pid != my_pid) {
        LOG_DEBUG("Skip inherited exit cleanup; cached pid %d != self %d",
                  region_info.pid, my_pid);
        return;
    }
    LOG_MSG("Cleanup on exit for PID %d", my_pid);

    // ========================================================================
    // CRITICAL CLEANUP (Must succeed, no lock needed)
    // ========================================================================

    // 1. Release the lock only if this exiting thread itself holds it.
    // Another live thread holding lock_shrreg() may still reach unlock_shrreg()
    // before _exit(); posting here would let both post and leave sem == 2.
    if (shrreg_lock_held) {
        shrreg_lock_held = 0;
        size_t current_owner = atomic_load_explicit(&region->owner_pid, memory_order_acquire);
        if (current_owner == (size_t)my_pid) {
            LOG_WARN("Exit while holding owner_pid, releasing atomically");
            size_t expected = (size_t)my_pid;
            if (atomic_compare_exchange_strong_explicit(&region->owner_pid, &expected, 0,
                                                        memory_order_release, memory_order_acquire)) {
                LOG_DEBUG("Released owner_pid and posting semaphore");
                sem_post(&region->sem);  // Unlock the semaphore
            }
        }
    }

    // 2. Mark our process slot as exiting (atomic, no lock needed).
    // Keep the PID: atexit runs before the driver tears the context down, so
    // the memory in used[] is still held, and the teardown's own frees still
    // need to find this slot.  Readers and clear_proc_slot_nolock() drop the
    // slot once proc_alive() reports the whole process gone.
    for (int slot = 0; slot < SHARED_REGION_MAX_PROCESS_NUM; slot++) {
        int32_t slot_pid = atomic_load_explicit(&region->procs[slot].pid, memory_order_acquire);
        if (slot_pid == my_pid) {
            LOG_DEBUG("Marking process slot %d as exiting (PID %d)", slot, my_pid);
            atomic_store_explicit(&region->procs[slot].status, 0, memory_order_release);
            break;
        }
    }

    LOG_MSG("Exit cleanup complete for PID %d", my_pid);
}


static void set_shrreg_lock_owner(shared_region_t *region) {
    shrreg_lock_held = 1;
    atomic_store_explicit(&region->owner_pid, (size_t)getpid(), memory_order_release);
    __sync_synchronize();
    SEQ_POINT_MARK(SEQ_UPDATE_OWNER_OK);
}

static int shrreg_enter(int wait) {
    if (shrreg_counted) return 0;
    atomic_fetch_add(&shrreg_busy, 1);
    if (atomic_load(&shrreg_closing)) {
        // Exiting: try-lock fails, lock waits for _exit as main did.
        atomic_fetch_sub(&shrreg_busy, 1);
        if (!wait) return -1;
        usleep(SHRREG_CLOSE_WAIT_MS * 1000);
        return 0;
    }
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &shrreg_cancel);
    shrreg_counted = 1;
    return 0;
}

static void shrreg_leave(void) {
    if (!shrreg_counted) return;
    shrreg_counted = 0;
    atomic_fetch_sub(&shrreg_busy, 1);
    pthread_setcancelstate(shrreg_cancel, NULL);
}

__attribute__((destructor)) static void shrreg_close(void) {
    if (region_info.init_status == PTHREAD_ONCE_INIT || region_info.shared_region == NULL ||
        (region_info.pid != 0 && region_info.pid != getpid())) {
        return;
    }
    atomic_store(&shrreg_closing, 1);
    for (int i = 0; i < SHRREG_CLOSE_WAIT_MS && atomic_load(&shrreg_busy) > shrreg_counted; i++) {
        usleep(1000);
    }
}

static int try_lock_shrreg(void) {
    shared_region_t *region = region_info.shared_region;
    if (shrreg_enter(0) != 0) return -1;
    SEQ_POINT_MARK(SEQ_BEFORE_ACQUIRE_SEMLOCK);
    if (sem_trywait(&region->sem) != 0) {
        shrreg_leave();
        return -1;
    }
    SEQ_POINT_MARK(SEQ_ACQUIRE_SEMLOCK_OK);
    set_shrreg_lock_owner(region);
    return 0;
}

void lock_shrreg() {
    shared_region_t* region = region_info.shared_region;
    int trials = 0;
    shrreg_enter(1);
    while (1) {
        // CRITICAL: Create fresh timeout for each iteration!
        // If created outside loop, timestamp becomes stale after first timeout
        struct timespec sem_ts;
        get_timespec(SEM_WAIT_TIME, &sem_ts);

        SEQ_POINT_MARK(SEQ_BEFORE_ACQUIRE_SEMLOCK);
        int status = sem_timedwait(&region->sem, &sem_ts);
        SEQ_POINT_MARK(SEQ_ACQUIRE_SEMLOCK_OK);

        if (status == 0) {
            set_shrreg_lock_owner(region);
            break;
        } else if (errno == ETIMEDOUT) {
            trials++;
            size_t current_owner = atomic_load_explicit(&region->owner_pid, memory_order_acquire);

            if (trials <= 3 || trials % 5 == 0) {  // Log first 3, then every 5th
                LOG_WARN("Lock shrreg timeout (trial %d/%d), owner=%ld",
                         trials, SEM_WAIT_RETRY_TIMES, current_owner);
            }

            // SIGKILL RECOVERY: Check if owner is dead (the ONLY case where exit cleanup fails)
            if (current_owner != 0) {
                int owner_status = proc_alive((int32_t)current_owner);
                if (owner_status == PROC_STATE_NONALIVE) {
                    LOG_WARN("Owner %ld is dead (was SIGKILL'd), cleaning up stale lock", current_owner);
                    // Use CAS so only one process does this
                    size_t expected = current_owner;
                    if (atomic_compare_exchange_strong_explicit(&region->owner_pid, &expected, 0,
                                                               memory_order_release, memory_order_acquire)) {
                        LOG_WARN("Cleared dead owner_pid and posting semaphore");
                        sem_post(&region->sem);  // Unlock
                        usleep(10000);  // 10ms for semaphore to propagate
                        continue;  // Retry immediately
                    }
                    // Another process is handling it, wait a bit
                    usleep(100000);  // 100ms
                    continue;
                }
                continue;  // slow wait path
            }

            // If we're still waiting after many tries, something is seriously wrong
            if (trials > 30) {  // 30 × 10s = 5 minutes
                LOG_ERROR("Cannot acquire lock after 5 minutes, owner=%ld", current_owner);
                LOG_ERROR("This should not happen - please report this bug");
                LOG_ERROR("Workaround: Delete /tmp/cudevshr.cache and restart all processes");
                exit(-1);
            }
            continue;  // Keep retrying
        } else {
            LOG_ERROR("Failed to lock shrreg: %d", errno);
        }
    }
}

void unlock_shrreg() {
    SEQ_POINT_MARK(SEQ_BEFORE_UNLOCK_SHRREG);
    shared_region_t* region = region_info.shared_region;

    shrreg_lock_held = 0;
    __sync_synchronize();
    atomic_store_explicit(&region->owner_pid, 0, memory_order_release);
    SEQ_POINT_MARK(SEQ_RESET_OWNER_OK);

    sem_post(&region->sem);
    SEQ_POINT_MARK(SEQ_RELEASE_SEMLOCK_OK);
    shrreg_leave();
}

int lock_postinit() {
    if (postinit_lock_held) {
        LOG_ERROR("Postinit lock cannot be acquired recursively");
        return 0;
    }
    lock_postinit_local();
    if (!postinit_file_lock(F_WRLCK)) {
        unlock_postinit_local();
        return 0;
    }
    postinit_lock_held = 1;
    LOG_DEBUG("Acquired postinit file lock (PID %d)", getpid());
    return 1;
}

void unlock_postinit() {
    if (!postinit_lock_held) {
        LOG_ERROR("Postinit unlock attempted by a thread that does not hold the lock");
        return;
    }
    if (!postinit_file_lock(F_UNLCK)) {
        /*
         * Keep the local guard held.  POSIX record locks are process-wide, so
         * letting another thread proceed could overlap the still-held lock.
         */
        return;
    }
    postinit_lock_held = 0;
    unlock_postinit_local();
}


/*
 * Free the slots of dead processes. Returns 1 if it freed one, or a charge
 * left in a free slot.
 *
 * Never move a live slot: its owner updates it without the lock through a
 * pointer it validated earlier, so a move would send that update to the old
 * index. A dead slot is zeroed in place with PID 0 for the next registration
 * to reuse, and free slots at the end of the table are dropped.
 */
int clear_proc_slot_nolock(int do_clear) {
    int res = 0;
    int cleaned_dead = 0;
    shared_region_t* region = region_info.shared_region;
    int proc_num = atomic_load_explicit(&region->proc_num, memory_order_acquire);

    for (int i = 0; i < proc_num; i++) {
        shrreg_proc_slot_t* slot = &region->procs[i];
        int32_t pid = atomic_load_explicit(&slot->pid, memory_order_acquire);
        int charged = 1;

        if (pid == 0) {
            // Older libraries set PID 0 on exit and leave the other fields behind
            charged = proc_slot_has_usage(slot);
        } else {
            // Limit to 10 dead slots per call to avoid holding the lock too long
            if (do_clear <= 0 || cleaned_dead >= 10 ||
                slot_proc_state(slot, pid) != PROC_STATE_NONALIVE) {
                continue;
            }
            LOG_INFO("Kick dead proc %d (proc_alive check)", pid);
            cleaned_dead++;
        }
        clear_proc_slot_atomic(slot);
        // An owner killed mid-update left the count odd.
        atomic_store_explicit(&slot->seqlock, 0, memory_order_release);
        res |= charged;
    }
    while (proc_num > 0 &&
           atomic_load_explicit(&region->procs[proc_num - 1].pid, memory_order_acquire) == 0) {
        proc_num--;
    }
    atomic_store_explicit(&region->proc_num, proc_num, memory_order_release);
    return res;
}

void init_proc_slot_withlock() {
    lock_shrreg();  // Still need lock for modifying process slots
    if (!init_proc_slot_nolock()) {
        exit_withlock(-1);
    }
    unlock_shrreg();
}

static int init_proc_slot_nolock(void) {
    int32_t current_pid = getpid();
    shared_region_t* region = region_info.shared_region;

    clear_proc_slot_nolock(1);
    int proc_num = atomic_load_explicit(&region->proc_num, memory_order_acquire);
    install_status_handler(SIGUSR1, sig_restore_stub);
    install_status_handler(SIGUSR2, sig_swap_stub);

    // If, by any means a pid of itself is found in region->process, then it is probably caused by crashloop
    // we need to reset it.
    int i,found=0;
    int free_slot = proc_num;
    for (i=0; i < proc_num; i++) {
        int32_t slot_pid = atomic_load_explicit(&region->procs[i].pid, memory_order_acquire);
        if (slot_pid == 0 && free_slot == proc_num) {
            free_slot = i;
        }
        if (slot_pid == current_pid) {
            stamp_proc_slot(&region->procs[i], current_pid);
            atomic_store_explicit(&region->procs[i].seqlock, 0, memory_order_relaxed);  // Reset seqlock
            atomic_store_explicit(&region->procs[i].status, 1, memory_order_release);

            // Zero out atomics
            for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
                atomic_store_explicit(&region->procs[i].used[dev].total, 0, memory_order_relaxed);
                atomic_store_explicit(&region->procs[i].used[dev].context_size, 0, memory_order_relaxed);
                atomic_store_explicit(&region->procs[i].used[dev].module_size, 0, memory_order_relaxed);
                atomic_store_explicit(&region->procs[i].used[dev].data_size, 0, memory_order_relaxed);
                atomic_store_explicit(&region->procs[i].device_util[dev].sm_util, 0, memory_order_relaxed);
                atomic_store_explicit(&region->procs[i].monitorused[dev], 0, memory_order_relaxed);
            }

            region_info.my_slot = &region->procs[i];  // Cache our slot pointer
            found = 1;
            break;
        }
    }

    if (!found) {
        if (free_slot >= SHARED_REGION_MAX_PROCESS_NUM) {
            return 0;
        }
        // A reused slot is already in the table, so the PID goes last. Until then refuse charges,
        // which add_gpu_device_memory_usage() would otherwise keep out of the slot.
        __atomic_store_n(&slot_registered, 0, __ATOMIC_SEQ_CST);
        atomic_store_explicit(&region->procs[free_slot].seqlock, 0, memory_order_relaxed);  // Start even (no write)
        atomic_store_explicit(&region->procs[free_slot].hostpid, 0, memory_order_relaxed);
        atomic_store_explicit(&region->procs[free_slot].status, 1, memory_order_release);

        for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
            atomic_store_explicit(&region->procs[free_slot].used[dev].total,
                atomic_load_explicit(&self_used[dev].total, memory_order_relaxed), memory_order_relaxed);
            atomic_store_explicit(&region->procs[free_slot].used[dev].context_size,
                atomic_load_explicit(&self_used[dev].context_size, memory_order_relaxed), memory_order_relaxed);
            atomic_store_explicit(&region->procs[free_slot].used[dev].module_size,
                atomic_load_explicit(&self_used[dev].module_size, memory_order_relaxed), memory_order_relaxed);
            atomic_store_explicit(&region->procs[free_slot].used[dev].data_size,
                atomic_load_explicit(&self_used[dev].data_size, memory_order_relaxed), memory_order_relaxed);
            atomic_store_explicit(&region->procs[free_slot].device_util[dev].sm_util, 0, memory_order_relaxed);
            atomic_store_explicit(&region->procs[free_slot].monitorused[dev], 0, memory_order_relaxed);
        }
        stamp_proc_slot(&region->procs[free_slot], current_pid);
        atomic_store_explicit(&region->procs[free_slot].pid, current_pid, memory_order_release);

        region_info.my_slot = &region->procs[free_slot];  // Cache our slot pointer
        if (free_slot == proc_num) {
            atomic_store_explicit(&region->proc_num, proc_num + 1, memory_order_release);
        }
    }

    slot_registered = 1;
    return 1;
}

void print_all() {
    enum { SNAPSHOT_MAX_PROCESSES = 16 };
    typedef struct {
        int32_t pid, hostpid;
        struct {
            uint64_t sm, memory, record;
        } devices[CUDA_DEVICE_MAX_COUNT];
    } process_snapshot_t;

    if (__atomic_load_n(&g_log_level, __ATOMIC_RELAXED) < 4 || region_info.shared_region == NULL) {
        return;
    }
    process_snapshot_t snapshot[SNAPSHOT_MAX_PROCESSES] = {0};

    shared_region_t *region = region_info.shared_region;
    // Diagnostics must not delay initialization when another process holds the lock.
    if (try_lock_shrreg() != 0) {
        LOG_DEBUG("Shared-region snapshot skipped: lock unavailable (errno=%d)", errno);
        return;
    }
    int count = atomic_load_explicit(&region->proc_num, memory_order_acquire);
    if (count < 0 || count > SHARED_REGION_MAX_PROCESS_NUM) {
        unlock_shrreg();
        LOG_WARN("Invalid shared-region process count: %d", count);
        return;
    }
    uint64_t device_count = region->device_num;
    if (device_count > CUDA_DEVICE_MAX_COUNT) device_count = CUDA_DEVICE_MAX_COUNT;
    int copied = count < SNAPSHOT_MAX_PROCESSES ? count : SNAPSHOT_MAX_PROCESSES;
    int last_index = count - 1;
    if (count > copied) {
        for (int i = copied - 1; i < count; i++) {
            if (atomic_load_explicit(&region->procs[i].pid, memory_order_relaxed) == getpid()) {
                last_index = i;
                break;
            }
        }
    }
    for (int i = 0; i < copied; i++) {
        int index = count > copied && i == copied - 1 ? last_index : i;
        shrreg_proc_slot_t *slot = &region->procs[index];
        snapshot[i].pid = atomic_load_explicit(&slot->pid, memory_order_relaxed);
        snapshot[i].hostpid = atomic_load_explicit(&slot->hostpid, memory_order_relaxed);
        for (uint64_t dev = 0; dev < device_count; dev++) {
            snapshot[i].devices[dev].sm = atomic_load_explicit(&slot->device_util[dev].sm_util, memory_order_relaxed);
            snapshot[i].devices[dev].memory = atomic_load_explicit(&slot->monitorused[dev], memory_order_relaxed);
            snapshot[i].devices[dev].record = atomic_load_explicit(&slot->used[dev].total, memory_order_relaxed);
        }
    }
    unlock_shrreg();

    LOG_DEBUG("Shared-region snapshot: total processes: %d, shown: %d", count, copied);
    for (int i = 0; i < copied; i++) {
        LOG_DEBUG("Shared-region process %d hostPid: %d", snapshot[i].pid, snapshot[i].hostpid);
        for (uint64_t dev = 0; dev < device_count; dev++) {
            if (snapshot[i].devices[dev].sm == 0 && snapshot[i].devices[dev].memory == 0 &&
                snapshot[i].devices[dev].record == 0) continue;
            LOG_DEBUG("Shared-region process %d hostPid: %d device: %" PRIu64 ", sm: %" PRIu64
                      ", memory: %" PRIu64 ", record: %" PRIu64,
                      snapshot[i].pid, snapshot[i].hostpid, dev,
                      snapshot[i].devices[dev].sm, snapshot[i].devices[dev].memory,
                      snapshot[i].devices[dev].record);
        }
    }
}

void child_reinit_flag() {
    LOG_DEBUG("Detect child pid: %d -> %d", region_info.pid, getpid());
    region_info.init_status = PTHREAD_ONCE_INIT;
    region_info.pid = getpid();
    postinit_lock_held = 0;
    shrreg_lock_held = 0;
    shrreg_counted = 0;
    atomic_store(&shrreg_busy, 0);
    atomic_store(&shrreg_closing, 0);
    atomic_flag_clear_explicit(&postinit_local_lock, memory_order_release);
    memset(ctx_activate, 0, sizeof(ctx_activate));
    /* The child may have inherited g_uuid_table_lock held by a thread that does
     * not exist in it; re-initialize rather than unlock (it is not the owner).
     * NVML must be re-initialized per process, so clear the readiness flag. */
    pthread_mutex_init(&g_uuid_table_lock, NULL);
    pthread_mutex_init(&g_uuid_slot_lock, NULL);
    atomic_store_explicit(&g_nvml_ready, 0, memory_order_relaxed);
    g_last_collect_ms = 0;
    g_last_init_ms = 0;
    g_local_nvml_ok = 0;
    slot_registered = 0;
}

/* Every user in the container must be able to write the cache. The umask
 * belongs to the whole process, so the two functions below leave it alone.
 * They set the mode under a temporary name and then move the result into
 * place, so no other process ever finds it closed. A cancelled thread must
 * not leave the temporary behind. */
static int open_cache_file(const char* path) {
    char tmp[PATH_MAX];
    int fd, cancel_state, linked = 0;
    fd = open(path, O_RDWR);
    if (fd != -1 || errno != ENOENT)
        return fd;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &cancel_state);
    if (snprintf(tmp, sizeof(tmp), "%s.XXXXXX", path) < (int)sizeof(tmp) &&
        (fd = mkstemp(tmp)) != -1) {
        linked = fchmod(fd, 0666) == 0 && link(tmp, path) == 0;
        unlink(tmp);
        if (!linked)
            close(fd);
    }
    if (!linked) {
        /* Another process created it first, or links do not work here. */
        fd = open(path, O_RDWR | O_CREAT | O_EXCL, 0666);
        if (fd != -1 && fchmod(fd, 0666) != 0)
            LOG_WARN("Fail to set the mode of %s: errno=%d", path, errno);
        if (fd == -1 && errno == EEXIST)
            fd = open(path, O_RDWR | O_CREAT, 0666);
    }
    pthread_setcancelstate(cancel_state, NULL);
    return fd;
}

static int create_cache_dir(const char* path) {
    char tmp[PATH_MAX], tmp_file[PATH_MAX], fd_path[32];
    struct stat st;
    int fd, file_fd, cancel_state, err, res = -1;
    if (lstat(path, &st) == 0)
        return 0;
    if (snprintf(tmp, sizeof(tmp), "%s.XXXXXX", path) >= (int)sizeof(tmp) ||
        snprintf(tmp_file, sizeof(tmp_file), "%s.XXXXXX/usage.cache", path) >=
            (int)sizeof(tmp_file)) {
        errno = ENAMETOOLONG;
        return -1;
    }
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &cancel_state);
    if (mkdtemp(tmp) != NULL) {
        memcpy(tmp_file, tmp, strlen(tmp));
        /* O_PATH works even if the umask took the read permission away, and
         * chmod() through it cannot be led to another file by a link. */
        fd = open(tmp, O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        snprintf(fd_path, sizeof(fd_path), "/proc/self/fd/%d", fd);
        if (fd != -1 && chmod(fd_path, 0777) == 0) {
            /* rename() replaces an empty directory. With the cache already
             * in it, no process can replace the one another is using. */
            file_fd = open_cache_file(tmp_file);
            if (file_fd != -1) {
                close(file_fd);
                res = rename(tmp, path);
            }
        }
        err = errno;
        if (res != 0) {
            unlink(tmp_file);
            rmdir(tmp);
            /* Another process created it first. */
            if (lstat(path, &st) == 0)
                res = 0;
        }
        if (fd != -1)
            close(fd);
        errno = err;
    }
    pthread_setcancelstate(cancel_state, NULL);
    return res;
}

int set_env_utilization_switch() {
    char *utilization_env;
    utilization_env = getenv("GPU_CORE_UTILIZATION_POLICY");
    if (utilization_env!=NULL){
        if ((strcmp(utilization_env,"FORCE") ==0 ) || (strcmp(utilization_env,"force") ==0))
            return 1;
        if ((strcmp(utilization_env,"DISABLE") ==0 ) || (strcmp(utilization_env,"disable") ==0 ))
            return 2;
    }
    return 0;
}

/* SLURM_JOB_ID is a decimal number. Accept nothing else, so the value
 * cannot point the cache path at another directory. */
static int is_slurm_job_id(const char* s) {
    size_t n;
    if (s == NULL || s[0] == '\0')
        return 0;
    for (n = 0; s[n] != '\0'; ++n) {
        if (n >= 20 || s[n] < '0' || s[n] > '9')
            return 0;
    }
    return 1;
}

void try_create_shrreg() {
    LOG_DEBUG("Try create shrreg")
    if (region_info.fd == -1) {
        // fd is initialized to -1 and only set after this check, so the exit
        // handler is registered once; a fork child skips it (fd is already set)
        if (0 != atexit(exit_handler)) {
            LOG_ERROR("Register exit handler failed: %d", errno);
        }
    }

    /* A forked child re-enters here still holding the parent's fd and mapping.
       Drop them before locking the new fd, since closing any fd on the file
       releases this process's lockf locks. Clear the pointer before unmapping
       so the inherited SIGUSR1 and SIGUSR2 handlers never read unmapped memory.
       The program may have closed the inherited fd and reused its number, so
       close it only if it still refers to the cache file. */
    if (region_info.shared_region != NULL) {
        shared_region_t* inherited = region_info.shared_region;
        region_info.shared_region = NULL;
        munmap(inherited, SHARED_REGION_SIZE_MAGIC);
    }
    if (region_info.fd != -1) {
        struct stat inherited_file;
        if (fstat(region_info.fd, &inherited_file) == 0 &&
            inherited_file.st_dev == region_file_dev &&
            inherited_file.st_ino == region_file_ino) {
            close(region_info.fd);
        }
    }

    env_utilization_switch = set_env_utilization_switch();
    static int atfork_registered;
    if (!atfork_registered) {
        pthread_atfork(NULL, NULL, child_reinit_flag);
        atfork_registered = 1;
    }

    region_info.pid = getpid();
    region_info.fd = -1;
    /* Zero, so pre_launch_kernel records this process's first launch even
     * when it comes within the record interval of the process start. */
    region_info.last_kernel_time = 0;

    char* shr_reg_file = getenv(MULTIPROCESS_SHARED_REGION_CACHE_ENV);
    static char synthesized_container_dir[PATH_MAX];
    static char synthesized_cache_path[PATH_MAX];
    int shr_reg_file_synthesized = 0;
    if (shr_reg_file == NULL) {
        const char* hook_path      = getenv(MULTIPROCESS_SHARED_REGION_HOOK_PATH_ENV);
        const char* pod_uid        = getenv(MULTIPROCESS_SHARED_REGION_POD_UID_ENV);
        const char* container_name = getenv(MULTIPROCESS_SHARED_REGION_CONTAINER_NAME_ENV);
        const char* slurm_job_id   = getenv(MULTIPROCESS_SHARED_REGION_SLURM_JOB_ID_ENV);

        if (hook_path == NULL || hook_path[0] == '\0') {
            hook_path = MULTIPROCESS_SHARED_REGION_HOOK_PATH_DEFAULT;
        }

        if (pod_uid != NULL && pod_uid[0] != '\0' &&
            container_name != NULL && container_name[0] != '\0') {
            int dir_written = snprintf(synthesized_container_dir, sizeof(synthesized_container_dir),
                                        "%s/containers/%s_%s",
                                        hook_path, pod_uid, container_name);
            int file_written = -1;
            if (dir_written >= 0 && (size_t)dir_written < sizeof(synthesized_container_dir)) {
                file_written = snprintf(synthesized_cache_path, sizeof(synthesized_cache_path),
                                         "%s/usage.cache", synthesized_container_dir);
            }
            if (dir_written < 0 || (size_t)dir_written >= sizeof(synthesized_container_dir) ||
                file_written < 0 || (size_t)file_written >= sizeof(synthesized_cache_path)) {
                LOG_WARN("Synthesized shrreg cache path was truncated or invalid "
                         "(hook_path=%s, pod_uid=%s, container_name=%s), "
                         "using default: %s",
                         hook_path, pod_uid, container_name,
                         MULTIPROCESS_SHARED_REGION_CACHE_DEFAULT);
                shr_reg_file = MULTIPROCESS_SHARED_REGION_CACHE_DEFAULT;
            } else if (create_cache_dir(synthesized_container_dir) != 0) {
                LOG_WARN("Fail to create synthesized container dir %s: errno=%d, "
                         "using default cache path: %s",
                         synthesized_container_dir, errno,
                         MULTIPROCESS_SHARED_REGION_CACHE_DEFAULT);
                shr_reg_file = MULTIPROCESS_SHARED_REGION_CACHE_DEFAULT;
            } else {
                shr_reg_file = synthesized_cache_path;
                shr_reg_file_synthesized = 1;
                LOG_INFO("CUDA_DEVICE_MEMORY_SHARED_CACHE not set, "
                         "synthesized: %s", shr_reg_file);
            }
        } else if (is_slurm_job_id(slurm_job_id)) {
            /* A bare-metal Slurm job has no POD_UID. With the default file,
             * every job on the node would share one region, so a later job
             * would keep the first job's limit and count the other jobs'
             * usage. Give each job its own file; the steps of one job still
             * share it. If the file cannot be opened, fail below instead of
             * falling back to the default file: the other processes of the
             * job may already use the job file, and the two files would
             * count the job's usage apart. */
            snprintf(synthesized_cache_path, sizeof(synthesized_cache_path),
                     MULTIPROCESS_SHARED_REGION_SLURM_CACHE_FMT, slurm_job_id);
            shr_reg_file = synthesized_cache_path;
            LOG_INFO("CUDA_DEVICE_MEMORY_SHARED_CACHE not set, "
                     "using the Slurm job cache: %s", shr_reg_file);
        } else {
            shr_reg_file = MULTIPROCESS_SHARED_REGION_CACHE_DEFAULT;
            LOG_WARN("CUDA_DEVICE_MEMORY_SHARED_CACHE not set and "
                     "POD_UID/CONTAINER_NAME unavailable, "
                     "using default: %s", shr_reg_file);
        }
    }
    int fd = open_cache_file(shr_reg_file);
    if (fd == -1 && shr_reg_file_synthesized) {
        LOG_WARN("Fail to open synthesized shrreg %s: errno=%d, "
                 "falling back to default cache path: %s",
                 shr_reg_file, errno, MULTIPROCESS_SHARED_REGION_CACHE_DEFAULT);
        shr_reg_file = MULTIPROCESS_SHARED_REGION_CACHE_DEFAULT;
        fd = open_cache_file(shr_reg_file);
    }
    if (fd == -1) {
        LOG_ERROR("Fail to open shrreg %s: errno=%d", shr_reg_file, errno);
        goto fail;
    }
    region_info.fd = fd;
    struct stat region_file;
    if (fstat(fd, &region_file) == 0) {
        region_file_dev = region_file.st_dev;
        region_file_ino = region_file.st_ino;
    }
    off_t offset = lseek(fd, SHARED_REGION_SIZE_MAGIC, SEEK_SET);
    if (offset != SHARED_REGION_SIZE_MAGIC) {
        LOG_ERROR("Fail to init shrreg %s: errno=%d", shr_reg_file, errno);
        goto fail;
    }
    ssize_t check_bytes = write(fd, "\0", 1);
    if (check_bytes != 1) {
        LOG_ERROR("Fail to write shrreg %s: errno=%d", shr_reg_file, errno);
        goto fail;
    }
    if (lseek(fd, 0, SEEK_SET) != 0) {
        LOG_ERROR("Fail to reseek shrreg %s: errno=%d", shr_reg_file, errno);
        goto fail;
    }
    region_info.shared_region = (shared_region_t*) mmap(
        NULL, SHARED_REGION_SIZE_MAGIC,
        PROT_WRITE | PROT_READ, MAP_SHARED, fd, 0);
    shared_region_t* region = region_info.shared_region;
    if (region == MAP_FAILED) {
        LOG_ERROR("Fail to map shrreg %s: errno=%d", shr_reg_file, errno);
        goto fail;
    }
    if (lockf(fd, F_LOCK, SHARED_REGION_SIZE_MAGIC) != 0) {
        LOG_ERROR("Fail to lock shrreg %s: errno=%d", shr_reg_file, errno);
        goto fail;
    }
    int32_t init_flag = atomic_load_explicit(&region->initialized_flag, memory_order_acquire);
    if (init_flag != MULTIPROCESS_SHARED_REGION_MAGIC_FLAG) {
        region->major_version = MAJOR_VERSION;
        region->minor_version = MINOR_VERSION;
        do_init_device_memory_limits(
            region->limit, CUDA_DEVICE_MAX_COUNT);
        do_init_device_sm_limits(
            region->sm_limit,CUDA_DEVICE_MAX_COUNT);
        if (sem_init(&region->sem, 1, 1) != 0) {
            LOG_ERROR("Fail to init sem %s: errno=%d", shr_reg_file, errno);
        }
        if (sem_init(&region->sem_postinit, 1, 1) != 0) {
            LOG_ERROR("Fail to init sem_postinit %s: errno=%d", shr_reg_file, errno);
        }

        atomic_store_explicit(&region->sm_init_flag, 0, memory_order_relaxed);
        atomic_store_explicit(&region->utilization_switch, 1, memory_order_relaxed);
        atomic_store_explicit(&region->recent_kernel, 2, memory_order_relaxed);
        atomic_store_explicit(&region->proc_num, 0, memory_order_relaxed);
        /* Start the container's idle time at its first process. Only kernel
         * launches move it after this, not later processes attaching. */
        atomic_store_explicit(&region->last_kernel_time, (uint64_t)time(NULL), memory_order_relaxed);
        region->priority = 1;
        char *_priority_env = getenv(CUDA_TASK_PRIORITY_ENV);
        if (_priority_env != NULL)
            region->priority = atoi(_priority_env);

        // Release barrier ensures all initialization is visible before flag is set
        atomic_thread_fence(memory_order_release);
        atomic_store_explicit(&region->initialized_flag, MULTIPROCESS_SHARED_REGION_MAGIC_FLAG, memory_order_release);
    } else {
        /* An older minor version is compatible: the region only grew. */
        if (region->major_version != MAJOR_VERSION ||
                region->minor_version > MINOR_VERSION) {
            LOG_ERROR("The current version number %d.%d"
                    " is different from the file's version number %d.%d",
                    MAJOR_VERSION, MINOR_VERSION,
                    region->major_version, region->minor_version);
        }
        uint64_t local_limits[CUDA_DEVICE_MAX_COUNT];
        do_init_device_memory_limits(local_limits, CUDA_DEVICE_MAX_COUNT);
        int i;
        for (i = 0; i < CUDA_DEVICE_MAX_COUNT; ++i) {
            if (local_limits[i] != region->limit[i]) {
                LOG_ERROR("Limit inconsistency detected for %dth device"
                    ", %lu expected, get %lu", 
                    i, local_limits[i], region->limit[i]);
            }
        }
        do_init_device_sm_limits(local_limits,CUDA_DEVICE_MAX_COUNT);
        for (i = 0; i < CUDA_DEVICE_MAX_COUNT; ++i) {
            if (local_limits[i] != region->sm_limit[i]) {
                LOG_INFO("SM limit inconsistency detected for %dth device"
                    ", %lu expected, get %lu", 
                    i, local_limits[i], region->sm_limit[i]);
            }
        }
    }
    if (lockf(fd, F_ULOCK, SHARED_REGION_SIZE_MAGIC) != 0) {
        LOG_ERROR("Fail to unlock shrreg %s: errno=%d", shr_reg_file, errno);
    }
    LOG_DEBUG("shrreg created");
    return;

fail:
    if (region_info.shared_region != NULL && region_info.shared_region != MAP_FAILED) {
        munmap(region_info.shared_region, SHARED_REGION_SIZE_MAGIC);
    }
    region_info.shared_region = NULL;
    if (fd != -1) {
        close(fd);
    }
    region_info.fd = -1;
    exit(EXIT_FAILURE);
}

void initialized() {
    /* A process started from SSH, su -, sudo or cron has no limit variables.
       Load the override file first, so try_create_shrreg() below sees them. */
    load_env_from_file(ENV_OVERRIDE_FILE);
    log_utils_init();  /* the file may set LIBCUDA_LOG_LEVEL */
    pthread_mutex_init(&_kernel_mutex, NULL);
    char* _record_kernel_interval_env = getenv("RECORD_KERNEL_INTERVAL");
    if (_record_kernel_interval_env) {
        _record_kernel_interval = atoi(_record_kernel_interval_env);
    }
    memset(self_used, 0, sizeof(self_used));
    try_create_shrreg();
    init_proc_slot_withlock();
}

void ensure_initialized() {
    (void) pthread_once(&region_info.init_status, initialized);
}

int update_host_pid() {
    int i;
    for (i=0;i<region_info.shared_region->proc_num;i++){
        if (region_info.shared_region->procs[i].pid == getpid()){
            if (region_info.shared_region->procs[i].hostpid!=0)
                pidfound=1; 
        }
    }
    return 0;
}

int set_host_pid(int hostpid) {
    int i,j,found=0,cancel_state;
    /* A compaction moves slots under this lock; without it the write can land in the slot being cleared.
     * A cancel inside the locked section would leave the semaphore held by a live process. */
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &cancel_state);
    lock_shrreg();
    for (i=0;i<region_info.shared_region->proc_num;i++){
        if (region_info.shared_region->procs[i].pid == getpid()){
            LOG_INFO("SET PID= %d",hostpid);
            found=1;
            region_info.shared_region->procs[i].hostpid = hostpid;
            for (j=0;j<CUDA_DEVICE_MAX_COUNT;j++)
                region_info.shared_region->procs[i].monitorused[j]=0;
        }
    }
    unlock_shrreg();
    pthread_setcancelstate(cancel_state, NULL);
    if (!found) {
        LOG_ERROR("HOST PID NOT FOUND. %d",hostpid);
        return -1;
    }
    setspec();
    return 0;
}

int set_current_device_sm_limit(int dev, int limit) {
    ensure_initialized();
    if (region_info.shared_region->sm_init_flag==1) return 0;
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        LOG_ERROR("Illegal device id: %d", dev);
        return -1;
    }
    LOG_INFO("dev %d new sm limit set to %d",dev,limit);
    region_info.shared_region->sm_limit[dev]=limit;
    region_info.shared_region->sm_init_flag = 1;
    return 0;
}

// Suspend/resume is only used by the SM-utilization limiter. When every GPU
// has an unlimited share (100%), waiting for a process status is unnecessary
// and can stall CUDA calls if the shared status bookkeeping is disrupted.
int is_gpu_core_limit_enabled(void) {
    shared_region_t* region = region_info.shared_region;
    if (region == NULL) {
        return 0;
    }

    uint64_t device_num = region->device_num;
    if (device_num > CUDA_DEVICE_MAX_COUNT) {
        device_num = CUDA_DEVICE_MAX_COUNT;
    }
    for (uint64_t dev = 0; dev < device_num; dev++) {
        uint64_t limit = atomic_load_explicit(&region->sm_limit[dev],
                                              memory_order_acquire);
        if (limit > 0 && limit < 100) {
            return 1;
        }
    }
    return 0;
}

int get_current_device_sm_limit(int dev) {
    ensure_initialized();
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        LOG_ERROR("Illegal device id: %d", dev);
        return -1;
    }
    return region_info.shared_region->sm_limit[dev];
}

int set_current_device_memory_limit(const int dev,size_t newlimit) {
    ensure_initialized();
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        LOG_ERROR("Illegal device id: %d", dev);
        return -1;
    }
    LOG_INFO("dev %d new limit set to %ld",dev,newlimit);
    region_info.shared_region->limit[dev]=newlimit;
    return 0; 
}

/* NVML index + 1 of each CUDA device whose UUID matched, 0 while unknown.
 * The CUDA and NVML numbering of a process never change, so a match is kept
 * (also in a fork child, which sees the same devices). */
static int refusal_nvml_index[CUDA_DEVICE_MAX_COUNT];

/* Whether cuda_to_nvml_map() was built from CUDA_VISIBLE_DEVICES: unset or a
 * list of plain indices. For a MIG entry, or a UUID that could not be looked
 * up, it keeps the identity map, which can name another GPU. */
static int visible_devices_are_indices(void) {
    const char *s = getenv("CUDA_VISIBLE_DEVICES");

    if (s == NULL)
        return 1;
    for (; *s != '\0'; s++) {
        if (*s != ',' && (*s < '0' || *s > '9'))
            return 0;
    }
    return 1;
}

int nvml_index_for_cuda_device(int cudadev) {
    CUdevice dev;
    CUuuid uuid;
    char uuid_str[48];
    const unsigned char *b = (const unsigned char *)uuid.bytes;
    nvmlDevice_t handle;
    unsigned int index;

    if (cuDeviceGet(&dev, cudadev) == CUDA_SUCCESS &&
        cuDeviceGetUuid(&uuid, dev) == CUDA_SUCCESS) {
        snprintf(uuid_str, sizeof(uuid_str),
                 "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-"
                 "%02x%02x%02x%02x%02x%02x",
                 b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                 b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
        if (nvmlDeviceGetHandleByUUID(uuid_str, &handle) == NVML_SUCCESS &&
            nvmlDeviceGetIndex(handle, &index) == NVML_SUCCESS &&
            index < CUDA_DEVICE_MAX_COUNT) {
            return (int)index;
        }
        /* Falling back to identity here while another process matched the
         * UUID would charge one GPU to two slots. */
        return shared_table_index_for_uuid(b);
    }
    return -1;
}

/* NVML index of a CUDA device, found by its UUID: CUDA and NVML can number
 * the GPUs differently, so the map alone can name another GPU. When the
 * lookup fails the map is used only if it was built from indices; otherwise
 * CUDA_DEVICE_MAX_COUNT, so the refusal is not counted on a GPU that may be
 * the wrong one. The lookup is tried again next time. */
static unsigned int refusal_device_index(int cudadev) {
    int cached = __atomic_load_n(&refusal_nvml_index[cudadev], __ATOMIC_RELAXED);
    int index;

    if (cached > 0)
        return (unsigned int)(cached - 1);
    index = nvml_index_for_cuda_device(cudadev);
    if (index >= 0) {
        __atomic_store_n(&refusal_nvml_index[cudadev], index + 1, __ATOMIC_RELAXED);
        return (unsigned int)index;
    }
    if (!visible_devices_are_indices())
        return CUDA_DEVICE_MAX_COUNT;
    return cuda_to_nvml_map((unsigned int)cudadev);
}

void count_memory_refusal(int cudadev) {
    shared_region_t *region = region_info.shared_region;
    unsigned int dev;

    if (region == NULL || cudadev < 0 || cudadev >= CUDA_DEVICE_MAX_COUNT)
        return;
    /* Log the final refusal once, even if the NVML index is unknown. */
    LOG_ERROR("Device %d OOM (memory limit %" PRIu64 " bytes)", cudadev, region->limit[cudadev]);
    dev = refusal_device_index(cudadev);
    if (dev >= CUDA_DEVICE_MAX_COUNT)
        return;
    atomic_fetch_add_explicit(&region->limit_refusals[dev], 1, memory_order_relaxed);
}

uint64_t get_current_device_memory_limit(const int dev) {
    ensure_initialized();
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        LOG_ERROR("Illegal device id: %d", dev);
        return 0;
    }
    return region_info.shared_region->limit[dev];       
}

uint64_t get_current_device_memory_monitor(const int dev) {
    ensure_initialized();
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        LOG_ERROR("Illegal device id: %d", dev);
        return 0;
    }
    uint64_t result = get_gpu_memory_monitor(dev);
    return result;
}

/*
 * Drop exited slots from the table so later readers, and the host monitor
 * that maps this file, stop seeing them.  Readers must never wait here, so
 * give up if the lock is taken; the sum already skipped those slots.
 */
static void reap_exited_proc_slots(void) {
    if (try_lock_shrreg() != 0) {
        return;
    }
    clear_proc_slot_nolock(1);
    unlock_shrreg();
}

// Reporting path for nvmlDeviceGetMemoryInfo and cuMemGetInfo.
uint64_t get_current_device_memory_usage(const int dev) {
    return get_current_device_memory_usage_with_self(dev, NULL);
}

/* The pod total on device `dev` and, when `self_usage` is not NULL, this
 * process's share of it, read in the same pass over the process slots so a
 * concurrent allocation or free cannot make the share disagree with the
 * total. The share is 0 when the process has no slot. */
uint64_t get_current_device_memory_usage_with_self(const int dev, uint64_t *self_usage) {
    clock_t start,finish;
    uint64_t result;
    if (self_usage != NULL) {
        *self_usage = 0;
    }
    int exited_seen = 0;
    start = clock();
    ensure_initialized();
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        LOG_ERROR("Illegal device id: %d", dev);
        return 0;
    }
    if (self_usage == NULL) {
        result = sum_gpu_memory_usage(dev, 1, &exited_seen, NULL);
    } else {
        /* Slots are moved only with the region lock held (compaction copies
         * a slot, its seqlock included, to a lower index), so hold it while
         * the share is matched to this process by PID. */
        lock_shrreg();
        result = sum_gpu_memory_usage(dev, 1, &exited_seen, self_usage);
        unlock_shrreg();
    }
    if (exited_seen) {
        reap_exited_proc_slots();
    }
    finish=clock();
    LOG_DEBUG("get_current_device_memory_usage:tick=%lu result=%lu\n",finish-start,result);
    return result;
}

int get_recent_kernel(){
    return region_info.shared_region->recent_kernel;
}

int set_recent_kernel(int value){
    region_info.shared_region->recent_kernel=value;
    return 0;
}

int cas_recent_kernel(int expected, int desired) {
    return atomic_compare_exchange_strong(&region_info.shared_region->recent_kernel,
                                          &expected, desired);
}

int get_utilization_switch() {
    if (env_utilization_switch==1)
        return 1;
    if (env_utilization_switch==2)
        return 0;
    return region_info.shared_region->utilization_switch; 
}

void suspend_all(){
    int i;
    for (i=0;i<region_info.shared_region->proc_num;i++){
        int32_t pid = atomic_load(&region_info.shared_region->procs[i].pid);
        if (pid <= 0) continue;
        LOG_INFO("Sending USR2 to %d", pid);
        kill(pid, SIGUSR2);
    }
}

void resume_all(){
    int i;
    for (i=0;i<region_info.shared_region->proc_num;i++){
        int32_t pid = atomic_load(&region_info.shared_region->procs[i].pid);
        if (pid <= 0) continue;
        LOG_INFO("Sending USR1 to %d", pid);
        kill(pid, SIGUSR1);
    }
}

int wait_status_self(int status){
    shrreg_proc_slot_t* slot = get_current_proc_slot();
    if (slot != NULL) {
        int32_t cur = atomic_load_explicit(&slot->status, memory_order_acquire);
        // 0 is exit_handler's mark; CUDA calls after it must not block.
        return (cur == status || cur == 0) ? 1 : 0;
    }
    return -1;
}

int wait_status_all(int status){
    int i;
    int released = 1;
    for (i=0;i<region_info.shared_region->proc_num;i++) {
        int32_t pid = atomic_load(&region_info.shared_region->procs[i].pid);
        if (pid <= 0) continue;
        LOG_INFO("i=%d pid=%d status=%d", i, pid, region_info.shared_region->procs[i].status);
        if ((region_info.shared_region->procs[i].status != status) && (pid != getpid()))
            released = 0; 
    }
    LOG_INFO("Return released=%d",released);
    return released;
}

// NVML reports host PIDs on older drivers and container PIDs on newer ones,
// so fall back to the slot's own-namespace pid when no hostpid matches.
shrreg_proc_slot_t *find_proc_by_hostpid(int hostpid) {
    int i;
    for (i=0;i<region_info.shared_region->proc_num;i++) {
        if (region_info.shared_region->procs[i].hostpid == hostpid) 
            return &region_info.shared_region->procs[i];
    }
    for (i=0;i<region_info.shared_region->proc_num;i++) {
        if (region_info.shared_region->procs[i].pid == hostpid)
            return &region_info.shared_region->procs[i];
    }
    return NULL;
}


