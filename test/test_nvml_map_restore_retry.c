/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * GPU-free regression tests for the CUDA->NVML map and the shared UUID table
 * around a failed first nvmlInit_v2 (driver from test/nvml_retry_fixture.c,
 * found via LD_LIBRARY_PATH; its first nvmlInit_v2 fails).
 *
 *   retry      the map is restored right after the failed init, and again
 *              matches after the successful retry (table empty at start)
 *   populated  another process already filled the table: the lookup matches
 *              during the failed init, and the map must already be restored;
 *              readiness must wait for this process's own nvmlInit, so the
 *              next lookup retries it
 *   log_level  nvmlInit applies LIBCUDA_LOG_LEVEL (issue #473)
 *   recover    GPU 1's UUID query fails for longer than any fixed retry cap,
 *              then recovers: a later lookup must still pick it up
 *
 * The uuid_* cases cover CUDA_VISIBLE_DEVICES entries that are GPU UUIDs
 * (issue #505), whichever of CUDA and NVML starts first.
 *
 * With CUDA_VISIBLE_DEVICES=1,0, CUDA device 0 is NVML 1 and CUDA 1 is NVML 0.
 * Built with UUID_RECOLLECT_INTERVAL_MS=0 so every lookup may re-collect.
 */
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include "include/libvgpu.h"
#include "include/libcuda_hook.h"
#include "multiprocess/multiprocess_memory_limit.h"

/* The real dlsym, as libvgpu.c resolves it in a full build. Left NULL, the
 * NVML loader looks it up as GLIBC_2.2.5 and then in libc.so.6, and neither
 * finds it on arm64 with glibc older than 2.34. */
fp_dlsym real_dlsym = dlsym;
static int failures;

static void check(int condition, const char *message) {
    if (!condition) {
        fprintf(stderr, "FAIL %s\n", message);
        failures++;
    }
}

/* What the CUDA driver makes visible: the NVML index behind each CUDA device.
 * Two devices by default, matching CUDA_VISIBLE_DEVICES below, so the map is
 * virtualized. */
static int visible_count = 2;
static int visible_nvml[2] = {1, 0};

static CUresult device_count(int *count) {
    *count = visible_count;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGet(CUdevice *device, int ordinal) {
    if (ordinal < 0 || ordinal >= visible_count) return CUDA_ERROR_INVALID_DEVICE;
    *device = ordinal;
    return CUDA_SUCCESS;
}

/* The fixture's UUIDs: GPU-0000000<NVML index>-0000-0000-0000-000000000000. */
CUresult cuDeviceGetUuid(CUuuid *uuid, CUdevice dev) {
    memset(uuid, 0, sizeof(*uuid));
    uuid->bytes[3] = (char)visible_nvml[dev];
    return CUDA_SUCCESS;
}

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END] = {
    [OVERRIDE_cuDeviceGetCount] = {.fn_ptr = device_count},
};

/* Raw form of GPU-00000001-0000-0000-0000-000000000000 (NVML index 1). */
static const uint8_t gpu1[16] = {0, 0, 0, 1};

static void check_map(const char *when) {
    char msg[160];
    snprintf(msg, sizeof(msg), "CUDA 0 -> NVML 1 %s", when);
    check(cuda_to_nvml_map(0) == 1, msg);
    snprintf(msg, sizeof(msg), "CUDA 1 -> NVML 0 %s", when);
    check(cuda_to_nvml_map(1) == 0, msg);
}

/* Fill the table as another process sharing the region would have: the
 * device count and the first two slots, NULL leaving a slot empty. */
static int prefill_slots(const char *cache_path, int device_num,
                         const char *uuid0, const char *uuid1) {
    int fd = open(cache_path, O_RDWR);
    if (fd < 0) {
        perror("open(shared-region cache)");
        return -1;
    }
    shared_region_t *region = mmap(NULL, sizeof(shared_region_t),
                                   PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (region == MAP_FAILED) {
        perror("mmap(shared-region cache)");
        return -1;
    }
    const char *uuids[2] = {uuid0, uuid1};
    for (unsigned int i = 0; i < 2; i++) {
        memset(region->uuids[i], 0, sizeof(region->uuids[i]));
        if (uuids[i] != NULL)
            snprintf(region->uuids[i], sizeof(region->uuids[i]), "%s", uuids[i]);
    }
    region->device_num = device_num;
    munmap(region, sizeof(shared_region_t));
    return 0;
}

#define UUID_GPU0 "GPU-00000000-0000-0000-0000-000000000000"
#define UUID_GPU1 "GPU-00000001-0000-0000-0000-000000000000"

/* With legacy set, write what an older build's v1 lookup stored while GPU 0
 * had no permission: GPU 1 in slot 0 and slot 1 empty. */
static int prefill_table_as(const char *cache_path, int legacy) {
    return legacy ? prefill_slots(cache_path, 2, UUID_GPU1, NULL)
                  : prefill_slots(cache_path, 2, UUID_GPU0, UUID_GPU1);
}

static int prefill_table(const char *cache_path) {
    return prefill_table_as(cache_path, 0);
}

/* The map as nvmlInit_v2 saw it, recorded from inside the fixture's init. */
static int map_during_init[2] = {-1, -1};

static void record_map_during_init(void) {
    map_during_init[0] = (int)cuda_to_nvml_map(0);
    map_during_init[1] = (int)cuda_to_nvml_map(1);
}

/* Sets CUDA_VISIBLE_DEVICES and what the driver shows for it: count devices,
 * which are NVML first and, when there are two, the other GPU. */
static void select_devices(const char *value, int count, int first) {
    if (value != NULL)
        setenv("CUDA_VISIBLE_DEVICES", value, 1);
    else
        unsetenv("CUDA_VISIBLE_DEVICES");
    visible_count = count;
    visible_nvml[0] = first;
    visible_nvml[1] = 1 - first;
}

/* Starts both libraries: map_cuda_visible_devices() is what cuInit runs. */
static void start_libraries(int nvml_first) {
    if (nvml_first) check(nvmlInit_v2() == NVML_SUCCESS, "nvmlInit before CUDA");
    map_cuda_visible_devices();
    if (!nvml_first) check(nvmlInit_v2() == NVML_SUCCESS, "nvmlInit after CUDA");
}

/* Runs fn(arg) in a child process, so each case starts with neither library
 * initialized and the shared region not mapped, and adds its failures. */
static void run_in_child(void (*fn)(const void *), const void *arg) {
    int status = 0;
    pid_t pid = fork();
    if (pid == 0) {
        failures = 0;
        ensure_initialized();
        fn(arg);
        fflush(NULL);
        _exit(failures == 0 ? 0 : 1);
    }
    check(pid > 0 && waitpid(pid, &status, 0) == pid &&
          WIFEXITED(status) && WEXITSTATUS(status) == 0, "child case passes");
}

typedef struct {
    const char *visible;   /* CUDA_VISIBLE_DEVICES */
    int count, first;      /* what CUDA shows for it, see select_devices() */
    int nvml_first;
    int by_uuid_fails;     /* NVML cannot look GPUs up by UUID */
} selector_t;

/* Every visible CUDA device must map to the GPU CUDA put behind it. */
static void check_selector(const void *arg) {
    const selector_t *c = arg;
    char msg[200];

    select_devices(c->visible, c->count, c->first);
    start_libraries(c->nvml_first);
    for (int i = 0; i < c->count; i++) {
        snprintf(msg, sizeof(msg), "%s, %s first: CUDA %d -> NVML %d, got %u",
                 c->visible, c->nvml_first ? "NVML" : "CUDA", i, visible_nvml[i],
                 cuda_to_nvml_map(i));
        check((int)cuda_to_nvml_map(i) == visible_nvml[i], msg);
        check((int)nvml_to_cuda_map(visible_nvml[i]) == i, msg);
    }
    /* CUDA shows only GPU 1, so no CUDA device may stand for GPU 0. */
    if (c->count == 1 && c->first == 1) {
        snprintf(msg, sizeof(msg), "%s, %s first: NVML 0 is not visible, got CUDA %d",
                 c->visible, c->nvml_first ? "NVML" : "CUDA", (int)nvml_to_cuda_map(0));
        check(nvml_to_cuda_map(0) == ~0u, msg);
    }
}

/* CUDA_VISIBLE_DEVICES unset: CUDA orders the GPUs fastest first, NVML by
 * PCI bus, so with two GPU models CUDA 0 can be NVML 1. The map must follow
 * the UUID CUDA reports, and stay identity when NVML cannot be asked. */
static void check_unset(const void *arg) {
    const selector_t *c = arg;
    char msg[200];

    select_devices("", c->count, c->first);
    unsetenv("CUDA_VISIBLE_DEVICES");
    start_libraries(c->nvml_first);
    for (int i = 0; i < c->count; i++) {
        snprintf(msg, sizeof(msg), "unset, %s first: CUDA %d -> NVML %d, got %u",
                 c->nvml_first ? "NVML" : "CUDA", i, visible_nvml[i],
                 cuda_to_nvml_map(i));
        check((int)cuda_to_nvml_map(i) == visible_nvml[i], msg);
    }
}

/* NVML never starts in this process, but another process sharing the region
 * filled the UUID table: the map must still follow the CUDA UUIDs. */
static void check_nvml_down_shared_table(const void *arg) {
    const selector_t *c = arg;
    char msg[200];

    select_devices(c->visible, c->count, c->first);
    map_cuda_visible_devices();
    for (int i = 0; i < c->count; i++) {
        snprintf(msg, sizeof(msg), "%s, NVML down: CUDA %d -> NVML %d from the shared table, got %u",
                 c->visible != NULL ? c->visible : "(unset)", i, visible_nvml[i],
                 cuda_to_nvml_map(i));
        check((int)cuda_to_nvml_map(i) == visible_nvml[i], msg);
    }
}

typedef struct {
    selector_t worker[2];
    int gpu;   /* the NVML index both workers allocate on */
} shared_gpu_t;

/* Two processes allocate 64 and 128 MiB on the same GPU. Each must see 192 MiB
 * there and nothing on the other GPU. */
static void check_shared_gpu(const shared_gpu_t *c) {
    enum { MIB = 1 << 20, READY = 0, CHECKED = 1 };
    int to_parent[2][2], to_child[2][2];
    pid_t pid[2];
    char byte = 0;

    for (int w = 0; w < 2; w++) {
        if (pipe(to_parent[w]) != 0 || pipe(to_child[w]) != 0 ||
            (pid[w] = fork()) < 0) {
            perror("start worker");
            exit(1);
        }
        if (pid[w] != 0) continue;
        const selector_t *me = &c->worker[w];
        char msg[200];
        failures = 0;
        if (me->by_uuid_fails) setenv("NVML_FIXTURE_BY_UUID_FAILS", "1", 1);
        ensure_initialized();
        select_devices(me->visible, me->count, me->first);
        start_libraries(me->nvml_first);
        int cudadev = me->first == c->gpu ? 0 : 1;
        add_gpu_device_memory_usage(getpid(), cudadev, (size_t)64 * MIB * (w + 1), 2);
        /* Wait until both workers have allocated, then until both have read. */
        for (int step = READY; step <= CHECKED; step++) {
            if (step == CHECKED) {
                size_t used = get_gpu_memory_usage(c->gpu) / MIB;
                size_t other = get_gpu_memory_usage(1 - c->gpu) / MIB;
                snprintf(msg, sizeof(msg),
                         "%s / %s, %s first%s: worker %d sees %zu MiB on GPU %d and %zu on the other",
                         c->worker[0].visible != NULL ? c->worker[0].visible : "(unset)",
                         c->worker[1].visible != NULL ? c->worker[1].visible : "(unset)",
                         me->nvml_first ? "NVML" : "CUDA",
                         me->by_uuid_fails ? ", UUID lookup fails" : "", w + 1, used, c->gpu, other);
                check(used == 192 && other == 0, msg);
            }
            if (write(to_parent[w][1], &byte, 1) != 1 ||
                read(to_child[w][0], &byte, 1) != 1) _exit(1);
        }
        fflush(NULL);
        _exit(failures == 0 ? 0 : 1);
    }
    for (int step = 0; step < 2; step++) {
        for (int w = 0; w < 2; w++)
            check(read(to_parent[w][0], &byte, 1) == 1, "worker reports");
        for (int w = 0; w < 2; w++)
            check(write(to_child[w][1], &byte, 1) == 1, "worker continues");
    }
    for (int w = 0; w < 2; w++) {
        int status = 0;
        check(waitpid(pid[w], &status, 0) == pid[w] && WIFEXITED(status) &&
              WEXITSTATUS(status) == 0, "worker passes");
        for (int end = 0; end < 2; end++) {
            close(to_parent[w][end]);
            close(to_child[w][end]);
        }
    }
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "retry";
    char cache_path[] = "/tmp/hami-nvml-map-retry.XXXXXX";
    int fd = mkstemp(cache_path);
    if (fd < 0) {
        perror("mkstemp");
        return 1;
    }
    close(fd);
    unlink(cache_path);
    if (setenv(MULTIPROCESS_SHARED_REGION_CACHE_ENV, cache_path, 1) != 0 ||
        setenv("CUDA_VISIBLE_DEVICES", "1,0", 1) != 0 ||
        setenv("LIBCUDA_LOG_LEVEL", "0", 0) != 0) {
        perror("setenv");
        return 1;
    }
    log_utils_init();

    if (strcmp(mode, "uuid_selectors") == 0) {
        /* Runs before this process maps the shared region. */
        static const selector_t cases[] = {
            {UUID_GPU0, 1, 0, 0}, {UUID_GPU1, 1, 1, 0},
            {UUID_GPU0 "," UUID_GPU1, 2, 0, 0}, {UUID_GPU1 "," UUID_GPU0, 2, 1, 0},
            {"GPU-00000001", 1, 1, 0},               /* CUDA accepts a prefix */
            {UUID_GPU1 ",GPU-ffffffff", 1, 1, 0},    /* stops at a bad entry */
            {"1", 1, 1, 0}, {"1,0", 2, 1, 0},        /* indexes still work */
            /* CUDA stops at an index it cannot use and shows those before it */
            {"1,-1", 1, 1, 0}, {"1,7", 1, 1, 0}, {"1,", 1, 1, 0}, {"1,0,-1", 2, 1, 0},
            /* CUDA numbers the GPUs its own way: its 0 can be NVML 1. */
            {"0", 1, 1, 0}, {"1", 1, 0, 0}, {"0,1", 2, 1, 0},
        };
        setenv("NVML_FIXTURE_INIT_OK", "1", 1);
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
            for (int nvml_first = 0; nvml_first < 2; nvml_first++) {
                selector_t c = cases[i];
                c.nvml_first = nvml_first;
                run_in_child(check_selector, &c);
            }
        }
        goto done;
    }
    if (strcmp(mode, "unset_visible_devices") == 0) {
        static const selector_t cases[] = {
            {NULL, 2, 1, 0},   /* the fast GPU 1 is CUDA 0 */
            {NULL, 2, 0, 0},   /* CUDA and NVML agree */
            {NULL, 1, 1, 0},   /* one GPU, NVML 1 */
        };
        setenv("NVML_FIXTURE_INIT_OK", "1", 1);
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
            for (int nvml_first = 0; nvml_first < 2; nvml_first++) {
                selector_t c = cases[i];
                c.nvml_first = nvml_first;
                run_in_child(check_unset, &c);
            }
        }
        goto done;
    }
    if (strcmp(mode, "unset_visible_devices_nvml_down") == 0) {
        /* NVML never starts: the map stays identity, with no crash. */
        unsetenv("NVML_FIXTURE_INIT_OK");
        setenv("NVML_FIXTURE_INIT_FAILS_FIRST", "1000", 1);
        select_devices("", 2, 1);
        unsetenv("CUDA_VISIBLE_DEVICES");
        ensure_initialized();
        map_cuda_visible_devices();
        check(cuda_to_nvml_map(0) == 0 && cuda_to_nvml_map(1) == 1,
              "the map is identity while NVML is down");
        goto done;
    }
    if (strcmp(mode, "unset_shared_gpu_lookup_fails") == 0) {
        /* CUDA_VISIBLE_DEVICES unset and CUDA 0 is NVML 1. NVML cannot look
         * the UUIDs up in the second worker: it must still charge NVML 1,
         * from the shared table, not fall back to identity. */
        setenv("NVML_FIXTURE_INIT_OK", "1", 1);
        for (int order = 0; order < 4; order++) {
            const shared_gpu_t c = {
                .worker = {{NULL, 2, 1, order & 1, 0}, {NULL, 2, 1, order >> 1, 1}},
                .gpu = 1,
            };
            unlink(cache_path);
            check_shared_gpu(&c);
        }
        goto done;
    }
    if (strcmp(mode, "uuid_shared_gpu") == 0) {
        /* Workers that select the same GPU in different ways. */
        static const struct { const char *a, *b; int na, fa, nb, fb, gpu; } cases[] = {
            {UUID_GPU0, UUID_GPU1 "," UUID_GPU0, 1, 0, 2, 1, 0},
            {UUID_GPU0 "," UUID_GPU1, UUID_GPU1, 2, 0, 1, 1, 1},
            {"1", UUID_GPU1, 1, 1, 1, 1, 1},
            {UUID_GPU0, UUID_GPU0 "," UUID_GPU1, 1, 0, 2, 0, 0},
            {"1", "1", 1, 1, 1, 1, 1},
            {"1", "1,-1", 1, 1, 1, 1, 1},
            {"1,0", UUID_GPU1 "," UUID_GPU0, 2, 1, 2, 1, 0},
            /* CUDA 0 is NVML 1: an unset list and an index name the same
             * GPU, or another one, only through its UUID. */
            {NULL, "0", 2, 1, 1, 1, 1},
            {NULL, "1", 2, 1, 1, 0, 0},
            {NULL, UUID_GPU1, 2, 1, 1, 1, 1},
            {"0", UUID_GPU1, 1, 1, 1, 1, 1},
        };
        setenv("NVML_FIXTURE_INIT_OK", "1", 1);
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
            for (int order = 0; order < 4; order++) {
                const shared_gpu_t c = {
                    .worker = {{cases[i].a, cases[i].na, cases[i].fa, order & 1},
                               {cases[i].b, cases[i].nb, cases[i].fb, order >> 1}},
                    .gpu = cases[i].gpu,
                };
                unlink(cache_path);
                check_shared_gpu(&c);
            }
        }
        goto done;
    }
    ensure_initialized();   /* map the shared region, as hami_core_init does */

    if (strcmp(mode, "nvml_down_shared_table") == 0) {
        static const selector_t cases[] = {
            {NULL, 2, 1, 0}, {"0", 1, 1, 0}, {"1", 1, 0, 0}, {UUID_GPU1, 1, 1, 0},
        };
        if (prefill_table(cache_path) != 0) return 1;
        unsetenv("NVML_FIXTURE_INIT_OK");
        setenv("NVML_FIXTURE_INIT_FAILS_FIRST", "1000", 1);
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
            run_in_child(check_nvml_down_shared_table, &cases[i]);
        goto done;
    }

    if (strcmp(mode, "log_level") == 0) {
        /* A process that only uses NVML never runs preInit(). */
        setenv("LIBCUDA_LOG_LEVEL", "1", 1);
        g_log_level = 2;
        nvmlInit_v2();
        check(g_log_level == 1, "nvmlInit reads LIBCUDA_LOG_LEVEL");
    } else if (strcmp(mode, "retry") == 0) {
        /* The first lookup's nvmlInit fails, and so do the two the map
         * rebuild makes to match the GPUs by UUID. */
        setenv("NVML_FIXTURE_INIT_FAILS_FIRST", "3", 1);
        check(nvml_index_for_device_uuid(gpu1) == -2,
              "lookup reports not ready while the first nvmlInit fails");
        check_map("right after the failed nvmlInit");
        check(nvml_index_for_device_uuid(gpu1) == 1,
              "lookup matches NVML index 1 once nvmlInit succeeds");
        check_map("after the successful retry");
    } else if (strcmp(mode, "populated") == 0) {
        if (prefill_table(cache_path) != 0) return 1;
        check(nvml_index_for_device_uuid(gpu1) == 1,
              "lookup matches the table another process filled");
        check_map("while this process's nvmlInit failed");
        /* The hook opened the fixture by soname; this returns the same
         * instance, so its call counter is the one the lookups advance. */
        void *fixture = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_NOLOAD);
        int (*init_calls)(void) = fixture == NULL ? NULL :
            (int (*)(void))dlsym(fixture, "nvml_fixture_init_calls");
        check(init_calls != NULL, "fixture exports nvml_fixture_init_calls");
        if (init_calls != NULL) {
            int before = init_calls();
            check(nvml_index_for_device_uuid(gpu1) == 1,
                  "lookup still matches on the next call");
            check(init_calls() > before,
                  "next lookup retries nvmlInit after the failed one");
        }
    } else if (strcmp(mode, "recover") == 0) {
        /* More failures than the eight collections the old cap allowed. */
        setenv("NVML_FIXTURE_UUID1_FAILS", "12", 1);
        int found = -2;
        for (int i = 0; i < 20 && found != 1; i++) {
            found = nvml_index_for_device_uuid(gpu1);
            check(found == 1 || found == -2,
                  "an unresolved GPU is reported as not ready, never as a miss");
        }
        check(found == 1, "GPU 1 is matched once its UUID query recovers");
    } else if (strcmp(mode, "gpu0_fails") == 0) {
        /* GPU 0 is not accessible. GPU 1 must still match its own NVML index
         * (the one hami_core_nvml_to_cuda resolves with the v2 lookup), and
         * lookups after the first successful nvmlInit must not call it
         * again. */
        setenv("NVML_FIXTURE_INIT_OK", "1", 1);
        setenv("NVML_FIXTURE_GPU0_FAILS", "1", 1);
        check(nvml_index_for_device_uuid(gpu1) == 1, "GPU 1 matches while GPU 0 fails");
        void *fixture = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_NOLOAD);
        int (*init_calls)(void) = fixture == NULL ? NULL :
            (int (*)(void))dlsym(fixture, "nvml_fixture_init_calls");
        check(init_calls != NULL, "fixture exports nvml_fixture_init_calls");
        int before = init_calls ? init_calls() : 0;
        static const uint8_t gpu0[16] = {0, 0, 0, 0};
        for (int i = 0; i < 4; i++) {
            check(nvml_index_for_device_uuid(gpu1) == 1, "GPU 1 keeps matching");
            check(nvml_index_for_device_uuid(gpu0) == -2, "GPU 0 stays not ready");
        }
        if (init_calls != NULL) {
            check(init_calls() == before, "no nvmlInit after the first success");
        }
    } else if (strcmp(mode, "no_identity_window") == 0) {
        /* CUDA built the map first (cuInit's postInit). The first nvmlInit
         * must not reset it to identity, even for a moment: a charge read
         * then would land in the wrong NVML slot. */
        setenv("NVML_FIXTURE_INIT_OK", "1", 1);
        map_cuda_visible_devices();
        check_map("after CUDA built the map");
        void *fixture = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_GLOBAL);
        void (*set_hook)(void (*)(void)) = fixture == NULL ? NULL :
            (void (*)(void (*)(void)))dlsym(fixture, "nvml_fixture_set_init_hook");
        check(set_hook != NULL, "fixture exports nvml_fixture_set_init_hook");
        if (set_hook != NULL) set_hook(record_map_during_init);
        check(nvml_index_for_device_uuid(gpu1) == 1, "lookup matches NVML index 1");
        check(map_during_init[0] == 1 && map_during_init[1] == 0,
              "the map keeps CUDA_VISIBLE_DEVICES during nvmlInit");
        check_map("after nvmlInit");
    } else if (strcmp(mode, "legacy_slots") == 0) {
        /* An older build filled the table with the v1 lookup while GPU 0 had
         * no permission. The stale copy of GPU 1 in slot 0 must not win. */
        if (prefill_table_as(cache_path, 1) != 0) return 1;
        setenv("NVML_FIXTURE_INIT_OK", "1", 1);
        setenv("NVML_FIXTURE_GPU0_FAILS", "1", 1);
        check(nvml_index_for_device_uuid(gpu1) == 1,
              "GPU 1 matches its own slot, not the stale legacy one");
    } else if (strcmp(mode, "legacy_slots_gpu1_fails") == 0) {
        /* The same legacy table, but GPU 1's own UUID query also fails during
         * the first collection and the first re-collection. The stale slot 0
         * must never be returned for GPU 1, before or after it recovers. */
        if (prefill_table_as(cache_path, 1) != 0) return 1;
        setenv("NVML_FIXTURE_INIT_OK", "1", 1);
        setenv("NVML_FIXTURE_GPU0_FAILS", "1", 1);
        setenv("NVML_FIXTURE_UUID1_FAILS", "2", 1);
        int found = -2;
        for (int i = 0; i < 8 && found != 1; i++) {
            found = nvml_index_for_device_uuid(gpu1);
            check(found == 1 || found == -2,
                  "GPU 1 is not ready or matches slot 1, never the stale slot 0");
        }
        check(found == 1, "GPU 1 matches slot 1 once its UUID query recovers");
    } else if (strcmp(mode, "uuid_lookup_fails") == 0) {
        /* A UUID neither NVML nor the shared table can find leaves the map
         * identity instead of sending every device to 0. Once the table
         * lists it, the map comes from the table, as in the processes that
         * filled it. A later build finds it, and once found another failure
         * must not lose it. */
        select_devices(UUID_GPU1 "," UUID_GPU0, 2, 1);
        setenv("NVML_FIXTURE_INIT_OK", "1", 1);
        setenv("NVML_FIXTURE_BY_UUID_FAILS", "1", 1);
        /* Keep lazy initialization from filling the deliberately empty table. */
        setenv("NVML_FIXTURE_COUNT_FAILS", "1", 1);
        check(prefill_slots(cache_path, 2, NULL, NULL) == 0, "empty the table");
        map_cuda_visible_devices();
        check(cuda_to_nvml_map(0) == 0 && cuda_to_nvml_map(1) == 1,
              "a failed UUID lookup with an empty table leaves the map identity");
        unsetenv("NVML_FIXTURE_COUNT_FAILS");
        check(nvml_index_for_device_uuid(gpu1) == 1, "lookup matches NVML index 1");
        map_cuda_visible_devices();
        check_map("from the shared table while NVML cannot look the UUID up");
        unsetenv("NVML_FIXTURE_BY_UUID_FAILS");
        map_cuda_visible_devices();
        check_map("once the UUID lookup works");
        setenv("NVML_FIXTURE_BY_UUID_FAILS", "1", 1);
        map_cuda_visible_devices();
        check_map("after a later UUID lookup fails");
    } else if (strcmp(mode, "uuid_nvml_down") == 0) {
        /* NVML does not start: the map stays identity, with no crash. */
        select_devices(UUID_GPU1, 1, 1);
        setenv("NVML_FIXTURE_INIT_FAILS_FIRST", "2", 1);
        map_cuda_visible_devices();
        check(cuda_to_nvml_map(0) == 0, "the map is identity while NVML is down");
        map_cuda_visible_devices();
        check(cuda_to_nvml_map(0) == 1, "the map follows the UUID once NVML is up");
    } else if (strcmp(mode, "uuid_nvml_retry") == 0) {
        /* NVML fails once: the first build of the map already follows the
         * UUID, because nothing builds it again later. */
        select_devices(UUID_GPU1, 1, 1);
        setenv("NVML_FIXTURE_INIT_FAILS_FIRST", "1", 1);
        map_cuda_visible_devices();
        check(cuda_to_nvml_map(0) == 1, "the map follows the UUID after one failed init");
    } else if (strcmp(mode, "mig_visible_devices") == 0) {
        /* A MIG entry is neither an index nor a GPU UUID. */
        select_devices("MIG-" UUID_GPU1 "/1/0", 1, 1);
        setenv("NVML_FIXTURE_INIT_OK", "1", 1);
        map_cuda_visible_devices();
        check(cuda_to_nvml_map(0) == 0, "a MIG entry leaves the map identity");
    } else if (strcmp(mode, "replaced_gpu1") == 0) {
        /* GPU 1 was replaced: the cache still holds the old GPU's UUID in
         * slot 1, and the new GPU's first two UUID queries fail. Its lookup
         * must never be a clean miss, which the Vulkan layer would cache as
         * untracked. */
        if (prefill_slots(cache_path, 2, UUID_GPU0,
                          "GPU-00000009-0000-0000-0000-000000000000") != 0) return 1;
        setenv("NVML_FIXTURE_INIT_OK", "1", 1);
        setenv("NVML_FIXTURE_UUID1_FAILS", "2", 1);
        int found = -2;
        for (int i = 0; i < 8 && found != 1; i++) {
            found = nvml_index_for_device_uuid(gpu1);
            check(found == 1 || found == -2,
                  "the new GPU 1 is not ready or matches, never a clean miss");
        }
        check(found == 1, "the new GPU 1 matches slot 1 once its query recovers");
    } else if (strcmp(mode, "stale_count") == 0) {
        /* The cache was written on a one-GPU node; this node has two, and the
         * first two device-count queries fail. The stale count must not be
         * reported, or the Vulkan layer takes its single-GPU fallback. */
        if (prefill_slots(cache_path, 1, UUID_GPU0, NULL) != 0) return 1;
        setenv("NVML_FIXTURE_INIT_OK", "1", 1);
        setenv("NVML_FIXTURE_COUNT_FAILS_FIRST", "2", 1);
        int count = -2;
        for (int i = 0; i < 8 && count != 2; i++) {
            count = shared_region_device_count();
            check(count == 2 || count == -2,
                  "the device count is not ready or 2, never the stale 1");
        }
        check(count == 2, "the device count is 2 once the query recovers");
    } else if (strcmp(mode, "miss_while_init_fails") == 0) {
        /* The cache holds a replaced GPU's UUID in slot 1 and this process's
         * first two nvmlInit calls fail. Nothing in the table is verified
         * yet, so neither the count nor a miss may be reported as final: the
         * Vulkan layer would cache the miss as untracked. */
        if (prefill_slots(cache_path, 2, UUID_GPU0,
                          "GPU-00000009-0000-0000-0000-000000000000") != 0) return 1;
        /* Two lookups' nvmlInit calls fail, and the two the map rebuild
         * makes in between to match the GPUs by UUID. */
        setenv("NVML_FIXTURE_INIT_FAILS_FIRST", "4", 1);
        check(shared_region_device_count() == -2,
              "the device count is not ready while nvmlInit fails");
        check(nvml_index_for_device_uuid(gpu1) == -2,
              "a miss is not final while nvmlInit fails");
        int found = -2;
        for (int i = 0; i < 8 && found != 1; i++) {
            found = nvml_index_for_device_uuid(gpu1);
            check(found == 1 || found == -2, "GPU 1 is never a clean miss");
        }
        check(found == 1, "GPU 1 matches once nvmlInit succeeds");
    } else if (strcmp(mode, "verified_slot_overwritten") == 0) {
        /* This process verified both slots; then a process of an older build
         * sharing the cache, with GPU 0 hidden, rewrites slot 0 with GPU 1's
         * UUID. The rewritten slot must not match GPU 1. */
        setenv("NVML_FIXTURE_INIT_OK", "1", 1);
        check(nvml_index_for_device_uuid(gpu1) == 1, "GPU 1 matches before the rewrite");
        if (prefill_slots(cache_path, 2, UUID_GPU1, UUID_GPU1) != 0) return 1;
        check(nvml_index_for_device_uuid(gpu1) == 1,
              "GPU 1 still matches its own slot after slot 0 is rewritten");
        static const uint8_t gpu0[16] = {0, 0, 0, 0};
        int found = -2;
        for (int i = 0; i < 8 && found != 0; i++) {
            found = nvml_index_for_device_uuid(gpu0);
            check(found == 0 || found == -2, "GPU 0 is never a clean miss");
        }
        check(found == 0, "GPU 0 matches once its slot is collected again");
    } else if (strcmp(mode, "count_fails") == 0) {
        /* nvmlInit succeeds but the device count does not: the table stays
         * empty and lookups report not ready, without initializing NVML
         * again. */
        setenv("NVML_FIXTURE_INIT_OK", "1", 1);
        setenv("NVML_FIXTURE_COUNT_FAILS", "1", 1);
        check(nvml_index_for_device_uuid(gpu1) == -2,
              "lookup is not ready while the count fails");
        /* The first lookup also rebuilt the map, which initializes NVML to
         * match the GPUs by UUID; count only what later lookups call. */
        void *fixture = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_NOLOAD);
        int (*init_calls)(void) = fixture == NULL ? NULL :
            (int (*)(void))dlsym(fixture, "nvml_fixture_init_calls");
        int before = init_calls != NULL ? init_calls() : -1;
        for (int i = 0; i < 3; i++) {
            check(nvml_index_for_device_uuid(gpu1) == -2,
                  "lookup is not ready while the count fails");
        }
        check(init_calls != NULL && init_calls() == before,
              "nvmlInit is not called again after it succeeds");
    } else {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 1;
    }

done:
    unlink(cache_path);
    if (failures != 0) {
        fprintf(stderr, "%s: %d assertion(s) failed\n", mode, failures);
        return 1;
    }
    printf("nvml map restore %s test passed\n", mode);
    return 0;
}
