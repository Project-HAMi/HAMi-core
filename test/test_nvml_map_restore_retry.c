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
 *   recover    GPU 1's UUID query fails for longer than any fixed retry cap,
 *              then recovers: a later lookup must still pick it up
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

/* Two visible CUDA devices, matching CUDA_VISIBLE_DEVICES below, so the map
 * is virtualized. */
static CUresult device_count(int *count) {
    *count = 2;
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
    ensure_initialized();   /* map the shared region, as hami_core_init does */

    if (strcmp(mode, "retry") == 0) {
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
    } else if (strcmp(mode, "uuid_visible_devices") == 0) {
        /* CUDA_VISIBLE_DEVICES may list GPU UUIDs. They are not indexes, so
         * the map stays identity instead of sending every device to 0, and
         * nvmlInit keeps it that way. */
        setenv("CUDA_VISIBLE_DEVICES", UUID_GPU0 "," UUID_GPU1, 1);
        setenv("NVML_FIXTURE_INIT_OK", "1", 1);
        map_cuda_visible_devices();
        check(cuda_to_nvml_map(0) == 0 && cuda_to_nvml_map(1) == 1,
              "UUID entries leave the map identity after CUDA builds it");
        check(nvml_index_for_device_uuid(gpu1) == 1, "lookup matches NVML index 1");
        check(cuda_to_nvml_map(0) == 0 && cuda_to_nvml_map(1) == 1,
              "UUID entries leave the map identity after nvmlInit");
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
        setenv("NVML_FIXTURE_INIT_FAILS_FIRST", "2", 1);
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
        for (int i = 0; i < 4; i++) {
            check(nvml_index_for_device_uuid(gpu1) == -2,
                  "lookup is not ready while the count fails");
        }
        void *fixture = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_NOLOAD);
        int (*init_calls)(void) = fixture == NULL ? NULL :
            (int (*)(void))dlsym(fixture, "nvml_fixture_init_calls");
        check(init_calls != NULL && init_calls() == 1,
              "nvmlInit is called once after it succeeds");
    } else {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 1;
    }

    unlink(cache_path);
    if (failures != 0) {
        fprintf(stderr, "%s: %d assertion(s) failed\n", mode, failures);
        return 1;
    }
    printf("nvml map restore %s test passed\n", mode);
    return 0;
}
