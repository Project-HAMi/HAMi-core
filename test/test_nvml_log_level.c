// Copyright 2026 The HAMi Authors.
/*
 * GPU-free regression test for LIBCUDA_LOG_LEVEL initialization on the NVML
 * path (nvml_preInit) and via ENV_OVERRIDE_FILE in initialized() (issue #473).
 *
 * Each case runs in its own child because g_log_level and region_info are
 * initialized once per process.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "include/log_utils.h"
#include "multiprocess/multiprocess_memory_limit.h"

void nvml_preInit(void);
int __real_dlclose(void *handle);
int __wrap_dlclose(void *handle) {
    if (handle == NULL) {
        return 0;
    }
    return __real_dlclose(handle);
}
static void *dummy_dlsym(void *handle, const char *sym) {
    (void)handle;
    (void)sym;
    return NULL;
}
void *(*real_dlsym)(void *, const char *) = dummy_dlsym;
int cuda_to_nvml_map_array[CUDA_DEVICE_MAX_COUNT];

static void fresh_cache(char *path, size_t len) {
    int fd;

    snprintf(path, len, "/tmp/hami-nvml-log.XXXXXX");
    fd = mkstemp(path);
    if (fd < 0) {
        perror("mkstemp");
        _exit(2);
    }
    close(fd);
    unlink(path);
}

static void write_override(const char *content) {
    FILE *f = fopen(ENV_OVERRIDE_FILE, "w");

    if (f == NULL || fputs(content, f) == EOF || fclose(f) != 0) {
        perror("write " ENV_OVERRIDE_FILE);
        _exit(2);
    }
}

static int run_nvml_env_case(const char *level_str, int expected_level) {
    char cache[64];

    fresh_cache(cache, sizeof(cache));
    unlink(ENV_OVERRIDE_FILE);
    setenv(MULTIPROCESS_SHARED_REGION_CACHE_ENV, cache, 1);
    if (level_str != NULL) {
        setenv("LIBCUDA_LOG_LEVEL", level_str, 1);
    } else {
        unsetenv("LIBCUDA_LOG_LEVEL");
    }

    nvml_preInit();
    unlink(cache);
    if (g_log_level != expected_level) {
        fprintf(stderr, "g_log_level=%d, expected %d\n",
                g_log_level, expected_level);
        return 1;
    }
    return 0;
}

static int case_nvml_level_0(void) { return run_nvml_env_case("0", 0); }
static int case_nvml_level_1(void) { return run_nvml_env_case("1", 1); }
static int case_nvml_level_unset(void) { return run_nvml_env_case(NULL, 2); }

static int case_nvml_override_file(void) {
    char cache[64];
    char content[256];

    fresh_cache(cache, sizeof(cache));
    unsetenv("LIBCUDA_LOG_LEVEL");
    snprintf(content, sizeof(content),
             "LIBCUDA_LOG_LEVEL=0\n"
             "CUDA_DEVICE_MEMORY_SHARED_CACHE=%s\n",
             cache);
    write_override(content);

    nvml_preInit();
    unlink(cache);
    if (g_log_level != 0) {
        fprintf(stderr, "override g_log_level=%d, expected 0\n", g_log_level);
        return 1;
    }
    return 0;
}

int main(void) {
    static const struct {
        const char *name;
        int (*run)(void);
    } cases[] = {
        {"nvml level 0", case_nvml_level_0},
        {"nvml level 1", case_nvml_level_1},
        {"nvml level unset", case_nvml_level_unset},
        {"nvml override file", case_nvml_override_file},
    };
    int failures = 0;
    size_t i;

    if (strcmp(ENV_OVERRIDE_FILE, "/overrideEnv") == 0) {
        fprintf(stderr, "build with -DENV_OVERRIDE_FILE=<scratch path>\n");
        return 1;
    }

    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        int status;
        pid_t pid = fork();

        if (pid < 0) {
            perror("fork");
            return 1;
        }
        if (pid == 0) {
            _exit(cases[i].run());
        }
        if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) ||
            WEXITSTATUS(status) != 0) {
            fprintf(stderr, "case \"%s\" failed\n", cases[i].name);
            failures++;
        }
    }
    unlink(ENV_OVERRIDE_FILE);

    if (failures != 0) {
        fprintf(stderr, "%d nvml log level case(s) failed\n", failures);
        return 1;
    }
    puts("nvml log level tests passed");
    return 0;
}
