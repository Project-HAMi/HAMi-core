/*
 * GPU-free regression test for the Slurm job cache (issue #636).
 *
 * Without CUDA_DEVICE_MEMORY_SHARED_CACHE or POD_UID, a process with
 * SLURM_JOB_ID uses /tmp/cudevshr.slurm-<id>.cache. If that file cannot be
 * opened, initialization has to fail. Falling back to the default file would
 * let this process count its usage apart from the other processes of the job.
 *
 * Each case runs in its own child because the library initializes once per
 * process. Slurm job IDs are 32-bit, so the IDs here, above 4294967295, never
 * name the cache of a running job.
 */
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "multiprocess/multiprocess_memory_limit.h"

static void job_cache_path(char *path, size_t len, const char *job_id) {
    snprintf(path, len, MULTIPROCESS_SHARED_REGION_SLURM_CACHE_FMT, job_id);
}

/* Initialize in a child that has SLURM_JOB_ID but no other cache hint, and
   return its wait status. */
static int init_in_child(const char *job_id) {
    pid_t pid = fork();
    int status;

    if (pid < 0) {
        perror("fork");
        exit(2);
    }
    if (pid == 0) {
        unsetenv(MULTIPROCESS_SHARED_REGION_CACHE_ENV);
        unsetenv(MULTIPROCESS_SHARED_REGION_POD_UID_ENV);
        unsetenv(MULTIPROCESS_SHARED_REGION_CONTAINER_NAME_ENV);
        setenv("CUDA_DEVICE_MEMORY_LIMIT", "1g", 1);
        setenv(MULTIPROCESS_SHARED_REGION_SLURM_JOB_ID_ENV, job_id, 1);
        ensure_initialized();
        _exit(0);
    }
    if (waitpid(pid, &status, 0) != pid) {
        perror("waitpid");
        exit(2);
    }
    return status;
}

static int test_job_cache_used(const char *job_id) {
    char path[PATH_MAX];
    struct stat st;
    int status;
    int rc = 0;

    job_cache_path(path, sizeof(path), job_id);
    unlink(path);
    status = init_in_child(job_id);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "initialization failed with a usable job cache\n");
        rc = 1;
    } else if (stat(path, &st) != 0 || st.st_size == 0) {
        fprintf(stderr, "no shared region at %s\n", path);
        rc = 1;
    }
    unlink(path);
    return rc;
}

/* A directory in place of the file: open() fails with EISDIR, even as root. */
static int test_job_cache_unopenable(const char *job_id) {
    char path[PATH_MAX];
    int status;
    int rc = 0;

    job_cache_path(path, sizeof(path), job_id);
    rmdir(path);
    if (mkdir(path, 0700) != 0) {
        perror("mkdir");
        return 1;
    }
    status = init_in_child(job_id);
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        fprintf(stderr, "initialization used another cache instead of failing\n");
        rc = 1;
    } else if (!WIFEXITED(status) || WEXITSTATUS(status) != EXIT_FAILURE) {
        fprintf(stderr, "initialization did not exit with EXIT_FAILURE (status 0x%x)\n",
                (unsigned)status);
        rc = 1;
    }
    rmdir(path);
    return rc;
}

int main(void) {
    char job_id[32];
    int failed = 0;

    snprintf(job_id, sizeof(job_id), "5000000000%d", (int)getpid());
    failed |= test_job_cache_used(job_id);
    snprintf(job_id, sizeof(job_id), "5000000001%d", (int)getpid());
    failed |= test_job_cache_unopenable(job_id);
    if (failed == 0) {
        printf("slurm_job_cache: all cases passed\n");
    }
    return failed;
}
