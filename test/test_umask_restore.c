/*
 * GPU-free regression test for the process umask.
 *
 * The shared region is created with umask 0 so every user in the container
 * can write it. The umask is process-wide: left at 0, every file the
 * application creates later is world-writable.
 */
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

#include "multiprocess/multiprocess_memory_limit.h"

#define APP_UMASK 027

static int check_mode(const char *path, mode_t expected) {
    struct stat st;

    if (stat(path, &st) != 0) {
        perror(path);
        return 1;
    }
    if ((st.st_mode & 0777) != expected) {
        fprintf(stderr, "%s has mode %04o, expected %04o\n", path,
                (unsigned int)(st.st_mode & 0777), (unsigned int)expected);
        return 1;
    }
    return 0;
}

int main(void) {
    char root[] = "/tmp/hami-umask.XXXXXX";
    char containers[64], dir[96], cache[128];
    mode_t after;
    int failures = 0;

    if (mkdtemp(root) == NULL) {
        perror("mkdtemp");
        return 1;
    }
    snprintf(containers, sizeof(containers), "%s/containers", root);
    snprintf(dir, sizeof(dir), "%s/uid_app", containers);
    snprintf(cache, sizeof(cache), "%s/usage.cache", dir);
    if (mkdir(containers, 0755) != 0) {
        perror("mkdir");
        rmdir(root);
        return 1;
    }
    /* No cache path, so the library creates both the directory and the file. */
    unsetenv(MULTIPROCESS_SHARED_REGION_CACHE_ENV);
    setenv(MULTIPROCESS_SHARED_REGION_HOOK_PATH_ENV, root, 1);
    setenv(MULTIPROCESS_SHARED_REGION_POD_UID_ENV, "uid", 1);
    setenv(MULTIPROCESS_SHARED_REGION_CONTAINER_NAME_ENV, "app", 1);

    umask(APP_UMASK);
    ensure_initialized();
    after = umask(APP_UMASK);

    if (after != APP_UMASK) {
        fprintf(stderr, "umask is %04o after init, expected %04o\n",
                (unsigned int)after, (unsigned int)APP_UMASK);
        failures++;
    }
    failures += check_mode(dir, 0777);
    failures += check_mode(cache, 0666);

    unlink(cache);
    rmdir(dir);
    rmdir(containers);
    rmdir(root);
    if (failures != 0) {
        return 1;
    }
    puts("umask restore test passed");
    return 0;
}
