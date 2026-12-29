/*
 * GPU-free regression test for the process umask and the cache modes.
 *
 * Every user in the container must be able to write the shared region. The
 * umask is process-wide, so the library must get those modes without touching
 * it: another thread can change it, or init can be cancelled, at any point.
 */
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include "multiprocess/multiprocess_memory_limit.h"

#define APP_UMASK 027
#define NEW_UMASK 077

static char containers[64], dir[96], cache[128];
static int change_umask_in_open, cancel_in_open, links_unsupported;
static int published;

static void *set_new_umask(void *unused) {
    umask(NEW_UMASK);
    return unused;
}

/* Replaces libc's open() to act at the moment the cache is opened. */
int open(const char *path, int flags, ...) {
    mode_t mode = 0;

    if (flags & O_CREAT) {
        va_list args;
        va_start(args, flags);
        mode = va_arg(args, mode_t);
        va_end(args);
    }
    if (cancel_in_open && strncmp(path, dir, strlen(dir)) == 0) {
        cancel_in_open = 0;
        pthread_cancel(pthread_self());
        pthread_testcancel();
    }
    if (change_umask_in_open && strcmp(path, cache) == 0) {
        pthread_t thread;
        change_umask_in_open = 0;
        if (pthread_create(&thread, NULL, set_new_umask, NULL) != 0 ||
            pthread_join(thread, NULL) != 0) {
            _exit(2);
        }
    }
    return (int)syscall(SYS_openat, AT_FDCWD, path, flags, mode);
}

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

/* Replace rename() and link(), which make the directory and the file visible
 * to other processes. Both must have their final mode by then, and the
 * directory must hold the cache: another rename() can replace an empty one. */
int rename(const char *from, const char *to) {
    char file[160];

    snprintf(file, sizeof(file), "%s/usage.cache", from);
    if (check_mode(from, 0777) != 0 || check_mode(file, 0666) != 0) {
        _exit(3);
    }
    published++;
    return (int)syscall(SYS_renameat, AT_FDCWD, from, AT_FDCWD, to);
}

int link(const char *from, const char *to) {
    if (links_unsupported) {
        errno = EPERM;
        return -1;
    }
    if (check_mode(from, 0666) != 0) {
        _exit(3);
    }
    published++;
    return (int)syscall(SYS_linkat, AT_FDCWD, from, AT_FDCWD, to, 0);
}

static int check_after_init(mode_t expected_umask) {
    mode_t after = umask(APP_UMASK);
    int failures = 0;

    if (after != expected_umask) {
        fprintf(stderr, "umask is %04o after init, expected %04o\n",
                (unsigned int)after, (unsigned int)expected_umask);
        failures++;
    }
    return failures + check_mode(dir, 0777) + check_mode(cache, 0666);
}

static int plain_init(void) {
    ensure_initialized();
    return check_after_init(APP_UMASK) + (published != 2);
}

static int umask_blocks_everyone(void) {
    umask(0777);
    ensure_initialized();
    return check_after_init(0777);
}

static int no_link_support(void) {
    links_unsupported = 1;
    ensure_initialized();
    return check_after_init(APP_UMASK);
}

static int umask_changed_during_init(void) {
    change_umask_in_open = 1;
    ensure_initialized();
    return check_after_init(NEW_UMASK);
}

static void *cancelled_init(void *unused) {
    cancel_in_open = 1;
    ensure_initialized();
    return unused;
}

static int init_cancelled_then_retried(void) {
    pthread_t thread;
    void *result = NULL;

    if (pthread_create(&thread, NULL, cancelled_init, NULL) != 0 ||
        pthread_join(thread, &result) != 0) {
        return 1;
    }
    if (result != PTHREAD_CANCELED) {
        fprintf(stderr, "init was not cancelled\n");
        return 1;
    }
    ensure_initialized();
    return check_after_init(APP_UMASK);
}

/* Someone may have created the cache with a stricter mode on purpose. */
static int existing_cache_keeps_mode(void) {
    int fd;

    if (mkdir(dir, 0777) != 0) {
        return 1;
    }
    fd = open(cache, O_RDWR | O_CREAT, 0600);
    if (fd == -1) {
        return 1;
    }
    close(fd);
    ensure_initialized();
    return check_mode(dir, 0750) + check_mode(cache, 0600);
}

/* The cache path can be a symlink planted by another user. */
static int symlink_target_keeps_mode(void) {
    char target[160];
    int fd, failures;

    snprintf(target, sizeof(target), "%s/target", dir);
    if (mkdir(dir, 0777) != 0 || symlink(target, cache) != 0) {
        return 1;
    }
    fd = open(target, O_RDWR | O_CREAT, 0600);
    if (fd == -1) {
        return 1;
    }
    close(fd);
    ensure_initialized();
    failures = check_mode(target, 0600);
    unlink(target);
    return failures;
}

/* Init runs once per process, so each case gets its own. */
static int run_case(const char *name, int (*test_case)(void)) {
    char root[] = "/tmp/hami-umask.XXXXXX";
    int status = 0, failed;
    pid_t child;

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

    child = fork();
    if (child == 0) {
        umask(APP_UMASK);
        exit(test_case() != 0);
    }
    failed = child < 0 || waitpid(child, &status, 0) != child ||
             !WIFEXITED(status) || WEXITSTATUS(status) != 0;
    unlink(cache);
    if (rmdir(dir) != 0 || rmdir(containers) != 0 || rmdir(root) != 0) {
        fprintf(stderr, "a temporary was left in %s\n", root);
        failed = 1;
    }
    printf("%s: %s\n", name, failed ? "FAIL" : "ok");
    fflush(stdout);
    return failed;
}

int main(void) {
    int failures = 0;

    failures += run_case("plain init", plain_init);
    failures += run_case("umask changed during init", umask_changed_during_init);
    failures += run_case("init cancelled, then retried", init_cancelled_then_retried);
    failures += run_case("umask 0777", umask_blocks_everyone);
    failures += run_case("no link support", no_link_support);
    failures += run_case("existing cache keeps its mode", existing_cache_keeps_mode);
    failures += run_case("symlink target keeps its mode", symlink_target_keeps_mode);
    return failures != 0;
}
