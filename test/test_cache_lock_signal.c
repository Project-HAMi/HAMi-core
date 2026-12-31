/*
 * GPU-free regression test: a signal during the wait for the cache file lock.
 *
 * The parent holds the lock while a child initializes. The child has a timer
 * and a handler without SA_RESTART, so lockf() returns EINTR. Initialization
 * has to keep waiting instead of ending the application.
 */
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

#include "multiprocess/multiprocess_memory_limit.h"

#define ALARMS_BEFORE_UNLOCK 10

static int alarm_pipe[2];

static void on_alarm(int signo) {
    int saved_errno = errno;
    (void)signo;
    if (write(alarm_pipe[1], "a", 1) != 1) _exit(2);
    errno = saved_errno;
}

static void init_with_timer(const char *path) {
    struct sigaction action = {.sa_handler = on_alarm};
    struct itimerval timer = {{0, 20000}, {0, 20000}};

    setenv(MULTIPROCESS_SHARED_REGION_CACHE_ENV, path, 1);
    if (sigaction(SIGALRM, &action, NULL) != 0 ||
        setitimer(ITIMER_REAL, &timer, NULL) != 0) {
        _exit(2);
    }
    ensure_initialized();
    _exit(0);
}

int main(void) {
    char path[] = "/tmp/hami_cache_lock_signal.XXXXXX";
    int fd = mkstemp(path);
    int status, seen = 0;
    char byte;
    pid_t child;

    if (fd < 0 || pipe(alarm_pipe) != 0 || lockf(fd, F_LOCK, SHARED_REGION_SIZE_MAGIC) != 0) {
        perror("lock the cache file");
        return 2;
    }
    child = fork();
    if (child < 0) {
        perror("fork");
        return 2;
    }
    if (child == 0) {
        close(alarm_pipe[0]);
        init_with_timer(path);
    }
    close(alarm_pipe[1]);
    /* Hold the lock over several alarms. read() returns 0 if the child exits. */
    while (seen < ALARMS_BEFORE_UNLOCK && read(alarm_pipe[0], &byte, 1) == 1) {
        seen++;
    }
    /* Closing the file releases the lock. */
    close(fd);
    if (waitpid(child, &status, 0) != child) {
        perror("waitpid");
        return 2;
    }
    unlink(path);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "initialization ended the application (status 0x%x)\n",
                (unsigned)status);
        return 1;
    }
    if (seen < ALARMS_BEFORE_UNLOCK) {
        fprintf(stderr, "initialization did not wait for the lock\n");
        return 1;
    }
    return 0;
}
