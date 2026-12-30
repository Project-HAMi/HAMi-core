// Copyright 2026 The HAMi Authors.
/* GPU-free: a program's SIGUSR1 or SIGUSR2 handler survives registration (issue #161). */
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#include "multiprocess/multiprocess_memory_limit.h"

unsigned int cuda_to_nvml_map(unsigned int cudadev) { return cudadev; }

static void app_handler(int signo) { (void)signo; }

static int has_handler(int signo, void (*handler)(int)) {
    struct sigaction current;
    return sigaction(signo, NULL, &current) == 0 && current.sa_handler == handler;
}

/* The program uses one signal, so HAMi must leave the other unused as well. */
static int keeps_app_handler(int used, int unused) {
    int status;
    pid_t child = fork();
    if (child == 0) {
        signal(used, app_handler);
        ensure_initialized();
        _exit(!has_handler(used, app_handler) || !has_handler(unused, SIG_DFL));
    }
    return child > 0 && waitpid(child, &status, 0) == child && status == 0;
}

int main(void) {
    char path[] = "/tmp/hami-app-signals.XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0 || setenv(MULTIPROCESS_SHARED_REGION_CACHE_ENV, path, 1) != 0) return 1;
    close(fd);

    int kept = keeps_app_handler(SIGUSR1, SIGUSR2) && keeps_app_handler(SIGUSR2, SIGUSR1);

    /* Neither signal is used here, so they suspend and resume CUDA calls. */
    ensure_initialized();
    raise(SIGUSR2);
    int suspended = !wait_status_self(1);
    raise(SIGUSR1);
    int resumed = wait_status_self(1);

    /* These children inherit HAMi's handlers. */
    int kept_in_child = keeps_app_handler(SIGUSR1, SIGUSR2) && keeps_app_handler(SIGUSR2, SIGUSR1);

    unlink(path);
    printf("kept %d, suspended %d, resumed %d, kept in child %d\n", kept, suspended, resumed, kept_in_child);
    return !(kept && suspended && resumed && kept_in_child);
}
