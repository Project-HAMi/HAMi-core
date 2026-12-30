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

/* An external resume and suspend must neither end the program nor block its CUDA calls. */
static int keeps_app_handler(int signo) {
    struct sigaction current;
    signal(signo, app_handler);
    ensure_initialized();
    raise(SIGUSR1);
    raise(SIGUSR2);
    return sigaction(signo, NULL, &current) == 0 && current.sa_handler == app_handler &&
           wait_status_self(1) == 1;
}

static int keeps_sigusr1(void) { return keeps_app_handler(SIGUSR1); }
static int keeps_sigusr2(void) { return keeps_app_handler(SIGUSR2); }

/* The program uses neither signal, so they suspend and resume its CUDA calls. */
static int suspends_and_resumes(void) {
    ensure_initialized();
    raise(SIGUSR2);
    int suspended = wait_status_self(1) == 0;
    raise(SIGUSR1);
    return suspended && wait_status_self(1) == 1;
}

static int passes_in_child(int (*check)(void)) {
    int status;
    pid_t child = fork();
    if (child == 0) _exit(!check());
    return child > 0 && waitpid(child, &status, 0) == child && status == 0;
}

int main(void) {
    char path[] = "/tmp/hami-app-signals.XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0 || setenv(MULTIPROCESS_SHARED_REGION_CACHE_ENV, path, 1) != 0) return 1;
    close(fd);

    int kept = passes_in_child(keeps_sigusr1) && passes_in_child(keeps_sigusr2);
    int works = suspends_and_resumes();
    /* These children inherit HAMi's handlers. */
    int kept_later = passes_in_child(keeps_sigusr1) && passes_in_child(keeps_sigusr2);
    int works_in_child = passes_in_child(suspends_and_resumes);

    unlink(path);
    printf("kept %d, works %d, kept later %d, works in child %d\n", kept, works, kept_later, works_in_child);
    return !(kept && works && kept_later && works_in_child);
}
