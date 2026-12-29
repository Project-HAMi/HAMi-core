/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * GPU-free regression for issue #161: registering with the shared region
 * replaced the SIGUSR1 and SIGUSR2 handlers a program had installed. The
 * program's handler never ran, and with a core limit its own SIGUSR2 made
 * every later CUDA call wait for a resume that nobody sends. A program that
 * uses neither signal must still be suspended and resumed by them.
 */
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "include/log_utils.h"
#include "multiprocess/multiprocess_memory_limit.h"

static volatile sig_atomic_t app_signal;
static volatile sig_atomic_t app_sender;
static int failures;

unsigned int cuda_to_nvml_map(unsigned int cudadev) {
    return cudadev;
}

#define EXPECT(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "FAIL %s line %d: %s\n", __func__, __LINE__, #condition); \
        failures++; \
    } \
} while (0)

static void app_handler(int signo) {
    app_signal = signo;
}

static void app_info_handler(int signo, siginfo_t *info, void *context) {
    (void)context;
    app_signal = signo;
    app_sender = info->si_pid;
}

static int runs_app_handler(int signo) {
    app_signal = 0;
    raise(signo);
    return app_signal == signo;
}

static int is_default(int signo) {
    struct sigaction current;

    return sigaction(signo, NULL, &current) == 0 && current.sa_handler == SIG_DFL;
}

/* What ENSURE_RUNNING waits on when a core limit is set. */
static int cuda_calls_run(void) {
    return wait_status_self(1);
}

static void test_sigusr1_handler_kept(void) {
    signal(SIGUSR1, app_handler);
    ensure_initialized();
    EXPECT(runs_app_handler(SIGUSR1));
    /* No suspend without its resume. */
    EXPECT(is_default(SIGUSR2));
    EXPECT(cuda_calls_run());
}

static void test_sigusr2_handler_kept(void) {
    signal(SIGUSR2, app_handler);
    ensure_initialized();
    EXPECT(runs_app_handler(SIGUSR2));
    EXPECT(cuda_calls_run());
    EXPECT(is_default(SIGUSR1));
}

static void test_siginfo_handler_kept(void) {
    struct sigaction action, current;

    memset(&action, 0, sizeof(action));
    action.sa_sigaction = app_info_handler;
    action.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&action.sa_mask);
    sigaddset(&action.sa_mask, SIGTERM);
    sigaction(SIGUSR2, &action, NULL);
    ensure_initialized();
    EXPECT(sigaction(SIGUSR2, NULL, &current) == 0);
    EXPECT((current.sa_flags & SA_SIGINFO) != 0);
    EXPECT(sigismember(&current.sa_mask, SIGTERM) == 1);
    EXPECT(runs_app_handler(SIGUSR2));
    EXPECT(app_sender == getpid());
    EXPECT(cuda_calls_run());
}

static void test_ignored_signals_stay_ignored(void) {
    signal(SIGUSR1, SIG_IGN);
    signal(SIGUSR2, SIG_IGN);
    ensure_initialized();
    raise(SIGUSR2);
    EXPECT(cuda_calls_run());
    raise(SIGUSR1);
    EXPECT(cuda_calls_run());
}

static void expect_suspend_and_resume(void) {
    EXPECT(cuda_calls_run());
    raise(SIGUSR2);
    EXPECT(!cuda_calls_run());
    raise(SIGUSR1);
    EXPECT(cuda_calls_run());
}

/* Control: a program that uses neither signal is suspended and resumed. */
static void test_unused_signals_suspend_and_resume(void) {
    ensure_initialized();
    expect_suspend_and_resume();
}

/* A handler installed after the first CUDA call always won; it still does. */
static void test_later_handler_wins(void) {
    ensure_initialized();
    signal(SIGUSR2, app_handler);
    EXPECT(runs_app_handler(SIGUSR2));
    EXPECT(cuda_calls_run());
}

static int run_in_child(void (*test)(void)) {
    int status = 0;
    pid_t child, waited;

    fflush(NULL);
    child = fork();
    if (child == 0) {
        failures = 0;
        test();
        fflush(NULL);
        _exit(failures == 0 ? 0 : 1);
    }
    if (child < 0) {
        return 0;
    }
    do {
        waited = waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
    return waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

/* A forked worker registers again, with the handlers it inherited. */
static void test_forked_worker_keeps_app_handler(void) {
    signal(SIGUSR2, app_handler);
    ensure_initialized();
    EXPECT(run_in_child(test_sigusr2_handler_kept));
}

static void worker_suspends_and_resumes(void) {
    ensure_initialized();
    expect_suspend_and_resume();
}

static void test_forked_worker_suspends_and_resumes(void) {
    ensure_initialized();
    EXPECT(run_in_child(worker_suspends_and_resumes));
    expect_suspend_and_resume();
}

/* The worker takes one signal over from the pair it inherited. */
static void test_forked_worker_installs_own_handler(void) {
    ensure_initialized();
    EXPECT(run_in_child(test_sigusr1_handler_kept));
    EXPECT(run_in_child(test_sigusr2_handler_kept));
    expect_suspend_and_resume();
}

static void worker_resets_sigusr1(void) {
    signal(SIGUSR1, SIG_DFL);
    ensure_initialized();
    expect_suspend_and_resume();
}

/* A reset signal is unused, so the worker gets the complete pair again. */
static void test_forked_worker_resets_signal(void) {
    ensure_initialized();
    EXPECT(run_in_child(worker_resets_sigusr1));
}

static void failing_child(void) {
    failures = 1;
}

/* While SIGCHLD is ignored the kernel reaps the child, and its exit status is
 * lost. That must not count as success. */
static void test_lost_child_status_is_a_failure(void) {
    EXPECT(!run_in_child(failing_child));
    signal(SIGCHLD, SIG_IGN);
    EXPECT(!run_in_child(failing_child));
}

int main(void) {
    static const struct {
        const char *name;
        void (*run)(void);
    } tests[] = {
        {"SIGUSR1 handler kept", test_sigusr1_handler_kept},
        {"SIGUSR2 handler kept", test_sigusr2_handler_kept},
        {"SA_SIGINFO handler kept", test_siginfo_handler_kept},
        {"ignored signals stay ignored", test_ignored_signals_stay_ignored},
        {"unused signals suspend and resume", test_unused_signals_suspend_and_resume},
        {"later handler wins", test_later_handler_wins},
        {"forked worker keeps handler", test_forked_worker_keeps_app_handler},
        {"forked worker suspends and resumes", test_forked_worker_suspends_and_resumes},
        {"forked worker installs own handler", test_forked_worker_installs_own_handler},
        {"forked worker resets signal", test_forked_worker_resets_signal},
        {"lost child status is a failure", test_lost_child_status_is_a_failure},
    };
    char cache_path[] = "/tmp/hami-app-signals.XXXXXX";
    int cache_fd = mkstemp(cache_path);
    int failed = 0;

    if (cache_fd < 0) {
        perror("mkstemp(shared-region cache)");
        return 1;
    }
    close(cache_fd);
    unlink(cache_path);
    if (setenv(MULTIPROCESS_SHARED_REGION_CACHE_ENV, cache_path, 1) != 0 ||
        setenv("LIBCUDA_LOG_LEVEL", "0", 1) != 0) {
        perror("setenv");
        return 1;
    }
    log_utils_init();
    /* The launcher may have left SIGCHLD ignored; run_in_child needs the status. */
    signal(SIGCHLD, SIG_DFL);
    /* Each case registers in its own process, as a program does at cuInit. */
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
        int ok = run_in_child(tests[i].run);

        printf("%s: %s\n", ok ? "ok" : "FAILED", tests[i].name);
        failed += !ok;
    }
    unlink(cache_path);
    return failed != 0;
}
