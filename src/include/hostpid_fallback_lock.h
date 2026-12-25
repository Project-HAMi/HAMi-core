#ifndef SRC_INCLUDE_HOSTPID_FALLBACK_LOCK_H_
#define SRC_INCLUDE_HOSTPID_FALLBACK_LOCK_H_

#include <errno.h>
#include <sys/types.h>
#include <time.h>

#define HOSTPID_FALLBACK_LOCK_PATH "/tmp/vgpulock/hostpid"
#ifndef HOSTPID_FALLBACK_LOCK_TIMEOUT_MS
#define HOSTPID_FALLBACK_LOCK_TIMEOUT_MS 30000U
#endif

#ifdef HOSTPID_FALLBACK_LOCK_TESTING
typedef void (*hostpid_fallback_lock_test_hook)(void);
void hostpid_fallback_lock_set_before_flock_hook(
    hostpid_fallback_lock_test_hook hook);
void hostpid_fallback_lock_set_after_flock_hook(
    hostpid_fallback_lock_test_hook hook);
int hostpid_fallback_lock_acquire_at(const char *path, uid_t trusted_owner,
                                     unsigned int timeout_ms);
int hostpid_fallback_lock_acquire_at_until(
    const char *path, uid_t trusted_owner, const struct timespec *deadline);
int hostpid_fallback_lock_acquire_shared_at_until(
    const char *path, uid_t trusted_owner, const struct timespec *deadline);
int hostpid_fallback_lock_acquire_at_strict(const char *path,
                                            uid_t trusted_owner,
                                            unsigned int timeout_ms,
                                            int require_readonly);
/* Diagnostic snapshot only: callers must not close or unlock this descriptor. */
int hostpid_fallback_lock_active_fd(void);
#endif

int hostpid_fallback_lock_deadline_after_ms(struct timespec *deadline,
                                            unsigned int timeout_ms);
/* One lock per process: postInit() and the Vulkan probe may ask from two
 * threads. Acquiring a lock this process already holds, from any thread,
 * returns EDEADLK. Only the thread that acquired it releases it. Thread
 * cancellation is not supported. The lock directory must sit on a read-only
 * mount, owned by root with root-owned ancestors, on a supported filesystem. */
int hostpid_fallback_lock_acquire_until(const struct timespec *deadline);
/* 1 when the calling thread holds the lock. */
int hostpid_fallback_lock_held_by_this_thread(void);

/* As above, but waits while another thread of this process holds it, so the
 * CUDA and Vulkan probes of one process take turns. Inline, so a test that
 * replaces hostpid_fallback_lock_acquire_until also replaces it here. */
static inline int hostpid_fallback_lock_wait_until(const struct timespec *deadline) {
    const struct timespec pause = {.tv_sec = 0, .tv_nsec = 10 * 1000 * 1000};
    for (unsigned int i = 0; i < HOSTPID_FALLBACK_LOCK_TIMEOUT_MS / 10; i++) {
        if (hostpid_fallback_lock_acquire_until(deadline) == 0) return 0;
        /* Held by this very thread (a CUDA call inside vkCreateDevice): it would wait for itself. */
        if (errno != EDEADLK || hostpid_fallback_lock_held_by_this_thread()) return -1;
        nanosleep(&pause, NULL);
    }
    return -1;
}
/* Broker context sizing may overlap other sizing calls, but never an
 * exclusive NVML PID-discovery window. Release with the same release API. */
int hostpid_fallback_lock_acquire_shared_until(const struct timespec *deadline);
int hostpid_fallback_lock_release(void);
/* Call only in the fork child, before using the lock API there. */
void hostpid_fallback_lock_after_fork(void);

#endif  // SRC_INCLUDE_HOSTPID_FALLBACK_LOCK_H_
