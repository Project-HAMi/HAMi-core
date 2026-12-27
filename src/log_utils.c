#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * Cached log level, read once from LIBCUDA_LOG_LEVEL by log_utils_init().
 * Default 2 = warn/msg/error (matches original behavior when env is unset).
 */
int g_log_level = 2;

#ifdef FILEDEBUG
#ifndef HAMI_LOG_PATH
#define HAMI_LOG_PATH "/tmp/vgpulog"
#endif

static FILE *log_file;

static void open_log_file(void) {
    log_file = fopen(HAMI_LOG_PATH, "a");
}

FILE *hami_log_stream(void) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, open_log_file);
    return log_file != NULL ? log_file : stderr;
}
#endif

void log_utils_init(void) {
    const char *env = getenv("LIBCUDA_LOG_LEVEL");
    if (env != NULL) {
        __atomic_store_n(&g_log_level, atoi(env), __ATOMIC_RELAXED);
    }
    /* else: keep default of 2 (warn level) */
}
