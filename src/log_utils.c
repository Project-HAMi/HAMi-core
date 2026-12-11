#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * Cached log level, read once from LIBCUDA_LOG_LEVEL by log_utils_init().
 * Default 2 = warn/msg/error (matches original behavior when env is unset).
 */
int g_log_level = 2;

FILE *fp1 = NULL;

static pthread_mutex_t g_log_init_lock = PTHREAD_MUTEX_INITIALIZER;

void log_utils_init(void) {
    pthread_mutex_lock(&g_log_init_lock);
    const char *env = getenv("LIBCUDA_LOG_LEVEL");
    if (env != NULL) {
        g_log_level = atoi(env);
    }
    /* else: keep default of 2 (warn level) */
    pthread_mutex_unlock(&g_log_init_lock);
}
