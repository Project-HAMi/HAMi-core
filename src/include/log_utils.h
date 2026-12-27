#ifndef __LOG_UTILS_H__
#define __LOG_UTILS_H__

#include <libgen.h>
#include <assert.h>
#include <unistd.h>
#include <pthread.h>
#include <stdlib.h>
#include <stdio.h>

/*
 * Cached log level — initialized once by log_utils_init().
 * Default is 2 (WARN/MSG/ERROR) to match original behavior when
 * LIBCUDA_LOG_LEVEL is unset.
 *
 * Levels: 0=off, 1=error-only, 2=warn(default), 3=info, 4=debug
 */
extern int g_log_level;

/* Caches LIBCUDA_LOG_LEVEL. Called early and again once the override file is loaded. */
void log_utils_init(void);

#ifdef FILEDEBUG
FILE *hami_log_stream(void);
#define HAMI_LOG_STREAM hami_log_stream()
#else
#define HAMI_LOG_STREAM stderr
#endif

#define LOG_DEBUG(msg, ...) { \
    if (g_log_level >= 4) { \
        fprintf(HAMI_LOG_STREAM, "[HAMI-core Debug(%d:%ld:%s:%d)]: " msg "\n", \
                getpid(), pthread_self(), basename(__FILE__), __LINE__, ##__VA_ARGS__); \
    } \
}
#define LOG_INFO(msg, ...) { \
    if (g_log_level >= 3) { \
        fprintf(HAMI_LOG_STREAM, "[HAMI-core Info(%d:%ld:%s:%d)]: " msg "\n", \
                getpid(), pthread_self(), basename(__FILE__), __LINE__, ##__VA_ARGS__); \
    } \
}
#define LOG_WARN(msg, ...) { \
    if (g_log_level >= 2) { \
        fprintf(HAMI_LOG_STREAM, "[HAMI-core Warn(%d:%ld:%s:%d)]: " msg "\n", \
                getpid(), pthread_self(), basename(__FILE__), __LINE__, ##__VA_ARGS__); \
    } \
}
#define LOG_MSG(msg, ...) { \
    if (g_log_level >= 2) { \
        fprintf(HAMI_LOG_STREAM, "[HAMI-core Msg(%d:%ld:%s:%d)]: " msg "\n", \
                getpid(), pthread_self(), basename(__FILE__), __LINE__, ##__VA_ARGS__); \
    } \
}
#define LOG_ERROR(msg, ...) { \
    fprintf(HAMI_LOG_STREAM, "[HAMI-core ERROR (pid:%d thread=%ld %s:%d)]: " msg "\n", \
            getpid(), pthread_self(), basename(__FILE__), __LINE__, ##__VA_ARGS__); \
}

#define CHECK_DRV_API(f)  {                   \
    CUresult status = (f);                    \
    if (status != CUDA_SUCCESS) {             \
        LOG_WARN("Driver error at %d: %d",   \
            __LINE__, status);                \
        return status;                        \
    } }                                       \

#define CHECK_NVML_API(f)  {                  \
    nvmlReturn_t status = (f);                \
    if (status != NVML_SUCCESS) {             \
        LOG_WARN("NVML error at line %d: %d",    \
            __LINE__, status);                \
        return status;                        \
    } }                                       \

#define CHECK_CU_RESULT(res)  {               \
    if (res != CUDA_SUCCESS) {                \
        LOG_WARN("Driver error at %d: %d",   \
            __LINE__, res);                   \
        return res;                           \
    } }                                       \


#endif
