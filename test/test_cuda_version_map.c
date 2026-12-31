/*
 * libcudart asks cuGetProcAddress for a base name and expects the spelling
 * cuda.h gave it for its own CUDA version. find_symbols_in_table() probes
 * _v3, _v2 and the bare name instead, so g_func_map has to pin the rest.
 *
 * The stub below exports exactly what a build of that version compiles in,
 * which is what makes the pass-through cases real rather than incidental.
 */
#include <stdio.h>
#include <string.h>

#include "include/libcuda_hook.h"

void *find_symbols_in_table_by_cudaversion(const char *symbol, int cudaVersion);
CUresult _cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion,
                              cuuint64_t flags,
                              CUdriverProcAddressQueryResult *symbolStatus);
CUresult _cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, cuuint64_t flags);

/* Native symbol-loader dependency supplied by the regression fixture. */
typedef void *(*fp_dlsym)(void *, const char *);
fp_dlsym real_dlsym;

/* Set per case to the hook spellings the build under test exports. */
static const char *g_present[4];
static int callable_context_hooks;

typedef struct {
    unsigned int api_version;
} fixture_context_t;

static fixture_context_t legacy_context = {3010};
static fixture_context_t current_context = {3020};
static fixture_context_t *active_context;

/** Model the driver's pre-3.2 context, which accepts legacy allocations. */
static CUresult CUDAAPI create_legacy_context(CUcontext *context, unsigned int flags, CUdevice device) {
    (void)flags;
    (void)device;
    active_context = &legacy_context;
    *context = (CUcontext)active_context;
    return CUDA_SUCCESS;
}

/** Model the identically shaped v2 entry, which creates a different context API. */
static CUresult CUDAAPI create_current_context(CUcontext *context, unsigned int flags, CUdevice device) {
    (void)flags;
    (void)device;
    active_context = &current_context;
    *context = (CUcontext)active_context;
    return CUDA_SUCCESS;
}

/** Model cuCtxGetApiVersion independently of the resolver's selected name. */
static CUresult fixture_context_api_version(CUcontext context, unsigned int *version) {
    *version = ((fixture_context_t *)context)->api_version;
    return CUDA_SUCCESS;
}

/** Model legacy cuMemAlloc, whose 32-bit pointer requires a legacy context. */
static CUresult fixture_legacy_alloc(unsigned int *pointer, unsigned int bytes) {
    if (active_context == NULL || active_context->api_version != 3010)
        return CUDA_ERROR_INVALID_CONTEXT;
    if (bytes != 4096) return CUDA_ERROR_INVALID_VALUE;
    *pointer = 0x1000;
    return CUDA_SUCCESS;
}

/** Return the configured exported hook for a procedure lookup. */
void *__dlsym_hook_section(void *handle, const char *symbol) {
    (void)handle;
    for (int i = 0; g_present[i] != NULL; i++) {
        if (strcmp(g_present[i], symbol) == 0) {
            if (callable_context_hooks && strcmp(symbol, "cuCtxCreate_v2") == 0)
                return (void *)create_current_context;
            return (void *)g_present[i]; /* identifies the winner, never called */
        }
    }
    return NULL;
}

static int check(const char *what, const char *base, const char *const *present,
                 int cudaVersion, const char *expect) {
    for (int i = 0; i < 4; i++)
        g_present[i] = (i < 3) ? present[i] : NULL;

    void *pfn = find_symbols_in_table_by_cudaversion(base, cudaVersion);
    const char *got = pfn ? (const char *)pfn : "(pass-through)";
    const char *want = expect ? expect : "(pass-through)";

    if (strcmp(got, want) != 0) {
        printf("FAIL %s %s: cudaVersion=%d resolved to %s, expected %s\n",
               base, what, cudaVersion, got, want);
        return 1;
    }
    printf("ok   %s %s: cudaVersion=%d -> %s\n", base, what, cudaVersion, got);
    return 0;
}

typedef struct {
    int cudaVersion;
    const char *expect; /* NULL: the build compiles that spelling out */
} Case;

static int check_cases(const char *base, const char *const *present,
                       const char *build, const Case *cases, int n) {
    int failures = 0;
    for (int i = 0; i < n; i++)
        failures += check(build, base, present, cases[i].cudaVersion,
                          cases[i].expect);
    return failures;
}

/* The driver writes symbolStatus for every answered lookup, so a table hit
   has to reach it too or the caller reads whatever was already there. */
#define STATUS_POISON ((CUdriverProcAddressQueryResult)0x5A5A)

static CUdriverProcAddressQueryResult *seen_status;
static int depth, loaded;
static CUresult lookup_result;
static CUdriverProcAddressQueryResult lookup_status;
static void *lookup_pointer = (void *)"native";

/** Return the configured native procedure lookup pointer and result. */
static CUresult stub_get_proc_address(const char *symbol, void **pfn, int version, cuuint64_t flags) {
    (void)symbol; (void)version; (void)flags;
    if (depth != 1) return CUDA_ERROR_UNKNOWN;
    if (lookup_result == CUDA_ERROR_NOT_INITIALIZED) return lookup_result;
    if (pfn != NULL) *pfn = lookup_pointer;
    return lookup_result;
}

/** Return the configured native procedure lookup pointer, result, and version status. */
static CUresult stub_get_proc_address_v2(const char *symbol, void **pfn,
                                         int cudaVersion, cuuint64_t flags,
                                         CUdriverProcAddressQueryResult *status) {
    (void)symbol; (void)cudaVersion; (void)flags;
    seen_status = status;
    if (depth != 1) return CUDA_ERROR_UNKNOWN;
    if (lookup_result == CUDA_ERROR_NOT_INITIALIZED) return lookup_result;
    if (pfn != NULL) *pfn = lookup_pointer;
    if (status != NULL) *status = lookup_status;
    return lookup_result;
}

static int driver_initialized;
int cuda_driver_initialized(void) { return driver_initialized; }

void driver_init_enter(void) { depth++; }
void driver_init_leave(void) { depth--; }

int cuda_driver_loaded(void) {
    if (!loaded) {
        cuda_library_entry[OVERRIDE_cuGetProcAddress].fn_ptr = stub_get_proc_address;
        cuda_library_entry[OVERRIDE_cuGetProcAddress_v2].fn_ptr = stub_get_proc_address_v2;
        loaded = 1;
    }
    return 1;
}

static int check_startup(void) {
    g_present[0] = "cuInit";
    for (int v2 = 1; v2 >= 0; --v2) {
        loaded = 0;
        cuda_library_entry[OVERRIDE_cuGetProcAddress].fn_ptr = NULL;
        cuda_library_entry[OVERRIDE_cuGetProcAddress_v2].fn_ptr = NULL;
        for (int fail = 0; fail <= 1; ++fail) {
            void *pfn = NULL;
            CUdriverProcAddressQueryResult status = STATUS_POISON;
            lookup_result = fail ? CUDA_ERROR_NOT_INITIALIZED : CUDA_SUCCESS;
            CUresult rc = v2 ? cuGetProcAddress_v2("cuInit", &pfn, 2000, 0, &status)
                             : cuGetProcAddress("cuInit", &pfn, 2000, 0);
            if (!loaded || depth || rc != lookup_result || pfn != (fail ? NULL : g_present[0]) ||
                status != (v2 && !fail ? CU_GET_PROC_ADDRESS_SUCCESS : STATUS_POISON))
                return 1;
        }
    }
    lookup_result = CUDA_SUCCESS;
    return 0;
}

/** Exercise callable entries: equal signatures alone do not preserve context semantics. */
static int check_legacy_context_creation(void) {
    typedef CUresult (CUDAAPI *create_context_fn)(CUcontext *, unsigned int, CUdevice);
    const int versions[] = {2000, 3010, 3019, 3020, 9000};
    int failures = 0;
    cuda_library_entry[OVERRIDE_cuGetProcAddress].fn_ptr = stub_get_proc_address;
    cuda_library_entry[OVERRIDE_cuGetProcAddress_v2].fn_ptr = stub_get_proc_address_v2;
    g_present[0] = "cuCtxCreate_v2";
    g_present[1] = NULL;
    callable_context_hooks = 1;
    lookup_result = CUDA_SUCCESS;
    lookup_status = CU_GET_PROC_ADDRESS_SUCCESS;
    for (int entry = 0; entry < 4; entry++) {
        for (size_t i = 0; i < sizeof(versions) / sizeof(versions[0]); i++) {
            int legacy = versions[i] < 3020;
            lookup_pointer = legacy ? (void *)create_legacy_context : (void *)create_current_context;
            void *pfn = NULL;
            CUdriverProcAddressQueryResult status = STATUS_POISON;
            CUresult result;
            if (entry == 0) result = cuGetProcAddress("cuCtxCreate", &pfn, versions[i], 0);
            else if (entry == 1) result = _cuGetProcAddress("cuCtxCreate", &pfn, versions[i], 0);
            else if (entry == 2) result = cuGetProcAddress_v2("cuCtxCreate", &pfn, versions[i], 0, &status);
            else result = _cuGetProcAddress_v2("cuCtxCreate", &pfn, versions[i], 0, &status);
            CUcontext context = NULL;
            active_context = NULL;
            unsigned int api_version = 0;
            unsigned int pointer = 0;
            CUresult allocation = CUDA_ERROR_INVALID_CONTEXT;
            if (result == CUDA_SUCCESS && pfn != NULL)
                result = ((create_context_fn)pfn)(&context, 0, 0);
            if (context != NULL) {
                fixture_context_api_version(context, &api_version);
                allocation = fixture_legacy_alloc(&pointer, 4096);
            }
            CUresult expected_allocation = legacy ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT;
            if (result != CUDA_SUCCESS || context == NULL || api_version != (legacy ? 3010u : 3020u) ||
                allocation != expected_allocation || (legacy && pointer == 0) ||
                (entry >= 2 && status != CU_GET_PROC_ADDRESS_SUCCESS)) {
                printf("FAIL context semantics: entry=%d version=%d api=%u allocation=%d\n",
                       entry, versions[i], api_version, allocation);
                failures++;
            }
        }
    }
    callable_context_hooks = 0;
    active_context = NULL;
    lookup_pointer = (void *)"native";
    return failures;
}

static int check_symbol_status(void) {
    /* A name the probe already answers, so this case turns on symbolStatus
       alone and not on the version map above. */
    static const char *const present[] = {"cuMemAlloc_v2", NULL, NULL};
    CUdriverProcAddressQueryResult status = STATUS_POISON;
    void *pfn = NULL;
    CUresult res;
    int i;

    for (i = 0; i < 4; i++) g_present[i] = (i < 3) ? present[i] : NULL;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuGetProcAddress_v2)].fn_ptr =
        (void *)stub_get_proc_address_v2;
    seen_status = NULL;

    res = _cuGetProcAddress_v2("cuMemAlloc", &pfn, 13030, 0, &status);
    if (res != CUDA_SUCCESS || pfn == NULL) {
        printf("FAIL symbolStatus: table hit returned %d pfn=%p\n", res, pfn);
        return 1;
    }
    if (seen_status != &status || status != CU_GET_PROC_ADDRESS_SUCCESS) {
        printf("FAIL symbolStatus: left unwritten on the hooked path\n");
        return 1;
    }
    /* cuMemCreate did not exist in CUDA 10.0. The driver returns success
     * with a NULL pointer, even when the optional status is omitted. */
    g_present[0] = "cuMemCreate";
    lookup_pointer = NULL;
    lookup_status = CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT;
    res = cuGetProcAddress_v2("cuMemCreate", &pfn, 10000, 0, &status);
    void *direct = pfn;
    CUresult indirect = _cuGetProcAddress_v2("cuMemCreate", &pfn, 10000, 0, NULL);
    lookup_pointer = (void *)"native";
    lookup_status = CU_GET_PROC_ADDRESS_SUCCESS;
    if (res != CUDA_SUCCESS || indirect != CUDA_SUCCESS || direct || pfn ||
        status != CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT) {
        printf("FAIL unavailable cuMemCreate: direct=%p indirect=%p\n", direct, pfn);
        return 1;
    }
    printf("ok   symbolStatus: written on the hooked path\n");
    return 0;
}

static int check_proc_address_abi(void) {
    cuda_library_entry[OVERRIDE_cuGetProcAddress].fn_ptr = stub_get_proc_address;
    cuda_library_entry[OVERRIDE_cuGetProcAddress_v2].fn_ptr = stub_get_proc_address_v2;
    g_present[0] = "cuGetProcAddress";
    g_present[1] = "cuGetProcAddress_v2";
    g_present[2] = NULL;
    int failures = 0;
    for (int entry = 0; entry < 4; entry++) {
        for (int v2 = 0; v2 <= 1; v2++) {
            int version = v2 ? 12000 : 11030;
            void *pfn = NULL;
            void *indirect = v2 ? (void *)_cuGetProcAddress_v2 : (void *)_cuGetProcAddress;
            CUdriverProcAddressQueryResult status = STATUS_POISON;
            CUresult res;
            if (entry == 0) res = cuGetProcAddress("cuGetProcAddress", &pfn, version, 0);
            else if (entry == 1) res = _cuGetProcAddress("cuGetProcAddress", &pfn, version, 0);
            else if (entry == 2) res = cuGetProcAddress_v2("cuGetProcAddress", &pfn, version, 0, &status);
            else res = _cuGetProcAddress_v2("cuGetProcAddress", &pfn, version, 0, &status);
            /* The fixture identifies public wrappers by name and indirect ones by address. */
            if (res != CUDA_SUCCESS || (pfn != indirect && pfn != g_present[v2]) ||
                (entry >= 2 && status != CU_GET_PROC_ADDRESS_SUCCESS)) {
                printf("FAIL cuGetProcAddress ABI: entry=%d version=%d\n", entry, version);
                failures++;
            }
        }
    }

    /* Explicit spelling can return CUDA_SUCCESS without an entry point. */
    void *native = lookup_pointer;
    for (int i = 0; i < 3; i++) {
        void *pfn = NULL;
        CUdriverProcAddressQueryResult status = STATUS_POISON;
        lookup_pointer = i == 2 ? native : NULL;
        lookup_status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
        CUresult res = cuGetProcAddress_v2("cuGetProcAddress_v2", &pfn, 12000, 0, i ? &status : NULL);
        if (res != CUDA_SUCCESS || pfn != lookup_pointer || (i && status != lookup_status)) {
            printf("FAIL explicit cuGetProcAddress_v2 lookup: case=%d\n", i);
            failures++;
        }
    }
    lookup_pointer = native;
    lookup_status = CU_GET_PROC_ADDRESS_SUCCESS;
    return failures;
}

/* Replaces the wrapper context.c provides in libvgpu.so, to see what it gets. */
static void *wrapped_native;
static char legacy_wrapper[] = "legacy reset wrapper";
void *primary_context_reset_legacy(void *native) {
    wrapped_native = native;
    return legacy_wrapper;
}

/** A CUDA 10.0 lookup of cuDevicePrimaryCtxReset keeps the driver's legacy
 *  entry point behind HAMi's reset cleanup, through every lookup entry. */
static int check_legacy_primary_reset(void) {
    static char native_reset[] = "native legacy reset";
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuGetProcAddress)].fn_ptr = (void *)stub_get_proc_address;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuGetProcAddress_v2)].fn_ptr =
        (void *)stub_get_proc_address_v2;
    g_present[0] = "cuDevicePrimaryCtxReset_v2";
    g_present[1] = NULL;
    for (int failure = 0; failure < 3; failure++) {
        lookup_result = failure == 1 ? CUDA_ERROR_NOT_FOUND : CUDA_SUCCESS;
        lookup_status = failure == 2 ? CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT
                                     : CU_GET_PROC_ADDRESS_SUCCESS;
        lookup_pointer = failure == 1 ? NULL : native_reset;
        for (int entry = 0; entry < 4; entry++) {
            void *pfn = NULL;
            CUdriverProcAddressQueryResult status = STATUS_POISON;
            CUresult result;
            wrapped_native = NULL;
            if (entry == 0) result = cuGetProcAddress("cuDevicePrimaryCtxReset", &pfn, 10000, 0);
            else if (entry == 1) result = _cuGetProcAddress("cuDevicePrimaryCtxReset", &pfn, 10000, 0);
            else if (entry == 2) result = cuGetProcAddress_v2("cuDevicePrimaryCtxReset", &pfn, 10000, 0, &status);
            else result = _cuGetProcAddress_v2("cuDevicePrimaryCtxReset", &pfn, 10000, 0, &status);
            /* Only a lookup that found the symbol is wrapped; status only
             * exists for the _v2 entries. */
            int found = failure == 0 || (failure == 2 && entry < 2);
            void *want = found ? (void *)legacy_wrapper : lookup_pointer;
            if (result != lookup_result || pfn != want ||
                wrapped_native != (found ? (void *)native_reset : NULL)) {
                printf("FAIL legacy primary reset: entry=%d failure=%d pfn=%p\n", entry, failure, pfn);
                return 1;
            }
        }
    }
    lookup_result = CUDA_SUCCESS;
    lookup_status = CU_GET_PROC_ADDRESS_SUCCESS;
    lookup_pointer = (void *)"native";
    puts("ok   legacy cuDevicePrimaryCtxReset keeps HAMi's reset cleanup");
    return 0;
}

/** Check per-thread graph and capture hooks across procedure lookup entry points. */
static int check_graph_stream_flags(void) {
    const char *names[] = {"cuGraphLaunch", "cuGraphUpload", "cuGraphInstantiateWithParams",
                           "cuStreamBeginCapture", "cuStreamEndCapture", "cuStreamBeginCapture_v2"};
    const char *legacy[] = {"cuGraphLaunch", "cuGraphUpload", "cuGraphInstantiateWithParams",
                            "cuStreamBeginCapture_v2", "cuStreamEndCapture", "cuStreamBeginCapture_v2"};
    const char *ptsz[] = {"cuGraphLaunch_ptsz", "cuGraphUpload_ptsz", "cuGraphInstantiateWithParams_ptsz",
                          "cuStreamBeginCapture_v2_ptsz", "cuStreamEndCapture_ptsz", "cuStreamBeginCapture_v2_ptsz"};
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuGetProcAddress)].fn_ptr = (void *)stub_get_proc_address;
    for (int i = 0; i < 6; i++) {
        g_present[0] = legacy[i]; g_present[1] = ptsz[i]; g_present[2] = NULL;
        for (int per_thread = 0; per_thread < 2; per_thread++) {
            cuuint64_t flags = per_thread ? CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM
                                          : CU_GET_PROC_ADDRESS_LEGACY_STREAM;
            const char *expected = per_thread ? ptsz[i] : legacy[i];
            for (int entry = 0; entry < 4; entry++) {
                void *pfn = NULL;
                CUdriverProcAddressQueryResult status = STATUS_POISON;
                CUresult res;
                if (entry == 0) res = cuGetProcAddress(names[i], &pfn, 13000, flags);
                else if (entry == 1) res = _cuGetProcAddress(names[i], &pfn, 13000, flags);
                else if (entry == 2) res = cuGetProcAddress_v2(names[i], &pfn, 13000, flags, &status);
                else res = _cuGetProcAddress_v2(names[i], &pfn, 13000, flags, &status);
                if (res != CUDA_SUCCESS || pfn == NULL || strcmp(pfn, expected) != 0 ||
                    (entry >= 2 && status != CU_GET_PROC_ADDRESS_SUCCESS)) {
                    printf("FAIL stream flags: %s flags=%llu entry=%d\n", names[i], flags, entry);
                    return 1;
                }
            }
        }
    }
    puts("ok   graph stream flags: legacy and per-thread lookup paths");
    return 0;
}

/** Check that graph hook lookup preserves native failures, NULL results, and version status. */
static int check_graph_lookup_failures(void) {
    const char *names[] = {"cuGraphLaunch", "cuGraphUpload", "cuGraphInstantiateWithParams",
                           "cuStreamBeginCapture", "cuStreamEndCapture"};
    const char *hooks[] = {"cuGraphLaunch_ptsz", "cuGraphUpload_ptsz", "cuGraphInstantiateWithParams_ptsz",
                           "cuStreamBeginCapture_v2_ptsz", "cuStreamEndCapture_ptsz"};
    for (int i = 0; i < 5; i++) {
        g_present[0] = hooks[i]; g_present[1] = NULL;
        for (int failure = 0; failure < 3; failure++) {
            lookup_result = failure == 0 ? CUDA_ERROR_NOT_FOUND : CUDA_SUCCESS;
            lookup_status = failure == 1 ? CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT
                                         : CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
            lookup_pointer = NULL;
            for (int entry = 0; entry < 4; entry++) {
                void *pfn = (void *)"poison";
                CUdriverProcAddressQueryResult status = STATUS_POISON;
                cuuint64_t flags = CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM;
                CUresult result;
                if (entry == 0) result = cuGetProcAddress(names[i], &pfn, 10000, flags);
                else if (entry == 1) result = _cuGetProcAddress(names[i], &pfn, 10000, flags);
                else if (entry == 2) result = cuGetProcAddress_v2(names[i], &pfn, 10000, flags, &status);
                else result = _cuGetProcAddress_v2(names[i], &pfn, 10000, flags, &status);
                if (result != lookup_result || pfn != NULL || (entry >= 2 && status != lookup_status)) {
                    printf("FAIL lookup preservation: %s entry=%d failure=%d\n", names[i], entry, failure);
                    return 1;
                }
            }
        }
    }
    lookup_result = CUDA_SUCCESS;
    lookup_status = CU_GET_PROC_ADDRESS_SUCCESS;
    lookup_pointer = (void *)"native";
    g_present[0] = "cuStreamBeginCapture_v2";
    g_present[1] = "cuStreamBeginCapture_v2_ptsz";
    g_present[2] = NULL;
    void *pfn = NULL;
    CUresult result = cuGetProcAddress("cuStreamBeginCapture", &pfn, 10000,
                                      CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM);
    if (result != CUDA_SUCCESS || pfn != lookup_pointer) {
        puts("FAIL CUDA 10.0 capture ABI passthrough");
        return 1;
    }
    g_present[0] = "cuStreamBeginCapture";
    g_present[1] = "cuStreamBeginCapture_ptsz";
    for (int pt = 0; pt < 2; pt++) for (int entry = 0; entry < 4; entry++) {
        const char *expected = g_present[pt];
        CUdriverProcAddressQueryResult status = STATUS_POISON;
        cuuint64_t flags = pt ? CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM : CU_GET_PROC_ADDRESS_LEGACY_STREAM;
        if (entry == 0) result = cuGetProcAddress("cuStreamBeginCapture", &pfn, 10000, flags);
        else if (entry == 1) result = _cuGetProcAddress("cuStreamBeginCapture", &pfn, 10000, flags);
        else if (entry == 2) result = cuGetProcAddress_v2("cuStreamBeginCapture", &pfn, 10000, flags, &status);
        else result = _cuGetProcAddress_v2("cuStreamBeginCapture", &pfn, 10000, flags, &status);
        if (result != CUDA_SUCCESS || pfn != (void *)expected ||
            (entry >= 2 && status != CU_GET_PROC_ADDRESS_SUCCESS)) {
            puts("FAIL CUDA 10.0 capture ABI selection");
            return 1;
        }
    }
    puts("ok   graph lookup failures preserve native results and pointers");
    return 0;
}

static CUresult stream_proc_result;
static CUdriverProcAddressQueryResult stream_proc_status;
static int stream_proc_pointer, stream_proc_version;
static cuuint64_t stream_proc_flags;
static const char *stream_proc_name;
static void native_marker(void) {}

/** Return the configured native lookup result and record the request. */
static CUresult stream_get_proc(const char *symbol, void **pfn, int version, cuuint64_t flags) {
    stream_proc_name = symbol; stream_proc_version = version; stream_proc_flags = flags;
    *pfn = stream_proc_result == CUDA_SUCCESS && stream_proc_pointer ? (void *)native_marker : NULL;
    return stream_proc_result;
}

/** Return the configured native lookup result and v2 symbol status. */
static CUresult stream_get_proc_v2(const char *symbol, void **pfn, int version, cuuint64_t flags,
                                   CUdriverProcAddressQueryResult *status) {
    CUresult result = stream_get_proc(symbol, pfn, version, flags);
    if (status != NULL) *status = stream_proc_status;
    if (stream_proc_status != CU_GET_PROC_ADDRESS_SUCCESS) *pfn = NULL;
    return result;
}

/** Check stream hook selection and native lookup outcomes across both APIs. */
static int check_stream_procs(void) {
    static const char *const names[][3] = {
        {"cuMemAllocAsync", "cuMemAllocAsync_ptsz"},
        {"cuMemAllocFromPoolAsync", "cuMemAllocFromPoolAsync_ptsz"},
        {"cuMemFreeAsync", "cuMemFreeAsync_ptsz"},
        {"cuMemcpyAsync", "cuMemcpyAsync_ptsz"},
        {"cuStreamSynchronize", "cuStreamSynchronize_ptsz"},
        {"cuMemcpyHtoDAsync", "cuMemcpyHtoDAsync_v2_ptsz", "cuMemcpyHtoDAsync_v2"},
        {"cuMemcpyDtoHAsync", "cuMemcpyDtoHAsync_v2_ptsz", "cuMemcpyDtoHAsync_v2"},
        {"cuMemcpyDtoDAsync", "cuMemcpyDtoDAsync_v2_ptsz", "cuMemcpyDtoDAsync_v2"},
        {"cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync_v2_ptsz", "cuMemcpyHtoDAsync_v2"},
        {"cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync_v2_ptsz", "cuMemcpyDtoHAsync_v2"},
        {"cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync_v2_ptsz", "cuMemcpyDtoDAsync_v2"},
        {"cuMemsetD8Async", "cuMemsetD8Async_ptsz", "cuMemsetD8Async"},
        {"cuMemsetD2D8Async", "cuMemsetD2D8Async_ptsz", "cuMemsetD2D8Async"},
        {"cuMemsetD16Async", "cuMemsetD16Async_ptsz", "cuMemsetD16Async"},
        {"cuMemsetD2D16Async", "cuMemsetD2D16Async_ptsz", "cuMemsetD2D16Async"},
        {"cuMemsetD32Async", "cuMemsetD32Async_ptsz", "cuMemsetD32Async"},
        {"cuMemsetD2D32Async", "cuMemsetD2D32Async_ptsz", "cuMemsetD2D32Async"},
        {"cuLaunchKernel", "cuLaunchKernel_ptsz", "cuLaunchKernel"},
        {"cuMemcpy2DAsync", "cuMemcpy2DAsync_v2_ptsz", "cuMemcpy2DAsync_v2"},
        {"cuMemcpy2DAsync_v2", "cuMemcpy2DAsync_v2_ptsz", "cuMemcpy2DAsync_v2"},
        {"cuMemcpy3DAsync", "cuMemcpy3DAsync_v2_ptsz", "cuMemcpy3DAsync_v2"},
        {"cuMemcpy3DAsync_v2", "cuMemcpy3DAsync_v2_ptsz", "cuMemcpy3DAsync_v2"},
        {"cuMemcpy3DPeerAsync", "cuMemcpy3DPeerAsync_ptsz", "cuMemcpy3DPeerAsync"},
        {"cuMemcpyPeerAsync", "cuMemcpyPeerAsync_ptsz", "cuMemcpyPeerAsync"},
        {"cuMemPrefetchAsync", "cuMemPrefetchAsync_v2_ptsz", "cuMemPrefetchAsync_v2"},
        {"cuMemPrefetchAsync_v2", "cuMemPrefetchAsync_v2_ptsz", "cuMemPrefetchAsync_v2"},
        {"cuLaunchCooperativeKernel", "cuLaunchCooperativeKernel_ptsz", "cuLaunchCooperativeKernel"},
        {"cuMemcpy", "cuMemcpy_ptds", "cuMemcpy"},
        {"cuMemcpyHtoD", "cuMemcpyHtoD_v2_ptds", "cuMemcpyHtoD_v2"},
        {"cuMemcpyHtoD_v2", "cuMemcpyHtoD_v2_ptds", "cuMemcpyHtoD_v2"},
        {"cuMemcpyDtoH", "cuMemcpyDtoH_v2_ptds", "cuMemcpyDtoH_v2"},
        {"cuMemcpyDtoH_v2", "cuMemcpyDtoH_v2_ptds", "cuMemcpyDtoH_v2"},
        {"cuMemcpyDtoD", "cuMemcpyDtoD_v2_ptds", "cuMemcpyDtoD_v2"},
        {"cuMemcpyDtoD_v2", "cuMemcpyDtoD_v2_ptds", "cuMemcpyDtoD_v2"},
        {"cuMemcpyAtoD", "cuMemcpyAtoD_v2_ptds", "cuMemcpyAtoD_v2"},
        {"cuMemcpyAtoD_v2", "cuMemcpyAtoD_v2_ptds", "cuMemcpyAtoD_v2"},
        {"cuMemcpyDtoA", "cuMemcpyDtoA_v2_ptds", "cuMemcpyDtoA_v2"},
        {"cuMemcpyDtoA_v2", "cuMemcpyDtoA_v2_ptds", "cuMemcpyDtoA_v2"},
        {"cuMemcpyPeer", "cuMemcpyPeer_ptds", "cuMemcpyPeer"},
        {"cuMemcpy2D", "cuMemcpy2D_v2_ptds", "cuMemcpy2D_v2"},
        {"cuMemcpy2D_v2", "cuMemcpy2D_v2_ptds", "cuMemcpy2D_v2"},
        {"cuMemcpy2DUnaligned", "cuMemcpy2DUnaligned_v2_ptds", "cuMemcpy2DUnaligned_v2"},
        {"cuMemcpy2DUnaligned_v2", "cuMemcpy2DUnaligned_v2_ptds", "cuMemcpy2DUnaligned_v2"},
        {"cuMemcpy3D", "cuMemcpy3D_v2_ptds", "cuMemcpy3D_v2"},
        {"cuMemcpy3D_v2", "cuMemcpy3D_v2_ptds", "cuMemcpy3D_v2"},
        {"cuMemcpy3DPeer", "cuMemcpy3DPeer_ptds", "cuMemcpy3DPeer"},
        {"cuMemsetD8", "cuMemsetD8_v2_ptds", "cuMemsetD8_v2"},
        {"cuMemsetD8_v2", "cuMemsetD8_v2_ptds", "cuMemsetD8_v2"},
        {"cuMemsetD2D8", "cuMemsetD2D8_v2_ptds", "cuMemsetD2D8_v2"},
        {"cuMemsetD2D8_v2", "cuMemsetD2D8_v2_ptds", "cuMemsetD2D8_v2"},
        {"cuMemsetD16", "cuMemsetD16_v2_ptds", "cuMemsetD16_v2"},
        {"cuMemsetD16_v2", "cuMemsetD16_v2_ptds", "cuMemsetD16_v2"},
        {"cuMemsetD2D16", "cuMemsetD2D16_v2_ptds", "cuMemsetD2D16_v2"},
        {"cuMemsetD2D16_v2", "cuMemsetD2D16_v2_ptds", "cuMemsetD2D16_v2"},
        {"cuMemsetD32", "cuMemsetD32_v2_ptds", "cuMemsetD32_v2"},
        {"cuMemsetD32_v2", "cuMemsetD32_v2_ptds", "cuMemsetD32_v2"},
        {"cuMemsetD2D32", "cuMemsetD2D32_v2_ptds", "cuMemsetD2D32_v2"},
        {"cuMemsetD2D32_v2", "cuMemsetD2D32_v2_ptds", "cuMemsetD2D32_v2"},
        {"cuLaunchKernelEx", "cuLaunchKernelEx_ptsz", "cuLaunchKernelEx"}
    };
    static const cuuint64_t flags[] = {CU_GET_PROC_ADDRESS_DEFAULT, CU_GET_PROC_ADDRESS_LEGACY_STREAM,
                                      CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM};
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuGetProcAddress)].fn_ptr = (void *)stream_get_proc;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuGetProcAddress_v2)].fn_ptr = (void *)stream_get_proc_v2;
    int failures = 0;
    size_t count = sizeof(names) / sizeof(names[0]);
    for (size_t n = 0; n < count; n++) for (int explicit_pt = 0; explicit_pt < 2; explicit_pt++)
        for (int api = 0; api < 4; api++) for (int f = 0; f < 3; f++) for (int state = 0; state < 4; state++) {
            g_present[0] = names[n][2] != NULL ? names[n][2] : names[n][0];
            g_present[1] = names[n][1]; g_present[2] = NULL;
            stream_proc_result = state == 1 ? CUDA_ERROR_NOT_FOUND : CUDA_SUCCESS;
            stream_proc_pointer = state != 2;
            stream_proc_status = state == 3 ? CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT : CU_GET_PROC_ADDRESS_SUCCESS;
            stream_proc_name = NULL;
            void *pfn = NULL;
            CUdriverProcAddressQueryResult status = STATUS_POISON;
            const char *symbol = names[n][explicit_pt];
            CUresult result;
            if (api == 0) result = cuGetProcAddress(symbol, &pfn, 13030, flags[f]);
            else if (api == 1) result = _cuGetProcAddress(symbol, &pfn, 13030, flags[f]);
            else if (api == 2) result = cuGetProcAddress_v2(symbol, &pfn, 13030, flags[f], &status);
            else result = _cuGetProcAddress_v2(symbol, &pfn, 13030, flags[f], &status);
            int available = stream_proc_result == CUDA_SUCCESS && stream_proc_pointer && (api < 2 || state != 3);
            int per_thread = explicit_pt || f == 2;
            void *expected = available ? (void *)g_present[per_thread] : NULL;
            if (result != stream_proc_result || pfn != expected || stream_proc_name != symbol ||
                stream_proc_flags != flags[f] || stream_proc_version != 13030 ||
                (api >= 2 && status != stream_proc_status)) {
                printf("FAIL stream lookup %s api=%d flags=%u state=%d\n", symbol, api,
                       (unsigned int)flags[f], state);
                failures++;
            }
        }
    return failures;
}

#include "test/graph_node_proc_fixture.h"
#include "test/graph_loader_fixture.h"
/** Preserve the original copy ABI when the requested CUDA version predates size_t counts. */
static int check_legacy_copy_abi(void) {
    static const char *const names[][3] = {
        {"cuMemcpyHtoDAsync", "cuMemcpyHtoDAsync_v2_ptsz", "cuMemcpyHtoDAsync_v2"},
        {"cuMemcpyDtoHAsync", "cuMemcpyDtoHAsync_v2_ptsz", "cuMemcpyDtoHAsync_v2"},
        {"cuMemcpyDtoDAsync", "cuMemcpyDtoDAsync_v2_ptsz", "cuMemcpyDtoDAsync_v2"},
        {"cuMemcpyAtoD", "cuMemcpyAtoD_v2_ptds", "cuMemcpyAtoD_v2"},
        {"cuMemcpyDtoA", "cuMemcpyDtoA_v2_ptds", "cuMemcpyDtoA_v2"}
    };
    lookup_result = CUDA_SUCCESS; lookup_status = CU_GET_PROC_ADDRESS_SUCCESS;
    lookup_pointer = (void *)"native";
    cuda_library_entry[OVERRIDE_cuGetProcAddress].fn_ptr = stub_get_proc_address;
    cuda_library_entry[OVERRIDE_cuGetProcAddress_v2].fn_ptr = stub_get_proc_address_v2;
    for (size_t n = 0; n < sizeof(names) / sizeof(names[0]); n++) {
        g_present[0] = names[n][2]; g_present[1] = names[n][1]; g_present[2] = NULL;
        void *pfn = NULL;
        if (cuGetProcAddress(names[n][0], &pfn, 3000, 0) != CUDA_SUCCESS || pfn != lookup_pointer) return 1;
    }
    return 0;
}

static int check_unavailable_context_proc(const char *name) {
    static const struct {
        CUresult result;
        CUdriverProcAddressQueryResult status;
    } cases[] = {
        {CUDA_SUCCESS, CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND},
        {CUDA_SUCCESS, CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT},
        {CUDA_ERROR_NOT_FOUND, CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND},
        {CUDA_ERROR_INVALID_VALUE, CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT}
    };
    int failures = 0;
    lookup_pointer = NULL;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        lookup_result = cases[i].result;
        lookup_status = cases[i].status;
        for (int api = 0; api < 4; api++) {
            void *p = (void *)"sentinel";
            CUdriverProcAddressQueryResult status = STATUS_POISON;
            CUresult r;
            if (api == 0) r = cuGetProcAddress(name, &p, 13000, 0);
            else if (api == 1) r = _cuGetProcAddress(name, &p, 13000, 0);
            else if (api == 2) r = cuGetProcAddress_v2(name, &p, 13000, 0, &status);
            else r = _cuGetProcAddress_v2(name, &p, 13000, 0, &status);
            if (r != lookup_result || p != NULL || (api >= 2 && status != lookup_status)) {
                printf("FAIL unavailable %s api=%d case=%zu result=%d status=%d p=%p\n",
                       name, api, i, r, status, p);
                failures++;
            }
        }
    }
    lookup_result = CUDA_SUCCESS;
    lookup_status = CU_GET_PROC_ADDRESS_SUCCESS;
    lookup_pointer = (void *)"native";
    return failures;
}

static int check_context_procs(void) {
    const char *names[][2] = {
        {"cuCtxGetDevice", "cuCtxGetDevice_v2"},
        {"cuCtxSynchronize", "cuCtxSynchronize_v2"}
    };
    const int versions[] = {2000, 12090, 13000, 13030};
    cuda_library_entry[OVERRIDE_cuGetProcAddress].fn_ptr = stub_get_proc_address;
    cuda_library_entry[OVERRIDE_cuGetProcAddress_v2].fn_ptr = stub_get_proc_address_v2;
    lookup_result = CUDA_SUCCESS;
    lookup_status = CU_GET_PROC_ADDRESS_SUCCESS;
    for (size_t n = 0; n < 2; n++) {
        g_present[0] = names[n][0];
        g_present[1] = names[n][1];
        g_present[2] = NULL;
        for (int v2 = 0; v2 <= 1; v2++) {
            for (size_t i = 0; i < sizeof(versions) / sizeof(versions[0]); i++) {
                int version = versions[i];
                void *p = NULL;
                CUdriverProcAddressQueryResult status = STATUS_POISON;
                lookup_pointer = (void *)"native";
                CUresult r = v2 ? _cuGetProcAddress_v2(names[n][0], &p, version, 0, &status)
                                : _cuGetProcAddress(names[n][0], &p, version, 0);
                if (r != CUDA_SUCCESS || p != g_present[version >= 13000] ||
                    (v2 && status != CU_GET_PROC_ADDRESS_SUCCESS)) {
                    printf("FAIL %s version=%d resolver_v2=%d\n", names[n][0], version, v2);
                    return 1;
                }
            }
            lookup_pointer = NULL;
            void *p = NULL;
            CUresult r = v2 ? _cuGetProcAddress_v2(names[n][0], &p, 13000, 0, NULL)
                            : _cuGetProcAddress(names[n][0], &p, 13000, 0);
            if (r != CUDA_SUCCESS || p != NULL) return 1;
        }
        if (check_unavailable_context_proc(names[n][0]) ||
            check_unavailable_context_proc(names[n][1])) return 1;
    }
    return 0;
}

/** Run CUDA version mapping and graph procedure lookup regressions. */
int main(void) {
    if (check_startup()) {
        puts("FAIL cold procedure lookup");
        return 1;
    }
    /* cuCtxCreate keeps the native legacy entry before 3020, then selects
       _v2, _v3 from 11040 and _v4 from 12050. All context hooks remain in
       CUDA 13 builds; only the older advice and prefetch hooks are absent. */
    static const char *const ctx12[] = {"cuCtxCreate_v2", "cuCtxCreate_v3",
                                        "cuCtxCreate_v4"};
    static const char *const ctx13[] = {"cuCtxCreate_v2", "cuCtxCreate_v3",
                                        "cuCtxCreate_v4"};
    static const char *const advise12[] = {"cuMemAdvise", "cuMemAdvise_v2", NULL};
    static const char *const advise13[] = {"cuMemAdvise_v2", NULL, NULL};
    static const char *const prefetch12[] = {"cuMemPrefetchAsync",
                                             "cuMemPrefetchAsync_v2", NULL};
    static const char *const prefetch13[] = {"cuMemPrefetchAsync_v2", NULL, NULL};

    static const Case ctx_on12[] = {
        {10000, "cuCtxCreate_v2"}, {11039, "cuCtxCreate_v2"},
        {11040, "cuCtxCreate_v3"}, {12049, "cuCtxCreate_v3"},
        {12050, "cuCtxCreate_v4"}, {12090, "cuCtxCreate_v4"},
        {13030, "cuCtxCreate_v4"}};
    static const Case ctx_on13[] = {
        {11039, "cuCtxCreate_v2"}, {11040, "cuCtxCreate_v3"}, {12049, "cuCtxCreate_v3"},
        {12050, "cuCtxCreate_v4"}, {12090, "cuCtxCreate_v4"},
        {13030, "cuCtxCreate_v4"}};
    static const Case advise_on12[] = {
        {10000, "cuMemAdvise"}, {12019, "cuMemAdvise"},
        {12020, "cuMemAdvise_v2"}, {12090, "cuMemAdvise_v2"},
        {13030, "cuMemAdvise_v2"}};
    static const Case advise_on13[] = {
        {12019, NULL}, {12020, "cuMemAdvise_v2"}, {13030, "cuMemAdvise_v2"}};
    static const Case prefetch_on12[] = {
        {10000, "cuMemPrefetchAsync"}, {12019, "cuMemPrefetchAsync"},
        {12020, "cuMemPrefetchAsync_v2"}, {12090, "cuMemPrefetchAsync_v2"},
        {13030, "cuMemPrefetchAsync_v2"}};
    static const Case prefetch_on13[] = {
        {12019, NULL}, {12020, "cuMemPrefetchAsync_v2"},
        {13030, "cuMemPrefetchAsync_v2"}};

    int failures = 0;
    /* Legacy cuCtxCreate has the same arguments as _v2, but creates a
       different context API version. Preserve the native entry below 3020. */
    failures += check("legacy context", "cuCtxCreate", ctx12, 2000, NULL);
    failures += check("legacy context", "cuCtxCreate", ctx12, 3010, NULL);
    failures += check("legacy context", "cuCtxCreate", ctx13, 3019, NULL);
    failures += check("legacy typedef", "cuCtxCreate", ctx12, 3020, "cuCtxCreate_v2");
    failures += check("legacy typedef", "cuCtxCreate", ctx12, 9000, "cuCtxCreate_v2");
    failures += check("legacy typedef", "cuMemAdvise", advise12, 8000, "cuMemAdvise");
    failures += check("legacy typedef", "cuMemAdvise", advise12, 9000, "cuMemAdvise");
    failures += check("legacy typedef, cuda13 build", "cuMemAdvise", advise13, 8000, NULL);
    failures += check("legacy typedef, cuda13 build", "cuCtxCreate", ctx13, 3020, "cuCtxCreate_v2");
    failures += check("exact name", "cuMemAdvise_v2", advise13, 12020, "cuMemAdvise_v2");
    failures += check_cases("cuCtxCreate", ctx12, "cuda12 build", ctx_on12, 7);
    failures += check_cases("cuCtxCreate", ctx13, "cuda13 build", ctx_on13, 6);
    failures += check_cases("cuMemAdvise", advise12, "cuda12 build", advise_on12, 5);
    failures += check_cases("cuMemAdvise", advise13, "cuda13 build", advise_on13, 3);
    failures += check_cases("cuMemPrefetchAsync", prefetch12, "cuda12 build",
                            prefetch_on12, 5);
    failures += check_cases("cuMemPrefetchAsync", prefetch13, "cuda13 build",
                            prefetch_on13, 3);
    const char *enabled[] = {"cuGraphNodeSetEnabled", NULL, NULL};
    failures += check("graph node toggle", "cuGraphNodeSetEnabled", enabled, 12000, "cuGraphNodeSetEnabled");
    /* The driver answers cuGraphInstantiate with _v2 from 11000, also on CUDA 12 and 13. */
    const char *instantiate[] = {"cuGraphInstantiate", "cuGraphInstantiate_v2", NULL};
    static const Case instantiate_on[] = {
        {10000, "cuGraphInstantiate"}, {10999, "cuGraphInstantiate"},
        {11000, "cuGraphInstantiate_v2"}, {12000, "cuGraphInstantiate_v2"},
        {13000, "cuGraphInstantiate_v2"}};
    failures += check_cases("cuGraphInstantiate", instantiate, "graph instantiate", instantiate_on, 5);
    failures += check_symbol_status();
    failures += check_proc_address_abi();
    failures += check_graph_stream_flags();
    failures += check_graph_lookup_failures();
    failures += check_legacy_primary_reset();
    failures += check_stream_procs();
    failures += check_legacy_copy_abi();
    failures += check_graph_node_procs();
    failures += check_graph_pool_procs();

    failures += check_context_procs();
    /* After cuInit a hook table hit no longer asks the driver. */
    driver_initialized = 1;
    failures += check_context_procs();
    driver_initialized = 0;
    failures += check_legacy_context_creation();
    failures += check_graph_loader_abi();

    if (failures) {
        printf("%d version map check(s) failed\n", failures);
        return 1;
    }
    printf("all version map checks passed\n");
    return 0;
}
