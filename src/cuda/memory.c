#include <dirent.h>
#include <inttypes.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#include "allocator/allocator.h"
#include "include/libcuda_hook.h"
#include "include/libvgpu.h"
#include "include/memory_limit.h"
#include "multiprocess/multiprocess_utilization_watcher.h"

extern int pidfound;

int check_oom() {
//    return 0;
    CUdevice dev;
    CHECK_DRV_API(cuCtxGetDevice(&dev));
    memory_op_enter();
    int ret = oom_check(dev, 0);
    memory_op_leave();
    return ret;
}

typedef struct array_allocation_struct {
    const void *handle;  /* A CUarray or a CUmipmappedArray. */
    CUcontext ctx;       /* The context that owns it, and its generation. */
    cuuint64_t ctx_id;
    CUdevice device;
    size_t bytes;
    struct array_allocation_struct *next;
} array_allocation_t;

static array_allocation_t *array_allocations;
static pthread_mutex_t array_allocations_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t array_allocations_atfork_once = PTHREAD_ONCE_INIT;
static CUcontext array_primary_ctx[CUDA_DEVICE_MAX_COUNT];
static cuuint64_t array_primary_ctx_id[CUDA_DEVICE_MAX_COUNT];

/*
 * A forked child cannot use the parent's arrays, and the lock may have been
 * held by a thread that does not exist in the child. Drop the inherited
 * entries without refunds: they are charged to the parent's process slot.
 */
static void reset_array_allocations_after_fork(void) {
    array_allocations_mutex = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    while (array_allocations != NULL) {
        array_allocation_t *next = array_allocations->next;
        free(array_allocations);
        array_allocations = next;
    }
    memset(array_primary_ctx, 0, sizeof(array_primary_ctx));
    memset(array_primary_ctx_id, 0, sizeof(array_primary_ctx_id));
}

static void register_array_allocations_atfork(void) {
    pthread_atfork(NULL, NULL, reset_array_allocations_after_fork);
}

static void lock_array_allocations(void) {
    pthread_once(&array_allocations_atfork_once, register_array_allocations_atfork);
    pthread_mutex_lock(&array_allocations_mutex);
}

static CUresult checked_array_multiply(size_t *value, size_t multiplier) {
    if (multiplier != 0 && *value > SIZE_MAX / multiplier) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *value *= multiplier;
    return CUDA_SUCCESS;
}

/*
 * Sizes an array the way the driver lays it out. Leaves *bytes at 0 for a
 * descriptor that cannot be sized here (planar or packed video formats,
 * channel counts the driver rejects, or no width or descriptor), which leaves
 * the size to driver_array_bytes.
 */
static CUresult array_alloc_bytes(CUarray_format format, unsigned int channels,
                                  size_t width, size_t height, size_t depth,
                                  size_t *bytes) {
    size_t element = 0;
    size_t block = 0;
    unsigned int block_channels = 0;
    size_t result;
    CUresult res;

    *bytes = 0;
    /* The driver rejects other counts, so let it report the error. */
    int channels_valid = channels == 1 || channels == 2 || channels == 4;
    switch (format) {
    case CU_AD_FORMAT_UNSIGNED_INT8:
    case CU_AD_FORMAT_SIGNED_INT8:
        element = 1;
        break;
    case CU_AD_FORMAT_UNSIGNED_INT16:
    case CU_AD_FORMAT_SIGNED_INT16:
    case CU_AD_FORMAT_HALF:
        element = 2;
        break;
    case CU_AD_FORMAT_UNSIGNED_INT32:
    case CU_AD_FORMAT_SIGNED_INT32:
    case CU_AD_FORMAT_FLOAT:
        element = 4;
        break;
#if CUDA_VERSION >= 11050
    /* Normalized formats carry their channel count in the format. */
    case CU_AD_FORMAT_UNORM_INT8X1:
    case CU_AD_FORMAT_SNORM_INT8X1:
        channels = 1;
        element = 1;
        break;
    case CU_AD_FORMAT_UNORM_INT8X2:
    case CU_AD_FORMAT_SNORM_INT8X2:
    case CU_AD_FORMAT_UNORM_INT16X1:
    case CU_AD_FORMAT_SNORM_INT16X1:
        channels = 1;
        element = 2;
        break;
    case CU_AD_FORMAT_UNORM_INT8X4:
    case CU_AD_FORMAT_SNORM_INT8X4:
    case CU_AD_FORMAT_UNORM_INT16X2:
    case CU_AD_FORMAT_SNORM_INT16X2:
        channels = 1;
        element = 4;
        break;
    case CU_AD_FORMAT_UNORM_INT16X4:
    case CU_AD_FORMAT_SNORM_INT16X4:
        channels = 1;
        element = 8;
        break;
    /* Block-compressed formats store 4x4 texel blocks. */
    /* Each block format also fixes its channel count. */
    case CU_AD_FORMAT_BC1_UNORM:
    case CU_AD_FORMAT_BC1_UNORM_SRGB:
        block = 8;
        block_channels = 4;
        break;
    case CU_AD_FORMAT_BC4_UNORM:
    case CU_AD_FORMAT_BC4_SNORM:
        block = 8;
        block_channels = 1;
        break;
    case CU_AD_FORMAT_BC2_UNORM:
    case CU_AD_FORMAT_BC2_UNORM_SRGB:
    case CU_AD_FORMAT_BC3_UNORM:
    case CU_AD_FORMAT_BC3_UNORM_SRGB:
    case CU_AD_FORMAT_BC7_UNORM:
    case CU_AD_FORMAT_BC7_UNORM_SRGB:
        block = 16;
        block_channels = 4;
        break;
    case CU_AD_FORMAT_BC5_UNORM:
    case CU_AD_FORMAT_BC5_SNORM:
        block = 16;
        block_channels = 2;
        break;
    case CU_AD_FORMAT_BC6H_UF16:
    case CU_AD_FORMAT_BC6H_SF16:
        block = 16;
        block_channels = 3;
        break;
#endif
    default:
        return CUDA_SUCCESS;
    }
    if (width == 0) {
        return CUDA_SUCCESS;
    }
    height = height == 0 ? 1 : height;
    depth = depth == 0 ? 1 : depth;
    if (block != 0) {
        if (channels != block_channels) {
            return CUDA_SUCCESS;
        }
        width = width / 4 + (width % 4 != 0);
        height = height / 4 + (height % 4 != 0);
        result = block;
    } else {
        if (!channels_valid) {
            return CUDA_SUCCESS;
        }
        result = element;
        if ((res = checked_array_multiply(&result, channels)) != CUDA_SUCCESS) {
            return res;
        }
    }
    if ((res = checked_array_multiply(&result, width)) != CUDA_SUCCESS ||
        (res = checked_array_multiply(&result, height)) != CUDA_SUCCESS ||
        (res = checked_array_multiply(&result, depth)) != CUDA_SUCCESS) {
        return res;
    }
    *bytes = result;
    return CUDA_SUCCESS;
}

static CUresult compute_array_alloc_bytes_checked(const CUDA_ARRAY_DESCRIPTOR *desc,
                                                  size_t *bytes) {
    if (desc == NULL) {
        *bytes = 0;
        return CUDA_SUCCESS;
    }
    return array_alloc_bytes(desc->Format, desc->NumChannels, desc->Width,
                             desc->Height, 1, bytes);
}

static CUresult compute_3d_array_alloc_bytes_checked(const CUDA_ARRAY3D_DESCRIPTOR *desc,
                                                     size_t *bytes) {
    *bytes = 0;
    if (desc == NULL) {
        return CUDA_SUCCESS;
    }
#ifdef CUDA_ARRAY3D_SPARSE
    /* Sparse arrays get no backing memory until it is mapped. */
    if (desc->Flags & CUDA_ARRAY3D_SPARSE) {
        return CUDA_SUCCESS;
    }
#endif
#ifdef CUDA_ARRAY3D_DEFERRED_MAPPING
    if (desc->Flags & CUDA_ARRAY3D_DEFERRED_MAPPING) {
        return CUDA_SUCCESS;
    }
#endif
    return array_alloc_bytes(desc->Format, desc->NumChannels, desc->Width,
                             desc->Height, desc->Depth, bytes);
}

/*
 * Sums every mip level, each half the size of the one before it. Layered and
 * cubemap arrays keep their layer count (Depth) on every level. Leaves *bytes
 * at 0 when the array cannot be sized here, like array_alloc_bytes.
 */
static CUresult compute_mipmapped_array_alloc_bytes_checked(const CUDA_ARRAY3D_DESCRIPTOR *desc,
                                                            unsigned int levels,
                                                            size_t *bytes) {
    size_t width, height, depth, level_bytes, largest, total = 0;
    unsigned int full_levels;
    int keep_depth;
    CUresult res;

    *bytes = 0;
    if (desc == NULL) {
        return CUDA_SUCCESS;
    }
#ifdef CUDA_ARRAY3D_SPARSE
    if (desc->Flags & CUDA_ARRAY3D_SPARSE) {
        return CUDA_SUCCESS;
    }
#endif
#ifdef CUDA_ARRAY3D_DEFERRED_MAPPING
    if (desc->Flags & CUDA_ARRAY3D_DEFERRED_MAPPING) {
        return CUDA_SUCCESS;
    }
#endif
    keep_depth = (desc->Flags & (CUDA_ARRAY3D_LAYERED | CUDA_ARRAY3D_CUBEMAP)) != 0;
    width = desc->Width;
    height = desc->Height;
    depth = desc->Depth;
    /*
     * The driver clamps the level count to [1, 1 + floor(log2(largest
     * dimension))], where layers do not count as a dimension.
     */
    largest = width > height ? width : height;
    if (!keep_depth && depth > largest) {
        largest = depth;
    }
    for (full_levels = 1; largest > 1; largest /= 2) {
        full_levels++;
    }
    if (levels == 0) {
        levels = 1;
    } else if (levels > full_levels) {
        levels = full_levels;
    }
    for (unsigned int level = 0; level < levels; level++) {
        res = array_alloc_bytes(desc->Format, desc->NumChannels, width, height, depth,
                                &level_bytes);
        if (res != CUDA_SUCCESS) {
            return res;
        }
        if (level_bytes == 0) {
            return CUDA_SUCCESS;
        }
        if (total > SIZE_MAX - level_bytes) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        total += level_bytes;
        width = width > 1 ? width / 2 : 1;
        height = height > 1 ? height / 2 : height;
        if (!keep_depth) {
            depth = depth > 1 ? depth / 2 : depth;
        }
    }
    *bytes = total;
    return CUDA_SUCCESS;
}

/*
 * What an array of one alignment unit takes. The driver lays it out in tiles
 * 64 bytes wide: rows round up to 64 bytes, and the row count up to a tile
 * height of 16 rows, growing to the next power of two up to 128 rows for
 * taller arrays, and 3D depth up to a power of two up to 32. Measured on an
 * RTX 4050 (a 64 x 64 RGBA8 array takes 16 KiB, 1 x 1024 float 32 KiB) and
 * matching an RTX 3090 (16 KiB and 64 KiB); the 16-row minimum covers the
 * larger of the two. A block-compressed format stores 4 x 4 texel blocks, so
 * its rows are block rows (a 128 x 128 BC7 array takes 16 KiB on both). 0 if
 * the array cannot be sized here.
 */
static size_t array_tile_bytes(const CUDA_ARRAY3D_DESCRIPTOR *desc, size_t tile_rows) {
    size_t row = 0;
    size_t plane = 0;
    size_t height = desc->Height == 0 ? 1 : desc->Height;
    size_t depth = desc->Depth == 0 ? 1 : desc->Depth;
    size_t tile_depth = 1;

    if (height > (1u << 20) || depth > (1u << 20) ||
        array_alloc_bytes(desc->Format, desc->NumChannels, desc->Width, 1, 1, &row) !=
            CUDA_SUCCESS || row == 0 || row > (1u << 20) ||
        array_alloc_bytes(desc->Format, desc->NumChannels, desc->Width, height, 1, &plane) !=
            CUDA_SUCCESS || plane == 0) {
        return 0;
    }
    /* Rows of storage: one per texel row, or per block row of 4 texel rows. */
    height = plane / row;
    while (tile_rows < height && tile_rows < 128) {
        tile_rows *= 2;
    }
    int layers = 0;  /* layered and cubemap arrays tile each layer alone */

#ifdef CUDA_ARRAY3D_LAYERED
    layers = (desc->Flags & (CUDA_ARRAY3D_LAYERED | CUDA_ARRAY3D_CUBEMAP)) != 0;
#endif
    while (!layers && tile_depth < depth && tile_depth < 32) {
        tile_depth *= 2;
    }
    row = (row + 63) / 64 * 64;
    height = (height + tile_rows - 1) / tile_rows * tile_rows;
    depth = (depth + tile_depth - 1) / tile_depth * tile_depth;
    return row * height * depth;
}

static size_t small_array_tile_bytes(const CUDA_ARRAY3D_DESCRIPTOR *desc) {
    return array_tile_bytes(desc, 16);
}

/*
 * What a mipmapped array of one alignment unit takes. Each level is tiled as
 * above but with tiles from 8 rows, the levels of a layer together round up
 * to 2 KiB, and a chain over 8 KiB takes one more 2 KiB. Measured on an
 * RTX 4050 over 60 2D, 3D, 1D, layered, cubemap and block-compressed chains
 * (a 32 x 32 RGBA8 chain of 6 levels takes 8 KiB, as on an RTX 3090): never
 * below the measured size, and at most 6 KiB above it. The level count is
 * clamped as in compute_mipmapped_array_alloc_bytes_checked. 0 if the array
 * cannot be sized here.
 */
static size_t small_mipmap_tile_bytes(const CUDA_ARRAY3D_DESCRIPTOR *desc,
                                      unsigned int levels) {
    CUDA_ARRAY3D_DESCRIPTOR level = *desc;
    size_t layers = 1;
    size_t largest = desc->Width > desc->Height ? desc->Width : desc->Height;
    size_t total = 0;
    unsigned int full_levels;

    if ((desc->Flags & (CUDA_ARRAY3D_LAYERED | CUDA_ARRAY3D_CUBEMAP)) != 0) {
        layers = desc->Depth == 0 ? 1 : desc->Depth;
        level.Depth = 0;
    } else if (desc->Depth > largest) {
        largest = desc->Depth;
    }
    level.Flags = 0;
    for (full_levels = 1; largest > 1; largest /= 2) {
        full_levels++;
    }
    if (levels == 0) {
        levels = 1;
    } else if (levels > full_levels) {
        levels = full_levels;
    }
    if (layers > 4096) {
        return 0;
    }
    for (unsigned int i = 0; i < levels; i++) {
        size_t bytes = array_tile_bytes(&level, 8);

        if (bytes == 0 || bytes > ((size_t)1 << 30)) {
            return 0;
        }
        total += bytes;
        level.Width = level.Width > 1 ? level.Width / 2 : 1;
        level.Height = level.Height > 1 ? level.Height / 2 : level.Height;
        level.Depth = level.Depth > 1 ? level.Depth / 2 : level.Depth;
    }
    total = (total + 2047) / 2048 * 2048 * layers;
    if (total > 8192) {
        total += 2048;
    }
    return total;
}

/*
 * The driver stores an array in a tiled layout padded well past its texels:
 * a 1 x 16384 float array takes 1 MiB, not 64 KiB. It reports that size only
 * for arrays created with CUDA_ARRAY3D_DEFERRED_MAPPING, which get no memory
 * until mapped, so this sizes such a twin of the array and raises *bytes to
 * the driver's size. *bytes stays as computed when the twin cannot be made,
 * for example on a driver or device without deferred mapping.
 *
 * It is the only size for a format array_alloc_bytes does not know, such as
 * NV12, and leaves *bytes at 0 for a descriptor the driver rejects.
 *
 * The size is given in whole alignment units (64 KiB), and an array larger
 * than one unit takes about that. An array the driver sizes at one unit is
 * packed with others into far less, so it is charged small_array_tile_bytes
 * (small_mipmap_tile_bytes for a mipmapped array) instead, never more than
 * the unit.
 */
static void driver_array_bytes(const CUDA_ARRAY3D_DESCRIPTOR *desc, int mipmapped,
                               unsigned int levels, size_t *bytes) {
#if defined(CUDA_ARRAY3D_DEFERRED_MAPPING) && CUDA_VERSION >= 11060
    CUDA_ARRAY3D_DESCRIPTOR twin;
    CUDA_ARRAY_MEMORY_REQUIREMENTS req;
    CUdevice device;
    CUresult res;

    /* Neither kind gets memory of its own when it is created. */
    if (desc == NULL ||
        (desc->Flags & (CUDA_ARRAY3D_DEFERRED_MAPPING | CUDA_ARRAY3D_SPARSE)) != 0) {
        return;
    }
    if (mipmapped ? CUDA_FIND_ENTRY(cuda_library_entry, cuMipmappedArrayGetMemoryRequirements) == NULL
                  : CUDA_FIND_ENTRY(cuda_library_entry, cuArrayGetMemoryRequirements) == NULL) {
        return;
    }
    if (cuCtxGetDevice(&device) != CUDA_SUCCESS) {
        return;
    }
    twin = *desc;
    twin.Flags |= CUDA_ARRAY3D_DEFERRED_MAPPING;
    memset(&req, 0, sizeof(req));
    if (mipmapped) {
        CUmipmappedArray handle;

        if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuMipmappedArrayCreate, &handle, &twin,
                               levels) != CUDA_SUCCESS) {
            return;
        }
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMipmappedArrayGetMemoryRequirements,
                                 &req, handle, device);
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuMipmappedArrayDestroy, handle);
    } else {
        CUarray handle;

        if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuArray3DCreate_v2, &handle,
                               &twin) != CUDA_SUCCESS) {
            return;
        }
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuArrayGetMemoryRequirements, &req,
                                 handle, device);
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuArrayDestroy, handle);
    }
    if (res != CUDA_SUCCESS) {
        return;
    }
    if (req.alignment != 0 && req.size <= req.alignment) {
        size_t tiles = mipmapped ? small_mipmap_tile_bytes(desc, levels)
                                 : small_array_tile_bytes(desc);
        if (tiles != 0 && tiles < req.size) {
            req.size = tiles;
        }
    }
    if (req.size > *bytes) {
        *bytes = req.size;
    }
#else
    (void)desc;
    (void)mipmapped;
    (void)levels;
    (void)bytes;
#endif
}

/* The 3D descriptor of a 2D array, for driver_array_bytes. */
static CUDA_ARRAY3D_DESCRIPTOR array_3d_descriptor(const CUDA_ARRAY_DESCRIPTOR *desc) {
    CUDA_ARRAY3D_DESCRIPTOR d;

    memset(&d, 0, sizeof(d));
    d.Width = desc->Width;
    d.Height = desc->Height;
    d.Format = desc->Format;
    d.NumChannels = desc->NumChannels;
    return d;
}

/*
 * Reserves an array's bytes before the driver allocates it. On success the
 * memory-op gate stays held, like add_chunk, so a usage sample never sees the
 * reservation without the allocation; finish_array_allocation releases it.
 */
static CUresult begin_array_allocation(size_t bytes, array_allocation_t **allocation) {
    array_allocation_t *new_allocation;
    CUdevice device;
    CUresult res;

    /* Arrays take whole pages like other allocations. */
    bytes = device_alloc_charge(bytes);
    memory_op_enter();
    res = cuCtxGetDevice(&device);
    if (res != CUDA_SUCCESS) {
        memory_op_leave();
        return res;
    }
    new_allocation = calloc(1, sizeof(*new_allocation));
    if (new_allocation == NULL) {
        memory_op_leave();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    if (reserve_device_memory(device, bytes) != 0) {
        free(new_allocation);
        memory_op_leave();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    new_allocation->device = device;
    new_allocation->bytes = bytes;
    if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetCurrent, &new_allocation->ctx) == CUDA_SUCCESS &&
        new_allocation->ctx != NULL) {
        new_allocation->ctx_id = graph_context_id(new_allocation->ctx);
        memory_owner_context(&new_allocation->ctx, &new_allocation->ctx_id);
    }
    *allocation = new_allocation;
    return CUDA_SUCCESS;
}

/* Tracks a created array, or refunds a failed one, then leaves the gate. */
static CUresult finish_array_allocation(CUresult res, array_allocation_t *allocation,
                                        const void *handle) {
    if (res == CUDA_SUCCESS) {
        lock_array_allocations();
        allocation->handle = handle;
        allocation->next = array_allocations;
        array_allocations = allocation;
        pthread_mutex_unlock(&array_allocations_mutex);
    } else {
        release_device_memory(allocation->device, allocation->bytes);
        free(allocation);
    }
    memory_op_leave();
    return res;
}

static int remove_array_allocation(const void *handle, CUdevice *device, size_t *bytes) {
    array_allocation_t **current = &array_allocations;

    while (*current != NULL) {
        if ((*current)->handle == handle) {
            array_allocation_t *allocation = *current;

            *current = allocation->next;
            *device = allocation->device;
            *bytes = allocation->bytes;
            free(allocation);
            return 1;
        }
        current = &(*current)->next;
    }
    return 0;
}

/*
 * Called with the gate and the registry lock held across the driver destroy,
 * so a handle the driver reuses at once cannot be tracked before this one is
 * removed. Refunds the array only when the driver destroyed it.
 */
static void forget_array_allocation(CUresult res, const void *handle) {
    size_t bytes;
    CUdevice device;
    int found;

    found = res == CUDA_SUCCESS && remove_array_allocation(handle, &device, &bytes);
    pthread_mutex_unlock(&array_allocations_mutex);
    if (found) {
        release_device_memory(device, bytes);
    }
    memory_op_leave();
}

/*
 * CUDA frees a context's arrays when the context is destroyed, so refund the
 * ones that context created. Called only after a successful teardown.
 */
void array_context_destroyed(CUcontext ctx, cuuint64_t id) {
    array_allocation_t *detached = NULL;
    array_allocation_t **current;

    if (ctx == NULL) {
        return;
    }
    memory_op_enter();
    lock_array_allocations();
    current = &array_allocations;
    while (*current != NULL) {
        array_allocation_t *allocation = *current;

        if (allocation->ctx == ctx && allocation->ctx_id == id) {
            *current = allocation->next;
            allocation->next = detached;
            detached = allocation;
        } else {
            current = &allocation->next;
        }
    }
    pthread_mutex_unlock(&array_allocations_mutex);
    while (detached != NULL) {
        array_allocation_t *next = detached->next;

        release_device_memory(detached->device, detached->bytes);
        free(detached);
        detached = next;
    }
    memory_op_leave();
}

/* Remembers a device's primary context, whose teardown has no handle. */
void array_primary_context(CUdevice dev, CUcontext ctx) {
    cuuint64_t id;

    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        return;
    }
    id = graph_context_id(ctx);
    lock_array_allocations();
    array_primary_ctx[dev] = ctx;
    array_primary_ctx_id[dev] = id;
    pthread_mutex_unlock(&array_allocations_mutex);
}

/* A final release or a reset destroys the primary context and its arrays. */
void array_primary_context_released(CUdevice dev, int reset) {
    CUcontext ctx;
    cuuint64_t id;

    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        return;
    }
    lock_array_allocations();
    ctx = array_primary_ctx[dev];
    id = array_primary_ctx_id[dev];
    if (!reset) {
        array_primary_ctx[dev] = NULL;
        array_primary_ctx_id[dev] = 0;
    }
    pthread_mutex_unlock(&array_allocations_mutex);
    array_context_destroyed(ctx, id);
    if (reset && ctx != NULL) {
        /* The handle survives a reset; record its new generation. */
        array_primary_context(dev, ctx);
    }
}

CUresult cuArray3DCreate_v2(CUarray *arr, const CUDA_ARRAY3D_DESCRIPTOR *desc) {
    array_allocation_t *allocation;
    size_t bytes;
    CUresult res;

    LOG_DEBUG("cuArray3DCreate_v2");
    res = compute_3d_array_alloc_bytes_checked(desc, &bytes);
    if (res != CUDA_SUCCESS) {
        return res;
    }
    ENSURE_RUNNING();
    if (arr != NULL) {
        driver_array_bytes(desc, 0, 0, &bytes);
    }
    if (bytes == 0 || arr == NULL) {
        return CUDA_OVERRIDE_CALL(cuda_library_entry, cuArray3DCreate_v2, arr, desc);
    }
    res = begin_array_allocation(bytes, &allocation);
    if (res != CUDA_SUCCESS) {
        return res;
    }
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuArray3DCreate_v2, arr, desc);
    return finish_array_allocation(res, allocation, res == CUDA_SUCCESS ? *arr : NULL);
}


CUresult cuArrayCreate_v2(CUarray *arr, const CUDA_ARRAY_DESCRIPTOR *desc) {
    array_allocation_t *allocation;
    CUDA_ARRAY3D_DESCRIPTOR desc3d;
    size_t bytes;
    CUresult res;

    LOG_DEBUG("cuArrayCreate_v2");
    res = compute_array_alloc_bytes_checked(desc, &bytes);
    if (res != CUDA_SUCCESS) {
        return res;
    }
    ENSURE_RUNNING();
    if (arr != NULL && desc != NULL) {
        desc3d = array_3d_descriptor(desc);
        driver_array_bytes(&desc3d, 0, 0, &bytes);
    }
    if (bytes == 0 || arr == NULL) {
        return CUDA_OVERRIDE_CALL(cuda_library_entry, cuArrayCreate_v2, arr, desc);
    }
    res = begin_array_allocation(bytes, &allocation);
    if (res != CUDA_SUCCESS) {
        return res;
    }
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuArrayCreate_v2, arr, desc);
    return finish_array_allocation(res, allocation, res == CUDA_SUCCESS ? *arr : NULL);
}


CUresult cuArrayDestroy(CUarray arr) {
    CUresult res;

    LOG_DEBUG("cuArrayDestroy");
    memory_op_enter();
    lock_array_allocations();
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuArrayDestroy, arr);
    forget_array_allocation(res, arr);
    return res;
}

CUresult cuMemoryAllocate(CUdeviceptr* dptr, size_t bytesize, void* data) {
    CUresult res;
    res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemAlloc_v2,dptr,bytesize);
    return res;
}

CUresult cuMemAlloc_v2(CUdeviceptr* dptr, size_t bytesize) {
    LOG_INFO("into cuMemAllocing_v2 dptr=%p bytesize=%ld",dptr,bytesize);
    ENSURE_RUNNING();
    CUresult res = allocate_raw(dptr,bytesize);
    if (res!=CUDA_SUCCESS)
        return res;
    LOG_INFO("res=%d, cuMemAlloc_v2 success dptr=%p bytesize=%lu",0,(void *)*dptr,bytesize);
    return CUDA_SUCCESS;
}

/* Pinned host memory (cuMemAllocHost, cuMemHostAlloc, cuMemHostRegister)
 * lives in host RAM and is not charged to the device memory limit, so these
 * calls are not refused when the device is over it. */
CUresult cuMemAllocHost_v2(void** hptr, size_t bytesize) {
    LOG_DEBUG("cuMemAllocHost_v2 hptr=%p bytesize=%ld",hptr,bytesize);
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemAllocHost_v2, hptr, bytesize);
}

static void rollback_device_alloc(const char *operation, CUdevice dev, CUdeviceptr dptr, size_t bytes) {
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemFree_v2) == NULL) {
        LOG_WARN("%s rollback: cuMemFree_v2 unavailable, keeping %zu bytes charged", operation, bytes);
        return;
    }
    CUresult free_res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemFree_v2, dptr);
    if (free_res == CUDA_SUCCESS) {
        release_device_memory(dev, bytes);
    } else {
        LOG_WARN("%s rollback: cuMemFree_v2 failed (res=%d), keeping %zu bytes charged",
                 operation, free_res, bytes);
    }
}

CUresult cuMemAllocManaged(CUdeviceptr* dptr, size_t bytesize, unsigned int flags) {
    LOG_DEBUG("cuMemAllocManaged dptr=%p bytesize=%ld",dptr,bytesize);
    ENSURE_RUNNING();
    CUdevice dev;
    CHECK_DRV_API(cuCtxGetDevice(&dev));
    memory_op_enter();
    if (reserve_device_memory(dev, bytesize) != 0) {
        memory_op_leave();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemAllocManaged, dptr, bytesize, flags);
    if (res == CUDA_SUCCESS) {
        if (add_context_chunk_only(*dptr, bytesize, dev) != 0) {
            rollback_device_alloc(__func__, dev, *dptr, bytesize);
            memory_op_leave();
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    } else {
        release_device_memory(dev, bytesize);
    }
    memory_op_leave();
    return res;
}

CUresult cuMemAllocPitch_v2(CUdeviceptr* dptr, size_t* pPitch, size_t WidthInBytes,
                                      size_t Height, unsigned int ElementSizeBytes) {
    LOG_DEBUG("cuMemAllocPitch_v2 dptr=%p (%ld,%ld)",dptr,WidthInBytes,Height);
    ENSURE_RUNNING();
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemAllocPitch_v2) == NULL) {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    if (dptr == NULL || pPitch == NULL) {
        return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemAllocPitch_v2,
            dptr, pPitch, WidthInBytes, Height, ElementSizeBytes);
    }
    CUdevice dev;
    CHECK_DRV_API(cuCtxGetDevice(&dev));
    size_t bytesize = 0;
    if (ElementSizeBytes != 0 && WidthInBytes != 0 && Height != 0) {
        size_t blocks = ((WidthInBytes - 1) / ElementSizeBytes) + 1;
        if (blocks > SIZE_MAX / ElementSizeBytes) {
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        size_t guess_pitch = blocks * ElementSizeBytes;
        if (guess_pitch > SIZE_MAX / Height) {
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        bytesize = device_alloc_charge(guess_pitch * Height);
    }
    size_t actual;
    memory_op_enter();
    if (reserve_device_memory(dev, bytesize) != 0) {
        memory_op_leave();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemAllocPitch_v2,
        dptr, pPitch, WidthInBytes, Height, ElementSizeBytes);
    if (res != CUDA_SUCCESS) {
        release_device_memory(dev, bytesize);
        memory_op_leave();
        return res;
    }
    /* Driver pitch may exceed guess_pitch due to alignment; account for real size. */
    if (Height != 0 && *pPitch > SIZE_MAX / Height) {
        rollback_device_alloc(__func__, dev, *dptr, bytesize);
        memory_op_leave();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    actual = device_alloc_charge(*pPitch * Height);
    if (actual > bytesize) {
        if (reserve_device_memory(dev, actual - bytesize) != 0) {
            rollback_device_alloc(__func__, dev, *dptr, bytesize);
            memory_op_leave();
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    } else if (actual < bytesize) {
        release_device_memory(dev, bytesize - actual);
    }
    if (add_context_chunk_only(*dptr, actual, dev) != 0) {
        rollback_device_alloc(__func__, dev, *dptr, actual);
        memory_op_leave();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    memory_op_leave();
    return CUDA_SUCCESS;
}

CUresult cuMemFree_v2(CUdeviceptr dptr) {
    LOG_DEBUG("cuMemFree_v2 dptr=%llx",dptr);
    if (dptr == 0) {  // NULL
        return CUDA_SUCCESS;
    }
    module_graph_enter_whole_load();
    memory_op_enter();
    CUresult res = free_raw(dptr);
    memory_op_leave();
    module_graph_leave();
    LOG_INFO("after free_raw dptr=%p res=%d",(void *)dptr,res);
    return res;
}


CUresult cuMemFreeHost(void* hptr) {
    LOG_DEBUG("cuMemFreeHost_v2 hptr=%p",hptr);
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemFreeHost, hptr);
    return res;
}

CUresult cuMemHostAlloc(void** hptr, size_t bytesize, unsigned int flags) {
    LOG_DEBUG("cuMemHostAlloc hptr=%p bytesize=%lu",hptr,bytesize);
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemHostAlloc, hptr, bytesize, flags);
}


CUresult cuMemHostRegister_v2(void* hptr, size_t bytesize, unsigned int flags) {
    // TODO: process flags properly
    LOG_DEBUG("cuMemHostRegister_v2 hptr=%p bytesize=%ld",hptr,bytesize);
    ENSURE_RUNNING();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemHostRegister_v2, hptr, bytesize, flags);
    LOG_DEBUG("cuMemHostRegister_v2 returned :%d(%p:%ld)",res,hptr,bytesize);
    return res;
}


CUresult cuMemHostUnregister(void* hptr) {
    LOG_DEBUG("cuMemHostUnregister hptr=%p",hptr);
    ENSURE_RUNNING();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemHostUnregister, hptr);
    return res;
}


CUresult cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount ){
    LOG_DEBUG("cuMemcpy dst=%llx src=%llx count=%lu",dst,src,ByteCount);
    ENSURE_RUNNING();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemcpy,dst,src,ByteCount);
    return res;
}

CUresult cuPointerGetAttribute ( void* data, CUpointer_attribute attribute, CUdeviceptr ptr ){
    LOG_DEBUG("cuPointGetAttribute data=%p attribute=%d ptr=%llx", data, (int)attribute,ptr);
    ENSURE_RUNNING();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuPointerGetAttribute,data,attribute,ptr);
    return res;
}

CUresult cuPointerGetAttributes ( unsigned int  numAttributes, CUpointer_attribute* attributes, void** data, CUdeviceptr ptr ) {
    LOG_DEBUG("cuPointGetAttribute data=%p ptr=%llx", data, ptr);
    ENSURE_RUNNING();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuPointerGetAttributes,numAttributes,attributes,data,ptr);
    if (res != CUDA_SUCCESS) {
        return res;
    }
    int cur=0;
    for (cur=0;cur<numAttributes;cur++){
        if (attributes[cur]==CU_POINTER_ATTRIBUTE_MEMORY_TYPE){
            int j = check_memory_type(ptr);
            LOG_DEBUG("check result = %d %d",j,*(int *)(data[cur]));
        }
    }
    return res;
}

CUresult cuPointerSetAttribute ( const void* value, CUpointer_attribute attribute, CUdeviceptr ptr ){
    LOG_DEBUG("cuPointSetAttribute value=%p attribute=%d ptr=%llx", value, (int)attribute, ptr);
    ENSURE_RUNNING();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuPointerSetAttribute,value,attribute,ptr);
    return res;
}


CUresult cuIpcCloseMemHandle(CUdeviceptr dptr){
    LOG_DEBUG("cuIpcCloseMemHandle dptr=%llx",dptr);
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuIpcCloseMemHandle,dptr);
}

CUresult cuIpcGetMemHandle(CUipcMemHandle* pHandle, CUdeviceptr dptr) {
    LOG_MSG("cuIpcGetMemHandle dptr=%llx", dptr);
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuIpcGetMemHandle,pHandle,dptr);
}

CUresult cuIpcOpenMemHandle_v2 ( CUdeviceptr* pdptr, CUipcMemHandle handle, unsigned int  Flags ){
    LOG_DEBUG("cuIpcGetMemHandle dptr=%p",pdptr);
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuIpcOpenMemHandle_v2,pdptr,handle,Flags);
}


CUresult cuMemGetAddressRange_v2( CUdeviceptr* pbase, size_t* psize, CUdeviceptr dptr ){
    //TODO: Translate back
    LOG_DEBUG("cuMemGetAddressRange_v2,dptr=%llx",dptr);
    ENSURE_RUNNING();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemGetAddressRange_v2,pbase,psize,dptr);
    return res;
}

CUresult cuMemcpyAsync ( CUdeviceptr dst, CUdeviceptr src, size_t ByteCount, CUstream hStream ){
    LOG_DEBUG("cuMemcpyAsync,dst=%llx src=%llx count=%lu",dst,src,ByteCount);
    ENSURE_RUNNING();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemcpyAsync,dst,src,ByteCount,hStream);
    return res; 
}

CUresult cuMemcpyAtoD_v2( CUdeviceptr dstDevice, CUarray srcArray, size_t srcOffset, size_t ByteCount ){
    LOG_DEBUG("cuMemcpyAtoD_v2,dst=%llx count=%lu",dstDevice,ByteCount);
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemcpyAtoD_v2,dstDevice,srcArray,srcOffset,ByteCount);
}

CUresult cuMemcpyDtoA_v2 ( CUarray dstArray, size_t dstOffset, CUdeviceptr srcDevice, size_t ByteCount ){
    LOG_DEBUG("cuMemcpyDtoA_v2,src=%llx count=%lu",srcDevice,ByteCount);
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemcpyDtoA_v2,dstArray,dstOffset,srcDevice,ByteCount);
}

CUresult cuMemcpyDtoD_v2 ( CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount ){
    LOG_DEBUG("cuMemcpyDtoD_v2,dst=%llx src=%llx count=%lu",dstDevice,srcDevice,ByteCount);
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemcpyDtoD_v2,dstDevice,srcDevice,ByteCount);
}

CUresult cuMemcpyDtoDAsync_v2( CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream ){
    LOG_DEBUG("cuMemcpyDtoDAsync_v2,dst=%llx src=%llx count=%lu",dstDevice,srcDevice,ByteCount);
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemcpyDtoDAsync_v2,dstDevice,srcDevice,ByteCount,hStream);
}

CUresult cuMemcpyDtoH_v2(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    // TODO: compute bytesize
    LOG_DEBUG("cuMemcpyDtoH_v2,dst=%p src=%llx count=%lu",dstHost,srcDevice,ByteCount);
    ENSURE_RUNNING();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemcpyDtoH_v2, dstHost, srcDevice, ByteCount);
    return res;
}

CUresult cuMemcpyDtoHAsync_v2 ( void* dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream ){
    LOG_DEBUG("cuMemcpyDtoHAsync_v2,dst=%p src=%llx count=%lu",dstHost,srcDevice,ByteCount);
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemcpyDtoHAsync_v2,dstHost,srcDevice,ByteCount,hStream); 
}


CUresult cuMemcpyHtoD_v2(CUdeviceptr srcDevice, const void* dstHost, size_t ByteCount) {
    // TODO: compute bytesize
    LOG_DEBUG("cuMemcpyHtoD_v2,srcDevice=%llx dstHost=%p count=%lu",srcDevice,dstHost,ByteCount);
    ENSURE_RUNNING();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemcpyHtoD_v2, srcDevice, dstHost, ByteCount);
    return res;
}

CUresult cuMemcpyHtoDAsync_v2( CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount, CUstream hStream ){
    LOG_DEBUG("cuMemcpyHtoDAsync_v2,dst=%llx src=%p count=%lu",dstDevice,srcHost,ByteCount);
    ENSURE_RUNNING();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemcpyHtoDAsync_v2,dstDevice,srcHost,ByteCount,hStream);
    return res;
}


CUresult cuMemcpyPeer(CUdeviceptr dstDevice, CUcontext dstContext, CUdeviceptr srcDevice, CUcontext srcContext, size_t ByteCount) {
    LOG_DEBUG("cuMemcpyPeer dstDevice=%llx srcDevice=%llx",dstDevice,srcDevice);
    ENSURE_RUNNING();
    CUresult res=CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemcpyPeer,dstDevice,dstContext,srcDevice,srcContext,ByteCount);
    return res;
}

CUresult cuMemcpyPeerAsync ( CUdeviceptr dstDevice, CUcontext dstContext, CUdeviceptr srcDevice, CUcontext srcContext, size_t ByteCount, CUstream hStream){
    LOG_DEBUG("into cuMemcpyPeerAsync dstDevice=%llx srcDevice=%llx",dstDevice,srcDevice);
    ENSURE_RUNNING();
    CUresult res=CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemcpyPeerAsync,dstDevice,dstContext,srcDevice,srcContext,ByteCount,hStream);
    return res;
}

CUresult cuMemsetD16_v2 ( CUdeviceptr dstDevice, unsigned short us, size_t N ){
    ENSURE_RUNNING();
    CUresult res=CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemsetD16_v2,dstDevice,us,N);
    return res;
}

CUresult cuMemsetD16Async ( CUdeviceptr dstDevice, unsigned short us, size_t N, CUstream hStream ){
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemsetD16Async,dstDevice,us,N,hStream);
}

CUresult cuMemsetD2D16_v2 ( CUdeviceptr dstDevice, size_t dstPitch, unsigned short us, size_t Width, size_t Height ){
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemsetD2D16_v2,dstDevice,dstPitch,us,Width,Height);
}

CUresult cuMemsetD2D16Async (CUdeviceptr dstDevice, size_t dstPitch, unsigned short us, size_t Width, size_t Height, CUstream hStream ){
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemsetD2D16Async,dstDevice,dstPitch,us,Width,Height,hStream);
}

CUresult cuMemsetD2D32_v2 ( CUdeviceptr dstDevice, size_t dstPitch, unsigned int  ui, size_t Width, size_t Height ){
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemsetD2D32_v2,dstDevice,dstPitch,ui,Width,Height);
}


CUresult cuMemsetD2D32Async ( CUdeviceptr dstDevice, size_t dstPitch, unsigned int  ui, size_t Width, size_t Height, CUstream hStream ){
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemsetD2D32Async,dstDevice,dstPitch,ui,Width,Height,hStream);
}

CUresult cuMemsetD2D8_v2 ( CUdeviceptr dstDevice, size_t dstPitch, unsigned char  uc, size_t Width, size_t Height ){
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemsetD2D8_v2,dstDevice,dstPitch,uc,Width,Height);
}

CUresult cuMemsetD2D8Async ( CUdeviceptr dstDevice, size_t dstPitch, unsigned char  uc, size_t Width, size_t Height, CUstream hStream ){
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemsetD2D8Async,dstDevice,dstPitch,uc,Width,Height,hStream);
}

CUresult cuMemsetD32_v2 ( CUdeviceptr dstDevice, unsigned int  ui, size_t N ){
    ENSURE_RUNNING();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemsetD32_v2,dstDevice,ui,N);
    return res;
}

CUresult cuMemsetD32Async ( CUdeviceptr dstDevice, unsigned int  ui, size_t N, CUstream hStream ){
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemsetD32Async,dstDevice,ui,N,hStream);
}   


CUresult cuMemsetD8_v2 ( CUdeviceptr dstDevice, unsigned char  uc, size_t N ){
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemsetD8_v2,dstDevice,uc,N);
}

CUresult cuMemsetD8Async ( CUdeviceptr dstDevice, unsigned char  uc, size_t N, CUstream hStream ){
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemsetD8Async,dstDevice,uc,N,hStream);
}

#if CUDA_VERSION < 13000
CUresult cuMemAdvise( CUdeviceptr devPtr, size_t count, CUmem_advise advice, CUdevice device ){
    LOG_DEBUG("cuMemAdvise devPtr=%llx count=%lx",devPtr,count);
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemAdvise,devPtr,count,advice,device);
}
#endif

/* On CUDA 13+, cuda.h #defines cuMemAdvise as cuMemAdvise_v2 with a new CUmemLocation
   parameter. The old CUdevice wrapper above would conflict, so it is excluded.
   On CUDA 12 and below, both symbols exist separately and this is the explicit v2 wrapper. */
CUresult cuMemAdvise_v2(CUdeviceptr devPtr, size_t count, CUmem_advise advice, CUmemLocation location) {
    LOG_DEBUG("cuMemAdvise_v2 devPtr=%llx count=%lx", devPtr, count);
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemAdvise_v2) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    ENSURE_RUNNING();
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemAdvise_v2, devPtr, count, advice, location);
}

#ifdef HOOK_MEMINFO_ENABLE
CUresult cuMemGetInfo_v2(size_t* free, size_t* total) {
    CUdevice dev;
    size_t drv_free = 0, drv_total = 0, out_free, out_total;
    LOG_DEBUG("cuMemGetInfo_v2");
    ENSURE_INITIALIZED();
    ensure_hostpid();
    CHECK_DRV_API(cuCtxGetDevice(&dev));
    size_t usage = get_current_device_memory_usage(cuda_to_nvml_map(dev));
    size_t limit = get_current_device_memory_limit(dev);
    /* libnvoptix calls this with free=NULL, which the driver accepts, so read
       into locals and write back only what the caller asked for. */
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemGetInfo_v2,
                                      &drv_free, &drv_total);
    if (res != CUDA_SUCCESS) {
        return res;
    }

    out_total = (limit == 0 || limit > drv_total) ? drv_total : limit;
    if (usage > out_total) {
        LOG_WARN("CUDA meminfo: usage %lu exceeds total %lu, clamping", usage, out_total);
    }
    out_free = (usage < out_total) ? out_total - usage : 0;
    LOG_INFO("cuMemGetInfo_v2 drv_free=%ld drv_total=%ld free=%ld total=%ld limit=%ld usage=%ld",
        drv_free, drv_total, out_free, out_total, limit, usage);

    if (free != NULL) {
        *free = out_free;
    }
    if (total != NULL) {
        *total = out_total;
    }
    return CUDA_SUCCESS;
}
#endif

CUresult cuMipmappedArrayCreate(CUmipmappedArray* pHandle,
                                const CUDA_ARRAY3D_DESCRIPTOR* pMipmappedArrayDesc,
                                unsigned int numMipmapLevels) {
    array_allocation_t *allocation;
    size_t bytes;
    CUresult res;

    LOG_DEBUG("cuMipmappedArrayCreate\n");
    res = compute_mipmapped_array_alloc_bytes_checked(pMipmappedArrayDesc, numMipmapLevels,
                                                      &bytes);
    if (res != CUDA_SUCCESS) {
        return res;
    }
    ENSURE_RUNNING();
    if (pHandle != NULL) {
        driver_array_bytes(pMipmappedArrayDesc, 1, numMipmapLevels, &bytes);
    }
    if (bytes == 0 || pHandle == NULL) {
        /* Cannot be sized here: keep the old after-the-fact check. */
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMipmappedArrayCreate, pHandle,
                                 pMipmappedArrayDesc, numMipmapLevels);
        if (res == CUDA_SUCCESS && check_oom()) {
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuMipmappedArrayDestroy, *pHandle);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        return res;
    }
    res = begin_array_allocation(bytes, &allocation);
    if (res != CUDA_SUCCESS) {
        return res;
    }
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMipmappedArrayCreate, pHandle,
                             pMipmappedArrayDesc, numMipmapLevels);
    return finish_array_allocation(res, allocation, res == CUDA_SUCCESS ? *pHandle : NULL);
}

CUresult cuMipmappedArrayDestroy(CUmipmappedArray hMipmappedArray) {
    CUresult res;

    LOG_DEBUG("cuMipmappedArrayDestroy\n");
    memory_op_enter();
    lock_array_allocations();
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMipmappedArrayDestroy, hMipmappedArray);
    forget_array_allocation(res, hMipmappedArray);
    return res;
}

/* Capture records work for submit_graph() to account for on replay.
 * Only the limiter needs a known host PID, not the last kernel timestamp. */
static int prepare_kernel_launch(CUstream stream) {
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuStreamGetCaptureInfo_v3) != NULL ||
        CUDA_FIND_ENTRY(cuda_library_entry, cuStreamGetCaptureInfo_v2) != NULL) {
        CUstreamCaptureStatus cap;
        cuuint64_t id;
        CUgraph graph;
        if (graph_capture_info(stream, &cap, &id, &graph) == CUDA_SUCCESS &&
            cap != CU_STREAM_CAPTURE_STATUS_NONE) {
            return 0;
        }
    }
    pre_launch_kernel();
    return pidfound == 1;
}

/* A CUDA 12+ runtime launches a library kernel by passing its CUkernel as the
 * CUfunction, and with lazy loading the first such launch in a context is
 * where the driver places the kernel's library (see module_kernel_first_use). */
typedef struct {
    CUfunction f;
    unsigned int gx, gy, gz, bx, by, bz, shared;
    CUstream stream;
    void **params;
    void **extra;
} launch_kernel_args_t;

static CUresult launch_kernel_native(void *arg) {
    launch_kernel_args_t *a = (launch_kernel_args_t *)arg;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuLaunchKernel, a->f, a->gx, a->gy, a->gz,
                              a->bx, a->by, a->bz, a->shared, a->stream, a->params, a->extra);
}

static CUresult launch_cooperative_native(void *arg) {
    launch_kernel_args_t *a = (launch_kernel_args_t *)arg;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuLaunchCooperativeKernel, a->f, a->gx, a->gy,
                              a->gz, a->bx, a->by, a->bz, a->shared, a->stream, a->params);
}

typedef struct {
    const CUlaunchConfig *config;
    CUfunction f;
    void **params;
    void **extra;
} launch_kernel_ex_args_t;


static CUresult launch_kernel_ex_native(void *arg) {
    launch_kernel_ex_args_t *a = (launch_kernel_ex_args_t *)arg;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuLaunchKernelEx, a->config, a->f, a->params,
                              a->extra);
}

CUresult cuLaunchKernel ( CUfunction f, unsigned int  gridDimX, unsigned int  gridDimY, unsigned int  gridDimZ, unsigned int  blockDimX, unsigned int  blockDimY, unsigned int  blockDimZ, unsigned int  sharedMemBytes, CUstream hStream, void** kernelParams, void** extra ){
    ENSURE_RUNNING();
    if (prepare_kernel_launch(hStream)) {
        rate_limiter((int64_t)gridDimX * gridDimY * gridDimZ,
                   (int64_t)blockDimX * blockDimY * blockDimZ, hStream);
    }
    launch_stack_raise_t raise;
    launch_geometry_t geo = {{gridDimX, gridDimY, gridDimZ}, {blockDimX, blockDimY, blockDimZ},
                             sharedMemBytes, 0, NULL, 0};
    CUresult lmem = launch_reserve_local_memory(f, hStream, &geo, &raise);
    if (lmem != CUDA_SUCCESS) {
        return lmem;
    }
    launch_kernel_args_t args = {f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY,
                                 blockDimZ, sharedMemBytes, hStream, kernelParams, extra};
    return launch_finish_local_memory(
        &raise, module_kernel_first_use(f, hStream, launch_kernel_native, &args));
}

CUresult cuLaunchKernelEx(const CUlaunchConfig *config, CUfunction f, void **kernelParams, void **extra) {
    ENSURE_RUNNING();
    if (config == NULL) {
        if (CUDA_FIND_ENTRY(cuda_library_entry, cuLaunchKernelEx) == NULL) {
            return CUDA_ERROR_NOT_SUPPORTED;
        }
        return CUDA_OVERRIDE_CALL(cuda_library_entry, cuLaunchKernelEx, config, f, kernelParams, extra);
    }
    if (prepare_kernel_launch(config->hStream)) {
        rate_limiter((int64_t)config->gridDimX * config->gridDimY * config->gridDimZ,
                   (int64_t)config->blockDimX * config->blockDimY * config->blockDimZ, config->hStream);
    }
    launch_stack_raise_t raise;
    launch_geometry_t geo = {{config->gridDimX, config->gridDimY, config->gridDimZ},
                             {config->blockDimX, config->blockDimY, config->blockDimZ},
                             config->sharedMemBytes, 0, config->attrs, config->numAttrs};
    CUresult lmem = launch_reserve_local_memory(f, config->hStream, &geo, &raise);
    if (lmem != CUDA_SUCCESS) {
        return lmem;
    }
    launch_kernel_ex_args_t args = {config, f, kernelParams, extra};
    return launch_finish_local_memory(
        &raise, module_kernel_first_use(f, config->hStream, launch_kernel_ex_native, &args));
}

CUresult cuLaunchCooperativeKernel ( CUfunction f, unsigned int  gridDimX, unsigned int  gridDimY, unsigned int  gridDimZ, unsigned int  blockDimX, unsigned int  blockDimY, unsigned int  blockDimZ, unsigned int  sharedMemBytes, CUstream hStream, void** kernelParams ){
    ENSURE_RUNNING();
    if (prepare_kernel_launch(hStream)) {
        rate_limiter((int64_t)gridDimX * gridDimY * gridDimZ,
                   (int64_t)blockDimX * blockDimY * blockDimZ, hStream);
    }
    launch_stack_raise_t raise;
    launch_geometry_t geo = {{gridDimX, gridDimY, gridDimZ}, {blockDimX, blockDimY, blockDimZ},
                             sharedMemBytes, 1, NULL, 0};
    CUresult lmem = launch_reserve_local_memory(f, hStream, &geo, &raise);
    if (lmem != CUDA_SUCCESS) {
        return lmem;
    }
    launch_kernel_args_t args = {f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY,
                                 blockDimZ, sharedMemBytes, hStream, kernelParams, NULL};
    return launch_finish_local_memory(
        &raise, module_kernel_first_use(f, hStream, launch_cooperative_native, &args));
}

CUresult cuMemoryFree(CUdeviceptr dptr) {
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemFree_v2,dptr);
    return res;
}

CUresult cuMemAddressReserve(CUdeviceptr* ptr, size_t size,
    size_t alignment, CUdeviceptr addr, unsigned long long flags ) {
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,
        cuMemAddressReserve, ptr, size, alignment, addr, flags);
    if (res == CUDA_SUCCESS && ptr != NULL) {
        LOG_INFO("cuMemAddressReserve:%lx %llx", size, *ptr);
    }
    return res;
}

CUresult cuMemCreate ( CUmemGenericAllocationHandle* handle, size_t size, const CUmemAllocationProp* prop, unsigned long long flags ) {
    if (prop == NULL || handle == NULL) {
        LOG_INFO("cuMemCreate:%zu:null", size);
        ENSURE_RUNNING();
        if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemCreate) == NULL) {
            return CUDA_ERROR_NOT_SUPPORTED;
        }
        return CUDA_OVERRIDE_CALL(cuda_library_entry,
            cuMemCreate, handle, size, prop, flags);
    }
    ENSURE_RUNNING();
    /*
     * cuMemCreate allocates physical memory on the target device regardless of
     * which context is current on the calling thread. Skip device accounting
     * for non-device locations or out-of-range ordinals (including -1, which
     * oom_check treats as the current context device) so native driver
     * validation is preserved.
     */
    CUdevice dev = 0;
    int do_oom_check = 0;
    if (prop->location.type == CU_MEM_LOCATION_TYPE_DEVICE) {
        dev = prop->location.id;
        do_oom_check = (dev >= 0 && dev < CUDA_DEVICE_MAX_COUNT);
        LOG_INFO("cuMemCreate:%lld:%d", size, dev);
#if CUDA_VERSION >= 13040
    } else if (prop->location.type == CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN) {
        dev = prop->location.localized.deviceId;
        do_oom_check = (dev >= 0 && dev < CUDA_DEVICE_MAX_COUNT);
        LOG_INFO("cuMemCreate:%lld:%d", size, dev);
#endif
    } else {
        LOG_INFO("cuMemCreate:%lld:%d", size, prop->location.id);
    }
    if (do_oom_check &&
        CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGetCount) != NULL) {
        int count = 0;
        CUresult valid = CUDA_OVERRIDE_CALL(cuda_library_entry,
            cuDeviceGetCount, &count);
        if (valid != CUDA_SUCCESS) {
            return valid;
        }
        if (dev >= count) {
            do_oom_check = 0;
        }
    }
#if CUDA_VERSION >= 13040
    if (do_oom_check &&
        prop->location.type == CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN &&
        CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGetAttribute) != NULL) {
        int domain_count = 0;
        CUresult valid = CUDA_OVERRIDE_CALL(cuda_library_entry,
            cuDeviceGetAttribute, &domain_count,
            CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT, dev);
        if (valid != CUDA_SUCCESS) {
            return valid;
        }
        if (domain_count <= 0 ||
            (int)prop->location.localized.localityDomainId >= domain_count) {
            do_oom_check = 0;
        }
    }
#endif
    vmm_handle_entry *pending = NULL;
    if (do_oom_check) {
        memory_op_enter();
        if (reserve_device_memory(dev, size) != 0) {
            memory_op_leave();
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        /* Once CUDA creates the handle, publishing it must not need memory. */
        pending = vmm_create_begin(size, dev);
        if (pending == NULL) {
            release_device_memory(dev, size);
            memory_op_leave();
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,
        cuMemCreate, handle, size, prop, flags);
    if (pending != NULL) {
        vmm_create_end(pending, res == CUDA_SUCCESS ? handle : NULL);
        memory_op_leave();
    }
    return res;
}

CUresult cuMemRelease(CUmemGenericAllocationHandle handle) {
    LOG_INFO("cuMemRelease:%llx", handle);
    memory_op_enter();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemRelease, handle);
    if (res == CUDA_SUCCESS) {
        vmm_handle_released(handle);
    }
    memory_op_leave();
    return res;
}

CUresult cuMemMap( CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle, unsigned long long flags ) {
    LOG_INFO("cuMemMap:%lld(%llx,%llx)", size, ptr, offset);
    memory_op_enter();
    vmm_map_entry *m = NULL;
    if (vmm_map_begin(handle, &m) != 0) {
        memory_op_leave();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemMap,ptr,size,offset,handle,flags);
    vmm_map_end(m, ptr, res == CUDA_SUCCESS);
    memory_op_leave();
    return res;
}

CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
    LOG_INFO("cuMemUnmap:%lld(%llx)", size, ptr);
    memory_op_enter();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemUnmap, ptr, size);
    if (res == CUDA_SUCCESS) {
        vmm_unmapped(ptr, size);
    }
    memory_op_leave();
    return res;
}

CUresult cuMemRetainAllocationHandle(CUmemGenericAllocationHandle *handle, void *addr) {
    LOG_INFO("cuMemRetainAllocationHandle:%p", addr);
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemRetainAllocationHandle, handle, addr);
    if (res == CUDA_SUCCESS) {
        vmm_handle_retained(*handle);
    }
    return res;
}

CUresult cuMemExportToShareableHandle(void *osHandle, CUmemGenericAllocationHandle handle,
                                        CUmemAllocationHandleType type, unsigned long long flags) {
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemExportToShareableHandle) == NULL)
        return CUDA_ERROR_NOT_SUPPORTED;
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemExportToShareableHandle,
                                      osHandle, handle, type, flags);
    if (res == CUDA_SUCCESS && osHandle != NULL && type == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)
        vmm_handle_exported(handle, *(int *)osHandle);
    return res;
}

CUresult cuMemImportFromShareableHandle(CUmemGenericAllocationHandle *handle,
                                         void *osHandle, CUmemAllocationHandleType type) {
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemImportFromShareableHandle) == NULL)
        return CUDA_ERROR_NOT_SUPPORTED;
    vmm_handle_entry *pending = NULL;
    memory_op_enter();
    if (handle != NULL && type == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR &&
        vmm_import_begin((int)(intptr_t)osHandle, &pending) != 0) {
        memory_op_leave();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemImportFromShareableHandle,
                                      handle, osHandle, type);
    if (pending != NULL)
        vmm_import_end(pending, res == CUDA_SUCCESS ? *handle : 0, res == CUDA_SUCCESS);
    memory_op_leave();
    return res;
}

CUresult cuMemAllocAsync(CUdeviceptr *dptr, size_t bytesize, CUstream hStream) {
    LOG_DEBUG("cuMemAllocAsync:%ld",bytesize);
    return allocate_async_raw(dptr,bytesize,hStream);
}

CUresult cuMemFreeAsync(CUdeviceptr dptr, CUstream hStream) {
    LOG_DEBUG("cuMemFreeAsync dptr=%llx",dptr);
    if (dptr == 0) {  // NULL
        return CUDA_SUCCESS;
    }
    CUresult res = free_raw_async(dptr,hStream);
    LOG_DEBUG("after free_raw_async dptr=%p res=%d",(void *)dptr,res);
    return res;
}

/** Return 1 and the device when a graph pool location puts memory on a GPU. */
static int graph_alloc_device(const CUmemLocation *loc, CUdevice *dev) {
    if (loc->type == CU_MEM_LOCATION_TYPE_DEVICE) {
        *dev = loc->id;
        return 1;
    }
#if CUDA_VERSION >= 13040
    /* Also GPU memory, but the device is in localized.deviceId, not id. */
    if (loc->type == CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN) {
        *dev = loc->localized.deviceId;
        return 1;
    }
#endif
    return 0;
}

/* cuGraphClone remains untracked. */
/** Reserve graph bookkeeping and quota before recording an allocation node. */
CUresult cuGraphAddMemAllocNode(CUgraphNode *phGraphNode, CUgraph hGraph,
        const CUgraphNode *dependencies, size_t numDependencies,
        CUDA_MEM_ALLOC_NODE_PARAMS *nodeParams) {
    LOG_DEBUG("cuGraphAddMemAllocNode");
    CUdevice dev = 0;
    int charge = nodeParams != NULL &&
        graph_alloc_device(&nodeParams->poolProps.location, &dev);
    size_t size = charge ? nodeParams->bytesize : 0;
    graph_charge_entry *entry = NULL;
    if (charge) {
        module_graph_enter();
        cuuint64_t id = graph_capture_id_of(hGraph);
        CUresult res = graph_alloc_begin(hGraph, dev, size, id, id != 0, &entry);
        if (res != CUDA_SUCCESS) {
            module_graph_leave();
            return res;
        }
    }
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphAddMemAllocNode,
        phGraphNode, hGraph, dependencies, numDependencies, nodeParams);
    graph_alloc_end(entry, res == CUDA_SUCCESS && charge ? nodeParams->dptr : 0, res);
    if (charge) module_graph_leave();
    return res;
}


/** Reserve allocation demand and preserve native generic-node parameters and edge data. */
static CUresult graph_add_node(cuda_sym_t add, int edges, CUgraphNode *node, CUgraph graph,
                                const CUgraphNode *deps, const CUgraphEdgeData *data,
                                size_t count, CUgraphNodeParams *params) {
    if (add == NULL) return CUDA_ERROR_NOT_SUPPORTED;
#if CUDA_VERSION >= 13000
    CUgraph child = params != NULL && params->type == CU_GRAPH_NODE_TYPE_GRAPH &&
        params->graph.ownership == CU_GRAPH_CHILD_GRAPH_OWNERSHIP_MOVE ? params->graph.graph : NULL;
#endif
    CUdevice dev = 0;
    int charge = params != NULL && params->type == CU_GRAPH_NODE_TYPE_MEM_ALLOC &&
        graph_alloc_device(&params->alloc.poolProps.location, &dev);
    int gated = charge;
#if CUDA_VERSION >= 13000
    if (child != NULL) gated = 1;
#endif
    graph_charge_entry *entry = NULL;
    if (gated) module_graph_enter();
    if (charge) {
        cuuint64_t id = graph_capture_id_of(graph);
        CUresult res = graph_alloc_begin(graph, dev, params->alloc.bytesize,
            id, id != 0, &entry);
        if (res != CUDA_SUCCESS) {
            module_graph_leave();
            return res;
        }
    }
#if CUDA_VERSION >= 13000
    if (child != NULL) {
        CUresult res = graph_child_begin(graph, child);
        if (res != CUDA_SUCCESS) {
            graph_alloc_end(entry, 0, res);
            module_graph_leave();
            return res;
        }
    }
#endif
    CUresult res = edges ? add(node, graph, deps, data, count, params)
                         : add(node, graph, deps, count, params);
#if CUDA_VERSION >= 13000
    if (child != NULL) graph_child_end(graph, child, res);
#endif
    graph_alloc_end(entry, res == CUDA_SUCCESS && charge ? params->alloc.dptr : 0, res);
    if (gated) module_graph_leave();
    if (res == CUDA_SUCCESS && params != NULL && params->type == CU_GRAPH_NODE_TYPE_MEM_FREE)
        graph_mark_free(graph, params->free.dptr);
#if CUDA_VERSION >= 12030
    /* Conditional bodies are only reported here; the compute limiter needs them for launch costs. */
    if (res == CUDA_SUCCESS && params != NULL && params->type == CU_GRAPH_NODE_TYPE_CONDITIONAL)
        graph_conditional_added(*node, graph, params->conditional.phGraph_out, params->conditional.size);
#endif
    return res;
}

CUresult cuGraphAddNode(CUgraphNode *node, CUgraph graph, const CUgraphNode *deps,
                        size_t count, CUgraphNodeParams *params) {
    return graph_add_node((cuda_sym_t)CUDA_FIND_ENTRY(cuda_library_entry, cuGraphAddNode),
        0, node, graph, deps, NULL, count, params);
}

CUresult cuGraphAddNode_v2(CUgraphNode *node, CUgraph graph, const CUgraphNode *deps,
                           const CUgraphEdgeData *data, size_t count, CUgraphNodeParams *params) {
    return graph_add_node((cuda_sym_t)CUDA_FIND_ENTRY(cuda_library_entry, cuGraphAddNode_v2),
        1, node, graph, deps, data, count, params);
}

CUresult cuGraphAddNode_v3(CUgraphNode *node, CUgraph graph, const CUgraphNode *deps,
                           const CUgraphEdgeData *data, size_t count, CUgraphNodeParams *params) {
    return graph_add_node((cuda_sym_t)CUDA_FIND_ENTRY(cuda_library_entry, cuGraphAddNode_v3),
        1, node, graph, deps, data, count, params);
}

CUresult cuGraphAddMemFreeNode(CUgraphNode *phGraphNode, CUgraph hGraph,
        const CUgraphNode *dependencies, size_t numDependencies, CUdeviceptr dptr) {
    LOG_DEBUG("cuGraphAddMemFreeNode");
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphAddMemFreeNode,
        phGraphNode, hGraph, dependencies, numDependencies, dptr);
    if (res == CUDA_SUCCESS) {
        graph_mark_free(hGraph, dptr);
    }
    return res;
}

CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr *pdptr, void *p, unsigned int Flags){
    LOG_INFO("cuMemHostGetDevicePointer");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemHostGetDevicePointer_v2,pdptr,p,Flags);
}

CUresult cuMemHostGetFlags(unsigned int *pFlags, void *p){
    LOG_INFO("cuMemHostGetFlags");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemHostGetFlags,pFlags,p);
}

CUresult cuMemPoolTrimTo(CUmemoryPool pool, size_t minBytesToKeep) {
    LOG_DEBUG("cuMemPoolTrimTo");
    memory_op_enter();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemPoolTrimTo, pool, minBytesToKeep);
    if (res == CUDA_SUCCESS) {
        async_pool_limit_trimmed(pool);
    }
    memory_op_leave();
    return res;
}

CUresult cuMemPoolSetAttribute(CUmemoryPool pool, CUmemPool_attribute attr, void *value) {
    LOG_DEBUG("cuMemPoolSetAttribute");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemPoolSetAttribute,pool,attr,value);
}

static void log_mem_pool_attribute(CUmemPool_attribute attr, const void *value) {
    if (g_log_level < 3 || value == NULL) {
        return;
    }
    switch (attr) {
#if CUDA_VERSION >= 13020
        case CU_MEMPOOL_ATTR_LOCATION_ID:
#endif
        case CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES:
        case CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC:
        case CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES: {
            int v = 0;
            memcpy(&v, value, sizeof(v));
            LOG_INFO("cuMemPoolGetAttribute %d %d", (int)attr, v);
            break;
        }
#if CUDA_VERSION >= 13020
        case CU_MEMPOOL_ATTR_LOCATION_TYPE: {
            CUmemLocationType v = CU_MEM_LOCATION_TYPE_INVALID;
            memcpy(&v, value, sizeof(v));
            LOG_INFO("cuMemPoolGetAttribute %d %d", (int)attr, (int)v);
            break;
        }
#endif
#if CUDA_VERSION >= 11030
        case CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT:
        case CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH:
        case CU_MEMPOOL_ATTR_USED_MEM_CURRENT:
        case CU_MEMPOOL_ATTR_USED_MEM_HIGH:
#endif
        case CU_MEMPOOL_ATTR_RELEASE_THRESHOLD: {
            uint64_t v = 0;
            memcpy(&v, value, sizeof(v));
            LOG_INFO("cuMemPoolGetAttribute %d %" PRIu64, (int)attr, v);
            break;
        }
        default:
            LOG_INFO("cuMemPoolGetAttribute %d", (int)attr);
            break;
    }
}

CUresult cuMemPoolGetAttribute(CUmemoryPool pool, CUmemPool_attribute attr, void *value) {
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemPoolGetAttribute, pool, attr, value);
    if (res == CUDA_SUCCESS) {
        log_mem_pool_attribute(attr, value);
    }
    return res;
}

CUresult cuMemPoolSetAccess(CUmemoryPool pool, const CUmemAccessDesc *map, size_t count) {
    LOG_DEBUG("cuMemPoolSetAccess");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemPoolSetAccess,pool,map,count);
}

CUresult cuMemPoolGetAccess(CUmemAccess_flags *flags, CUmemoryPool memPool, CUmemLocation *location) {
    LOG_DEBUG("cuMemPoolGetAccess");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemPoolGetAccess,flags,memPool,location);
}

CUresult cuMemPoolCreate(CUmemoryPool *pool, const CUmemPoolProps *poolProps) {
    LOG_DEBUG("cuMemPoolCreate");
    mem_pool_device_entry *entry = NULL;
    if (pool != NULL && poolProps != NULL) {
        if (poolProps->location.type == CU_MEM_LOCATION_TYPE_DEVICE &&
            poolProps->location.id >= 0 &&
            poolProps->location.id < CUDA_DEVICE_MAX_COUNT) {
            entry = mem_pool_prepare_device(poolProps->location.id);
            if (entry == NULL) {
                return CUDA_ERROR_OUT_OF_MEMORY;
            }
#if CUDA_VERSION >= 12020
        } else if (poolProps->location.type == CU_MEM_LOCATION_TYPE_HOST ||
                   poolProps->location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA ||
                   poolProps->location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT) {
            entry = mem_pool_prepare_host();
            if (entry == NULL) {
                return CUDA_ERROR_OUT_OF_MEMORY;
            }
#endif
        }
    }
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemPoolCreate, pool, poolProps);
    mem_pool_commit_device(entry, (res == CUDA_SUCCESS && pool != NULL) ? *pool : NULL);
    return res;
}

CUresult cuMemPoolDestroy(CUmemoryPool pool) {
    LOG_DEBUG("cuMemPoolDestroy");
    return destroy_mem_pool_raw(pool);
}

CUresult cuMemAllocFromPoolAsync(CUdeviceptr *dptr, size_t bytesize, CUmemoryPool pool, CUstream hStream) {
    LOG_DEBUG("cuMemAllocFromPoolAsync:%ld", bytesize);
    return allocate_from_pool_async_raw(dptr, bytesize, pool, hStream);
}

CUresult cuMemPoolExportToShareableHandle(void *handle_out, CUmemoryPool pool, CUmemAllocationHandleType handleType, unsigned long long flags) {
    LOG_DEBUG("cuMemPoolExportToShareableHandle");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemPoolExportToShareableHandle,handle_out,pool,handleType,flags);
}

CUresult cuMemPoolImportFromShareableHandle(
        CUmemoryPool *pool_out,
        void *handle,
        CUmemAllocationHandleType handleType,
        unsigned long long flags) {
            LOG_DEBUG("cuMemPoolImportFromShareableHandle");
            return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemPoolImportFromShareableHandle,pool_out,handle,handleType,flags);
        }

CUresult cuMemPoolExportPointer(CUmemPoolPtrExportData *shareData_out, CUdeviceptr ptr) {
    LOG_DEBUG("cuMemPoolExportPointer");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemPoolExportPointer,shareData_out,ptr);
}

CUresult cuMemPoolImportPointer(CUdeviceptr *ptr_out, CUmemoryPool pool, CUmemPoolPtrExportData *shareData) {
    LOG_DEBUG("cuMemPoolImportPointer");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemPoolImportPointer,ptr_out,pool,shareData);
}

CUresult cuMemcpy2D_v2(const CUDA_MEMCPY2D *pCopy) {
    LOG_DEBUG("cuMemcpy2D_v2");
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemcpy2D, pCopy);
}

CUresult cuMemcpy2DUnaligned_v2(const CUDA_MEMCPY2D *pCopy) {
    LOG_DEBUG("cuMemcpy2DUnaligned_v2");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemcpy2DUnaligned_v2,pCopy);
}

CUresult cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D *pCopy, CUstream hStream) {
    LOG_DEBUG("cuMemcpy2DAsync_v2");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemcpy2DAsync,pCopy,hStream);
}

CUresult cuMemcpy3D_v2(const CUDA_MEMCPY3D *pCopy) {
    LOG_DEBUG("cuMemcpy3D_v2");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemcpy3D_v2,pCopy);
}

CUresult cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D *pCopy, CUstream hStream) {
    LOG_DEBUG("cuMemcpy3DAsync_v2");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemcpy3DAsync_v2,pCopy,hStream);
}

CUresult cuMemcpy3DPeer(const CUDA_MEMCPY3D_PEER *pCopy) {
    LOG_DEBUG("cuMemcpy3DPeer");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemcpy3DPeer,pCopy);
}

CUresult cuMemcpy3DPeerAsync(const CUDA_MEMCPY3D_PEER *pCopy, CUstream hStream) {
    LOG_DEBUG("cuMemcpy3DPeerAsync");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemcpy3DPeerAsync,pCopy,hStream);
}

#if CUDA_VERSION < 13000
CUresult cuMemPrefetchAsync(CUdeviceptr devPtr, size_t count, CUdevice dstDevice, CUstream hStream) {
    LOG_DEBUG("cuMemPrefetchAsync");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemPrefetchAsync,devPtr,count,dstDevice,hStream);
}
#endif

CUresult cuMemPrefetchAsync_v2(CUdeviceptr devPtr, size_t count, CUmemLocation location, unsigned int flags,
                               CUstream hStream) {
    LOG_DEBUG("cuMemPrefetchAsync_v2");
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemPrefetchAsync_v2) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemPrefetchAsync_v2, devPtr, count, location, flags, hStream);
}

CUresult cuMemRangeGetAttribute(void *data, size_t dataSize, CUmem_range_attribute attribute, CUdeviceptr devPtr, size_t count) {
    LOG_DEBUG("cuMemRangeGetAttribute");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemRangeGetAttribute,data,dataSize,attribute,devPtr,count);
}

CUresult cuMemRangeGetAttributes(void **data, size_t *dataSizes, CUmem_range_attribute *attributes, size_t numAttributes, CUdeviceptr devPtr, size_t count) {
    LOG_DEBUG("cuMemRangeGetAttributes");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuMemRangeGetAttributes,data,dataSizes,attributes,numAttributes,devPtr,count);
}

/* External Resource Management */
CUresult cuImportExternalMemory(CUexternalMemory *extMem_out, const CUDA_EXTERNAL_MEMORY_HANDLE_DESC *memHandleDesc) {
    LOG_DEBUG("cuImportExternalMemory");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuImportExternalMemory,extMem_out,memHandleDesc);
}

CUresult cuExternalMemoryGetMappedBuffer(CUdeviceptr *devPtr, CUexternalMemory extMem, const CUDA_EXTERNAL_MEMORY_BUFFER_DESC *bufferDesc) {
    LOG_DEBUG("cuExternalMemoryGetMappedBuffer");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuExternalMemoryGetMappedBuffer,devPtr,extMem,bufferDesc);
}

CUresult cuExternalMemoryGetMappedMipmappedArray(CUmipmappedArray *mipmap, CUexternalMemory extMem, const CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC *mipmapDesc) {
    LOG_DEBUG("cuExternalMemoryGetMappedMipmappedArray");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuExternalMemoryGetMappedMipmappedArray,mipmap,extMem,mipmapDesc);
}

CUresult cuDestroyExternalMemory(CUexternalMemory extMem) {
    LOG_DEBUG("cuDestroyExternalMemory");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuDestroyExternalMemory,extMem);
}

CUresult cuImportExternalSemaphore(CUexternalSemaphore *extSem_out, const CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC *semHandleDesc) {
    LOG_DEBUG("cuImportExternalSemaphore");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuImportExternalSemaphore,extSem_out,semHandleDesc);
}

CUresult cuSignalExternalSemaphoresAsync(const CUexternalSemaphore *extSemArray, const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS *paramsArray, unsigned int numExtSems, CUstream stream) {
    LOG_DEBUG("cuSignalExternalSemaphoresAsync");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuSignalExternalSemaphoresAsync,extSemArray,paramsArray,numExtSems,stream);
}

CUresult cuWaitExternalSemaphoresAsync(const CUexternalSemaphore *extSemArray, const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS *paramsArray, unsigned int numExtSems, CUstream stream) {
    LOG_DEBUG("cuWaitExternalSemaphoresAsync");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuWaitExternalSemaphoresAsync,extSemArray,paramsArray,numExtSems,stream);
}

CUresult cuDestroyExternalSemaphore(CUexternalSemaphore extSem) {
    LOG_DEBUG("cuDestroyExternalSemaphore");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuDestroyExternalSemaphore,extSem);
}

/** Allocate asynchronously with per-thread semantics for a NULL stream. */
CUresult cuMemAllocAsync_ptsz(CUdeviceptr *dptr, size_t bytesize, CUstream stream) {
    return cuMemAllocAsync(dptr, bytesize, stream == NULL ? CU_STREAM_PER_THREAD : stream);
}


/** Allocate from a pool with per-thread semantics for a NULL stream. */
CUresult cuMemAllocFromPoolAsync_ptsz(CUdeviceptr *dptr, size_t bytesize, CUmemoryPool pool, CUstream stream) {
    return cuMemAllocFromPoolAsync(dptr, bytesize, pool, stream == NULL ? CU_STREAM_PER_THREAD : stream);
}


/** Free asynchronously with per-thread semantics for a NULL stream. */
CUresult cuMemFreeAsync_ptsz(CUdeviceptr dptr, CUstream stream) {
    return cuMemFreeAsync(dptr, stream == NULL ? CU_STREAM_PER_THREAD : stream);
}


/** Copy asynchronously with per-thread semantics for a NULL stream. */
CUresult cuMemcpyAsync_ptsz(CUdeviceptr dst, CUdeviceptr src, size_t size, CUstream stream) {
    return cuMemcpyAsync(dst, src, size, stream == NULL ? CU_STREAM_PER_THREAD : stream);
}

/** Preserve per-thread stream semantics through the existing CUDA hook. */
CUresult cuMemcpyHtoDAsync_v2_ptsz(CUdeviceptr dst, const void *src, size_t size, CUstream stream) {
    return cuMemcpyHtoDAsync_v2(dst, src, size, stream == NULL ? CU_STREAM_PER_THREAD : stream);
}

/** Preserve per-thread stream semantics through the existing CUDA hook. */
CUresult cuMemcpyDtoHAsync_v2_ptsz(void *dst, CUdeviceptr src, size_t size, CUstream stream) {
    return cuMemcpyDtoHAsync_v2(dst, src, size, stream == NULL ? CU_STREAM_PER_THREAD : stream);
}

/** Preserve per-thread stream semantics through the existing CUDA hook. */
CUresult cuMemcpyDtoDAsync_v2_ptsz(CUdeviceptr dst, CUdeviceptr src, size_t size, CUstream stream) {
    return cuMemcpyDtoDAsync_v2(dst, src, size, stream == NULL ? CU_STREAM_PER_THREAD : stream);
}

/** Preserve per-thread stream semantics through the existing CUDA hook. */
CUresult cuMemsetD8Async_ptsz(CUdeviceptr ptr, unsigned char value, size_t count, CUstream stream) {
    return cuMemsetD8Async(ptr, value, count, stream == NULL ? CU_STREAM_PER_THREAD : stream);
}

/** Preserve per-thread stream semantics through the existing CUDA hook. */
CUresult cuMemsetD2D8Async_ptsz(CUdeviceptr ptr, size_t pitch, unsigned char value, size_t width,
    size_t height, CUstream stream) {
    return cuMemsetD2D8Async(ptr, pitch, value, width, height,
        stream == NULL ? CU_STREAM_PER_THREAD : stream);
}

/** Preserve per-thread stream semantics through the existing CUDA hook. */
CUresult cuMemsetD16Async_ptsz(CUdeviceptr ptr, uint16_t value, size_t count, CUstream stream) {
    return cuMemsetD16Async(ptr, value, count, stream == NULL ? CU_STREAM_PER_THREAD : stream);
}

/** Preserve per-thread stream semantics through the existing CUDA hook. */
CUresult cuMemsetD2D16Async_ptsz(CUdeviceptr ptr, size_t pitch, uint16_t value, size_t width, size_t height,
    CUstream stream) {
    return cuMemsetD2D16Async(ptr, pitch, value, width, height,
        stream == NULL ? CU_STREAM_PER_THREAD : stream);
}

/** Preserve per-thread stream semantics through the existing CUDA hook. */
CUresult cuMemsetD32Async_ptsz(CUdeviceptr ptr, unsigned int value, size_t count, CUstream stream) {
    return cuMemsetD32Async(ptr, value, count, stream == NULL ? CU_STREAM_PER_THREAD : stream);
}

/** Preserve per-thread stream semantics through the existing CUDA hook. */
CUresult cuMemsetD2D32Async_ptsz(CUdeviceptr ptr, size_t pitch, unsigned int value, size_t width,
    size_t height, CUstream stream) {
    return cuMemsetD2D32Async(ptr, pitch, value, width, height,
        stream == NULL ? CU_STREAM_PER_THREAD : stream);
}

/** Preserve per-thread stream semantics through the existing CUDA hook. */
CUresult cuLaunchKernel_ptsz(CUfunction function, unsigned int gx, unsigned int gy, unsigned int gz,
                              unsigned int bx, unsigned int by, unsigned int bz, unsigned int shared,
                              CUstream stream, void **params, void **extra) {
    return cuLaunchKernel(function, gx, gy, gz, bx, by, bz, shared,
        stream == NULL ? CU_STREAM_PER_THREAD : stream, params, extra);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemcpy2DAsync_v2_ptsz(const CUDA_MEMCPY2D *copy, CUstream stream) {
    return cuMemcpy2DAsync_v2(copy, stream == NULL ? CU_STREAM_PER_THREAD : stream);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemcpy3DAsync_v2_ptsz(const CUDA_MEMCPY3D *copy, CUstream stream) {
    return cuMemcpy3DAsync_v2(copy, stream == NULL ? CU_STREAM_PER_THREAD : stream);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemcpy3DPeerAsync_ptsz(const CUDA_MEMCPY3D_PEER *copy, CUstream stream) {
    return cuMemcpy3DPeerAsync(copy, stream == NULL ? CU_STREAM_PER_THREAD : stream);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemcpyPeerAsync_ptsz(CUdeviceptr dst, CUcontext dst_ctx, CUdeviceptr src, CUcontext src_ctx,
                                 size_t size, CUstream stream) {
    return cuMemcpyPeerAsync(dst, dst_ctx, src, src_ctx, size,
        stream == NULL ? CU_STREAM_PER_THREAD : stream);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemPrefetchAsync_ptsz(CUdeviceptr ptr, size_t count, CUdevice dev, CUstream stream) {
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemPrefetchAsync_ptsz, ptr, count, dev,
        stream == NULL ? CU_STREAM_PER_THREAD : stream);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemPrefetchAsync_v2_ptsz(CUdeviceptr ptr, size_t count, CUmemLocation location, unsigned int flags,
                                    CUstream stream) {
    return cuMemPrefetchAsync_v2(ptr, count, location, flags,
        stream == NULL ? CU_STREAM_PER_THREAD : stream);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuLaunchCooperativeKernel_ptsz(CUfunction function, unsigned int gx, unsigned int gy, unsigned int gz,
                                        unsigned int bx, unsigned int by, unsigned int bz,
                                        unsigned int shared, CUstream stream, void **params) {
    return cuLaunchCooperativeKernel(function, gx, gy, gz, bx, by, bz, shared,
        stream == NULL ? CU_STREAM_PER_THREAD : stream, params);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemcpy_ptds(CUdeviceptr dst, CUdeviceptr src, size_t size) {
    ENSURE_RUNNING();
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemcpy_ptds) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemcpy_ptds, dst, src, size);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemcpyHtoD_v2_ptds(CUdeviceptr dst, const void *src, size_t size) {
    ENSURE_RUNNING();
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemcpyHtoD_v2_ptds) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemcpyHtoD_v2_ptds, dst, src, size);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemcpyDtoH_v2_ptds(void *dst, CUdeviceptr src, size_t size) {
    ENSURE_RUNNING();
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemcpyDtoH_v2_ptds) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemcpyDtoH_v2_ptds, dst, src, size);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemcpyDtoD_v2_ptds(CUdeviceptr dst, CUdeviceptr src, size_t size) {
    ENSURE_RUNNING();
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemcpyDtoD_v2_ptds) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemcpyDtoD_v2_ptds, dst, src, size);
}

/** Copy from a CUDA array on the per-thread default stream. */
CUresult cuMemcpyAtoD_v2_ptds(CUdeviceptr dst, CUarray src, size_t src_offset, size_t size) {
    ENSURE_RUNNING();
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemcpyAtoD_v2_ptds) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemcpyAtoD_v2_ptds, dst, src, src_offset, size);
}

/** Copy to a CUDA array on the per-thread default stream. */
CUresult cuMemcpyDtoA_v2_ptds(CUarray dst, size_t dst_offset, CUdeviceptr src, size_t size) {
    ENSURE_RUNNING();
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemcpyDtoA_v2_ptds) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemcpyDtoA_v2_ptds, dst, dst_offset, src, size);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemcpyPeer_ptds(CUdeviceptr dst, CUcontext dst_ctx, CUdeviceptr src, CUcontext src_ctx, size_t size) {
    ENSURE_RUNNING();
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemcpyPeer_ptds) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemcpyPeer_ptds, dst, dst_ctx, src, src_ctx, size);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemcpy2D_v2_ptds(const CUDA_MEMCPY2D *copy) {
    ENSURE_RUNNING();
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemcpy2D_v2_ptds) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemcpy2D_v2_ptds, copy);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemcpy2DUnaligned_v2_ptds(const CUDA_MEMCPY2D *copy) {
    ENSURE_RUNNING();
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemcpy2DUnaligned_v2_ptds) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemcpy2DUnaligned_v2_ptds, copy);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemcpy3D_v2_ptds(const CUDA_MEMCPY3D *copy) {
    ENSURE_RUNNING();
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemcpy3D_v2_ptds) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemcpy3D_v2_ptds, copy);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemcpy3DPeer_ptds(const CUDA_MEMCPY3D_PEER *copy) {
    ENSURE_RUNNING();
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemcpy3DPeer_ptds) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemcpy3DPeer_ptds, copy);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemsetD8_v2_ptds(CUdeviceptr ptr, unsigned char value, size_t count) {
    ENSURE_RUNNING();
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemsetD8_v2_ptds) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemsetD8_v2_ptds, ptr, value, count);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemsetD2D8_v2_ptds(CUdeviceptr ptr, size_t pitch, unsigned char value, size_t width, size_t height) {
    ENSURE_RUNNING();
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemsetD2D8_v2_ptds) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemsetD2D8_v2_ptds, ptr, pitch, value, width, height);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemsetD16_v2_ptds(CUdeviceptr ptr, uint16_t value, size_t count) {
    ENSURE_RUNNING();
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemsetD16_v2_ptds) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemsetD16_v2_ptds, ptr, value, count);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemsetD2D16_v2_ptds(CUdeviceptr ptr, size_t pitch, uint16_t value, size_t width, size_t height) {
    ENSURE_RUNNING();
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemsetD2D16_v2_ptds) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemsetD2D16_v2_ptds, ptr, pitch, value, width, height);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemsetD32_v2_ptds(CUdeviceptr ptr, unsigned int value, size_t count) {
    ENSURE_RUNNING();
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemsetD32_v2_ptds) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemsetD32_v2_ptds, ptr, value, count);
}

/** Preserve native per-thread stream behavior and return values. */
CUresult cuMemsetD2D32_v2_ptds(CUdeviceptr ptr, size_t pitch, unsigned int value, size_t width, size_t height) {
    ENSURE_RUNNING();
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemsetD2D32_v2_ptds) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemsetD2D32_v2_ptds, ptr, pitch, value, width, height);
}

/** Copy the launch configuration while retaining the existing compute limiter. */
CUresult cuLaunchKernelEx_ptsz(const CUlaunchConfig *config, CUfunction function, void **params, void **extra) {
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuLaunchKernelEx) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    if (config == NULL) {
        if (CUDA_FIND_ENTRY(cuda_library_entry, cuLaunchKernelEx_ptsz) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
        return CUDA_OVERRIDE_CALL(cuda_library_entry, cuLaunchKernelEx_ptsz, config, function, params, extra);
    }
    CUlaunchConfig copy = *config;
    if (copy.hStream == NULL) copy.hStream = CU_STREAM_PER_THREAD;
    return cuLaunchKernelEx(&copy, function, params, extra);
}
