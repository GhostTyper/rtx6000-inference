#define _POSIX_C_SOURCE 200809L

#include "host_budget.h"
#include "image_gpu.h"
#include "vision_shape.h"

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum
{
    HORIZONTAL_COLUMNS = 64,
    HORIZONTAL_ROWS = 4,
    WIDE_COLUMNS = 8,
    VERTICAL_COLUMNS = 128,
    STRIP_BYTES = 12 * 1024 * 1024,
    MAX_STRIP_ROWS = 65535
};

typedef struct ImageGpuWork ImageGpuWork;

struct RtxImageGpu
{
    CUmodule module;
    CUfunction horizontal_tile;
    CUfunction horizontal_wide;
    CUfunction vertical;
    CUfunction vertical_strip;
    CUfunction pack;
    pthread_mutex_t jobs_mutex;
    pthread_mutex_t allocation_mutex;
    ImageGpuWork *jobs[2];
    size_t reserve_bytes;
    size_t fixed_bytes;
};

typedef struct
{
    CUdeviceptr spans;
    CUdeviceptr coefficients;
    int max_taps;
    int precision;
    size_t span_bytes;
    size_t bytes;
} ImageGpuAxis;

typedef struct
{
    uint8_t *host;
    CUevent uploaded;
    bool pending;
} ImageGpuStrip;

struct ImageGpuWork
{
    RtxImageGpu *gpu;
    CUstream stream;
    bool claimed;
    bool retired;
    uint64_t deadline;
    RtxImage image;
    ImageGpuAxis x;
    ImageGpuAxis y;
    void *pinned;
    uint8_t *host_axes;
    ImageGpuStrip strips[2];
    CUdeviceptr scratch;
    CUdeviceptr device_strip;
    CUdeviceptr intermediate;
    CUdeviceptr resized;
    CUdeviceptr partial[2];
    CUdeviceptr patches;
    size_t source_pitch;
    unsigned int shared_bytes;
    unsigned int pixel_vectors;
    int source_height;
    int source_width;
    int width;
    int height;
    int orientation;
    bool vertical_first;
    int vertical_finished;
    int pending_rows;
    int strip_rows;
    int next_row;
    int next_strip;
};

static bool image_gpu_error(RtxError *error, int status, const char *description)
{
    rtx_error(error, "%s", description);
    if (error != NULL)
        error->http_status = status;
    return false;
}

static bool cuda_ok(CUresult status, RtxError *error, const char *operation)
{
    if (status == CUDA_SUCCESS)
        return true;
    const char *description = NULL;
    cuGetErrorString(status, &description);
    rtx_error(error, "Image CUDA %s failed (%d): %s", operation, (int)status, description == NULL ? "unknown error" : description);
    if (error != NULL)
        error->http_status = status == CUDA_ERROR_OUT_OF_MEMORY ? 503 : 500;
    return false;
}

static uint64_t image_gpu_now_us(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
        return UINT64_MAX;
    return (uint64_t)now.tv_sec * 1000000 + (uint64_t)now.tv_nsec / 1000;
}

static bool image_gpu_wait(CUstream stream, CUevent ready, uint64_t deadline, RtxError *error, const char *operation)
{
    for (;;)
    {
        CUresult status = ready == NULL ? cuStreamQuery(stream) : cuEventQuery(ready);
        if (status != CUDA_ERROR_NOT_READY)
            return cuda_ok(status, error, operation);
        if (image_gpu_now_us() / 1000 >= deadline)
            return image_gpu_error(error, 422, "image processing deadline exceeded");
        const struct timespec delay = {.tv_nsec = 100000};
        nanosleep(&delay, NULL);
    }
}

static void image_gpu_destroy_work(ImageGpuWork *work);
static void image_gpu_reap(RtxImageGpu *gpu);
static bool image_gpu_claim(ImageGpuWork *work, RtxImageTiming *clock, RtxError *error);

RtxImageGpu *rtx_image_gpu_open(const char *kernel_directory, size_t reserve_bytes, RtxError *error)
{
    char path[4096];
    int length = snprintf(path, sizeof(path), "%s/image_resize.cubin", kernel_directory);
    if (length < 0 || (size_t)length >= sizeof(path))
    {
        image_gpu_error(error, 500, "Image CUDA kernel path is too long");
        return NULL;
    }
    RtxImageGpu *gpu = calloc(1, sizeof(*gpu));
    if (gpu == NULL)
    {
        image_gpu_error(error, 503, "cannot allocate image GPU module");
        return NULL;
    }
    if (pthread_mutex_init(&gpu->jobs_mutex, NULL) != 0)
    {
        free(gpu);
        image_gpu_error(error, 500, "cannot initialize image CUDA work slots");
        return NULL;
    }
    if (pthread_mutex_init(&gpu->allocation_mutex, NULL) != 0)
    {
        pthread_mutex_destroy(&gpu->jobs_mutex);
        free(gpu);
        image_gpu_error(error, 500, "cannot initialize image CUDA memory admission");
        return NULL;
    }
    gpu->reserve_bytes = reserve_bytes;
    if (!cuda_ok(cuModuleLoad(&gpu->module, path), error, "load image_resize.cubin") ||
        !cuda_ok(cuModuleGetFunction(&gpu->horizontal_tile, gpu->module, "image_resize_horizontal_tile"), error, "load tiled horizontal resize") ||
        !cuda_ok(cuModuleGetFunction(&gpu->horizontal_wide, gpu->module, "image_resize_horizontal_wide"), error, "load wide horizontal resize") ||
        !cuda_ok(cuModuleGetFunction(&gpu->vertical, gpu->module, "image_resize_vertical"), error, "load vertical resize") ||
        !cuda_ok(cuModuleGetFunction(&gpu->vertical_strip, gpu->module, "image_resize_vertical_strip"), error, "load streamed vertical resize") ||
        !cuda_ok(cuModuleGetFunction(&gpu->pack, gpu->module, "image_pack_bf16"), error, "load image patch packing"))
    {
        rtx_image_gpu_close(gpu);
        return NULL;
    }
    return gpu;
}

void rtx_image_gpu_set_fixed_bytes(RtxImageGpu *gpu, size_t bytes)
{
    gpu->fixed_bytes = bytes;
}

void rtx_image_gpu_close(RtxImageGpu *gpu)
{
    if (gpu == NULL)
        return;
    for (size_t i = 0; i < sizeof(gpu->jobs) / sizeof(gpu->jobs[0]); ++i)
        if (gpu->jobs[i] != NULL)
        {
            cuStreamSynchronize(gpu->jobs[i]->stream);
            image_gpu_destroy_work(gpu->jobs[i]);
        }
    pthread_mutex_destroy(&gpu->jobs_mutex);
    pthread_mutex_destroy(&gpu->allocation_mutex);
    if (gpu->module != NULL)
        cuModuleUnload(gpu->module);
    free(gpu);
}

static bool axis_size(ImageGpuAxis *axis, int source, int target)
{
    if (source == target)
        return true;
    axis->max_taps = rtx_image_resize_max_taps(source, target);
    axis->span_bytes = (size_t)target * sizeof(RtxImageResizeSpan);
    if (!rtx_size_mul((size_t)target, (size_t)axis->max_taps * sizeof(int16_t), &axis->bytes) || axis->bytes > SIZE_MAX - axis->span_bytes)
        return false;
    axis->bytes += axis->span_bytes;
    return true;
}

static bool axis_prepare(ImageGpuAxis *axis, int source, int target, uint8_t *host, bool flipped, uint64_t deadline, RtxError *error)
{
    if (axis->max_taps == 0)
        return true;
    RtxImageResizeSpan *spans = (RtxImageResizeSpan *)host;
    int16_t *weights = (int16_t *)(host + axis->span_bytes);
    if (!rtx_image_resize_axis_weights(source, target, axis->max_taps, spans, weights, &axis->precision, deadline, error))
        return false;
    if (flipped)
    {
        for (int i = 0; i < target; ++i)
        {
            if (image_gpu_now_us() / 1000 >= deadline)
                return image_gpu_error(error, 422, "image processing deadline exceeded");
            RtxImageResizeSpan *span = &spans[i];
            span->first = source - span->first - span->count;
            int16_t *row = weights + (size_t)i * axis->max_taps;
            for (int a = 0, b = span->count - 1; a < b; ++a, --b)
            {
                int16_t weight = row[a];
                row[a] = row[b];
                row[b] = weight;
            }
        }
        for (int a = 0, b = target - 1; a < b; ++a, --b)
        {
            if (image_gpu_now_us() / 1000 >= deadline)
                return image_gpu_error(error, 422, "image processing deadline exceeded");
            RtxImageResizeSpan span = spans[a];
            spans[a] = spans[b];
            spans[b] = span;
            int16_t *row_a = weights + (size_t)a * axis->max_taps;
            int16_t *row_b = weights + (size_t)b * axis->max_taps;
            for (int i = 0; i < axis->max_taps; ++i)
            {
                int16_t weight = row_a[i];
                row_a[i] = row_b[i];
                row_b[i] = weight;
            }
        }
    }
    return true;
}

static bool size_region(size_t *total, size_t rows, size_t row_bytes, size_t *offset)
{
    size_t bytes;
    if (!rtx_size_mul(rows, row_bytes, &bytes) || bytes > SIZE_MAX - 15)
        return false;
    bytes = (bytes + 15) & ~(size_t)15;
    if (bytes > SIZE_MAX - *total)
        return false;
    *offset = *total;
    *total += bytes;
    return true;
}

static bool image_gpu_pin(ImageGpuWork *work, size_t axes_bytes, size_t first_bytes, size_t second_bytes,
    RtxImageTiming *clock, RtxError *error)
{
    uint64_t held = rtx_image_host_reserved(clock);
    uint64_t capacity = rtx_host_budget_image_capacity();
    if (held > PTRDIFF_MAX || axes_bytes > PTRDIFF_MAX - held || first_bytes > PTRDIFF_MAX - held - axes_bytes ||
        second_bytes > PTRDIFF_MAX - held - axes_bytes - first_bytes)
        return image_gpu_error(error, 413, "image resize staging exceeds addressable host memory");
    size_t bytes = axes_bytes + first_bytes + second_bytes;
    if (capacity != 0 && held + bytes > capacity)
        return image_gpu_error(error, 413, "image buffers exceed usable host memory");
    do
    {
        if (image_gpu_now_us() / 1000 >= rtx_image_work_deadline(clock))
            return image_gpu_error(error, 422, "image processing deadline exceeded");
        if (rtx_host_budget_try_reserve_image(bytes))
        {
            CUresult status = cuMemAllocHost(&work->pinned, bytes);
            rtx_host_budget_release(bytes);
            if (status == CUDA_SUCCESS)
            {
                work->host_axes = work->pinned;
                work->strips[0].host = work->host_axes + axes_bytes;
                if (second_bytes != 0)
                    work->strips[1].host = work->strips[0].host + first_bytes;
                return true;
            }
            if (status != CUDA_ERROR_OUT_OF_MEMORY)
                return cuda_ok(status, error, "allocate pinned image workspace");
        }
        image_gpu_reap(work->gpu);
    } while (rtx_image_admission_retry(clock));
    return image_gpu_error(error, 503, "image processing memory is temporarily unavailable");
}

static bool image_gpu_allocate(ImageGpuWork *work, size_t scratch_bytes, size_t patch_bytes, RtxImageTiming *clock, RtxError *error)
{
    size_t reserve = work->gpu->reserve_bytes;
    do
    {
        if (image_gpu_now_us() / 1000 >= rtx_image_work_deadline(clock))
            return image_gpu_error(error, 422, "image processing deadline exceeded");
        size_t available = 0, total = 0;
        pthread_mutex_lock(&work->gpu->allocation_mutex);
        CUresult status = cuMemGetInfo(&available, &total);
        /* Physical capacity excludes the engine's immutable allocations. The live free count already excludes them. */
        size_t capacity = total > reserve ? total - reserve : 0;
        size_t fixed = work->gpu->fixed_bytes;
        capacity = capacity > fixed ? capacity - fixed : 0;
        if (status != CUDA_SUCCESS || scratch_bytes > capacity || patch_bytes > capacity - scratch_bytes)
        {
            pthread_mutex_unlock(&work->gpu->allocation_mutex);
            return status != CUDA_SUCCESS ? cuda_ok(status, error, "check resize workspace capacity") :
                image_gpu_error(error, 413, "image resize workspace exceeds usable GPU memory");
        }
        status = CUDA_ERROR_OUT_OF_MEMORY;
        if (available >= reserve && scratch_bytes <= available - reserve && patch_bytes <= available - reserve - scratch_bytes)
        {
            status = cuMemAllocAsync(&work->scratch, scratch_bytes, work->stream);
            if (status == CUDA_SUCCESS)
            {
                status = cuMemAllocAsync(&work->patches, patch_bytes, work->stream);
                if (status == CUDA_ERROR_OUT_OF_MEMORY)
                {
                    CUresult released = cuMemFreeAsync(work->scratch, work->stream);
                    if (released == CUDA_SUCCESS)
                        work->scratch = 0;
                    else
                    {
                        pthread_mutex_unlock(&work->gpu->allocation_mutex);
                        return cuda_ok(released, error, "release partial image resize allocation");
                    }
                }
            }
        }
        pthread_mutex_unlock(&work->gpu->allocation_mutex);
        if (status != CUDA_ERROR_OUT_OF_MEMORY)
            return cuda_ok(status, error, "allocate image resize workspace and BF16 patches");
        image_gpu_reap(work->gpu);
    } while (rtx_image_admission_retry(clock));
    return image_gpu_error(error, 503, "image resize workspace temporarily exceeds available GPU memory");
}

static bool image_gpu_begin(void *user, int original_width, int original_height, int decoded_width, int decoded_height, int orientation,
    RtxImageTiming *clock, RtxError *error)
{
    ImageGpuWork *work = user;
    if (orientation < 1 || orientation > 8)
        return image_gpu_error(error, 400, "invalid image orientation");
    if (decoded_width <= 0 || decoded_height <= 0 ||
        !rtx_image_geometry(original_width, original_height, &work->image.patch_columns, &work->image.patch_rows))
        return image_gpu_error(error, 400, "image dimensions exceed Gemma 4 patch budget");

    work->image.original_width = original_width;
    work->image.original_height = original_height;
    work->image.token_count = work->image.patch_columns * work->image.patch_rows / (RTX_IMAGE_POOL_SIZE * RTX_IMAGE_POOL_SIZE);
    work->orientation = orientation;
    /* A singleton axis replicates exactly under bicubic filtering. Expand it only during packing. */
    work->width = decoded_width == 1 ? 1 : work->image.patch_columns * RTX_IMAGE_PATCH_SIZE;
    work->height = decoded_height == 1 ? 1 : work->image.patch_rows * RTX_IMAGE_PATCH_SIZE;
    work->source_width = decoded_width;
    work->source_height = decoded_height;
    work->source_pitch = (size_t)decoded_width * 3;
    size_t rows = STRIP_BYTES / work->source_pitch;
    if (rows == 0)
        rows = 1;
    if (rows > MAX_STRIP_ROWS)
        rows = MAX_STRIP_ROWS;
    work->strip_rows = rows > (size_t)decoded_height ? decoded_height : (int)rows;

    size_t output_row_bytes = (size_t)work->width * 3;
    if (!axis_size(&work->x, decoded_width, work->width) || !axis_size(&work->y, decoded_height, work->height) ||
        work->x.bytes > SIZE_MAX - work->y.bytes)
        return image_gpu_error(error, 413, "image resize workspace exceeds the address space");
    size_t axes_bytes = work->x.bytes + work->y.bytes;
    int remaining = decoded_height - work->strip_rows;
    int second_rows = remaining < work->strip_rows ? remaining : work->strip_rows;
    if (!image_gpu_claim(work, clock, error) ||
        !cuda_ok(cuStreamCreate(&work->stream, CU_STREAM_NON_BLOCKING), error, "create private image resize stream") ||
        !image_gpu_pin(work, axes_bytes, work->source_pitch * work->strip_rows, work->source_pitch * second_rows, clock, error))
        return false;
    work->deadline = rtx_image_work_deadline(clock);
    if (axes_bytes != 0)
    {
        memset(work->host_axes, 0, axes_bytes);
        bool flip_x = orientation == 2 || orientation == 3 || orientation == 7 || orientation == 8;
        bool flip_y = orientation == 3 || orientation == 4 || orientation == 6 || orientation == 7;
        if (!axis_prepare(&work->x, decoded_width, work->width, work->host_axes, flip_x, work->deadline, error) ||
            !axis_prepare(&work->y, decoded_height, work->height, work->host_axes + work->x.bytes, flip_y, work->deadline, error))
            return false;
    }
    /* A transposed image must round the original vertical axis first. Also stream single-axis resizes. */
    work->vertical_first = work->y.max_taps != 0 && (orientation >= 5 || work->x.max_taps == 0);
    bool second_pass = work->vertical_first ? work->x.max_taps != 0 : work->y.max_taps != 0;
    bool filter_strips = work->vertical_first || work->x.max_taps != 0;
    if (work->vertical_first && decoded_height > work->strip_rows)
    {
        const RtxImageResizeSpan *spans = (const RtxImageResizeSpan *)(work->host_axes + work->x.bytes);
        /* Bound the number of simultaneously open filter windows; each bank holds one stripe boundary. */
        for (int y = 0, first = 0; y < work->height; ++y)
        {
            while (first < y && spans[first].first + spans[first].count <= spans[y].first)
                ++first;
            if (work->pending_rows < y - first + 1)
                work->pending_rows = y - first + 1;
        }
    }
    size_t scratch_bytes = 0, intermediate, resized, device_strip, partial_old, partial_new, axes;
    if (!size_region(&scratch_bytes, work->vertical_first ? work->height : decoded_height,
            work->vertical_first ? work->source_pitch : output_row_bytes, &intermediate) ||
        !size_region(&scratch_bytes, second_pass ? work->height : 0, output_row_bytes, &resized) ||
        !size_region(&scratch_bytes, filter_strips ? work->strip_rows : 0, work->source_pitch, &device_strip) ||
        !size_region(&scratch_bytes, work->pending_rows, work->source_pitch * sizeof(int32_t), &partial_old) ||
        !size_region(&scratch_bytes, work->pending_rows, work->source_pitch * sizeof(int32_t), &partial_new) ||
        !size_region(&scratch_bytes, 1, axes_bytes, &axes))
        return image_gpu_error(error, 413, "image resize workspace exceeds the address space");
    int patch_count = work->image.patch_columns * work->image.patch_rows;
    int padded_patches = (patch_count + VISION_ROW_ALIGNMENT - 1) / VISION_ROW_ALIGNMENT * VISION_ROW_ALIGNMENT;
    if (!image_gpu_allocate(work, scratch_bytes, (size_t)padded_patches * RTX_IMAGE_PATCH_VALUES * sizeof(uint16_t), clock, error))
        return false;
    work->deadline = rtx_image_work_deadline(clock);
    work->intermediate = work->scratch + intermediate;
    work->resized = second_pass ? work->scratch + resized : work->intermediate;
    work->device_strip = work->scratch + device_strip;
    work->partial[0] = work->scratch + partial_old;
    work->partial[1] = work->scratch + partial_new;
    work->x.spans = work->scratch + axes;
    work->x.coefficients = work->x.spans + work->x.span_bytes;
    work->y.spans = work->x.spans + work->x.bytes;
    work->y.coefficients = work->y.spans + work->y.span_bytes;
    if (axes_bytes != 0 && !cuda_ok(cuMemcpyHtoDAsync(work->x.spans, work->host_axes, axes_bytes, work->stream), error, "upload resize coefficients"))
        return false;

    if (work->x.max_taps != 0)
    {
        double scale = (double)decoded_width / work->width;
        double support = 2 * fmax(scale, 1);
        size_t pixels = (size_t)ceil((HORIZONTAL_COLUMNS - 1) * scale + 2 * support) + 1;
        if (pixels > (size_t)decoded_width)
            pixels = decoded_width;
        size_t vectors = (pixels * 3 + 30) / 16;
        size_t shared_bytes = vectors * 16 * HORIZONTAL_ROWS + (size_t)HORIZONTAL_COLUMNS * work->x.max_taps * sizeof(int16_t);
        if (shared_bytes <= 48 * 1024)
        {
            work->shared_bytes = (unsigned int)shared_bytes;
            work->pixel_vectors = (unsigned int)vectors;
        }
    }
    return true;
}

static uint8_t *image_gpu_acquire(void *user, int first_row, int *rows, RtxError *error)
{
    ImageGpuWork *work = user;
    assert(first_row == work->next_row && first_row < work->source_height && *rows > 0);
    int remaining = work->source_height - first_row;
    int capacity = remaining < work->strip_rows ? remaining : work->strip_rows;
    ImageGpuStrip *strip = &work->strips[work->next_strip];
    assert(strip->host != NULL);
    if (strip->uploaded == NULL &&
        !cuda_ok(cuEventCreate(&strip->uploaded, CU_EVENT_DISABLE_TIMING), error, "create RGB upload event"))
        return NULL;
    if (strip->pending)
    {
        if (!image_gpu_wait(work->stream, strip->uploaded, work->deadline, error, "wait for RGB strip upload"))
            return NULL;
        strip->pending = false;
    }
    if (image_gpu_now_us() / 1000 >= work->deadline)
    {
        image_gpu_error(error, 422, "image processing deadline exceeded");
        return NULL;
    }
    if (*rows > capacity)
        *rows = capacity;
    return strip->host;
}

static CUresult launch_horizontal(ImageGpuWork *work, CUdeviceptr source, CUdeviceptr output, int first_row, int rows)
{
    void *args[] = {&source, &output, &work->x.spans, &work->x.coefficients, &work->x.max_taps,
        &work->x.precision, &work->source_pitch, &work->width, &first_row, &rows, &work->pixel_vectors};
    if (work->shared_bytes != 0)
        return cuLaunchKernel(work->gpu->horizontal_tile, (work->width + HORIZONTAL_COLUMNS - 1) / HORIZONTAL_COLUMNS,
            (rows + HORIZONTAL_ROWS - 1) / HORIZONTAL_ROWS, 1, HORIZONTAL_COLUMNS, HORIZONTAL_ROWS, 1, work->shared_bytes, work->stream, args, NULL);
    return cuLaunchKernel(work->gpu->horizontal_wide, (work->width + WIDE_COLUMNS - 1) / WIDE_COLUMNS,
        rows, 1, WIDE_COLUMNS * 32, 1, 1, 0, work->stream, args, NULL);
}

static CUresult launch_vertical_strip(ImageGpuWork *work, CUdeviceptr source, int first_row, int rows)
{
    const RtxImageResizeSpan *spans = (const RtxImageResizeSpan *)(work->host_axes + work->x.bytes);
    int first_output = work->vertical_finished;
    int end = first_row + rows;
    int limit = first_output;
    while (limit < work->height && spans[limit].first < end)
        ++limit;
    while (work->vertical_finished < limit && spans[work->vertical_finished].first + spans[work->vertical_finished].count <= end)
        ++work->vertical_finished;
    if (limit == first_output)
        return CUDA_SUCCESS;

    void *args[] = {&source, &work->intermediate, &work->partial[work->next_strip ^ 1], &work->partial[work->next_strip],
        &work->y.spans, &work->y.coefficients, &work->y.max_taps, &work->y.precision, &work->source_width, &first_row, &rows,
        &first_output, &work->pending_rows};
    return cuLaunchKernel(work->gpu->vertical_strip, ((unsigned int)work->source_width + VERTICAL_COLUMNS - 1) / VERTICAL_COLUMNS,
        limit - first_output, 1, VERTICAL_COLUMNS, 1, 1, 0, work->stream, args, NULL);
}

static bool image_gpu_commit(void *user, int first_row, int rows, RtxError *error)
{
    ImageGpuWork *work = user;
    assert(first_row == work->next_row && rows > 0 && rows <= work->strip_rows && rows <= work->source_height - first_row);
    ImageGpuStrip *strip = &work->strips[work->next_strip];
    bool filter = work->vertical_first || work->x.max_taps != 0;
    CUdeviceptr target = filter ? work->device_strip : work->intermediate + (size_t)first_row * work->source_pitch;

    size_t bytes = (size_t)rows * work->source_pitch;
    CUresult status = cuMemcpyHtoDAsync(target, strip->host, bytes, work->stream);
    if (!cuda_ok(status, error, "upload RGB strip") || !cuda_ok(cuEventRecord(strip->uploaded, work->stream), error, "record RGB strip upload"))
        return false;
    if (filter)
    {
        status = work->vertical_first ? launch_vertical_strip(work, target, first_row, rows) : launch_horizontal(work, target, work->intermediate, first_row, rows);
        if (!cuda_ok(status, error, "launch streamed resize"))
            return false;
    }
    strip->pending = true;
    work->next_strip ^= 1;
    work->next_row += rows;
    return true;
}

static bool image_gpu_finish(ImageGpuWork *work, int orientation, RtxError *error)
{
    assert(work->scratch != 0 && work->next_row == work->source_height);
    assert(!work->vertical_first || work->vertical_finished == work->height);
    if (orientation != work->orientation)
        return image_gpu_error(error, 400, "inconsistent image orientation");
    if (image_gpu_now_us() / 1000 >= work->deadline)
        return image_gpu_error(error, 422, "image processing deadline exceeded");
    if (orientation >= 5)
    {
        int columns = work->image.patch_columns;
        work->image.patch_columns = work->image.patch_rows;
        work->image.patch_rows = columns;
    }
    int valid_patches = work->image.patch_columns * work->image.patch_rows;
    int padded_patches = (valid_patches + VISION_ROW_ALIGNMENT - 1) / VISION_ROW_ALIGNMENT * VISION_ROW_ALIGNMENT;
    if (work->vertical_first && work->x.max_taps != 0)
    {
        if (!cuda_ok(launch_horizontal(work, work->intermediate, work->resized, 0, work->height), error, "launch final horizontal resize"))
            return false;
    }
    else if (!work->vertical_first && work->y.max_taps != 0)
    {
        void *args[] = {&work->intermediate, &work->resized, &work->y.spans, &work->y.coefficients, &work->y.max_taps, &work->y.precision, &work->width};
        if (!cuda_ok(cuLaunchKernel(work->gpu->vertical, (work->width + VERTICAL_COLUMNS - 1) / VERTICAL_COLUMNS,
            work->height, 1, VERTICAL_COLUMNS, 1, 1, 0, work->stream, args, NULL), error, "launch vertical resize"))
            return false;
    }

    void *args[] = {&work->resized, &work->patches, &work->width, &work->height, &work->image.patch_columns, &valid_patches, &orientation};
    return cuda_ok(cuLaunchKernel(work->gpu->pack, padded_patches, 1, 1, 128, 1, 1, 0, work->stream, args, NULL), error, "launch BF16 patch packing");
}

static void image_gpu_destroy_work(ImageGpuWork *work)
{
    if (work->scratch != 0)
        cuMemFree(work->scratch);
    if (work->patches != 0)
        cuMemFree(work->patches);
    for (size_t i = 0; i < sizeof(work->strips) / sizeof(work->strips[0]); ++i)
    {
        ImageGpuStrip *strip = &work->strips[i];
        if (strip->uploaded != NULL)
            cuEventDestroy(strip->uploaded);
    }
    if (work->pinned != NULL)
        cuMemFreeHost(work->pinned);
    if (work->stream != NULL)
        cuStreamDestroy(work->stream);
    free(work);
}

static void image_gpu_reap(RtxImageGpu *gpu)
{
    ImageGpuWork *settled[sizeof(gpu->jobs) / sizeof(gpu->jobs[0])] = {0};
    pthread_mutex_lock(&gpu->jobs_mutex);
    for (size_t i = 0; i < sizeof(gpu->jobs) / sizeof(gpu->jobs[0]); ++i)
    {
        ImageGpuWork *previous = gpu->jobs[i];
        if (previous != NULL && previous->retired && cuStreamQuery(previous->stream) != CUDA_ERROR_NOT_READY)
        {
            settled[i] = previous;
            gpu->jobs[i] = NULL;
        }
    }
    pthread_mutex_unlock(&gpu->jobs_mutex);
    for (size_t i = 0; i < sizeof(settled) / sizeof(settled[0]); ++i)
        if (settled[i] != NULL)
            image_gpu_destroy_work(settled[i]);
}

static bool image_gpu_claim(ImageGpuWork *work, RtxImageTiming *clock, RtxError *error)
{
    RtxImageGpu *gpu = work->gpu;
    do
    {
        if (image_gpu_now_us() / 1000 >= rtx_image_work_deadline(clock))
            return image_gpu_error(error, 422, "image processing deadline exceeded");
        image_gpu_reap(gpu);
        pthread_mutex_lock(&gpu->jobs_mutex);
        for (size_t i = 0; i < sizeof(gpu->jobs) / sizeof(gpu->jobs[0]); ++i)
            if (gpu->jobs[i] == NULL)
            {
                gpu->jobs[i] = work;
                work->claimed = true;
                break;
            }
        pthread_mutex_unlock(&gpu->jobs_mutex);
        if (work->claimed)
            return true;
    } while (rtx_image_admission_retry(clock));
    return image_gpu_error(error, 503, "image processing CUDA streams are busy");
}

static void image_gpu_unclaim(ImageGpuWork *work, bool complete)
{
    if (!work->claimed)
    {
        image_gpu_destroy_work(work);
        return;
    }
    RtxImageGpu *gpu = work->gpu;
    pthread_mutex_lock(&gpu->jobs_mutex);
    if (complete)
    {
        size_t i = gpu->jobs[0] == work ? 0 : 1;
        assert(gpu->jobs[i] == work);
        gpu->jobs[i] = NULL;
    }
    else
        work->retired = true;
    pthread_mutex_unlock(&gpu->jobs_mutex);
    if (complete)
        image_gpu_destroy_work(work);
}

static bool image_gpu_prepare(RtxImageGpu *gpu, bool base64, const char *mime, const char *data, size_t length,
    uint64_t deadline_ms, RtxImage *image, CUdeviceptr *patches, RtxError *error)
{
    *image = (RtxImage){0};
    *patches = 0;
    uint64_t start = image_gpu_now_us();
    if (start == UINT64_MAX || (deadline_ms != 0 && start / 1000 >= deadline_ms))
        return image_gpu_error(error, 422, "image processing deadline exceeded");

    ImageGpuWork *work = calloc(1, sizeof(*work));
    if (work == NULL)
        return image_gpu_error(error, 503, "cannot allocate image processing state");
    work->gpu = gpu;
    RtxImageSink sink = {work, image_gpu_begin, image_gpu_acquire, image_gpu_commit};
    int orientation = 1;
    bool ok = base64 ? rtx_image_decode_base64(mime, data, length, deadline_ms, &sink, &orientation, error) :
        rtx_image_decode_url(data, length, deadline_ms, &sink, &orientation, error);
    if (ok)
        ok = image_gpu_finish(work, orientation, error);
    if (work->scratch != 0)
    {
        CUresult released = cuMemFreeAsync(work->scratch, work->stream);
        if (released == CUDA_SUCCESS)
            work->scratch = 0;
        if (ok)
            ok = cuda_ok(released, error, "release resize workspace");
    }
    bool complete = ok && image_gpu_wait(work->stream, NULL, work->deadline, error, "finish image preparation");
    ok = complete;

    uint64_t end = image_gpu_now_us();
    if (ok && end / 1000 >= work->deadline)
        ok = image_gpu_error(error, 422, "image processing deadline exceeded");
    if (ok)
    {
        work->image.prepare_us = end - start;
        *image = work->image;
        *patches = work->patches;
        work->patches = 0;
    }
    else if (work->patches != 0 && cuMemFreeAsync(work->patches, work->stream) == CUDA_SUCCESS)
    {
        work->patches = 0;
        complete = false;
    }
    /* A timed-out job keeps its staging until the private stream completes. There are two slots per CUDA context. */
    if (!complete)
        complete = work->stream == NULL || cuStreamQuery(work->stream) != CUDA_ERROR_NOT_READY;
    image_gpu_unclaim(work, complete);
    return ok;
}

bool rtx_image_gpu_prepare(RtxImageGpu *gpu, const char *url, size_t length, uint64_t deadline_ms,
    RtxImage *image, CUdeviceptr *patches, RtxError *error)
{
    return image_gpu_prepare(gpu, false, NULL, url, length, deadline_ms, image, patches, error);
}

bool rtx_image_gpu_prepare_base64(RtxImageGpu *gpu, const char *mime, const char *data, size_t length,
    uint64_t deadline_ms, RtxImage *image, CUdeviceptr *patches, RtxError *error)
{
    return image_gpu_prepare(gpu, true, mime, data, length, deadline_ms, image, patches, error);
}
