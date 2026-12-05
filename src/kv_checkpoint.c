/* Included by batch.c after kv_cache.c. A checkpoint owns immutable committed rows. */
#include <errno.h>
#include <unistd.h>

/* Checkpoints can outlive their scheduler and share GPU backing. Only count
 * a release once the last device reader has returned and CUDA frees it. */
static atomic_uint_fast64_t checkpoint_reclaim_epoch;
static atomic_uint_fast64_t checkpoint_ram_version;

struct RtxCheckpoint
{
    atomic_uint refs;
    pthread_mutex_t mutex;
    CUcontext context;
    CUdeviceptr device;
    RtxKvSlice *slices;
    void *host;
    /* Standalone backing for the shared prefix of the global planes only. */
    RtxCheckpoint *global_base;
    size_t bytes, copy_count;
    uint64_t status_visit;
    unsigned readers;
    bool spilling, global_only;
    uint32_t position, shared_position;
    uint32_t tokens[];
};

typedef struct
{
    CUcontext context;
    CUdeviceptr device;
    const RtxKvSlice *slices;
    const void *host;
    size_t copy_count;
} RtxCheckpointView;

static size_t checkpoint_global_size(uint32_t position)
{
    return (size_t)position * 10 * 4128;
}

static size_t checkpoint_payload_size(uint32_t position)
{
    uint32_t local = position < 1024 ? position : 1024;
    return checkpoint_global_size(position) + (size_t)local * 50 * 8320 + 5376 * sizeof(uint16_t);
}

static RtxCheckpoint *checkpoint_new(uint32_t position, bool global_only, RtxError *error)
{
    size_t token_bytes = global_only ? 0 : (size_t)position * sizeof(uint32_t);
    RtxCheckpoint *checkpoint = calloc(1, sizeof(*checkpoint) + token_bytes);
    if (checkpoint == NULL || pthread_mutex_init(&checkpoint->mutex, NULL) != 0)
    {
        free(checkpoint);
        rtx_error(error, "Cannot allocate continuation checkpoint");
        return NULL;
    }
    atomic_init(&checkpoint->refs, 1);
    checkpoint->position = position;
    checkpoint->global_only = global_only;
    checkpoint->bytes = global_only ? checkpoint_global_size(position) : checkpoint_payload_size(position);
    return checkpoint;
}

RtxCheckpoint *rtx_checkpoint_retain(RtxCheckpoint *checkpoint)
{
    if (checkpoint != NULL)
        atomic_fetch_add_explicit(&checkpoint->refs, 1, memory_order_relaxed);
    return checkpoint;
}

static void checkpoint_free_device(CUcontext context, CUdeviceptr device)
{
    if (device != 0 && cuCtxPushCurrent(context) == CUDA_SUCCESS)
    {
        if (cuMemFree(device) == CUDA_SUCCESS)
            atomic_fetch_add_explicit(&checkpoint_reclaim_epoch, 1, memory_order_relaxed);
        kv_pop_context(NULL);
    }
}

void rtx_checkpoint_release(RtxCheckpoint *checkpoint)
{
    if (checkpoint == NULL || atomic_fetch_sub_explicit(&checkpoint->refs, 1, memory_order_acq_rel) != 1)
        return;
    assert(checkpoint->readers == 0 && !checkpoint->spilling);
    checkpoint_free_device(checkpoint->context, checkpoint->device);
    rtx_checkpoint_release(checkpoint->global_base);
    free(checkpoint->slices);
    free(checkpoint->host);
    pthread_mutex_destroy(&checkpoint->mutex);
    free(checkpoint);
}

uint32_t rtx_checkpoint_tokens(const RtxCheckpoint *checkpoint, const uint32_t **ids)
{
    if (ids != NULL)
        *ids = checkpoint != NULL ? checkpoint->tokens : NULL;
    return checkpoint != NULL ? checkpoint->position : 0;
}

uint64_t rtx_checkpoint_status_ram(RtxCheckpoint *checkpoint, uint64_t visit)
{
    if (checkpoint == NULL || checkpoint->status_visit == visit)
        return 0;
    checkpoint->status_visit = visit;
    pthread_mutex_lock(&checkpoint->mutex);
    uint64_t bytes = sizeof(*checkpoint);
    if (!checkpoint->global_only)
        bytes += (size_t)checkpoint->position * sizeof(*checkpoint->tokens);
    if (checkpoint->host != NULL)
        bytes += checkpoint->bytes;
    if (checkpoint->slices != NULL)
        bytes += checkpoint->copy_count * sizeof(*checkpoint->slices);
    bytes += rtx_checkpoint_status_ram(checkpoint->global_base, visit);
    pthread_mutex_unlock(&checkpoint->mutex);
    return bytes;
}

uint64_t rtx_checkpoint_status_version(void)
{
    return atomic_load_explicit(&checkpoint_ram_version, memory_order_relaxed);
}

static CUcontext checkpoint_own_context(RtxCheckpoint *checkpoint)
{
    pthread_mutex_lock(&checkpoint->mutex);
    CUcontext context = checkpoint->host != NULL ? NULL : checkpoint->context;
    pthread_mutex_unlock(&checkpoint->mutex);
    return context;
}

static RtxCheckpoint *checkpoint_retain_base(RtxCheckpoint *checkpoint)
{
    if (checkpoint->shared_position == 0)
        return NULL;
    pthread_mutex_lock(&checkpoint->mutex);
    RtxCheckpoint *base = rtx_checkpoint_retain(checkpoint->global_base);
    pthread_mutex_unlock(&checkpoint->mutex);
    return base;
}

static void checkpoint_replace_base(RtxCheckpoint *checkpoint, RtxCheckpoint *base)
{
    pthread_mutex_lock(&checkpoint->mutex);
    RtxCheckpoint *previous = checkpoint->global_base;
    checkpoint->global_base = base;
    atomic_fetch_add_explicit(&checkpoint_ram_version, 1, memory_order_relaxed);
    pthread_mutex_unlock(&checkpoint->mutex);
    rtx_checkpoint_release(previous);
}

static CUcontext checkpoint_context(RtxCheckpoint *checkpoint)
{
    pthread_mutex_lock(&checkpoint->mutex);
    CUcontext context = checkpoint->host == NULL ? checkpoint->context : NULL;
    if (context != NULL && checkpoint->global_base != NULL && checkpoint_own_context(checkpoint->global_base) != context)
        context = NULL;
    pthread_mutex_unlock(&checkpoint->mutex);
    return context;
}

bool rtx_checkpoint_on_device(RtxCheckpoint *checkpoint)
{
    if (checkpoint == NULL)
        return false;
    pthread_mutex_lock(&checkpoint->mutex);
    bool on_device = (checkpoint->host == NULL && checkpoint->context != NULL) ||
        (checkpoint->global_base != NULL && checkpoint_own_context(checkpoint->global_base) != NULL);
    pthread_mutex_unlock(&checkpoint->mutex);
    return on_device;
}

static RtxCheckpointView checkpoint_pin(RtxCheckpoint *checkpoint)
{
    pthread_mutex_lock(&checkpoint->mutex);
    RtxCheckpointView view = {.host = checkpoint->host};
    if (view.host == NULL)
    {
        view = (RtxCheckpointView){checkpoint->context, checkpoint->device, checkpoint->slices, NULL, checkpoint->copy_count};
        checkpoint->readers++;
    }
    pthread_mutex_unlock(&checkpoint->mutex);
    return view;
}

static void checkpoint_unpin(RtxCheckpoint *checkpoint, RtxCheckpointView view)
{
    if (view.host != NULL)
        return;
    CUdeviceptr free_device = 0;
    RtxKvSlice *free_slices = NULL;
    pthread_mutex_lock(&checkpoint->mutex);
    assert(checkpoint->readers != 0);
    if (--checkpoint->readers == 0 && checkpoint->host != NULL)
    {
        free_device = checkpoint->device;
        free_slices = checkpoint->slices;
        checkpoint->device = 0;
        checkpoint->slices = NULL;
        if (free_slices != NULL)
            atomic_fetch_add_explicit(&checkpoint_ram_version, 1, memory_order_relaxed);
    }
    pthread_mutex_unlock(&checkpoint->mutex);
    checkpoint_free_device(view.context, free_device);
    free(free_slices);
}

static bool checkpoint_reserve_host(uint64_t bytes, RtxError *error)
{
    if (rtx_host_budget_try_reserve(bytes))
        return true;
    rtx_error(error, "Insufficient host memory for continuation checkpoint");
    return false;
}

static bool checkpoint_io(int fd, uint64_t *offset, void *buffer, size_t bytes, bool output, RtxError *error)
{
    size_t done = 0;
    bool sequential = *offset == UINT64_MAX;
    while (done < bytes)
    {
        size_t chunk = bytes - done < 16 * 1024 * 1024 ? bytes - done : 16 * 1024 * 1024;
        if (!sequential && (*offset > INT64_MAX || chunk > (uint64_t)INT64_MAX - *offset))
        {
            rtx_error(error, "Continuation checkpoint file offset exceeds the descriptor limit");
            return false;
        }
        char *data = (char *)buffer + done;
        ssize_t transferred = output ? (sequential ? write(fd, data, chunk) : pwrite(fd, data, chunk, (off_t)*offset)) :
            (sequential ? read(fd, data, chunk) : pread(fd, data, chunk, (off_t)*offset));
        if (transferred < 0 && errno == EINTR)
            continue;
        if (transferred <= 0)
        {
            rtx_error(error, "Cannot %s continuation checkpoint: %s", output ? "write" : "read",
                transferred == 0 ? "unexpected end of data" : strerror(errno));
            return false;
        }
        done += (size_t)transferred;
        if (!sequential)
            *offset += (uint64_t)transferred;
    }
    return true;
}

typedef struct
{
    RtxCheckpointView view;
    CUstream stream;
    uint8_t *buffer;
    size_t capacity, index, slice_offset;
} RtxCheckpointDownload;

static size_t checkpoint_download_capacity(size_t bytes)
{
    return bytes < 8 * 1024 * 1024 ? bytes : 8 * 1024 * 1024;
}

static bool checkpoint_download_start(RtxCheckpointDownload *download, size_t capacity, RtxError *error)
{
    assert(download->view.host == NULL && download->view.device != 0);
    download->capacity = capacity;
    return rtx_gpu_ok(cuStreamCreate(&download->stream, CU_STREAM_NON_BLOCKING), error, "create checkpoint download stream") &&
        rtx_gpu_ok(cuMemHostAlloc((void **)&download->buffer, download->capacity, CU_MEMHOSTALLOC_PORTABLE),
            error, "allocate checkpoint download staging");
}

static CUresult checkpoint_download_enqueue(RtxCheckpointDownload *download, uint8_t *buffer, size_t bytes)
{
    assert(bytes <= download->capacity);
    size_t at = 0;
    CUresult status = CUDA_SUCCESS;
    while (at < bytes && status == CUDA_SUCCESS)
    {
        size_t chunk = bytes - at;
        CUdeviceptr address = download->view.device + download->slice_offset;
        if (download->view.slices != NULL)
        {
            assert(download->index < download->view.copy_count);
            const RtxKvSlice *slice = &download->view.slices[download->index];
            if (chunk > slice->bytes - download->slice_offset)
                chunk = slice->bytes - download->slice_offset;
            address = slice->address + download->slice_offset;
        }
        status = cuMemcpyDtoHAsync(buffer + at, address, chunk, download->stream);
        at += chunk;
        download->slice_offset += chunk;
        if (download->view.slices != NULL && download->slice_offset == download->view.slices[download->index].bytes)
        {
            download->index++;
            download->slice_offset = 0;
        }
    }
    return status;
}

static bool checkpoint_download_finish(RtxCheckpointDownload *download, CUresult status, RtxError *error)
{
    CUresult completed = cuStreamSynchronize(download->stream);
    return rtx_gpu_ok(status, error, "download continuation checkpoint") &&
        rtx_gpu_ok(completed, error, "finish checkpoint download");
}

static void checkpoint_download_end(RtxCheckpointDownload *download)
{
    if (download->stream != NULL)
        cuStreamDestroy(download->stream);
    if (download->buffer != NULL)
        cuMemFreeHost(download->buffer);
}

/* All local layers occupy their useful prefix (or complete physical ring),
 * and global layers retain their absolute row indexing in each plane. */
static size_t checkpoint_plane_bytes(uint32_t position, uint32_t plane, bool global_only)
{
    assert(plane <= 240);
    if (plane == 240)
        return global_only ? 0 : 5376 * sizeof(uint16_t);
    bool global = (plane / 4) % 6 == 5;
    if (global_only && !global)
        return 0;
    size_t stride = plane % 4 < 2 ? (global ? 2048 : 4096) : (global ? 16 : 64);
    return (global || position < 1024 ? position : 1024) * stride;
}

static size_t checkpoint_owned_plane(const RtxCheckpoint *checkpoint, uint32_t plane)
{
    return checkpoint_plane_bytes(checkpoint->position, plane, checkpoint->global_only) -
        checkpoint_plane_bytes(checkpoint->shared_position, plane, true);
}

/* The saved base must supply every shared row from one immutable allocation. */
static RtxCheckpoint *checkpoint_global_backing(RtxCheckpoint *checkpoint, uint32_t position)
{
    if (checkpoint->shared_position == 0)
        return rtx_checkpoint_retain(checkpoint);
    return checkpoint->shared_position >= position ? checkpoint_retain_base(checkpoint) : NULL;
}

bool rtx_checkpoint_spill(RtxCheckpoint *checkpoint, RtxError *error)
{
    if (checkpoint == NULL)
        return true;
    RtxCheckpoint *base = checkpoint_retain_base(checkpoint);
    bool base_ready = rtx_checkpoint_spill(base, error);
    rtx_checkpoint_release(base);
    if (!base_ready)
        return false;
    pthread_mutex_lock(&checkpoint->mutex);
    bool ready = checkpoint->host != NULL;
    bool busy = checkpoint->spilling;
    if (!ready && !busy)
        checkpoint->spilling = true;
    pthread_mutex_unlock(&checkpoint->mutex);
    if (ready)
        return true;
    if (busy)
    {
        rtx_error(error, "Continuation checkpoint is already moving to host memory");
        return false;
    }

    size_t staging = checkpoint_download_capacity(checkpoint->bytes);
    uint64_t reservation = checkpoint->bytes + staging;
    bool reserved = checkpoint_reserve_host(reservation, error);
    uint8_t *host = reserved ? malloc(checkpoint->bytes) : NULL;
    if (reserved && host == NULL)
        rtx_error(error, "Cannot allocate continuation checkpoint host memory");
    RtxCheckpointDownload download = {.view = checkpoint_pin(checkpoint)};
    bool success = false;
    if (host != NULL && rtx_gpu_ok(cuCtxPushCurrent(download.view.context), error, "activate checkpoint download context"))
    {
        success = checkpoint_download_start(&download, staging, error);
        rtx_host_budget_release(staging);
        reservation -= staging;
        for (size_t at = 0; success && at < checkpoint->bytes;)
        {
            size_t bytes = checkpoint->bytes - at < download.capacity ? checkpoint->bytes - at : download.capacity;
            CUresult queued = checkpoint_download_enqueue(&download, download.buffer, bytes);
            success = checkpoint_download_finish(&download, queued, error);
            if (success)
                memcpy(host + at, download.buffer, bytes);
            at += bytes;
        }
        checkpoint_download_end(&download);
        success = kv_pop_context(success ? error : NULL) && success;
    }
    pthread_mutex_lock(&checkpoint->mutex);
    if (success)
    {
        checkpoint->host = host;
        atomic_fetch_add_explicit(&checkpoint_ram_version, 1, memory_order_relaxed);
    }
    checkpoint->spilling = false;
    pthread_mutex_unlock(&checkpoint->mutex);
    checkpoint_unpin(checkpoint, download.view);
    if (!success)
        free(host);
    if (reserved)
        rtx_host_budget_release(reservation);
    return success;
}

static uint64_t checkpoint_encoded_size(uint32_t position, uint32_t base)
{
    return sizeof(uint32_t) + (size_t)(position - base) * sizeof(uint32_t) +
        checkpoint_payload_size(position) - checkpoint_global_size(base);
}

uint64_t rtx_checkpoint_max_pair_size(void)
{
    return checkpoint_encoded_size(262144, 0) + checkpoint_encoded_size(262144, 262144);
}

static uint32_t checkpoint_position_from_size(uint64_t length, uint32_t base)
{
    uint32_t first = base != 0 ? base : 1, last = 262144;
    while (first < last)
    {
        uint32_t middle = first + (last - first) / 2;
        if (checkpoint_encoded_size(middle, base) < length)
            first = middle + 1;
        else
            last = middle;
    }
    return checkpoint_encoded_size(first, base) == length ? first : 0;
}

static uint64_t checkpoint_read_bytes(uint32_t position, uint32_t shared)
{
    return sizeof(RtxCheckpoint) + (size_t)position * sizeof(uint32_t) + checkpoint_payload_size(position) - checkpoint_global_size(shared);
}

uint64_t rtx_checkpoint_import_bytes(uint64_t length, uint64_t base_length)
{
    uint32_t base = base_length != 0 ? checkpoint_position_from_size(base_length, 0) : 0;
    if (base_length != 0 && base == 0)
        return 0;
    uint32_t position = checkpoint_position_from_size(length, base);
    return position != 0 ? checkpoint_read_bytes(position, base) : 0;
}

uint64_t rtx_checkpoint_size(RtxCheckpoint *checkpoint)
{
    return checkpoint != NULL ? checkpoint_encoded_size(checkpoint->position, 0) : 0;
}

uint64_t rtx_checkpoint_size_for_tokens(uint32_t count)
{
    return count != 0 && count <= 262144 ? checkpoint_encoded_size(count, 0) : 0;
}

uint64_t rtx_checkpoint_suffix_size(const RtxCheckpoint *checkpoint, const RtxCheckpoint *base)
{
    if (checkpoint == NULL || base == NULL || base->position > checkpoint->position ||
        memcmp(checkpoint->tokens, base->tokens, (size_t)base->position * sizeof(uint32_t)) != 0)
        return 0;
    return checkpoint_encoded_size(checkpoint->position, base->position);
}

typedef struct
{
    int fd;
    uint64_t offset;
    RtxCheckpointWrite write;
    void *user;
} RtxCheckpointOutput;

static bool checkpoint_write_bytes(RtxCheckpointOutput *output, void *buffer, size_t size, RtxError *error)
{
    if (output->write == NULL)
        return checkpoint_io(output->fd, &output->offset, buffer, size, true, error);
    if (size == 0 || output->write(output->user, buffer, size))
        return true;
    rtx_error(error, "Cannot write continuation checkpoint: %s", strerror(errno));
    return false;
}

static bool checkpoint_write_range(RtxCheckpointOutput *output, RtxCheckpointDownload *download, RtxCheckpointView view,
    size_t packed_offset, uint32_t plane, size_t plane_offset, size_t bytes, RtxError *error)
{
    if (bytes == 0)
        return true;
    if (view.host != NULL)
        return checkpoint_write_bytes(output, (char *)view.host + packed_offset + plane_offset, bytes, error);
    download->view = view;
    download->index = plane;
    download->slice_offset = (view.slices == NULL ? packed_offset : 0) + plane_offset;
    /* Large ranges alternate buffers so the next GPU copy runs while this chunk is written. */
    size_t window = bytes > download->capacity ? download->capacity / 2 : download->capacity;
    size_t chunk = bytes < window ? bytes : window;
    uint8_t *buffer = download->buffer;
    CUresult queued = checkpoint_download_enqueue(download, buffer, chunk);
    for (;;)
    {
        if (!checkpoint_download_finish(download, queued, error))
            return false;
        uint8_t *ready = buffer;
        size_t ready_bytes = chunk;
        bytes -= chunk;
        chunk = bytes < window ? bytes : window;
        if (chunk != 0)
        {
            buffer = buffer == download->buffer ? download->buffer + window : download->buffer;
            queued = checkpoint_download_enqueue(download, buffer, chunk);
        }
        if (!checkpoint_write_bytes(output, ready, ready_bytes, error))
        {
            if (chunk != 0)
                cuStreamSynchronize(download->stream);
            return false;
        }
        if (chunk == 0)
            return true;
    }
}

static bool checkpoint_write(RtxCheckpoint *checkpoint, uint32_t base, RtxCheckpointOutput *output,
    uint64_t *written, RtxError *error)
{
    if (checkpoint == NULL)
    {
        rtx_error(error, "Missing continuation checkpoint");
        return false;
    }
    *written = 0;
    uint32_t position = checkpoint->position;
    if (!checkpoint_write_bytes(output, &position, sizeof(position), error) ||
        !checkpoint_write_bytes(output, checkpoint->tokens + base, (size_t)(position - base) * sizeof(uint32_t), error))
        return false;

    RtxCheckpointView own = checkpoint_pin(checkpoint), shared = {0};
    RtxCheckpoint *global = base < checkpoint->shared_position ? checkpoint_retain_base(checkpoint) : NULL;
    assert(global != NULL || base >= checkpoint->shared_position);
    if (global != NULL)
        shared = checkpoint_pin(global);
    CUcontext context = own.context != NULL ? own.context : shared.context;
    bool success = true;
    if (own.context != NULL && shared.context != NULL && own.context != shared.context)
    {
        rtx_error(error, "Continuation checkpoint has backing on distinct CUDA contexts");
        success = false;
    }
    RtxCheckpointDownload download = {.view = own.context != NULL ? own : shared};
    bool pushed = success && context != NULL && rtx_gpu_ok(cuCtxPushCurrent(context), error, "activate checkpoint write context");
    success = success && context == NULL;
    size_t staging = checkpoint_download_capacity(checkpoint_payload_size(position));
    if (pushed && checkpoint_reserve_host(staging, error))
    {
        success = checkpoint_download_start(&download, staging, error);
        rtx_host_budget_release(staging);
    }
    if (success && base == 0 && checkpoint->shared_position == 0)
        success = checkpoint_write_range(output, &download, own, 0, 0, 0, checkpoint->bytes, error);
    else
    {
        size_t own_at = 0, shared_at = 0;
        for (uint32_t plane = 0; success && plane <= 240; plane++)
        {
            size_t shared_bytes = checkpoint_plane_bytes(checkpoint->shared_position, plane, true);
            size_t skip = checkpoint_plane_bytes(base, plane, true);
            size_t own_bytes = checkpoint_owned_plane(checkpoint, plane);
            size_t own_skip = skip > shared_bytes ? skip - shared_bytes : 0;
            if (skip < shared_bytes)
                success = checkpoint_write_range(output, &download, shared, shared_at, plane, skip, shared_bytes - skip, error);
            if (success)
                success = checkpoint_write_range(output, &download, own, own_at, plane, own_skip, own_bytes - own_skip, error);
            own_at += own_bytes;
            if (global != NULL)
                shared_at += checkpoint_owned_plane(global, plane);
        }
    }
    if (pushed)
    {
        checkpoint_download_end(&download);
        success = kv_pop_context(success ? error : NULL) && success;
    }
    checkpoint_unpin(checkpoint, own);
    if (global != NULL)
        checkpoint_unpin(global, shared);
    rtx_checkpoint_release(global);
    if (success)
        *written = checkpoint_encoded_size(position, base);
    return success;
}

bool rtx_checkpoint_write_to(RtxCheckpoint *checkpoint, const RtxCheckpoint *base, RtxCheckpointWrite write, void *user, uint64_t *written,
    RtxError *error)
{
    assert(write != NULL);
    if (base != NULL && rtx_checkpoint_suffix_size(checkpoint, base) == 0)
    {
        rtx_error(error, "Continuation checkpoint suffix does not extend its base");
        return false;
    }
    RtxCheckpointOutput output = {.write = write, .user = user};
    return checkpoint_write(checkpoint, base == NULL ? 0 : base->position, &output, written, error);
}

static RtxCheckpoint *checkpoint_read(RtxCheckpoint *base, int fd, uint64_t offset, uint64_t length,
    uint64_t *reserved, RtxError *error)
{
    uint32_t position, shared = base != NULL ? base->position : 0;
    if (length < sizeof(position) || length > checkpoint_encoded_size(262144, shared))
    {
        rtx_error(error, "Invalid continuation checkpoint length");
        return NULL;
    }
    if (!checkpoint_io(fd, &offset, &position, sizeof(position), false, error))
        return NULL;
    if (position == 0 || position < shared || position > 262144 || length != checkpoint_encoded_size(position, shared))
    {
        rtx_error(error, "Invalid continuation checkpoint position or length");
        return NULL;
    }
    uint64_t bytes = checkpoint_read_bytes(position, shared);
    if (reserved != NULL && *reserved < bytes)
    {
        rtx_error(error, "Continuation checkpoint exceeds the import reservation");
        return NULL;
    }
    if (reserved == NULL && !checkpoint_reserve_host(bytes, error))
        return NULL;
    RtxCheckpoint *checkpoint = checkpoint_new(position, false, error);
    if (checkpoint == NULL)
    {
        if (reserved == NULL)
            rtx_host_budget_release(bytes);
        return NULL;
    }
    if (shared != 0)
    {
        checkpoint->global_base = checkpoint_global_backing(base, shared);
        if (checkpoint->global_base == NULL)
        {
            rtx_error(error, "Continuation checkpoint base has no single backing for its global prefix");
            rtx_checkpoint_release(checkpoint);
            if (reserved == NULL)
                rtx_host_budget_release(bytes);
            return NULL;
        }
        memcpy(checkpoint->tokens, base->tokens, (size_t)shared * sizeof(uint32_t));
        checkpoint->shared_position = shared;
        checkpoint->bytes -= checkpoint_global_size(shared);
    }
    bool success = checkpoint_io(fd, &offset, checkpoint->tokens + shared, (size_t)(position - shared) * sizeof(uint32_t), false, error);
    if (success)
        for (size_t i = shared; i < position; i++)
            if (checkpoint->tokens[i] >= 262144)
            {
                rtx_error(error, "Continuation checkpoint contains an invalid token ID");
                success = false;
                break;
            }
    if (success)
    {
        checkpoint->host = malloc(checkpoint->bytes);
        if (checkpoint->host == NULL)
            rtx_error(error, "Cannot allocate continuation checkpoint host memory");
    }
    success = checkpoint->host != NULL;
    if (success)
        success = checkpoint_io(fd, &offset, checkpoint->host, checkpoint->bytes, false, error);
    if (!success)
    {
        rtx_checkpoint_release(checkpoint);
        checkpoint = NULL;
    }
    if (reserved != NULL && success)
        *reserved -= bytes;
    if (reserved == NULL || success)
        rtx_host_budget_release(bytes);
    return checkpoint;
}

RtxCheckpoint *rtx_checkpoint_read_reserved(RtxCheckpoint *base, int fd, uint64_t offset, uint64_t length,
    uint64_t *reserved, RtxError *error)
{
    assert(reserved != NULL);
    return checkpoint_read(base, fd, offset, length, reserved, error);
}

static RtxCheckpoint *checkpoint_capture(RtxBatch *batch, const uint32_t *prompt, uint32_t length,
    const uint32_t *completion, uint32_t completed, const Layer layers[60], CUdeviceptr norm, CUstream stream,
    uint32_t shared, bool global_only, RtxCheckpoint *base, CUdeviceptr *retired, size_t allocation_bytes, bool *exhausted,
    bool opportunistic, RtxError *error)
{
    if (exhausted != NULL)
        *exhausted = false;
    uint32_t position = length + completed;
    KvCopy copies[481];
    size_t count, bytes;
    CUcontext source_context = NULL;
    if (!kv_cache_layout(layers, norm, position, copies, &count, &bytes, error) ||
        !rtx_gpu_ok(cuCtxGetCurrent(&source_context), error, "get checkpoint capture context"))
        return NULL;
    if (source_context == NULL || bytes != checkpoint_payload_size(position) || count != 241)
    {
        rtx_error(error, "Continuation checkpoint capture layout differs from supported KV");
        return NULL;
    }
    RtxCheckpoint *checkpoint = checkpoint_new(position, global_only, error);
    if (checkpoint == NULL)
        return NULL;
    assert(shared <= position && (!global_only || shared == 0) && (base == NULL || base->shared_position == 0));
    checkpoint->shared_position = shared;
    checkpoint->global_base = rtx_checkpoint_retain(base);
    if (!global_only)
    {
        memcpy(checkpoint->tokens, prompt, (size_t)length * sizeof(uint32_t));
        if (completed != 0)
            memcpy(checkpoint->tokens + length, completion, (size_t)completed * sizeof(uint32_t));
    }

    if (shared != 0 || global_only)
    {
        count = bytes = 0;
        for (uint32_t plane = 0; plane <= 240; plane++)
        {
            size_t owned = checkpoint_owned_plane(checkpoint, plane);
            if (owned != 0)
            {
                size_t skip = checkpoint_plane_bytes(shared, plane, true);
                copies[count++] = (KvCopy){.source = copies[plane].source + skip, .bytes = owned};
                bytes += owned;
            }
        }
        checkpoint->bytes = bytes;
    }

    CUcontext destination_context = batch->engine->context;
    size_t slack = bytes / 2 < 64 * 1024 * 1024 ? bytes / 2 : 64 * 1024 * 1024;
    bool adopt = retired != NULL && *retired != 0 && allocation_bytes >= bytes && !global_only && shared == 0;
    CUresult allocation = CUDA_ERROR_OUT_OF_MEMORY;
    if (!adopt || allocation_bytes - bytes > slack)
    {
        bool remote = source_context != destination_context;
        if (remote && !rtx_gpu_ok(cuCtxPushCurrent(destination_context), error, "activate checkpoint destination"))
            goto failed;
        allocation = opportunistic ? cuMemAlloc(&checkpoint->device, bytes) :
            kv_cache_allocate(&batch->cache, destination_context, &checkpoint->device, bytes, false, NULL, NULL);
        if (allocation == CUDA_SUCCESS)
            checkpoint->context = destination_context;
        if (remote && !kv_pop_context(error))
            goto failed;
        if (allocation == CUDA_SUCCESS)
        {
            size_t at = 0;
            for (size_t i = 0; i < count; i++)
            {
                copies[i].destination = checkpoint->device + at;
                at += copies[i].bytes;
            }
            if (kv_copy_committed(source_context, destination_context, stream, copies, count, error))
                return checkpoint;
            goto failed;
        }
        if (allocation != CUDA_ERROR_OUT_OF_MEMORY)
        {
            rtx_gpu_ok(allocation, error, "allocate continuation checkpoint on device");
            goto failed;
        }
        if (!opportunistic)
            atomic_store_explicit(&batch->checkpoint_pressure, true, memory_order_relaxed);
    }

    if (adopt)
    {
        checkpoint->slices = malloc(count * sizeof(*checkpoint->slices));
        if (checkpoint->slices != NULL)
        {
            for (size_t i = 0; i < count; i++)
            {
                assert(copies[i].source >= *retired && copies[i].bytes <= allocation_bytes &&
                    copies[i].source - *retired <= allocation_bytes - copies[i].bytes);
                checkpoint->slices[i] = (RtxKvSlice){copies[i].source, copies[i].bytes};
            }
            checkpoint->copy_count = count;
            checkpoint->context = source_context;
            checkpoint->device = *retired;
            *retired = 0;
            return checkpoint;
        }
    }

    if (retired != NULL && shared != 0)
    {
        rtx_checkpoint_release(checkpoint);
        return checkpoint_capture(batch, prompt, length, completion, completed, layers, norm, stream, 0, false, NULL,
            retired, allocation_bytes, exhausted, opportunistic, error);
    }
    if (!(opportunistic ? rtx_host_budget_try_reserve(bytes) : rtx_engine_try_reserve_host(batch->engine, bytes)))
    {
        if (exhausted != NULL)
            *exhausted = true;
        rtx_error(error, "Insufficient host memory for continuation checkpoint");
        goto failed;
    }
    checkpoint->host = malloc(bytes);
    bool copied = checkpoint->host != NULL;
    if (!copied)
    {
        if (exhausted != NULL)
            *exhausted = true;
        rtx_error(error, "Cannot allocate continuation capture host memory");
    }
    size_t at = 0;
    for (size_t i = 0; copied && i < count; i++)
    {
        copied = rtx_gpu_ok(cuMemcpyDtoH((char *)checkpoint->host + at, copies[i].source, copies[i].bytes),
            error, "capture continuation KV in host memory");
        at += copies[i].bytes;
    }
    if (!copied)
    {
        free(checkpoint->host);
        checkpoint->host = NULL;
    }
    rtx_host_budget_release(bytes);
    if (copied)
        return checkpoint;

failed:
    rtx_checkpoint_release(checkpoint);
    return NULL;
}

static bool checkpoint_restore_host(const void *host, const KvCopy *copies, size_t count, size_t bytes,
    CUstream stream, RtxError *error)
{
    size_t capacity = checkpoint_download_capacity(bytes);
    uint8_t *buffer = NULL;
    CUresult allocated = CUDA_ERROR_OUT_OF_MEMORY;
    if (rtx_host_budget_try_reserve(capacity))
    {
        allocated = cuMemHostAlloc((void **)&buffer, capacity, CU_MEMHOSTALLOC_PORTABLE);
        rtx_host_budget_release(capacity);
    }
    if (allocated == CUDA_ERROR_OUT_OF_MEMORY)
    {
        if (!rtx_gpu_ok(cuStreamSynchronize(stream), error, "order host checkpoint restore"))
            return false;
        CUresult uploaded = CUDA_SUCCESS;
        for (size_t i = 0; i < count && uploaded == CUDA_SUCCESS; i++)
            uploaded = cuMemcpyHtoD(copies[i].destination, (const char *)host + copies[i].source, copies[i].bytes);
        CUresult completed = cuStreamSynchronize(CU_STREAM_LEGACY);
        return rtx_gpu_ok(uploaded, error, "restore continuation KV from host memory") &&
            rtx_gpu_ok(completed, error, "finish host checkpoint restore");
    }

    if (!rtx_gpu_ok(allocated, error, "allocate checkpoint restore staging"))
        return false;

    CUevent ready[2];
    unsigned events = 0;
    CUresult uploaded = CUDA_SUCCESS;
    if (bytes > capacity)
    {
        for (; events < 2; events++)
        {
            uploaded = cuEventCreate(&ready[events], CU_EVENT_DISABLE_TIMING);
            if (uploaded != CUDA_SUCCESS)
                break;
        }
        if (uploaded == CUDA_ERROR_OUT_OF_MEMORY)
            uploaded = CUDA_SUCCESS;
    }

    bool pipelined = events == 2;
    size_t stage_bytes = pipelined ? capacity / 2 : capacity;
    size_t index = 0, offset = 0;
    for (unsigned stage = 0; index < count && uploaded == CUDA_SUCCESS;)
    {
        uint8_t *staging = buffer + stage * stage_bytes;
        /* A stage can be filled again once all its queued copies have completed. */
        if (pipelined)
            uploaded = cuEventSynchronize(ready[stage]);
        for (size_t at = 0; at < stage_bytes && index < count && uploaded == CUDA_SUCCESS;)
        {
            const KvCopy *copy = copies + index;
            size_t chunk = copy->bytes - offset < stage_bytes - at ? copy->bytes - offset : stage_bytes - at;
            memcpy(staging + at, (const char *)host + copy->source + offset, chunk);
            uploaded = cuMemcpyHtoDAsync(copy->destination + offset, staging + at, chunk, stream);
            at += chunk;
            offset += chunk;
            if (offset == copy->bytes)
            {
                index++;
                offset = 0;
            }
        }
        if (uploaded == CUDA_SUCCESS && index < count)
            uploaded = pipelined ? cuEventRecord(ready[stage], stream) : cuStreamSynchronize(stream);
        if (pipelined)
            stage = 1 - stage;
    }
    /* Drain partial submissions before releasing their pinned source. */
    CUresult completed = cuStreamSynchronize(stream);
    bool success = rtx_gpu_ok(uploaded, error, "upload continuation checkpoint") &&
        rtx_gpu_ok(completed, error, "finish checkpoint upload");
    while (events != 0)
        success = rtx_gpu_ok(cuEventDestroy(ready[--events]), success ? error : NULL, "release checkpoint restore event") && success;
    return rtx_gpu_ok(cuMemFreeHost(buffer), success ? error : NULL, "release checkpoint restore staging") && success;
}

static bool checkpoint_restore_backing(RtxCheckpoint *checkpoint, RtxCheckpoint *backing, const KvCopy layout[481], bool shared,
    CUcontext context, CUstream stream, RtxRequestLog *log, RtxRequestGpuRole gpu, RtxError *error)
{
    KvCopy copies[481];
    size_t count = 0, bytes = 0, at = 0;
    uint64_t start = log != NULL ? rtx_request_log_now_us() : 0;
    RtxCheckpointView view = checkpoint_pin(backing);
    bool success = false;
    if (view.slices != NULL && view.copy_count != 241)
    {
        rtx_error(error, "Continuation checkpoint slice count differs from live KV");
        goto done;
    }
    for (uint32_t plane = 0; plane <= 240; plane++)
    {
        size_t owned = checkpoint_owned_plane(backing, plane);
        size_t prefix = checkpoint_plane_bytes(checkpoint->shared_position, plane, true);
        size_t copied = shared ? prefix : owned;
        if (copied != 0)
        {
            if (view.slices != NULL && view.slices[plane].bytes != owned)
            {
                rtx_error(error, "Continuation checkpoint slice differs from live KV");
                goto done;
            }
            assert(copied <= owned && layout[plane].bytes >= copied + (shared ? 0 : prefix));
            CUdeviceptr source = view.slices == NULL ? view.device + at : view.slices[plane].address;
            copies[count++] = (KvCopy){source, layout[plane].destination + (shared ? 0 : prefix), copied};
            bytes += copied;
        }
        at += owned;
    }
    if (view.host != NULL)
        success = checkpoint_restore_host(view.host, copies, count, bytes, stream, error);
    else if (context == view.context)
        success = kv_copy_committed(view.context, context, stream, copies, count, error);
    else if (rtx_gpu_ok(cuStreamSynchronize(stream), error, "order checkpoint restore on destination") &&
        rtx_gpu_ok(cuCtxPushCurrent(view.context), error, "activate checkpoint restore source"))
    {
        success = kv_copy_committed(view.context, context, CU_STREAM_PER_THREAD, copies, count, error);
        success = kv_pop_context(success ? error : NULL) && success;
    }

done:
    if (log != NULL)
        rtx_request_log_add(log, (RtxRequestAction){.kind = RTX_REQUEST_RESTORE, .gpu = gpu,
            .source = view.host != NULL ? RTX_REQUEST_SOURCE_HOST : RTX_REQUEST_SOURCE_DECODE,
            .destination = gpu == RTX_REQUEST_GPU_DECODE ? RTX_REQUEST_SOURCE_DECODE : RTX_REQUEST_SOURCE_PREFILL,
            .start_us = start, .end_us = rtx_request_log_now_us(), .tokens = shared ? checkpoint->shared_position : checkpoint->position,
            .bytes = success ? bytes : 0, .failed = !success});
    checkpoint_unpin(backing, view);
    return success;
}

static bool checkpoint_restore(RtxCheckpoint *checkpoint, const Layer layers[60], CUdeviceptr norm,
    CUcontext context, CUstream stream, RtxRequestLog *log, RtxRequestGpuRole gpu, RtxError *error)
{
    KvCopy layout[481];
    size_t count, bytes;
    if (!kv_cache_layout(layers, norm, checkpoint->position, layout, &count, &bytes, error) || count != 241 ||
        bytes != checkpoint->bytes + checkpoint_global_size(checkpoint->shared_position))
    {
        rtx_error(error, "Continuation checkpoint layout differs from live KV");
        return false;
    }
    RtxCheckpoint *base = checkpoint_retain_base(checkpoint);
    assert(base != NULL || checkpoint->shared_position == 0);
    bool restored = (base == NULL || checkpoint_restore_backing(checkpoint, base, layout, true, context, stream, log, gpu, error)) &&
        checkpoint_restore_backing(checkpoint, checkpoint, layout, false, context, stream, log, gpu, error);
    rtx_checkpoint_release(base);
    return restored;
}
