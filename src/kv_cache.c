/* Included by batch.c after kv_transfer.c. Pins protect immutable storage
 * across GPU workers. GPU copies and allocation never hold the LRU lock. */
#include "host_budget.h"

typedef struct
{
    CUdeviceptr address;
    size_t bytes;
} RtxKvSlice;

typedef enum
{
    RTX_KV_SAVE_DEVICE,
    RTX_KV_SAVE_SPILL,
    RTX_KV_SAVE_HOST
} RtxKvSavePolicy;

struct RtxKvEntry
{
    RtxKvEntry *newer, *older;
    RtxKvCache *owner;
    CUcontext context, move_destination;
    CUdeviceptr device;
    RtxKvSlice *slices;
    void *host;
    size_t bytes, copy_count;
    uint32_t position, pins;
    bool moving, unusable;
    uint32_t tokens[];
};

static bool kv_cache_init(RtxKvCache *cache)
{
    cache->initialized = pthread_mutex_init(&cache->mutex, NULL) == 0;
    return cache->initialized;
}

static void kv_cache_unlink(RtxKvCache *cache, RtxKvEntry *entry)
{
    if (entry->newer != NULL)
        entry->newer->older = entry->older;
    else
        cache->newest = entry->older;
    if (entry->older != NULL)
        entry->older->newer = entry->newer;
    else
        cache->oldest = entry->newer;
}

static void kv_cache_touch(RtxKvCache *cache, RtxKvEntry *entry)
{
    entry->newer = NULL;
    entry->older = cache->newest;
    if (cache->newest != NULL)
        cache->newest->newer = entry;
    else
        cache->oldest = entry;
    cache->newest = entry;
}

static void kv_cache_dispose(RtxKvEntry *entry)
{
    assert(entry->pins == 0);
    if (entry->device != 0)
        cuMemFree(entry->device);
    free(entry->slices);
    free(entry->host);
    free(entry);
}

/* Caller holds the LRU lock. Unlink before freeing an unpinned RAM entry. */
static bool kv_cache_reserve_host(RtxKvCache *cache, uint64_t bytes)
{
    while (!rtx_host_budget_try_reserve(bytes))
    {
        RtxKvEntry *entry = cache->oldest;
        while (entry != NULL && (entry->host == NULL || entry->pins != 0 || entry->moving))
            entry = entry->newer;
        if (entry == NULL)
            return false;
        assert(entry->device == 0);
        kv_cache_unlink(cache, entry);
        cache->host_bytes -= entry->bytes;
        pthread_mutex_unlock(&cache->mutex);
        kv_cache_dispose(entry);
        pthread_mutex_lock(&cache->mutex);
    }
    return true;
}

bool rtx_engine_try_reserve_host(RtxEngine *engine, uint64_t bytes)
{
    if (rtx_host_budget_try_reserve(bytes))
        return true;
    if (engine == NULL || engine->batch == NULL)
        return false;
    RtxKvCache *cache = &engine->batch->cache;
    pthread_mutex_lock(&cache->mutex);
    bool reserved = kv_cache_reserve_host(cache, bytes);
    pthread_mutex_unlock(&cache->mutex);
    return reserved;
}

static bool kv_cache_download(const RtxKvEntry *entry, void *host)
{
    if (entry->slices == NULL)
        return cuMemcpyDtoH(host, entry->device, entry->bytes) == CUDA_SUCCESS;
    size_t offset = 0;
    for (size_t i = 0; i < entry->copy_count; i++)
    {
        const RtxKvSlice *slice = &entry->slices[i];
        if (cuMemcpyDtoH((char *)host + offset, slice->address, slice->bytes) != CUDA_SUCCESS)
            return false;
        offset += slice->bytes;
    }
    return true;
}

static bool kv_cache_has_other_copy(const RtxKvCache *cache, const RtxKvEntry *moving)
{
    for (const RtxKvEntry *entry = cache->newest; entry != NULL; entry = entry->older)
        if (!entry->moving && !entry->unusable && entry->position == moving->position &&
            memcmp(entry->tokens, moving->tokens, (size_t)moving->position * sizeof(*moving->tokens)) == 0)
            return true;
    return false;
}

static CUdeviceptr kv_cache_move_device(const RtxKvEntry *entry, CUcontext destination)
{
    if (cuCtxPushCurrent(destination) != CUDA_SUCCESS)
        return 0;
    CUdeviceptr allocation = 0;
    size_t available, total;
    if (cuMemGetInfo(&available, &total) == CUDA_SUCCESS && available >= entry->bytes)
        cuMemAlloc(&allocation, entry->bytes);
    if (!kv_pop_context(NULL) || allocation == 0)
        return 0;

    KvCopy copies[481];
    size_t count = 1;
    copies[0] = (KvCopy){entry->device, allocation, entry->bytes};
    if (entry->slices != NULL)
    {
        size_t offset = 0;
        count = entry->copy_count;
        for (size_t i = 0; i < count; i++)
        {
            const RtxKvSlice *slice = &entry->slices[i];
            copies[i] = (KvCopy){slice->address, allocation + offset, slice->bytes};
            offset += slice->bytes;
        }
    }
    if (kv_copy_committed(entry->context, destination, CU_STREAM_PER_THREAD, copies, count, NULL))
        return allocation;
    if (cuCtxPushCurrent(destination) == CUDA_SUCCESS)
    {
        cuMemFree(allocation);
        kv_pop_context(NULL);
    }
    return 0;
}

/* A resident entry can become an eviction candidate between attempts. An
 * incoming copy can consume memory before it has a resident destination. */
static bool kv_cache_pressure_locked(const RtxKvCache *cache, CUcontext context)
{
    for (const RtxKvEntry *entry = cache->newest; entry != NULL; entry = entry->older)
        if ((entry->context == context && entry->device != 0) || entry->move_destination == context)
            return true;
    return false;
}

static CUresult kv_cache_evict_one(RtxKvCache *cache, CUcontext context, bool allow_spill, CUcontext peer_tier,
    bool *evicted, bool *cache_blocked)
{
    *evicted = false;
    pthread_mutex_lock(&cache->mutex);
    RtxKvEntry *entry = cache->oldest;
    while (entry != NULL && (entry->context != context || entry->device == 0 || entry->pins != 0 || entry->moving))
        entry = entry->newer;
    if (entry == NULL)
    {
        if (cache_blocked != NULL)
            *cache_blocked = kv_cache_pressure_locked(cache, context);
        pthread_mutex_unlock(&cache->mutex);
        return CUDA_SUCCESS;
    }
    bool spill = allow_spill && !entry->unusable;
    CUcontext destination = spill && peer_tier != context ? peer_tier : NULL;
    entry->moving = true;
    entry->move_destination = destination;
    pthread_mutex_unlock(&cache->mutex);

    CUdeviceptr moved = destination != NULL ? kv_cache_move_device(entry, destination) : 0;
    bool reserved = false;
    if (moved == 0 && spill)
    {
        /* Avoid evicting older RAM entries just to back this checkpoint. */
        pthread_mutex_lock(&cache->mutex);
        entry->move_destination = NULL;
        pthread_mutex_unlock(&cache->mutex);
        reserved = rtx_host_budget_try_reserve(entry->bytes);
    }
    void *host = reserved ? malloc(entry->bytes) : NULL;
    bool copied = host != NULL && kv_cache_download(entry, host);
    CUresult released = cuMemFree(entry->device);
    pthread_mutex_lock(&cache->mutex);
    bool retained = released == CUDA_SUCCESS && (moved != 0 || copied) && !kv_cache_has_other_copy(cache, entry);
    if (retained)
    {
        entry->device = moved;
        free(entry->slices);
        entry->slices = NULL;
        entry->context = moved != 0 ? destination : NULL;
        entry->host = host;
        if (copied)
            cache->host_bytes += entry->bytes;
    }
    else
    {
        if (moved != 0 || host != NULL)
        {
            pthread_mutex_unlock(&cache->mutex);
            if (moved != 0 && cuCtxPushCurrent(destination) == CUDA_SUCCESS)
            {
                cuMemFree(moved);
                kv_pop_context(NULL);
            }
            free(host);
            pthread_mutex_lock(&cache->mutex);
        }
        if (released == CUDA_SUCCESS)
        {
            kv_cache_unlink(cache, entry);
            entry->device = 0;
        }
        else
            /* Keep ownership for cleanup, but do not trust the cached data. */
            entry->unusable = true;
    }
    if (reserved)
        rtx_host_budget_release(entry->bytes);
    entry->moving = false;
    entry->move_destination = NULL;
    pthread_mutex_unlock(&cache->mutex);
    if (!retained && released == CUDA_SUCCESS)
        kv_cache_dispose(entry);
    *evicted = released == CUDA_SUCCESS;
    return released;
}

/* The caller owns the current CUDA context. Only actual allocation failure
 * may evict an idle checkpoint. The free-byte estimate is not authoritative. */
static CUresult kv_cache_allocate(RtxKvCache *cache, CUcontext context, CUdeviceptr *allocation,
    size_t bytes, bool allow_spill, CUcontext peer_tier, bool *cache_blocked)
{
    if (cache_blocked != NULL)
        *cache_blocked = false;
    CUresult status = cuMemAlloc(allocation, bytes);
    while (status == CUDA_ERROR_OUT_OF_MEMORY)
    {
        bool evicted;
        CUresult reclaimed = kv_cache_evict_one(cache, context, allow_spill, peer_tier, &evicted, cache_blocked);
        if (reclaimed != CUDA_SUCCESS)
            return reclaimed;
        if (!evicted)
            break;
        status = cuMemAlloc(allocation, bytes);
    }
    return status;
}

/* Recheck for storage made available after the final allocation scan. */
static bool kv_cache_pressure_pending(RtxKvCache *cache, CUcontext context)
{
    pthread_mutex_lock(&cache->mutex);
    bool pending = kv_cache_pressure_locked(cache, context);
    pthread_mutex_unlock(&cache->mutex);
    return pending;
}

/* A conversation resume can include images from earlier requests. Start
 * prefixes contain text only, so token IDs suffice up to the first image. */
static size_t kv_cache_text_prefix(size_t length, const RtxGenerationOptions *options)
{
    if (options->resume != NULL && !options->start_prefix_resume)
        return 0;
    if (options->image_count == 0)
        return length;
    if (options->images == NULL || options->images[0].start == 0)
        return 0;
    size_t delimiter = options->images[0].start - 1;
    return delimiter < length ? delimiter : length;
}

static uint32_t kv_cache_position(const RtxKvEntry *entry)
{
    return entry != NULL ? entry->position : 0;
}

static CUcontext kv_cache_context(const RtxKvEntry *entry)
{
    return entry != NULL ? entry->context : NULL;
}

static RtxKvEntry *kv_cache_match(RtxKvCache *cache, const uint32_t *prompt, size_t length, uint32_t minimum,
    const RtxGenerationOptions *options)
{
    length = kv_cache_text_prefix(length, options);
    if (length <= minimum)
        return NULL;
    pthread_mutex_lock(&cache->mutex);
    if (cache->host_bytes != 0)
        kv_cache_reserve_host(cache, 0);
    RtxKvEntry *best = NULL;
    for (RtxKvEntry *entry = cache->newest; entry != NULL; entry = entry->older)
        if (!entry->moving && !entry->unusable && entry->position > minimum && entry->position <= length &&
            memcmp(prompt, entry->tokens, (size_t)entry->position * sizeof(uint32_t)) == 0)
        {
            best = entry;
            minimum = entry->position;
            if (entry->position == length)
                break;
        }
    if (best != NULL)
    {
        kv_cache_unlink(cache, best);
        kv_cache_touch(cache, best);
        best->pins++;
    }
    pthread_mutex_unlock(&cache->mutex);
    rtx_status_lookup(options->status_request, best != NULL ? RTX_STATUS_LOOKUP_HIT : RTX_STATUS_LOOKUP_PENDING_MISS);
    return best;
}

static void kv_cache_release(RtxKvEntry *entry)
{
    if (entry != NULL)
    {
        RtxKvCache *cache = entry->owner;
        pthread_mutex_lock(&cache->mutex);
        assert(entry->pins != 0);
        entry->pins--;
        pthread_mutex_unlock(&cache->mutex);
    }
}

static bool kv_cache_layout(const Layer layers[60], CUdeviceptr norm, uint32_t position, KvCopy copies[481],
    size_t *count, size_t *bytes, RtxError *error)
{
    if (norm == 0 || !kv_committed_copies(layers, layers, position, copies, count, error))
        return false;
    assert(*count < 481);
    copies[(*count)++] = (KvCopy){.source = norm, .destination = norm, .bytes = 5376 * sizeof(uint16_t)};
    *bytes = 0;
    for (size_t i = 0; i < *count; i++)
        *bytes += copies[i].bytes;
    return true;
}

static bool kv_cache_restore(const RtxKvEntry *entry, const Layer layers[60], CUdeviceptr norm, CUstream stream, RtxError *error)
{
    KvCopy copies[481];
    size_t count, bytes;
    assert(entry != NULL);
    if (!kv_cache_layout(layers, norm, entry->position, copies, &count, &bytes, error) || bytes != entry->bytes ||
        (entry->slices != NULL && count != entry->copy_count))
    {
        rtx_error(error, "Continuation checkpoint layout differs from live KV");
        return false;
    }
    size_t offset = 0;
    if (entry->host != NULL)
    {
        if (!rtx_gpu_ok(cuStreamSynchronize(stream), error, "order host continuation restore"))
            return false;
        CUresult uploaded = CUDA_SUCCESS;
        for (size_t i = 0; i < count; i++)
        {
            uploaded = cuMemcpyHtoD(copies[i].destination, (const char *)entry->host + offset, copies[i].bytes);
            if (uploaded != CUDA_SUCCESS)
                break;
            offset += copies[i].bytes;
        }
        CUresult completed = cuStreamSynchronize(CU_STREAM_LEGACY);
        return rtx_gpu_ok(uploaded, error, "restore host continuation KV") &&
            rtx_gpu_ok(completed, error, "finish host continuation restore");
    }
    for (size_t i = 0; i < count; i++)
    {
        if (entry->slices != NULL && copies[i].bytes != entry->slices[i].bytes)
        {
            rtx_error(error, "Continuation checkpoint slice differs from live KV");
            return false;
        }
        copies[i].source = entry->slices != NULL ? entry->slices[i].address : entry->device + offset;
        offset += copies[i].bytes;
    }
    CUcontext current = NULL;
    if (!rtx_gpu_ok(cuCtxGetCurrent(&current), error, "get continuation restore context"))
        return false;
    if (entry->context == current)
        return kv_copy_committed(current, current, stream, copies, count, error);
    if (!rtx_gpu_ok(cuCtxPushCurrent(entry->context), error, "activate continuation checkpoint context"))
        return false;
    bool copied = kv_copy_committed(entry->context, current, CU_STREAM_PER_THREAD, copies, count, error);
    return rtx_gpu_ok(cuCtxPopCurrent(&current), error, "restore continuation destination context") && copied;
}

static bool kv_cache_duplicate(RtxKvCache *cache, const uint32_t *prompt, size_t length, const uint32_t *completion, size_t completed)
{
    for (RtxKvEntry *entry = cache->newest; entry != NULL; entry = entry->older)
        if (!entry->moving && !entry->unusable && entry->position == length + completed &&
            memcmp(entry->tokens, prompt, length * sizeof(uint32_t)) == 0 &&
            (completed == 0 || memcmp(entry->tokens + length, completion, completed * sizeof(uint32_t)) == 0))
        {
            kv_cache_unlink(cache, entry);
            kv_cache_touch(cache, entry);
            return true;
        }
    return false;
}

static RtxKvEntry *kv_cache_prepare(RtxKvCache *cache, const uint32_t *prompt, size_t length, const uint32_t *completion, size_t completed,
    const RtxGenerationOptions *options, const Layer layers[60], CUdeviceptr norm, KvCopy copies[481], size_t *count)
{
    if (length == 0 || length > 262144 || completed > 262144 - length || (completed != 0 && completion == NULL))
        return NULL;
    uint32_t position = (uint32_t)(length + completed);
    if (kv_cache_text_prefix(position, options) != position)
        return NULL;
    pthread_mutex_lock(&cache->mutex);
    if (cache->host_bytes != 0)
        kv_cache_reserve_host(cache, 0);
    bool duplicate = kv_cache_duplicate(cache, prompt, length, completion, completed);
    pthread_mutex_unlock(&cache->mutex);
    if (duplicate)
        return NULL;

    size_t bytes;
    if (!kv_cache_layout(layers, norm, position, copies, count, &bytes, NULL))
        return NULL;
    RtxKvEntry *entry = calloc(1, sizeof(*entry) + (size_t)position * sizeof(uint32_t));
    if (entry == NULL)
        return NULL;
    entry->position = position;
    entry->owner = cache;
    entry->bytes = bytes;
    memcpy(entry->tokens, prompt, length * sizeof(uint32_t));
    if (completed != 0)
        memcpy(entry->tokens + length, completion, completed * sizeof(uint32_t));
    return entry;
}

/* Retain a finished slot directly when its unused capacity is small. Readers
 * still copy from it into a new private slot, including every local ring. */
static bool kv_cache_adopt(RtxKvCache *cache, const uint32_t *prompt, size_t length, const uint32_t *completion, size_t completed,
    const RtxGenerationOptions *options, const Layer layers[60], CUdeviceptr norm, CUdeviceptr *allocation, size_t allocated_bytes,
    bool allow_slack)
{
    KvCopy copies[481];
    size_t count;
    RtxKvEntry *entry = kv_cache_prepare(cache, prompt, length, completion, completed, options, layers, norm, copies, &count);
    if (entry == NULL)
        return false;
    /* A slot reserves full local rings and max_tokens capacity. Prefer a
     * compact copy when padding is sizeable, retaining the slot if it fails. */
    size_t slack = entry->bytes / 2;
    if (slack > 64 * 1024 * 1024)
        slack = 64 * 1024 * 1024;
    if (*allocation == 0 || allocated_bytes < entry->bytes || (!allow_slack && allocated_bytes - entry->bytes > slack) ||
        cuCtxGetCurrent(&entry->context) != CUDA_SUCCESS || entry->context == NULL)
    {
        kv_cache_dispose(entry);
        return false;
    }
    entry->slices = malloc(count * sizeof(*entry->slices));
    if (entry->slices == NULL)
    {
        kv_cache_dispose(entry);
        return false;
    }
    for (size_t i = 0; i < count; i++)
    {
        if (copies[i].source < *allocation || copies[i].bytes > allocated_bytes ||
            copies[i].source - *allocation > allocated_bytes - copies[i].bytes)
        {
            kv_cache_dispose(entry);
            return false;
        }
        entry->slices[i] = (RtxKvSlice){copies[i].source, copies[i].bytes};
    }
    entry->copy_count = count;
    pthread_mutex_lock(&cache->mutex);
    bool retained = !kv_cache_duplicate(cache, prompt, length, completion, completed);
    if (retained)
    {
        entry->device = *allocation;
        *allocation = 0;
        kv_cache_touch(cache, entry);
    }
    pthread_mutex_unlock(&cache->mutex);
    if (!retained)
        kv_cache_dispose(entry);
    return retained;
}

static bool kv_cache_save(RtxKvCache *cache, const uint32_t *prompt, size_t length, const uint32_t *completion, size_t completed,
    const RtxGenerationOptions *options, const Layer layers[60], CUdeviceptr norm, CUstream stream, RtxKvSavePolicy policy)
{
    CUcontext context = NULL;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == NULL)
        return false;
    KvCopy copies[481];
    size_t count;
    RtxKvEntry *entry = kv_cache_prepare(cache, prompt, length, completion, completed, options, layers, norm, copies, &count);
    if (entry == NULL)
        return false;
    size_t bytes = entry->bytes;
    size_t available, total;
    if (policy != RTX_KV_SAVE_HOST && cuMemGetInfo(&available, &total) == CUDA_SUCCESS && available >= bytes &&
        cuMemAlloc(&entry->device, bytes) == CUDA_SUCCESS)
    {
        size_t offset = 0;
        for (size_t i = 0; i < count; i++)
        {
            copies[i].destination = entry->device + offset;
            offset += copies[i].bytes;
        }
        if (kv_copy_committed(context, context, stream, copies, count, NULL))
            entry->context = context;
        else
        {
            cuMemFree(entry->device);
            entry->device = 0;
        }
    }
    bool host_reserved = false;
    if (entry->device == 0 && policy != RTX_KV_SAVE_DEVICE)
    {
        pthread_mutex_lock(&cache->mutex);
        host_reserved = kv_cache_reserve_host(cache, bytes);
        pthread_mutex_unlock(&cache->mutex);
    }
    if (host_reserved)
        entry->host = malloc(bytes);
    bool host_copied = false;
    if (entry->host != NULL && cuStreamSynchronize(stream) == CUDA_SUCCESS)
    {
        size_t offset = 0;
        for (size_t i = 0; i < count; i++)
        {
            if (cuMemcpyDtoH((char *)entry->host + offset, copies[i].source, copies[i].bytes) != CUDA_SUCCESS)
                break;
            offset += copies[i].bytes;
        }
        host_copied = offset == bytes;
    }
    pthread_mutex_lock(&cache->mutex);
    bool retained = (entry->device != 0 || host_copied) && !kv_cache_duplicate(cache, prompt, length, completion, completed);
    if (retained)
    {
        if (host_copied)
            cache->host_bytes += bytes;
        kv_cache_touch(cache, entry);
    }
    pthread_mutex_unlock(&cache->mutex);
    if (!retained)
        kv_cache_dispose(entry);
    if (host_reserved)
        rtx_host_budget_release(bytes);
    return retained;
}

static void kv_cache_close(RtxKvCache *cache)
{
    if (!cache->initialized)
        return;
    while (cache->oldest != NULL)
    {
        RtxKvEntry *entry = cache->oldest;
        kv_cache_unlink(cache, entry);
        if (entry->context != NULL)
        {
            if (cuCtxPushCurrent(entry->context) == CUDA_SUCCESS)
            {
                kv_cache_dispose(entry);
                CUcontext ignored;
                cuCtxPopCurrent(&ignored);
                continue;
            }
            /* The driver owns the device storage until context destruction. */
            entry->device = 0;
        }
        kv_cache_dispose(entry);
    }
    pthread_mutex_destroy(&cache->mutex);
    cache->initialized = false;
}

/* Targets verify the input to each accepted output. The last emitted token
 * has no committed row yet, even with a multi-row verifier. */
static bool kv_cache_materialize(RtxEngine *engine, RtxExecution *execution, const Layer layers[60],
    uint32_t position, uint32_t pending, CUdeviceptr norm, RtxError *error)
{
    assert(norm != 0);
    bool queued = rtx_gpu_ok(cuMemsetD32Async(execution->ids, pending, 1, execution->stream),
        error, "stage confirmed continuation token") &&
        rtx_gpu_ok(cuMemsetD32Async(execution->positions, position, 1, execution->stream),
            error, "stage confirmed continuation position") &&
        forward_core(engine, execution, layers, execution->ids, 1, 1, execution->positions,
            position + 1, false, false, norm, error);
    return rtx_gpu_ok(cuStreamSynchronize(execution->stream), queued ? error : NULL, "finish confirmed continuation token") && queued;
}
