/* Included by batch.c. Only committed FP8 cache and BF16 continuation cross the handoff. */
#include "host_budget.h"

typedef struct
{
    CUdeviceptr source, destination;
    size_t bytes;
} KvCopy;

/* Global layers use absolute rows. Local layers keep the last window in a
 * ring shared by prefill and decode. A full ring can be copied in physical order. */
static bool kv_committed_copies(const Layer source[60], const Layer destination[60], uint32_t position,
    KvCopy copies[481], size_t *count, RtxError *error)
{
    *count = 0;
    if (position == 0)
    {
        rtx_error(error, "Cannot copy an empty committed KV prefix");
        return false;
    }
    for (size_t i = 0; i < 60; i++)
    {
        const Layer *src = &source[i], *dst = &destination[i];
        if (src->heads != dst->heads || src->dim != dst->dim || src->window != dst->window ||
            (src->window == 0 ? src->capacity < position || dst->capacity < position :
                src->capacity < src->window || src->capacity != dst->capacity))
        {
            rtx_error(error, "Incompatible committed KV layout in layer %zu", i);
            return false;
        }
        CUdeviceptr sources[] = {src->cache_k, src->cache_v, src->cache_ks, src->cache_vs};
        CUdeviceptr destinations[] = {dst->cache_k, dst->cache_v, dst->cache_ks, dst->cache_vs};
        size_t vectors = (size_t)src->heads * src->dim, scales = (size_t)src->heads * sizeof(float);
        size_t strides[] = {vectors, vectors, scales, scales};
        uint32_t rows = src->window != 0 && src->window < position ? src->window : position;
        uint32_t offset = rows == src->capacity ? 0 : (position - rows) % src->capacity;
        while (rows != 0)
        {
            uint32_t contiguous = src->capacity - offset;
            if (contiguous > rows) contiguous = rows;
            for (size_t plane = 0; plane < 4; plane++)
                copies[(*count)++] = (KvCopy){sources[plane] + offset * strides[plane],
                    destinations[plane] + offset * strides[plane], contiguous * strides[plane]};
            rows -= contiguous;
            offset = 0;
        }
    }
    return true;
}

static bool kv_pop_context(RtxError *error)
{
    CUcontext popped;
    return rtx_gpu_ok(cuCtxPopCurrent(&popped), error, "restore CUDA context after KV transfer");
}

static bool kv_peer_unavailable(CUresult status)
{
    return status == CUDA_ERROR_PEER_ACCESS_UNSUPPORTED || status == CUDA_ERROR_NOT_SUPPORTED ||
        status == CUDA_ERROR_TOO_MANY_PEERS;
}

static bool kv_peer_access(CUcontext source_context, CUdevice source_device, bool *peer, RtxError *error)
{
    CUdevice destination_device;
    int capable = 0;
    *peer = false;
    if (!rtx_gpu_ok(cuCtxGetDevice(&destination_device), error, "get KV transfer destination device") ||
        !rtx_gpu_ok(cuDeviceCanAccessPeer(&capable, destination_device, source_device), error, "query KV peer access"))
        return false;
    if (capable == 0) return true;
    CUresult status = cuCtxEnablePeerAccess(source_context, 0);
    if (kv_peer_unavailable(status)) return true;
    *peer = status == CUDA_SUCCESS || status == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED;
    return *peer || rtx_gpu_ok(status, error, "enable KV peer access");
}

/* Walk the same copy ranges for download and upload, using one fixed-size pinned
 * window even when the longest contiguous KV plane is hundreds of megabytes. */
static bool kv_stage_window(CUstream stream, const KvCopy *copies, size_t count, size_t *index, size_t *offset,
    uint8_t *buffer, size_t capacity, bool upload, RtxError *error)
{
    CUresult status = CUDA_SUCCESS;
    for (size_t at = 0; at < capacity && *index < count;)
    {
        const KvCopy *copy = &copies[*index];
        size_t bytes = copy->bytes - *offset;
        if (bytes > capacity - at) bytes = capacity - at;
        if (bytes != 0)
        {
            status = upload ? cuMemcpyHtoDAsync(copy->destination + *offset, buffer + at, bytes, stream) :
                cuMemcpyDtoHAsync(buffer + at, copy->source + *offset, bytes, stream);
            if (status != CUDA_SUCCESS) break;
        }
        at += bytes;
        *offset += bytes;
        if (*offset == copy->bytes)
        {
            ++(*index);
            *offset = 0;
        }
    }
    CUresult completed = cuStreamSynchronize(stream);
    return rtx_gpu_ok(status, error, upload ? "upload staged KV" : "download staged KV") &&
        rtx_gpu_ok(completed, error, upload ? "finish staged KV upload" : "finish staged KV download");
}

static bool kv_copy_via_host(CUcontext destination, CUstream source_stream, const KvCopy *copies, size_t count, RtxError *error)
{
    size_t capacity = 0;
    for (size_t i = 0; i < count; i++)
    {
        if (copies[i].bytes >= 8 * 1024 * 1024 - capacity)
        {
            capacity = 8 * 1024 * 1024;
            break;
        }
        capacity += copies[i].bytes;
    }
    if (capacity == 0)
        return true;
    size_t minimum = capacity < 64 * 1024 ? capacity : 64 * 1024;
    while (!rtx_host_budget_try_reserve(capacity))
    {
        if (capacity == minimum)
        {
            rtx_error(error, "Insufficient host memory for KV transfer staging");
            return false;
        }
        capacity = capacity / 2 < minimum ? minimum : capacity / 2;
    }
    uint8_t *buffer;
    CUresult allocated = cuMemHostAlloc((void **)&buffer, capacity, CU_MEMHOSTALLOC_PORTABLE);
    rtx_host_budget_release(capacity);
    if (!rtx_gpu_ok(allocated, error, "allocate KV transfer staging"))
        return false;

    CUstream destination_stream = NULL;
    bool success = true;
    size_t index = 0, offset = 0;
    while (success && index < count)
    {
        size_t upload_index = index, upload_offset = offset;
        success = kv_stage_window(source_stream, copies, count, &index, &offset, buffer, capacity, false, error) &&
            rtx_gpu_ok(cuCtxPushCurrent(destination), error, "select staged KV destination");
        if (!success) break;
        if (destination_stream == NULL)
            success = rtx_gpu_ok(cuStreamCreate(&destination_stream, CU_STREAM_NON_BLOCKING), error, "open staged KV stream");
        if (success)
            success = kv_stage_window(destination_stream, copies, count, &upload_index, &upload_offset, buffer, capacity, true, error);
        success = kv_pop_context(success ? error : NULL) && success;
    }
    if (destination_stream != NULL)
    {
        if (rtx_gpu_ok(cuCtxPushCurrent(destination), success ? error : NULL, "select staged KV stream context"))
        {
            success = rtx_gpu_ok(cuStreamDestroy(destination_stream), success ? error : NULL, "close staged KV stream") && success;
            success = kv_pop_context(success ? error : NULL) && success;
        }
        else success = false;
    }
    return rtx_gpu_ok(cuMemFreeHost(buffer), success ? error : NULL, "release KV transfer staging") && success;
}

/* The source stream belongs to the current context. The caller owns both
 * allocations until return and publishes the destination only on success. */
static bool kv_copy_committed(CUcontext source_context, CUcontext destination_context, CUstream source_stream,
    const KvCopy *copies, size_t count, RtxError *error)
{
    while (count != 0 && copies[0].bytes == 0)
    {
        copies++;
        count--;
    }
    if (count == 0) return true;
    bool same_context = source_context == destination_context;
    CUstream stream = source_stream;
    if (!same_context)
    {
        CUdevice source_device;
        if (!rtx_gpu_ok(cuCtxGetDevice(&source_device), error, "get KV transfer source device") ||
            !rtx_gpu_ok(cuStreamSynchronize(source_stream), error, "finish KV transfer producer") ||
            !rtx_gpu_ok(cuCtxPushCurrent(destination_context), error, "select KV transfer destination context"))
            return false;
        bool peer;
        bool success = kv_peer_access(source_context, source_device, &peer, error);
        if (success && peer)
            success = rtx_gpu_ok(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), error, "open KV peer copy stream");
        if (!success || !peer)
            return kv_pop_context(success ? error : NULL) && success &&
                kv_copy_via_host(destination_context, source_stream, copies, count, error);
    }

    /* A peer copy alone can leave the recipient's PCIe link at Gen1.
     * Queue local work on bytes the first copy will replace. */
    size_t local_bytes = copies[0].bytes < 4 ? copies[0].bytes : 4;
    CUresult local = same_context ? CUDA_SUCCESS : cuMemsetD8Async(copies[0].destination, 0, local_bytes, stream);
    CUresult status = local;
    for (size_t i = 0; status == CUDA_SUCCESS && i < count; i++)
    {
        const KvCopy *copy = &copies[i];
        if (copy->bytes == 0) continue;
        status = same_context ? cuMemcpyDtoDAsync(copy->destination, copy->source, copy->bytes, stream) :
            cuMemcpyPeerAsync(copy->destination, destination_context, copy->source, source_context, copy->bytes, stream);
    }
    CUresult completed = cuStreamSynchronize(stream);
    bool fallback = !same_context && kv_peer_unavailable(status) && completed == CUDA_SUCCESS;
    bool success = fallback || (rtx_gpu_ok(status, error, local == CUDA_SUCCESS ? "copy committed KV on device" : "start local KV recipient work") &&
        rtx_gpu_ok(completed, error, "finish committed KV device copy"));
    if (!same_context)
    {
        success = rtx_gpu_ok(cuStreamDestroy(stream), success ? error : NULL, "close KV peer copy stream") && success;
        success = kv_pop_context(success ? error : NULL) && success;
    }
    return success && (!fallback || kv_copy_via_host(destination_context, source_stream, copies, count, error));
}

static bool kv_transfer(CUcontext source_context, const Layer source[60], CUdeviceptr source_norm,
    CUcontext destination_context, const Layer destination[60], CUdeviceptr destination_norm,
    CUstream source_stream, uint32_t position, RtxError *error)
{
    KvCopy copies[481];
    size_t count;
    assert(source_norm != 0 && destination_norm != 0);
    if (!kv_committed_copies(source, destination, position, copies, &count, error))
        return false;
    copies[count++] = (KvCopy){source_norm, destination_norm, 5376 * 2};
    return kv_copy_committed(source_context, destination_context, source_stream, copies, count, error);
}

static bool kv_enqueue_first_token(RtxEngine *engine, RtxExecution *execution, CUdeviceptr norm, bool greedy, RtxError *error)
{
    return forward_head(engine, execution, norm, greedy, error) && (greedy ? greedy_result(engine, execution, 0, error) :
        rtx_gpu_ok(cuMemcpyDtoHAsync(execution->host_logits, execution->logits, 262144 * sizeof(float), execution->stream),
            error, "download continuation sampling logits"));
}
