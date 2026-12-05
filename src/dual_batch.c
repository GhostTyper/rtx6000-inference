/* Included by batch.c. Requests stay on the queue until the handoff finishes. */
static double dual_now_ms(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec * 1000 + (double)now.tv_nsec / 1000000;
}

static void dual_wait_until(pthread_cond_t *condition, pthread_mutex_t *mutex, double at_ms)
{
    double remaining_ms = at_ms - dual_now_ms();
    if (remaining_ms <= 0)
        return;
    struct timespec wake;
    clock_gettime(CLOCK_REALTIME, &wake);
    wake.tv_nsec += (long)(remaining_ms * 1000000);
    if (wake.tv_nsec >= 1000000000)
    {
        wake.tv_sec++;
        wake.tv_nsec -= 1000000000;
    }
    pthread_cond_timedwait(condition, mutex, &wake);
}

/* A local retired slot signals a definite release. Cross-worker cache moves
 * and unpins can finish between allocation and inspection without a signal. */
static bool dual_defer_oom(RtxBatchMemoryRetry *retry, bool local_live, bool cross_worker_live)
{
    if (local_live)
    {
        *retry = (RtxBatchMemoryRetry){.at_ms = INFINITY, .pending = true};
        return true;
    }
    if (cross_worker_live)
    {
        unsigned delay = retry->backoff_ms == 0 ? 10 : retry->backoff_ms * 2;
        if (delay > 200)
            delay = 200;
        *retry = (RtxBatchMemoryRetry){.at_ms = dual_now_ms() + delay, .backoff_ms = delay, .pending = true};
        return true;
    }
    if (retry->idle_probe)
        return false;
    /* Probe once after seeing an idle device in case a former blocker retired
     * just after the failed allocation. */
    *retry = (RtxBatchMemoryRetry){.idle_probe = true, .pending = true};
    return true;
}

static bool dual_defer_decode_oom(RtxBatch *batch, RtxBatchRequest *request, bool local_live, bool cross_worker_live, RtxError *error)
{
    if (local_live || cross_worker_live)
        return dual_defer_oom(&request->memory_retry, local_live, cross_worker_live);
    if (!atomic_load_explicit(&batch->checkpoint_reclaimable, memory_order_relaxed))
    {
        request->reclaim_deadline_ms = 0;
        return dual_defer_oom(&request->memory_retry, false, false);
    }
    double now = dual_now_ms();
    uint64_t epoch = atomic_load_explicit(&checkpoint_reclaim_epoch, memory_order_relaxed);
    if (request->reclaim_deadline_ms == 0 || request->reclaim_epoch != epoch)
    {
        request->reclaim_epoch = epoch;
        request->reclaim_deadline_ms = now + 30000;
    }
    if (now >= request->reclaim_deadline_ms)
    {
        request->reclaim_expired = true;
        rtx_error(error, "Could not release enough checkpoint memory. Please retry the request.");
        return false;
    }
    return dual_defer_oom(&request->memory_retry, false, true);
}

static bool dual_remote_phase(RtxBatchPhase phase)
{
    return phase == RTX_BATCH_REMOTE || phase == RTX_BATCH_RESERVE_SHORT || phase == RTX_BATCH_SHORT_RESERVED ||
        phase == RTX_BATCH_READY || phase == RTX_BATCH_TRANSFER || phase == RTX_BATCH_DROP_REMOTE;
}

static bool dual_prefill_retry_pending(const RtxBatchRequest *request)
{
    return request->phase == RTX_BATCH_REMOTE && request->memory_retry.pending;
}

static RtxBatchSlot *dual_available_slot(RtxBatch *batch)
{
    for (uint32_t i = 0; i < batch->maximum; i++)
        if (batch->slots[i].request == NULL)
            return &batch->slots[i];
    return NULL;
}

static size_t dual_kv_bytes(uint32_t position)
{
    /* Only global rows and the live sliding-window rows cross contexts. */
    return position == 0 ? 0 : (size_t)position * 10 * 4128 + (size_t)(position < 1024 ? position : 1024) * 50 * 8320 + 5376 * sizeof(uint16_t);
}

static double dual_restore_ms(const RtxBatch *batch, const RtxBatchRequest *request, const RtxEngine *destination)
{
    if (request->cached == 0)
        return 0;
    RtxCheckpoint *resume = batch_resume(request);
    CUcontext location = resume != NULL && request->cached == resume->position ? checkpoint_context(resume) : request->checkpoint_context;
    double link = destination == batch->engine ? batch->decode_pci_link : batch->prefill_pci_link;
    /* A peer restore must fit even when direct access falls back to staging. */
    double rate = location == destination->context ? 1000000000 : location != NULL ?
        rtx_pcie_staged_bytes_per_ms(batch->decode_pci_link, batch->prefill_pci_link) : rtx_pcie_host_bytes_per_ms(link);
    return dual_kv_bytes(request->cached) / rate;
}

static bool dual_has_fresh_images(const RtxBatchRequest *request, uint32_t cached)
{
    if (request->options.image_count == 0)
        return false;
    const RtxGenerationImage *last = request->options.images + request->options.image_count - 1;
    return last->start + last->count > cached;
}

static void dual_free_source(RtxBatchRequest *request)
{
    rtx_status_phase(request->options.status_request, RTX_STATUS_OTHER);
    kv_cache_release(request->checkpoint);
    request->checkpoint = NULL;
    if (request->source != NULL)
    {
        if (request->source->allocation != 0)
            cuMemFree(request->source->allocation);
        free(request->source);
        request->source = NULL;
    }
}

static CUresult dual_allocate_source(RtxBatch *batch, RtxEngine *engine, RtxBatchRequest *request, bool reclaim, bool *cache_blocked)
{
    if (cache_blocked != NULL)
        *cache_blocked = false;
    RtxBatchSlot *source = calloc(1, sizeof(*source));
    if (source == NULL)
    {
        dual_free_source(request);
        request->matched = false;
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    source->request = request;
    memcpy(source->layers, engine->layers, sizeof(source->layers));
    uint32_t capacity = ((uint32_t)request->prompt_length + 255) / 256 * 256;
    size_t cache_bytes = batch_cache_layout_rows(source, capacity, 0, 0);
    size_t bytes = cache_bytes + 5376 * 2;
    CUresult status = reclaim ? kv_cache_allocate(&batch->cache, engine->context, &source->allocation, bytes, true, NULL, cache_blocked) :
        batch_allocate_free_vram(&source->allocation, bytes);
    if (reclaim && status == CUDA_ERROR_OUT_OF_MEMORY && request->checkpoint != NULL && kv_cache_context(request->checkpoint) == engine->context)
    {
        kv_cache_release(request->checkpoint);
        request->checkpoint = NULL;
        batch_resume_estimate(request);
        status = kv_cache_allocate(&batch->cache, engine->context, &source->allocation, bytes, true, NULL, cache_blocked);
    }
    if (status != CUDA_SUCCESS)
    {
        kv_cache_release(request->checkpoint);
        request->checkpoint = NULL;
        request->matched = false;
        free(source);
        return status;
    }
    batch_cache_layout_rows(source, capacity, 0, source->allocation);
    source->allocation_bytes = bytes;
    source->feedback = source->allocation + cache_bytes;
    request->source = source;
    return CUDA_SUCCESS;
}

static bool dual_prepare_chunk(RtxBatch *batch, RtxEngine *engine, RtxBatchRequest *request, RtxError *error)
{
    RtxBatchSlot *source = request->source;
    RtxExecution *execution = &engine->execution;
    uint32_t rows = batch_prefill_rows(source, PREFILL_ROWS);
    bool last = source->prefilled + rows == request->prompt_length;
    if (rows != 0)
        rtx_status_phase(request->options.status_request, RTX_STATUS_KV);
    uint64_t started = rows != 0 && request->options.log != NULL ? rtx_request_log_now_us() : 0;
    bool submitted = batch_prefill_enqueue(engine, source, execution, rows, last, true, error);
    CUresult status = cuStreamSynchronize(execution->stream);
    prefill_execution_release(execution);
    bool success = submitted && rtx_gpu_ok(status, error, "finish separated prefill chunk");
    if (started != 0)
        rtx_request_log_add(request->options.log, (RtxRequestAction){.kind = RTX_REQUEST_PREFILL, .gpu = RTX_REQUEST_GPU_PREFILL,
            .start_us = started, .end_us = rtx_request_log_now_us(), .tokens = rows, .failed = !success});
    if (!success)
        return false;
    source->prefilled += rows;
    batch_capture_start_prefix(batch, source, execution);
    batch_save_image_prefix(batch, source, execution, rows);
    success = batch_capture_prompt(batch, source, execution, error);
    rtx_status_phase(request->options.status_request, last || !success ? RTX_STATUS_OTHER : RTX_STATUS_KV);
    return success;
}

static bool dual_overtake_fits(const RtxBatch *batch, const RtxBatchRequest *oldest, const RtxBatchRequest *candidate, bool restore_pending)
{
    if (oldest->cancelled || oldest->phase != RTX_BATCH_REMOTE || dual_prefill_retry_pending(oldest) ||
            dual_has_fresh_images(candidate, candidate->cached))
        return false;
    uint32_t position = oldest->remote_position;
    uint32_t remaining = (uint32_t)oldest->prompt_length - position;
    uint32_t fresh = (uint32_t)candidate->prompt_length - candidate->cached;
    double interruption = rtx_prefill_estimated_ms(candidate->cached, fresh);
    if (interruption < 22 && fresh != 0)
        interruption = 22;
    if (restore_pending)
        interruption += dual_restore_ms(batch, candidate, batch->engine->prefill_engine);
    interruption += dual_kv_bytes((uint32_t)candidate->prompt_length) /
        rtx_pcie_staged_bytes_per_ms(batch->decode_pci_link, batch->prefill_pci_link);
    if (candidate->preempt_pending)
        interruption += dual_now_ms() - candidate->preempt_started_ms;
    return oldest->interruption_ms + interruption <= rtx_prefill_estimated_ms(position, remaining) / 8;
}

static bool dual_recheck_overtake(RtxBatch *batch, const RtxBatchRequest *candidate, bool restore_pending)
{
    pthread_mutex_lock(&batch->mutex);
    bool fits = false;
    if (!candidate->cancelled && !batch->stopping)
        for (const RtxBatchRequest *oldest = batch->first; oldest != candidate; oldest = oldest->next)
            if (oldest->sequence == candidate->preempt_for)
            {
                fits = dual_overtake_fits(batch, oldest, candidate, restore_pending);
                break;
            }
    pthread_mutex_unlock(&batch->mutex);
    return fits;
}

/* The clock starts at the block boundary, including waits for rejected reservations. */
static void dual_end_overtake_locked(RtxBatch *batch, RtxBatchRequest *request)
{
    if (!request->preempt_pending)
        return;
    for (RtxBatchRequest *oldest = batch->first; oldest != NULL; oldest = oldest->next)
        if (oldest->sequence == request->preempt_for)
        {
            oldest->interruption_ms += dual_now_ms() - request->preempt_started_ms;
            break;
        }
    request->overtaking = false;
    request->preempt_pending = false;
}

static void dual_route_remote_locked(RtxBatch *batch, RtxBatchRequest *request)
{
    /* The estimate can wait in the queue. Only actual restore needs a pin. */
    kv_cache_release(request->checkpoint);
    request->checkpoint = NULL;
    request->matched = false;
    request->phase = RTX_BATCH_REMOTE;
    rtx_status_phase(request->options.status_request, RTX_STATUS_KV);
    batch_wait_end(request);
    batch_wait_begin(request, RTX_REQUEST_WAIT_PREFILL_GPU, RTX_REQUEST_GPU_PREFILL);
    batch_wake_locked(batch);
}

static RtxBatchRequest *dual_select_prefill_locked(RtxBatch *batch)
{
    RtxBatchRequest *oldest = NULL, *candidate = NULL, *awaiting = NULL, *queued = NULL;
    bool ready_waits = false, claiming = false;
    bool idle_restore = batch->first != NULL && batch->first->phase == RTX_BATCH_RESTORE_IDLE;
    for (RtxBatchRequest *request = batch->first; request != NULL; request = request->next)
    {
        if (dual_remote_phase(request->phase) && (request->cancelled || request->phase == RTX_BATCH_DROP_REMOTE ||
                request->phase == RTX_BATCH_TRANSFER))
            return request;
        if (batch->draining && request->source == NULL && (request->phase == RTX_BATCH_REMOTE || request->phase == RTX_BATCH_RESERVE_SHORT))
            continue;
        if (request->phase == RTX_BATCH_READY || request->phase == RTX_BATCH_CLAIM_READY)
            ready_waits = true;
        else if (request->phase == RTX_BATCH_RESERVE_SHORT)
            awaiting = request;
        else if (request->phase == RTX_BATCH_CLAIM_SHORT)
            claiming = true;
        else if (request->phase == RTX_BATCH_SHORT_RESERVED)
        {
            if (request->overtaking)
                return request;
            candidate = request;
        }
        else if (request->phase == RTX_BATCH_REMOTE && oldest == NULL)
            oldest = request;
        else if (idle_restore && queued == NULL && request->phase == RTX_BATCH_QUEUED && !request->cancelled)
            queued = request;
    }
    if (awaiting != NULL && (oldest == NULL || awaiting->preempt_for != oldest->sequence))
    {
        dual_end_overtake_locked(batch, awaiting);
        awaiting->phase = RTX_BATCH_REMOTE;
        if (oldest == NULL || awaiting->sequence < oldest->sequence)
            oldest = awaiting;
        awaiting = NULL;
        batch_wake_locked(batch);
    }
    if (candidate != NULL)
    {
        if (!ready_waits && oldest != NULL && candidate->preempt_for == oldest->sequence && dual_overtake_fits(batch, oldest, candidate, true))
            candidate->overtaking = true;
        else
        {
            dual_end_overtake_locked(batch, candidate);
            candidate->phase = RTX_BATCH_RELEASE_RESERVATION;
            rtx_status_phase(candidate->options.status_request, RTX_STATUS_OTHER);
        }
        batch_wake_locked(batch);
        if (candidate->overtaking)
            return candidate;
    }
    /* One short reservation round can run now because a real decode slot is
     * visibly vacant. The decode worker either allocates or rejects it. */
    if (awaiting != NULL || claiming)
        return NULL;
    /* Keep prefill working during the upload. Leave other contenders for
     * decode to match against the cache once it can dispatch again. */
    if (oldest == NULL && queued != NULL && !batch->draining)
    {
        dual_route_remote_locked(batch, queued);
        return queued;
    }
    if (!idle_restore && !batch->draining && !ready_waits && oldest != NULL && oldest->remote_ran_chunk && !batch->memory_wait &&
            dual_available_slot(batch) != NULL)
        for (RtxBatchRequest *request = oldest->next; request != NULL; request = request->next)
        {
            if (request->phase == RTX_BATCH_RELEASE_RESERVATION)
                break;
            if (request->phase == RTX_BATCH_REMOTE && request->preempt_for != oldest->sequence && dual_overtake_fits(batch, oldest, request, true))
            {
                oldest->remote_ran_chunk = false;
                request->phase = RTX_BATCH_RESERVE_SHORT;
                request->preempt_for = oldest->sequence;
                request->preempt_started_ms = dual_now_ms();
                request->preempt_pending = true;
                batch_wait_end(request);
                batch_wait_begin(request, RTX_REQUEST_WAIT_DECODE_SLOT, RTX_REQUEST_GPU_DECODE);
                batch_wake_locked(batch);
                return NULL;
            }
        }
    return oldest;
}

static bool dual_prefill_cross_pressure_locked(RtxBatch *batch)
{
    return batch_has_other_slot(batch, NULL) || kv_cache_pressure_pending(&batch->cache, batch->engine->prefill_engine->context);
}

static bool dual_prefill_can_retry_locked(RtxBatch *batch, RtxBatchRequest *request, bool cache_blocked)
{
    bool other_source = false;
    for (const RtxBatchRequest *other = batch->first; other != NULL; other = other->next)
        if (other != request && other->source != NULL)
        {
            other_source = true;
            break;
        }
    return dual_defer_oom(&request->memory_retry, other_source, !other_source && (cache_blocked || dual_prefill_cross_pressure_locked(batch)));
}

static void *dual_prefill_worker(void *argument)
{
    RtxBatch *batch = argument;
    RtxEngine *engine = batch->engine->prefill_engine;
    RtxError error = {0};
    bool initialized = rtx_gpu_ok(cuCtxSetCurrent(engine->context), &error, "activate separated prefill context");
    pthread_mutex_lock(&batch->mutex);
    batch->prefill_startup_success = initialized;
    batch->prefill_startup_error = error;
    batch->prefill_startup_done = true;
    batch_wake_locked(batch);
    while (initialized && !batch->stopping)
    {
        RtxBatchRequest *request = dual_select_prefill_locked(batch);
        bool drop = request != NULL && (request->cancelled || request->phase == RTX_BATCH_DROP_REMOTE);
        bool transfer = request != NULL && request->phase == RTX_BATCH_TRANSFER;
        bool short_reserved = request != NULL && request->phase == RTX_BATCH_SHORT_RESERVED;
        double retry_at = request != NULL && !drop && !transfer && !short_reserved ? request->memory_retry.at_ms : 0;
        if (request == NULL || isinf(retry_at))
        {
            /* A request waiting on a peer source is woken when a destination
             * reservation or cancellation lets the prefill worker drain it. */
            pthread_cond_wait(&batch->prefill_changed, &batch->mutex);
            continue;
        }
        /* Slot retirement signals this condition. If it removed the last
         * cross-worker blocker, probe immediately while decode is idle. */
        if (retry_at != 0 && retry_at > dual_now_ms() && dual_prefill_cross_pressure_locked(batch))
        {
            dual_wait_until(&batch->prefill_changed, &batch->mutex, retry_at);
            continue;
        }
        bool released_source = (drop || transfer) && request->source != NULL;
        batch_wait_end(request);
        batch->prefill_active = request;
        pthread_mutex_unlock(&batch->mutex);

        error = (RtxError){0};
        bool success = true, release_short = false, cache_blocked = false;
        CUresult allocation = CUDA_SUCCESS;
        if (drop)
            dual_free_source(request);
        else if (transfer)
        {
            rtx_status_phase(request->options.status_request, RTX_STATUS_OTHER);
            RtxBatchSlot *source = request->source;
            RtxBatchSlot *destination = request->destination;
            uint64_t started = batch_timing_start(request);
            success = kv_transfer(engine->context, source->layers, source->feedback, batch->engine->context, destination->layers,
                destination->feedback, engine->execution.stream, source->prefilled, &error);
            if (request->options.log != NULL)
                rtx_request_log_add(request->options.log, (RtxRequestAction){.kind = RTX_REQUEST_TRANSFER, .gpu = RTX_REQUEST_GPU_DECODE,
                    .source = RTX_REQUEST_SOURCE_PREFILL, .start_us = started, .end_us = rtx_request_log_now_us(),
                    .tokens = source->prefilled, .bytes = success ? dual_kv_bytes(source->prefilled) : 0, .failed = !success});
            dual_free_source(request);
        }
        else
        {
            if (request->source == NULL)
            {
                rtx_status_phase(request->options.status_request, RTX_STATUS_OTHER);
                batch_match_prefix(batch, request);
                if (short_reserved && !dual_recheck_overtake(batch, request, true))
                    release_short = true;
                else
                {
                    uint64_t started = batch_timing_start(request);
                    allocation = dual_allocate_source(batch, engine, request, !short_reserved, short_reserved ? NULL : &cache_blocked);
                    if (request->options.log != NULL)
                        rtx_request_log_add(request->options.log, (RtxRequestAction){.kind = RTX_REQUEST_PREPARE, .gpu = RTX_REQUEST_GPU_PREFILL,
                            .start_us = started, .end_us = rtx_request_log_now_us(), .failed = allocation != CUDA_SUCCESS});
                }
                if (!release_short && allocation == CUDA_SUCCESS)
                {
                    release_short = short_reserved && !dual_recheck_overtake(batch, request, true);
                    if (!release_short)
                    {
                        success = batch_restore_prefix(batch, engine, request->source, &engine->execution, &error);
                        if (success)
                        {
                            request->cached = request->source->prefilled;
                            release_short = short_reserved && !dual_recheck_overtake(batch, request, false);
                        }
                    }
                }
                if (release_short)
                {
                    dual_free_source(request);
                    request->matched = false;
                }
            }
            success = success && rtx_gpu_ok(allocation, &error, "allocate separated prefill KV") &&
                (release_short || dual_prepare_chunk(batch, engine, request, &error));
        }

        pthread_mutex_lock(&batch->mutex);
        if (drop || transfer)
        {
            dual_end_overtake_locked(batch, request);
            if (released_source)
                for (RtxBatchRequest *other = batch->first; other != NULL; other = other->next)
                    if (other->phase == RTX_BATCH_REMOTE)
                        other->memory_retry.at_ms = 0;
            if (transfer && !success)
                request->error = error;
            request->phase = transfer && success && !drop ? RTX_BATCH_TRANSFERRED : RTX_BATCH_REMOTE_FAILED;
            if (request->phase == RTX_BATCH_TRANSFERRED)
                batch_wait_begin(request, RTX_REQUEST_WAIT_HANDOFF, RTX_REQUEST_GPU_DECODE);
        }
        else if (release_short || (!success && allocation == CUDA_ERROR_OUT_OF_MEMORY && short_reserved))
        {
            dual_end_overtake_locked(batch, request);
            request->phase = RTX_BATCH_RELEASE_RESERVATION;
            batch_wait_begin(request, RTX_REQUEST_WAIT_DECODE_SLOT, RTX_REQUEST_GPU_DECODE);
        }
        else if (!success)
        {
            if (allocation != CUDA_ERROR_OUT_OF_MEMORY || !dual_prefill_can_retry_locked(batch, request, cache_blocked))
            {
                pthread_mutex_unlock(&batch->mutex);
                dual_free_source(request);
                pthread_mutex_lock(&batch->mutex);
                dual_end_overtake_locked(batch, request);
                request->error = error;
                request->phase = RTX_BATCH_REMOTE_FAILED;
            }
            else
            {
                rtx_status_phase(request->options.status_request, RTX_STATUS_KV);
                batch_wait_begin(request, RTX_REQUEST_WAIT_MEMORY, RTX_REQUEST_GPU_PREFILL);
            }
        }
        else
        {
            request->memory_retry = (RtxBatchMemoryRetry){0};
            request->remote_ran_chunk = true;
            request->remote_position = request->source->prefilled;
            if (request->source->prefilled == request->prompt_length)
            {
                request->phase = request->destination == NULL ? RTX_BATCH_READY : RTX_BATCH_TRANSFER;
                batch_wait_begin(request, request->destination == NULL ? RTX_REQUEST_WAIT_DECODE_SLOT : RTX_REQUEST_WAIT_HANDOFF,
                    request->destination == NULL ? RTX_REQUEST_GPU_DECODE : RTX_REQUEST_GPU_PREFILL);
            }
            else
                batch_wait_begin(request, RTX_REQUEST_WAIT_PREFILL_TURN, RTX_REQUEST_GPU_PREFILL);
        }
        batch->prefill_active = NULL;
        batch_wake_locked(batch);
    }
    while (initialized && !batch->prefill_stop)
        pthread_cond_wait(&batch->prefill_changed, &batch->mutex);
    /* The decode worker has stopped changing the queue and is joining us. */
    RtxBatchRequest *request = batch->first;
    pthread_mutex_unlock(&batch->mutex);
    if (initialized)
        for (; request != NULL; request = request->next)
            if (dual_remote_phase(request->phase) || request->phase == RTX_BATCH_RELEASE_RESERVATION)
                dual_free_source(request);
    return NULL;
}

static bool dual_older_precedes_locked(const RtxBatch *batch, const RtxBatchRequest *request)
{
    for (const RtxBatchRequest *older = batch->first; older != request; older = older->next)
        if (!older->cancelled && (older->phase == RTX_BATCH_READY || older->phase == RTX_BATCH_CLAIM_READY || dual_prefill_retry_pending(older)))
            return true;
    return false;
}

static bool dual_idle_restore_allowed_locked(const RtxBatch *batch, const RtxBatchRequest *request, double elapsed_ms)
{
    if (batch->first != request || request->next != NULL || request->checkpoint != NULL || request->cached == 0 ||
            batch->decode_pci_link <= 0)
        return false;
    RtxCheckpoint *resume = batch_resume(request);
    if (resume == NULL || rtx_checkpoint_on_device(resume))
        return false;
    /* A host checkpoint already has all committed rows. Upload it once to
     * decode if the copy and suffix each fit their own 500 ms budget. The
     * staging path serializes CPU copies and pinned PCIe uploads. */
    double pinned_bytes_per_ms = 56800000.0 * batch->decode_pci_link / 512;
    double upload_ms = dual_kv_bytes(request->cached) * (1.0 / 40000000.0 + 1.0 / pinned_bytes_per_ms);
    return elapsed_ms + upload_ms < 500 && rtx_local_prefill_allowed(request->cached,
        (uint32_t)request->prompt_length - request->cached, 0);
}

static bool dual_local_allowed_locked(RtxBatch *batch, RtxBatchRequest *request, RtxBatchSlot *slot)
{
    if (slot == NULL || request->cancelled || batch->stopping || batch->draining || dual_has_fresh_images(request, request->cached) || batch_has_other_slot(batch, slot) ||
            dual_older_precedes_locked(batch, request) || (request->options.temperature != 0 && batch->host_logits == NULL))
        return false;
    uint32_t cached = request->cached;
    return rtx_local_prefill_allowed(cached, (uint32_t)request->prompt_length - cached, dual_restore_ms(batch, request, batch->engine)) ||
        dual_idle_restore_allowed_locked(batch, request, 0);
}

static bool dual_local_ready_locked(const RtxBatch *batch, const RtxBatchSlot *slot, double elapsed_ms)
{
    const RtxBatchRequest *request = slot->request;
    /* The idle upload was charged separately before it started. Keep its
     * completed restore when a newer request arrives or the upload runs long. */
    double charged_ms = request->phase == RTX_BATCH_RESTORE_IDLE ? 0 : elapsed_ms;
    return !request->cancelled && !batch->stopping && !dual_older_precedes_locked(batch, request) && slot->prefilled == request->cached &&
        rtx_local_prefill_allowed(slot->prefilled, (uint32_t)request->prompt_length - slot->prefilled, charged_ms);
}

static bool dual_decode_dispatch(RtxBatch *batch, bool *worked, RtxError *error)
{
    RtxEngine *engine = batch->engine;
    pthread_mutex_lock(&batch->mutex);
    batch->decode_retry_at_ms = 0;
    if (batch->stopping)
    {
        pthread_mutex_unlock(&batch->mutex);
        return true;
    }
    RtxBatchRequest *ready = NULL, *short_request = NULL, *queued = NULL, *finished = NULL;
    for (RtxBatchRequest *request = batch->first; request != NULL; request = request->next)
    {
        bool cancelled_waiter = request->cancelled && (request->phase == RTX_BATCH_QUEUED ||
            (batch->prefill_active != request && (request->phase == RTX_BATCH_REMOTE || request->phase == RTX_BATCH_RESERVE_SHORT) && request->source == NULL));
        if (request->phase == RTX_BATCH_REMOTE_FAILED || request->phase == RTX_BATCH_TRANSFERRED ||
                request->phase == RTX_BATCH_RELEASE_RESERVATION || cancelled_waiter)
        {
            finished = request;
            break;
        }
        if (request->cancelled)
            continue;
        if (ready == NULL && request->phase == RTX_BATCH_READY)
            ready = request;
        else if (short_request == NULL && request->phase == RTX_BATCH_RESERVE_SHORT)
            short_request = request;
        else if (queued == NULL && request->phase == RTX_BATCH_QUEUED)
            queued = request;
    }
    if (finished != NULL)
    {
        *worked = true;
        RtxBatchSlot *slot = finished->destination;
        if (finished->phase == RTX_BATCH_RELEASE_RESERVATION)
        {
            batch_wait_end(finished);
            pthread_mutex_unlock(&batch->mutex);
            slot->prefill_busy = false;
            batch_free_cache(batch, slot);
            pthread_mutex_lock(&batch->mutex);
            slot->request = NULL;
            finished->destination = NULL;
            finished->phase = RTX_BATCH_REMOTE;
            rtx_status_phase(finished->options.status_request, RTX_STATUS_KV);
            batch_wait_begin(finished, RTX_REQUEST_WAIT_PREFILL_GPU, RTX_REQUEST_GPU_PREFILL);
            batch->memory_wait = false;
            batch_wake_locked(batch);
            pthread_mutex_unlock(&batch->mutex);
            return true;
        }
        if (slot == NULL)
        {
            if (finished->remote_position == finished->prompt_length && isinf(finished->memory_retry.at_ms))
                batch->memory_wait = false;
            dual_end_overtake_locked(batch, finished);
            batch_finish_queued_locked(batch, finished);
            pthread_mutex_unlock(&batch->mutex);
            return true;
        }
        bool resume = finished->phase == RTX_BATCH_TRANSFERRED && !finished->cancelled && !batch->stopping;
        batch_wait_end(finished);
        batch_remove_request_locked(batch, finished);
        pthread_mutex_unlock(&batch->mutex);
        slot->prefill_busy = false;
        if (!resume)
        {
            batch_finish_slot(batch, slot, false, "error", &finished->error);
            return true;
        }
        bool greedy = finished->options.temperature == 0;
        batch_record_cache_use(finished, finished->cached);
        rtx_status_phase(finished->options.status_request, RTX_STATUS_INFERENCE);
        slot->first_token_started_us = batch_timing_start(finished);
        bool submitted = kv_enqueue_first_token(engine, &engine->execution, slot->feedback, greedy, error);
        CUresult status = cuStreamSynchronize(engine->execution.stream);
        slot->prefilled = slot->processed = (uint32_t)finished->prompt_length;
        return submitted && rtx_gpu_ok(status, error, "finish separated initial token") &&
            batch_prefill_complete(batch, slot, &engine->execution, 0, true, false, error);
    }

    RtxBatchSlot *slot = batch->memory_wait ? NULL : dual_available_slot(batch);
    if (slot != NULL && ready != NULL && isfinite(ready->memory_retry.at_ms) && ready->memory_retry.at_ms > dual_now_ms())
    {
        batch->decode_retry_at_ms = ready->memory_retry.at_ms;
        slot = NULL;
    }
    if (short_request != NULL && (ready != NULL || slot == NULL || dual_older_precedes_locked(batch, short_request)))
    {
        dual_end_overtake_locked(batch, short_request);
        short_request->phase = RTX_BATCH_REMOTE;
        batch_wait_end(short_request);
        batch_wait_begin(short_request, RTX_REQUEST_WAIT_PREFILL_GPU, RTX_REQUEST_GPU_PREFILL);
        batch_wake_locked(batch);
        short_request = NULL;
    }
    RtxBatchRequest *reservation = ready != NULL ? ready : short_request;
    if (slot != NULL && reservation != NULL)
    {
        *worked = true;
        bool prepared = reservation->phase == RTX_BATCH_READY;
        batch_wait_end(reservation);
        reservation->phase = prepared ? RTX_BATCH_CLAIM_READY : RTX_BATCH_CLAIM_SHORT;
        rtx_status_phase(reservation->options.status_request, RTX_STATUS_OTHER);
        slot->request = reservation;
        pthread_mutex_unlock(&batch->mutex);
        bool fatal = false, cache_blocked = false;
        RtxBatchMemoryPolicy policy = !prepared ? RTX_BATCH_FREE_VRAM :
            batch_has_other_slot(batch, slot) ? RTX_BATCH_RECLAIM_VRAM : RTX_BATCH_SPILL_VRAM;
        bool allocated = batch_allocate_cache(batch, slot, policy, error, &fatal, prepared ? &cache_blocked : NULL);
        pthread_mutex_lock(&batch->mutex);
        if (allocated)
        {
            reservation->memory_retry = (RtxBatchMemoryRetry){0};
            reservation->destination = slot;
            slot->prefill_busy = true;
            reservation->phase = prepared ? RTX_BATCH_TRANSFER : RTX_BATCH_SHORT_RESERVED;
            if (!prepared)
                rtx_status_phase(reservation->options.status_request, RTX_STATUS_KV);
            batch_wait_begin(reservation, prepared ? RTX_REQUEST_WAIT_HANDOFF : RTX_REQUEST_WAIT_PREFILL_GPU, RTX_REQUEST_GPU_PREFILL);
        }
        else
        {
            slot->request = NULL;
            dual_end_overtake_locked(batch, reservation);
            if (!fatal && !prepared)
            {
                reservation->phase = RTX_BATCH_REMOTE;
                rtx_status_phase(reservation->options.status_request, RTX_STATUS_KV);
                batch_wait_begin(reservation, RTX_REQUEST_WAIT_PREFILL_GPU, RTX_REQUEST_GPU_PREFILL);
            }
            else if (!fatal && dual_defer_decode_oom(batch, reservation, batch_has_other_slot(batch, slot),
                    cache_blocked || kv_cache_pressure_pending(&batch->cache, engine->context), error))
            {
                reservation->phase = RTX_BATCH_READY;
                /* The decode slot retirement wakes this wait. A transient
                 * cross-context cache open is instead rechecked by timer. */
                batch->memory_wait = isinf(reservation->memory_retry.at_ms);
                batch_wait_begin(reservation, RTX_REQUEST_WAIT_MEMORY, RTX_REQUEST_GPU_DECODE);
            }
            else
            {
                reservation->error = *error;
                reservation->phase = RTX_BATCH_DROP_REMOTE;
            }
        }
        batch_wake_locked(batch);
        pthread_mutex_unlock(&batch->mutex);
        return !fatal;
    }

    if (queued == NULL)
    {
        pthread_mutex_unlock(&batch->mutex);
        return true;
    }
    *worked = true;
    batch_wait_end(queued);
    /* Leave checkpoints evictable during an older P allocation retry. Other
     * queued requests still need their cached length for overtake estimates. */
    for (RtxBatchRequest *older = batch->first; older != queued; older = older->next)
        if (!older->cancelled && dual_prefill_retry_pending(older))
        {
            dual_route_remote_locked(batch, queued);
            pthread_mutex_unlock(&batch->mutex);
            return true;
        }
    rtx_status_phase(queued->options.status_request, RTX_STATUS_OTHER);
    pthread_mutex_unlock(&batch->mutex);
    batch_match_prefix(batch, queued);
    pthread_mutex_lock(&batch->mutex);
    bool local = dual_local_allowed_locked(batch, queued, slot);
    if (!local)
    {
        dual_route_remote_locked(batch, queued);
        pthread_mutex_unlock(&batch->mutex);
        return true;
    }
    double local_started_ms = dual_now_ms();
    queued->phase = RTX_BATCH_CLAIM_LOCAL;
    slot->request = queued;
    pthread_mutex_unlock(&batch->mutex);
    bool fatal = false;
    bool allocated = batch_allocate_cache(batch, slot, RTX_BATCH_FREE_VRAM, error, &fatal, NULL);
    bool restore = false, restored = true;
    if (allocated)
    {
        pthread_mutex_lock(&batch->mutex);
        if (!queued->cancelled && !batch->stopping && !dual_older_precedes_locked(batch, queued))
        {
            uint32_t cached = queued->cached;
            double elapsed_ms = dual_now_ms() - local_started_ms;
            restore = rtx_local_prefill_allowed(cached, (uint32_t)queued->prompt_length - cached,
                elapsed_ms + dual_restore_ms(batch, queued, engine));
            if (!restore && !batch->draining && dual_idle_restore_allowed_locked(batch, queued, elapsed_ms))
            {
                restore = true;
                queued->phase = RTX_BATCH_RESTORE_IDLE;
            }
        }
        pthread_mutex_unlock(&batch->mutex);
        if (restore)
            restored = batch_restore_prefix(batch, engine, slot, &engine->execution, error);
    }
    pthread_mutex_lock(&batch->mutex);
    if (!restored)
    {
        batch_remove_request_locked(batch, queued);
        pthread_mutex_unlock(&batch->mutex);
        batch_finish_slot(batch, slot, false, "error", error);
        return true;
    }
    if (restore && dual_local_ready_locked(batch, slot, dual_now_ms() - local_started_ms))
    {
        batch_record_cache_use(queued, slot->prefilled);
        batch_remove_request_locked(batch, queued);
        rtx_status_phase(queued->options.status_request, RTX_STATUS_KV);
        pthread_mutex_unlock(&batch->mutex);
        return true;
    }
    pthread_mutex_unlock(&batch->mutex);
    if (allocated)
        batch_free_cache(batch, slot);
    pthread_mutex_lock(&batch->mutex);
    slot->request = NULL;
    if (restore && slot->prefilled != queued->cached)
        queued->cached = 0;
    dual_route_remote_locked(batch, queued);
    pthread_mutex_unlock(&batch->mutex);
    return !fatal;
}
