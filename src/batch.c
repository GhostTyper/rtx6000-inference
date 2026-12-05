/* Included by engine.c. Each worker owns its CUDA context and request KV. */
#include "kv_transfer.c"
#include "kv_cache.h"
#include "prefill_routing.h"
#include "request_log.h"

typedef enum
{
    RTX_BATCH_QUEUED,
    RTX_BATCH_CLAIM_LOCAL,
    RTX_BATCH_RESTORE_IDLE,
    RTX_BATCH_REMOTE,
    RTX_BATCH_RESERVE_SHORT,
    RTX_BATCH_CLAIM_SHORT,
    RTX_BATCH_CLAIM_READY,
    RTX_BATCH_SHORT_RESERVED,
    RTX_BATCH_READY,
    RTX_BATCH_TRANSFER,
    RTX_BATCH_TRANSFERRED,
    RTX_BATCH_REMOTE_FAILED,
    RTX_BATCH_RELEASE_RESERVATION,
    RTX_BATCH_DROP_REMOTE
} RtxBatchPhase;

typedef enum
{
    RTX_BATCH_FREE_VRAM,
    RTX_BATCH_RECLAIM_VRAM,
    RTX_BATCH_SPILL_VRAM
} RtxBatchMemoryPolicy;

typedef struct
{
    double at_ms;
    unsigned backoff_ms;
    bool idle_probe, pending;
} RtxBatchMemoryRetry;

typedef struct RtxBatchSlot RtxBatchSlot;

typedef struct RtxBatchRequest
{
    const uint32_t *prompt;
    size_t prompt_length;
    RtxGenerationOptions options;
    uint64_t state;
    RtxThinkingState thinking;
    uint32_t output[512];
    size_t output_first, output_count;
    pthread_cond_t changed;
    bool cancelled, drain_rejected, reclaim_expired, done, success;
    RtxGenerationResult result;
    RtxError error;
    /* Phase and ordering are shared under the scheduler mutex. CUDA storage
     * stays with its worker until that phase explicitly permits a handoff. */
    RtxBatchPhase phase;
    uint64_t sequence, preempt_for;
    uint64_t reclaim_epoch;
    uint64_t wait_started_us;
    RtxRequestWaitReason wait_reason;
    RtxRequestGpuRole wait_gpu;
    RtxRequestAction inference;
    double interruption_ms, preempt_started_ms, reclaim_deadline_ms;
    RtxBatchMemoryRetry memory_retry;
    uint32_t cached, remote_position;
    bool matched, remote_ran_chunk, preempt_pending, overtaking;
    bool start_prefix_attempted, start_prefix_restore_failed;
    RtxKvEntry *checkpoint;
    RtxCheckpoint *captured, *captured_prompt;
    CUcontext checkpoint_context;
    RtxBatchSlot *source, *destination;
    struct RtxBatchRequest *next;
} RtxBatchRequest;

struct RtxBatchSlot
{
    RtxBatchRequest *request;
    Layer layers[60];
    CUdeviceptr allocation, feedback, pending, verify_ids;
    size_t allocation_bytes;
    uint64_t first_token_started_us;
    uint32_t prefilled, processed, token;
    uint32_t *confirmed;
    bool prefill_busy, initial_selected;
};

typedef struct RtxBatch
{
    RtxEngine *engine;
    pthread_mutex_t mutex;
    pthread_cond_t changed, prefill_changed;
    pthread_t worker, prefill_worker;
    bool mutex_initialized, changed_initialized, worker_started;
    bool prefill_changed_initialized;
    bool stopping, draining, startup_done, startup_success, memory_wait;
    bool prefill_started, prefill_startup_done, prefill_startup_success, prefill_stop;
    uint64_t next_sequence, wake_generation;
    double decode_retry_at_ms;
    double decode_pci_link, prefill_pci_link;
    RtxError startup_error, prefill_startup_error;
    uint32_t maximum, inflight, prefill_cursor;
    RtxBatchRequest *first, *last, *prefill_active;
    RtxKvCache cache;
    atomic_bool checkpoint_pressure, checkpoint_reclaimable;
    Layer basis[60];
    RtxBatchSlot slots[8];
    uint32_t *host_ids, *host_positions;
    GreedyResult *host_results, *host_drafts;
    float *host_logits;
    RtxAssistantBatch *assistant;
    CUdeviceptr device_results;
    CUgraph graph;
    CUgraphExec executable;
    uint32_t graph_mask, graph_span, graph_attention_key[8];
    uint32_t graph_retry_rounds;
} RtxBatch;

#include "kv_cache.c"

static void batch_wait_begin(RtxBatchRequest *request, RtxRequestWaitReason reason, RtxRequestGpuRole gpu)
{
    if (request->options.log == NULL)
        return;
    assert(request->wait_reason == RTX_REQUEST_WAIT_NONE);
    request->wait_started_us = rtx_request_log_now_us();
    request->wait_reason = reason;
    request->wait_gpu = gpu;
}

static void batch_wait_end(RtxBatchRequest *request)
{
    if (request->wait_reason == RTX_REQUEST_WAIT_NONE)
        return;
    rtx_request_log_add(request->options.log, (RtxRequestAction){.kind = RTX_REQUEST_WAIT, .gpu = request->wait_gpu,
        .reason = request->wait_reason, .start_us = request->wait_started_us, .end_us = rtx_request_log_now_us()});
    request->wait_reason = RTX_REQUEST_WAIT_NONE;
}

static uint64_t batch_timing_start(const RtxBatchRequest *request)
{
    return request->options.log != NULL ? rtx_request_log_now_us() : 0;
}

static void batch_inference_record(RtxBatchRequest *request, uint64_t start, uint64_t end, uint32_t tokens)
{
    if (request->options.log == NULL)
        return;
    RtxRequestAction *action = &request->inference;
    if (action->rounds == 0)
        *action = (RtxRequestAction){.kind = RTX_REQUEST_INFERENCE, .gpu = RTX_REQUEST_GPU_DECODE, .start_us = start};
    action->end_us = end;
    action->rounds++;
    action->tokens += tokens;
    if (tokens > action->max_tokens_per_round)
        action->max_tokens_per_round = tokens;
}

static void batch_inference_end(RtxBatchRequest *request)
{
    if (request->inference.rounds == 0)
        return;
    rtx_request_log_add(request->options.log, request->inference);
    request->inference.rounds = 0;
}

static uint64_t batch_round_start(RtxBatchSlot *const *slots, uint32_t count)
{
    for (uint32_t i = 0; i < count; i++)
        if (slots[i]->request->options.log != NULL)
            return rtx_request_log_now_us();
    return 0;
}
#include "kv_checkpoint.c"

bool rtx_engine_take_checkpoint_pressure(RtxEngine *engine)
{
    return engine != NULL && engine->batch != NULL &&
        atomic_exchange_explicit(&engine->batch->checkpoint_pressure, false, memory_order_relaxed);
}

void rtx_engine_set_checkpoint_reclaimable(RtxEngine *engine, bool reclaimable)
{
    if (engine != NULL && engine->batch != NULL)
        atomic_store_explicit(&engine->batch->checkpoint_reclaimable, reclaimable, memory_order_relaxed);
}

static void batch_wake_decode_locked(RtxBatch *batch)
{
    batch->wake_generation++;
    pthread_cond_broadcast(&batch->changed);
}

static void batch_wake_locked(RtxBatch *batch)
{
    batch_wake_decode_locked(batch);
    if (batch->prefill_changed_initialized)
        pthread_cond_signal(&batch->prefill_changed);
}

static void batch_remove_request_locked(RtxBatch *batch, RtxBatchRequest *request)
{
    RtxBatchRequest *previous = NULL;
    RtxBatchRequest *current = batch->first;
    while (current != request)
    {
        assert(current != NULL);
        previous = current;
        current = current->next;
    }
    if (previous == NULL)
        batch->first = request->next;
    else
        previous->next = request->next;
    if (batch->last == request)
        batch->last = previous;
    request->next = NULL;
}

static void batch_discard_graph(RtxBatch *batch)
{
    if (batch->executable != NULL)
        cuGraphExecDestroy(batch->executable);
    if (batch->graph != NULL)
        cuGraphDestroy(batch->graph);
    batch->executable = NULL;
    batch->graph = NULL;
    batch->graph_mask = 0;
    batch->graph_span = 0;
    memset(batch->graph_attention_key, 0, sizeof(batch->graph_attention_key));
}

static void batch_free_cache(RtxBatch *batch, RtxBatchSlot *slot)
{
    assert(!slot->prefill_busy);
    batch_discard_graph(batch);
    if (slot->allocation != 0)
        cuMemFree(slot->allocation);
    slot->allocation = 0;
    slot->allocation_bytes = 0;
    for (uint32_t i = 0; i < 60; i++)
    {
        Layer *layer = &slot->layers[i];
        layer->cache_k = layer->cache_v = layer->cache_ks = layer->cache_vs = 0;
        layer->staged_k = layer->staged_v = layer->staged_ks = layer->staged_vs = 0;
    }
    slot->feedback = slot->pending = slot->verify_ids = 0;
    free(slot->confirmed);
    slot->confirmed = NULL;
}

static void batch_finish_locked(RtxBatch *batch, RtxBatchRequest *request, bool success, const char *reason, const RtxError *error)
{
    batch_wait_end(request);
    batch_inference_end(request);
    request->success = success;
    request->result.finish_reason = reason;
    if (error != NULL)
        request->error = *error;
    request->done = true;
    batch->inflight--;
    pthread_cond_signal(&request->changed);
    batch_wake_locked(batch);
}

static void batch_finish_queued_locked(RtxBatch *batch, RtxBatchRequest *request)
{
    rtx_status_phase(request->options.status_request, RTX_STATUS_OTHER);
    batch_remove_request_locked(batch, request);
    kv_cache_release(request->checkpoint);
    request->checkpoint = NULL;
    if (request->drain_rejected)
        rtx_error(&request->error, "The inference engine is draining");
    else if (request->cancelled)
        rtx_error(&request->error, "Generation cancelled by output consumer");
    const char *reason = request->cancelled && !request->drain_rejected ? "cancelled" :
        request->drain_rejected || request->reclaim_expired ? "unavailable" : "error";
    batch_finish_locked(batch, request, false, reason, NULL);
}

static void batch_reject_unstarted_locked(RtxBatch *batch)
{
    for (RtxBatchRequest *request = batch->first; request != NULL; request = request->next)
        if (!request->cancelled && (request->phase == RTX_BATCH_QUEUED ||
                ((request->phase == RTX_BATCH_REMOTE || request->phase == RTX_BATCH_RESERVE_SHORT) &&
                    request != batch->prefill_active && request->source == NULL)))
        {
            request->drain_rejected = request->cancelled = true;
            pthread_cond_signal(&request->changed);
        }
}

static uint32_t batch_start_prefix_capture_position(const RtxBatchRequest *request)
{
    return request->options.start_prefix_ready != NULL && !request->start_prefix_attempted ? request->options.start_prefix_tokens : 0;
}

static RtxCheckpoint *batch_resume(const RtxBatchRequest *request)
{
    return request->start_prefix_restore_failed ? NULL : request->options.resume;
}

static void batch_resume_estimate(RtxBatchRequest *request)
{
    request->cached = rtx_checkpoint_tokens(batch_resume(request), NULL);
    request->checkpoint_context = NULL;
}

static void batch_record_cache_use(RtxBatchRequest *request, uint32_t restored)
{
    request->result.cached_tokens = restored;
    /* A matching anonymous checkpoint must be strictly longer than a valid managed prefix. */
    request->result.used_start_prefix = request->options.start_prefix_resume && restored != 0 &&
        restored == rtx_checkpoint_tokens(batch_resume(request), NULL);
}

static void batch_match_prefix(RtxBatch *batch, RtxBatchRequest *request)
{
    if (request->matched)
        return;
    batch_resume_estimate(request);
    if (!request->start_prefix_restore_failed && (request->cached == 0 || request->options.start_prefix_resume))
    {
        size_t limit = request->options.capture_prompt_tokens != 0 && request->options.capture_prompt_tokens < request->prompt_length ?
            request->options.capture_prompt_tokens - 1 : request->prompt_length;
        uint32_t start_prefix = batch_start_prefix_capture_position(request);
        if (start_prefix != 0 && start_prefix < limit)
            limit = start_prefix;
        request->checkpoint = kv_cache_match(&batch->cache, request->prompt, limit, request->cached, &request->options);
        if (request->checkpoint != NULL)
        {
            request->cached = kv_cache_position(request->checkpoint);
            request->checkpoint_context = kv_cache_context(request->checkpoint);
        }
    }
    request->matched = true;
}

static bool batch_has_other_slot(const RtxBatch *batch, const RtxBatchSlot *slot)
{
    for (uint32_t i = 0; i < batch->maximum; i++)
        if (&batch->slots[i] != slot && batch->slots[i].request != NULL)
            return true;
    return false;
}

static RtxKvSavePolicy batch_cache_save_policy(const RtxBatch *batch, const RtxBatchSlot *slot)
{
    if (slot->request->source == slot)
        return RTX_KV_SAVE_HOST;
    return batch->engine->prefill_engine == NULL && !batch_has_other_slot(batch, slot) ? RTX_KV_SAVE_SPILL : RTX_KV_SAVE_DEVICE;
}

static void batch_finish_slot(RtxBatch *batch, RtxBatchSlot *slot, bool success, const char *reason, const RtxError *error)
{
    RtxBatchRequest *request = slot->request;
    rtx_status_phase(request->options.status_request, RTX_STATUS_OTHER);
    uint64_t cleanup_started = batch_timing_start(request);
    kv_cache_release(request->checkpoint);
    request->checkpoint = NULL;
    batch_free_cache(batch, slot);
    if (request->options.log != NULL)
        rtx_request_log_add(request->options.log, (RtxRequestAction){.kind = RTX_REQUEST_CLEANUP, .gpu = RTX_REQUEST_GPU_DECODE,
            .start_us = cleanup_started, .end_us = rtx_request_log_now_us()});
    pthread_mutex_lock(&batch->mutex);
    slot->request = NULL;
    batch->memory_wait = false;
    if (request->cancelled)
    {
        success = false;
        reason = "cancelled";
        rtx_error(&request->error, "Generation cancelled by output consumer");
        error = NULL;
    }
    batch_finish_locked(batch, request, success, reason, error);
    pthread_mutex_unlock(&batch->mutex);
}

static size_t batch_cache_layout_rows(RtxBatchSlot *slot, uint32_t capacity, uint32_t staged_rows, CUdeviceptr allocation)
{
    bool mtp = staged_rows != 0;
    size_t bytes = 0;
    for (uint32_t i = 0; i < 60; i++)
    {
        Layer *layer = &slot->layers[i];
        layer->capacity = layer->window == 0 ? capacity : 1024;
        size_t elements = (size_t)layer->capacity * layer->heads * layer->dim;
        size_t scales = (size_t)layer->capacity * layer->heads * sizeof(float);
        CUdeviceptr *pointers[] = {&layer->cache_k, &layer->cache_v, &layer->cache_ks, &layer->cache_vs,
            &layer->staged_k, &layer->staged_v, &layer->staged_ks, &layer->staged_vs};
        size_t sizes[] = {elements, elements, scales, scales, staged_rows * layer->heads * layer->dim, staged_rows * layer->heads * layer->dim,
            staged_rows * layer->heads * sizeof(float), staged_rows * layer->heads * sizeof(float)};
        for (uint32_t j = 0; j < 8; j++)
        {
            if (j >= 4 && !mtp)
            {
                *pointers[j] = 0;
                continue;
            }
            *pointers[j] = allocation != 0 ? allocation + bytes : 0;
            bytes += (sizes[j] + 255) / 256 * 256;
        }
    }
    CUdeviceptr *pointers[] = {&slot->feedback, &slot->pending, &slot->verify_ids};
    size_t sizes[] = {5376 * 2, sizeof(uint32_t), staged_rows * sizeof(uint32_t)};
    for (uint32_t i = 0; i < 3; i++)
    {
        *pointers[i] = mtp && allocation != 0 ? allocation + bytes : 0;
        if (mtp)
            bytes += (sizes[i] + 255) / 256 * 256;
    }
    return bytes;
}

static size_t batch_cache_layout(RtxBatchSlot *slot, uint32_t capacity, bool mtp, CUdeviceptr allocation)
{
    return batch_cache_layout_rows(slot, capacity, mtp ? 5 : 0, allocation);
}

/* Speculative reservations use existing capacity without moving checkpoints. */
static CUresult batch_allocate_free_vram(CUdeviceptr *allocation, size_t bytes)
{
    size_t available, total;
    CUresult status = cuMemGetInfo(&available, &total);
    if (status != CUDA_SUCCESS)
        return status;
    return available < bytes ? CUDA_ERROR_OUT_OF_MEMORY : cuMemAlloc(allocation, bytes);
}

static bool batch_allocate_cache(RtxBatch *batch, RtxBatchSlot *slot, RtxBatchMemoryPolicy policy, RtxError *error, bool *fatal, bool *cache_blocked)
{
    if (cache_blocked != NULL)
        *cache_blocked = false;
    if (policy != RTX_BATCH_FREE_VRAM && slot->request->options.temperature != 0 && batch->host_logits == NULL &&
        !rtx_gpu_ok(cuMemHostAlloc((void **)&batch->host_logits,
            (size_t)batch->maximum * (batch->engine->mtp != NULL ? batch->engine->mtp->drafts + 1 : 1) *
                262144 * sizeof(float), CU_MEMHOSTALLOC_PORTABLE), error, "allocate parallel sampling logits"))
    {
        *fatal = true;
        return false;
    }
    memcpy(slot->layers, batch->basis, sizeof(slot->layers));
    uint32_t capacity = (uint32_t)((slot->request->prompt_length + slot->request->options.max_tokens + 255) / 256 * 256);
    bool mtp = batch->engine->mtp != NULL;
    size_t cache_bytes = batch_cache_layout(slot, capacity, mtp, 0);
    size_t bytes = cache_bytes + (mtp ? 0 : 5376 * 2);
    bool reclaim = policy != RTX_BATCH_FREE_VRAM;
    bool allow_spill = policy == RTX_BATCH_SPILL_VRAM;
    CUdeviceptr allocation = 0;
    uint64_t started = batch_timing_start(slot->request);
    CUresult status = reclaim ? kv_cache_allocate(&batch->cache, batch->engine->context, &allocation, bytes, allow_spill, NULL, cache_blocked) :
        batch_allocate_free_vram(&allocation, bytes);
    if (reclaim && status == CUDA_ERROR_OUT_OF_MEMORY && slot->request->checkpoint != NULL &&
            kv_cache_context(slot->request->checkpoint) == batch->engine->context)
    {
        kv_cache_release(slot->request->checkpoint);
        slot->request->checkpoint = NULL;
        batch_resume_estimate(slot->request);
        status = kv_cache_allocate(&batch->cache, batch->engine->context, &allocation, bytes, allow_spill, NULL, cache_blocked);
    }
    if (slot->request->options.log != NULL)
        rtx_request_log_add(slot->request->options.log, (RtxRequestAction){.kind = RTX_REQUEST_PREPARE, .gpu = RTX_REQUEST_GPU_DECODE,
            .start_us = started, .end_us = rtx_request_log_now_us(), .failed = status != CUDA_SUCCESS});
    if (!rtx_gpu_ok(status, error, "allocate request KV and MTP state"))
    {
        if (status == CUDA_ERROR_OUT_OF_MEMORY && reclaim)
            atomic_store_explicit(&batch->checkpoint_pressure, true, memory_order_relaxed);
        *fatal = status != CUDA_ERROR_OUT_OF_MEMORY;
        return false;
    }
    slot->allocation = allocation;
    slot->allocation_bytes = bytes;
    batch_cache_layout(slot, capacity, mtp, allocation);
    if (!mtp)
        slot->feedback = allocation + cache_bytes;
    slot->prefilled = 0;
    slot->processed = 0;
    slot->token = 0;
    slot->first_token_started_us = 0;
    slot->initial_selected = false;
    const RtxGenerationOptions *options = &slot->request->options;
    slot->confirmed = options->capture != NULL || (options->capture_prompt == NULL &&
        (options->resume == NULL || options->start_prefix_resume) && options->image_count == 0) ?
        malloc(options->max_tokens * sizeof(*slot->confirmed)) : NULL;
    slot->request->reclaim_deadline_ms = 0;
    return true;
}

static bool batch_capture_completion(RtxBatch *batch, RtxBatchSlot *slot, RtxError *error)
{
    RtxBatchRequest *request = slot->request;
    RtxExecution *execution = &batch->engine->execution;
    size_t completed = request->result.completion_tokens;
    bool raw = request->options.capture != NULL;
    RtxCheckpoint *clean = request->captured_prompt != NULL ? request->captured_prompt : request->options.capture_base;
    bool pending_tool = raw && request->options.allow_tool_checkpoint_fallback && slot->token == 50;
    bool use_raw_backing = false;
    RtxCheckpoint *saved_base = clean != NULL ? checkpoint_retain_base(clean) : NULL;
    bool capture_globals = clean != NULL && clean->shared_position != 0 &&
        (saved_base == NULL || (!pending_tool && saved_base->position > clean->position));
    rtx_checkpoint_release(saved_base);
    if (capture_globals)
    {
        uint64_t start = batch_timing_start(request);
        bool exhausted;
        RtxError global_error = {0};
        RtxCheckpoint *globals = checkpoint_capture(batch, NULL, clean->position, NULL, 0, slot->layers, slot->feedback,
            execution->stream, 0, true, NULL, NULL, 0, &exhausted, false, &global_error);
        if (start != 0)
            rtx_request_log_add(request->options.log, (RtxRequestAction){.kind = RTX_REQUEST_COMMIT,
                .gpu = RTX_REQUEST_GPU_DECODE, .source = RTX_REQUEST_SOURCE_DECODE,
                .destination = globals == NULL ? RTX_REQUEST_SOURCE_NONE : rtx_checkpoint_on_device(globals) ?
                    RTX_REQUEST_SOURCE_DECODE : RTX_REQUEST_SOURCE_HOST,
                .start_us = start, .end_us = rtx_request_log_now_us(), .tokens = clean->position,
                .bytes = globals != NULL ? globals->bytes : 0, .failed = globals == NULL});
        if (globals != NULL)
            checkpoint_replace_base(clean, globals);
        else
        {
            /* The native stream validates the pending calls before publishing this pair. */
            use_raw_backing = exhausted && pending_tool;
            if (!use_raw_backing)
            {
                *error = global_error;
                return false;
            }
        }
    }
    if (!raw)
    {
        if (clean == NULL)
            rtx_error(error, "Continuation prompt checkpoint was never captured");
        return clean != NULL;
    }
    RtxCheckpoint *base = clean != NULL ? checkpoint_global_backing(clean, clean->position) : NULL;
    uint64_t start = batch_timing_start(request);
    request->captured = checkpoint_capture(batch, request->prompt, (uint32_t)request->prompt_length, slot->confirmed,
        (uint32_t)completed, slot->layers, slot->feedback, execution->stream, base != NULL ? clean->position : 0, false,
        base, &slot->allocation, slot->allocation_bytes, NULL, false, error);
    rtx_checkpoint_release(base);
    if (use_raw_backing && request->captured != NULL)
        checkpoint_replace_base(clean, rtx_checkpoint_retain(request->captured));
    if (start != 0)
        rtx_request_log_add(request->options.log, (RtxRequestAction){.kind = RTX_REQUEST_COMMIT,
            .gpu = RTX_REQUEST_GPU_DECODE, .source = RTX_REQUEST_SOURCE_DECODE,
            .destination = request->captured == NULL ? RTX_REQUEST_SOURCE_NONE :
                checkpoint_own_context(request->captured) != NULL ? RTX_REQUEST_SOURCE_DECODE : RTX_REQUEST_SOURCE_HOST,
            .start_us = start, .end_us = rtx_request_log_now_us(), .tokens = (uint32_t)(request->prompt_length + completed),
            .bytes = request->captured != NULL && slot->allocation != 0 ? request->captured->bytes : 0, .failed = request->captured == NULL});
    return request->captured != NULL;
}

static bool batch_save_completion(RtxBatch *batch, RtxBatchSlot *slot, RtxError *error)
{
    RtxBatchRequest *request = slot->request;
    RtxExecution *execution = &batch->engine->execution;
    size_t completed = request->result.completion_tokens;
    bool raw = request->options.capture != NULL;
    bool native = raw || request->options.capture_prompt != NULL;
    if (!native && ((request->options.resume != NULL && !request->options.start_prefix_resume) || request->options.image_count != 0))
        return true;
    if ((raw || !native) && (slot->confirmed == NULL || slot->processed != request->prompt_length + completed - 1 ||
            !kv_cache_materialize(batch->engine, execution, slot->layers, slot->processed, slot->token, slot->feedback, native ? error : NULL)))
    {
        if (native && error->message[0] == '\0')
            rtx_error(error, "Cannot materialize the full continuation checkpoint");
        return !native;
    }
    pthread_mutex_lock(&batch->mutex);
    bool cancelled = request->cancelled || batch->stopping;
    pthread_mutex_unlock(&batch->mutex);
    if (cancelled)
        return true;
    if (native)
        return batch_capture_completion(batch, slot, error);
    if (!kv_cache_adopt(&batch->cache, request->prompt, request->prompt_length, slot->confirmed, completed, &request->options,
            slot->layers, slot->feedback, &slot->allocation, slot->allocation_bytes, false) &&
        !kv_cache_save(&batch->cache, request->prompt, request->prompt_length, slot->confirmed, completed, &request->options,
            slot->layers, slot->feedback, execution->stream, batch_cache_save_policy(batch, slot)))
        kv_cache_adopt(&batch->cache, request->prompt, request->prompt_length, slot->confirmed, completed, &request->options,
            slot->layers, slot->feedback, &slot->allocation, slot->allocation_bytes, true);
    return true;
}

static bool batch_append(RtxBatch *batch, RtxBatchSlot *slot, uint32_t token)
{
    RtxBatchRequest *request = slot->request;
    pthread_mutex_lock(&batch->mutex);
    bool cancelled = request->cancelled || batch->stopping;
    if (!cancelled)
    {
        size_t index = (request->output_first + request->output_count) % 512;
        request->output[index] = token;
        request->output_count++;
        if (slot->confirmed != NULL)
            slot->confirmed[request->result.completion_tokens] = token;
        request->result.completion_tokens++;
        rtx_status_token(request->options.status_request);
        pthread_cond_signal(&request->changed);
    }
    bool length = request->result.completion_tokens == request->options.max_tokens;
    pthread_mutex_unlock(&batch->mutex);
    slot->token = token;
    if (cancelled)
    {
        batch_finish_slot(batch, slot, false, "cancelled", NULL);
        return false;
    }
    bool stop = token == 1 || token == 106 || token == 50;
    if (stop || length)
    {
        rtx_status_phase(request->options.status_request, RTX_STATUS_OTHER);
        RtxError error = {0};
        bool saved = batch_save_completion(batch, slot, &error);
        batch_finish_slot(batch, slot, saved, saved ? (stop ? "stop" : "length") : "error", saved ? NULL : &error);
        return false;
    }
    return true;
}

static uint32_t batch_prompt_capture_position(const RtxBatchRequest *request)
{
    if (request->options.capture_prompt == NULL || request->captured_prompt != NULL)
        return 0;
    return request->options.capture_prompt_tokens != 0 ? request->options.capture_prompt_tokens : (uint32_t)request->prompt_length;
}

static uint32_t batch_prefill_rows(const RtxBatchSlot *slot, uint32_t limit)
{
    const RtxBatchRequest *request = slot->request;
    uint32_t rows = (uint32_t)request->prompt_length - slot->prefilled;
    uint32_t anchor = batch_prompt_capture_position(request);
    if (anchor > slot->prefilled && anchor - slot->prefilled < rows)
        rows = anchor - slot->prefilled;
    uint32_t start_prefix = batch_start_prefix_capture_position(request);
    if (start_prefix > slot->prefilled && start_prefix - slot->prefilled < rows)
        rows = start_prefix - slot->prefilled;
    uint32_t prefix = (uint32_t)kv_cache_text_prefix(request->prompt_length, &request->options);
    if (prefix > slot->prefilled && prefix - slot->prefilled < rows)
        rows = prefix - slot->prefilled;
    return rtx_vision_prompt_chunk_rows(&request->options, slot->prefilled, rows < limit ? rows : limit);
}

static void batch_capture_start_prefix(RtxBatch *batch, const RtxBatchSlot *slot, RtxExecution *execution)
{
    RtxBatchRequest *request = slot->request;
    uint32_t position = batch_start_prefix_capture_position(request);
    if (position == 0 || slot->prefilled != position)
        return;
    rtx_status_phase(request->options.status_request, RTX_STATUS_OTHER);
    request->start_prefix_attempted = true;
    bool remote = request->source == slot;
    uint64_t start = batch_timing_start(request);
    RtxCheckpoint *checkpoint = checkpoint_capture(batch, request->prompt, position, NULL, 0, slot->layers,
        slot->feedback, execution->stream, 0, false, NULL, NULL, 0, NULL, true, NULL);
    if (start != 0)
        rtx_request_log_add(request->options.log, (RtxRequestAction){.kind = RTX_REQUEST_COMMIT,
            .gpu = remote ? RTX_REQUEST_GPU_PREFILL : RTX_REQUEST_GPU_DECODE,
            .source = remote ? RTX_REQUEST_SOURCE_PREFILL : RTX_REQUEST_SOURCE_DECODE,
            .destination = checkpoint == NULL ? RTX_REQUEST_SOURCE_NONE :
                rtx_checkpoint_on_device(checkpoint) ? RTX_REQUEST_SOURCE_DECODE : RTX_REQUEST_SOURCE_HOST,
            .start_us = start, .end_us = rtx_request_log_now_us(), .tokens = position,
            .bytes = checkpoint != NULL ? checkpoint->bytes : 0, .failed = checkpoint == NULL});
    /* A failed optional capture releases the other requests waiting to build this prefix. */
    request->options.start_prefix_ready(request->options.start_prefix_user, checkpoint);
    rtx_checkpoint_release(checkpoint);
}

static bool batch_restore_prefix(RtxBatch *batch, RtxEngine *engine, RtxBatchSlot *slot, RtxExecution *execution, RtxError *error)
{
    RtxBatchRequest *request = slot->request;
    rtx_status_phase(request->options.status_request, RTX_STATUS_OTHER);
    assert(slot->prefilled == 0);
    RtxRequestGpuRole gpu = engine == batch->engine ? RTX_REQUEST_GPU_DECODE : RTX_REQUEST_GPU_PREFILL;
    RtxKvEntry *checkpoint = request->checkpoint;
    if (checkpoint != NULL)
    {
        uint64_t start = batch_timing_start(request);
        bool restored = kv_cache_restore(checkpoint, slot->layers, slot->feedback, execution->stream, NULL);
        if (start != 0)
            rtx_request_log_add(request->options.log, (RtxRequestAction){.kind = RTX_REQUEST_RESTORE, .gpu = gpu,
                .source = checkpoint->context == batch->engine->context ? RTX_REQUEST_SOURCE_DECODE :
                    checkpoint->context == NULL ? RTX_REQUEST_SOURCE_HOST : RTX_REQUEST_SOURCE_PREFILL,
                .destination = gpu == RTX_REQUEST_GPU_DECODE ? RTX_REQUEST_SOURCE_DECODE : RTX_REQUEST_SOURCE_PREFILL,
                .start_us = start, .end_us = rtx_request_log_now_us(), .tokens = request->cached,
                .bytes = restored ? checkpoint->bytes : 0, .failed = !restored});
        kv_cache_release(checkpoint);
        request->checkpoint = NULL;
        if (restored)
        {
            slot->prefilled = slot->processed = request->cached;
            batch_capture_start_prefix(batch, slot, execution);
            return true;
        }
        if (request->options.start_prefix_resume)
            batch_resume_estimate(request);
    }
    RtxCheckpoint *resume = batch_resume(request);
    if (resume != NULL)
    {
        assert(request->cached == resume->position);
        bool optional = request->options.start_prefix_resume;
        bool restored = checkpoint_restore(resume, slot->layers, slot->feedback, engine->context, execution->stream, request->options.log,
            gpu, optional ? NULL : error);
        if (restored)
        {
            slot->prefilled = slot->processed = resume->position;
            if (batch_prompt_capture_position(request) == resume->position)
                request->captured_prompt = rtx_checkpoint_retain(resume);
            batch_capture_start_prefix(batch, slot, execution);
        }
        else if (optional)
        {
            /* A failed copy is drained. At position zero prefill ignores the
             * prior contents and commits all rows it will subsequently read. */
            request->start_prefix_restore_failed = true;
            batch_resume_estimate(request);
        }
        return restored || optional;
    }
    return true;
}

/* Preserve the text-only local rings before any image rows overwrite them. */
static void batch_save_image_prefix(RtxBatch *batch, const RtxBatchSlot *slot, RtxExecution *execution, uint32_t rows)
{
    const RtxBatchRequest *request = slot->request;
    if (rows == 0 || slot->prefilled == request->prompt_length ||
        slot->prefilled != kv_cache_text_prefix(request->prompt_length, &request->options))
        return;
    rtx_status_phase(request->options.status_request, RTX_STATUS_OTHER);
    kv_cache_save(&batch->cache, request->prompt, slot->prefilled, NULL, 0, &request->options,
        slot->layers, slot->feedback, execution->stream, batch_cache_save_policy(batch, slot));
}

static bool batch_capture_prompt(RtxBatch *batch, const RtxBatchSlot *slot, RtxExecution *execution, RtxError *error)
{
    RtxBatchRequest *request = slot->request;
    uint32_t anchor = batch_prompt_capture_position(request);
    if (anchor == 0 || slot->prefilled != anchor || (request->source == slot && anchor == request->prompt_length))
        return true;
    rtx_status_phase(request->options.status_request, RTX_STATUS_OTHER);
    uint64_t start = batch_timing_start(request);
    request->captured_prompt = checkpoint_capture(batch, request->prompt, anchor, NULL, 0, slot->layers,
        slot->feedback, execution->stream, anchor, false, NULL, NULL, 0, NULL, false, error);
    if (start != 0)
        rtx_request_log_add(request->options.log, (RtxRequestAction){.kind = RTX_REQUEST_COMMIT,
            .gpu = request->source == slot ? RTX_REQUEST_GPU_PREFILL : RTX_REQUEST_GPU_DECODE,
            .source = request->source == slot ? RTX_REQUEST_SOURCE_PREFILL : RTX_REQUEST_SOURCE_DECODE,
            .destination = request->captured_prompt == NULL ? RTX_REQUEST_SOURCE_NONE :
                checkpoint_own_context(request->captured_prompt) != NULL ? RTX_REQUEST_SOURCE_DECODE : RTX_REQUEST_SOURCE_HOST,
            .start_us = start, .end_us = rtx_request_log_now_us(), .tokens = anchor,
            .bytes = request->captured_prompt != NULL ? request->captured_prompt->bytes : 0, .failed = request->captured_prompt == NULL});
    return request->captured_prompt != NULL;
}

static bool batch_prefill_enqueue(RtxEngine *engine, RtxBatchSlot *slot, RtxExecution *execution,
    uint32_t rows, bool last, bool deferred_head, RtxError *error)
{
    RtxBatchRequest *request = slot->request;
    rtx_status_lookup_finish(request->options.status_request);
    if (rows == 0)
        return deferred_head || kv_enqueue_first_token(engine, execution, slot->feedback, request->options.temperature == 0, error);
    uint32_t gemm_rows = prefill_gemm_rows(rows);
    if (!prefill_execution_prepare(engine, execution, gemm_rows, error))
        return false;
    memcpy(execution->host_ids, request->prompt + slot->prefilled, rows * sizeof(uint32_t));
    execution->host_positions[0] = slot->prefilled;
    uint32_t end = slot->prefilled + rows;
    bool save_feedback = last ? deferred_head : end == batch_prompt_capture_position(request) || end == batch_start_prefix_capture_position(request) ||
        end == kv_cache_text_prefix(request->prompt_length, &request->options);
    bool success = rtx_gpu_ok(cuMemcpyHtoDAsync(execution->ids, execution->host_ids, rows * sizeof(uint32_t), execution->stream),
        error, "upload parallel prefill IDs") &&
        rtx_gpu_ok(cuMemcpyHtoDAsync(execution->positions, execution->host_positions, sizeof(uint32_t), execution->stream),
            error, "upload parallel prefill position") &&
        forward_prefill_core(engine, execution, slot->layers, execution->ids, rows, gemm_rows, execution->positions,
            end, last && !deferred_head, request->options.temperature == 0,
            save_feedback ? slot->feedback : 0, &request->options, error);
    if (success && last && !deferred_head)
        success = request->options.temperature == 0 ? greedy_result(engine, execution, 0, error) :
            rtx_gpu_ok(cuMemcpyDtoHAsync(execution->host_logits, execution->logits, 262144 * sizeof(float), execution->stream),
                error, "download parallel prefill sampling logits");
    if (success && last && !deferred_head)
    {
        success = rtx_gpu_ok(cuMemcpyDtoDAsync(slot->feedback, execution->norm, 5376 * 2, execution->stream),
            error, "save parallel prefill feedback");
        if (success && engine->mtp != NULL && request->options.temperature == 0)
            success = rtx_gpu_ok(cuMemcpyDtoDAsync(slot->pending, execution->decode_id, sizeof(uint32_t), execution->stream),
                error, "save parallel initial pending token");
    }
    return success;
}

static bool batch_prefill_complete(RtxBatch *batch, RtxBatchSlot *slot, RtxExecution *execution,
    uint32_t rows, bool last, bool pending_saved, RtxError *error)
{
    assert(!slot->prefill_busy);
    slot->prefilled += rows;
    slot->processed = slot->prefilled;
    batch_capture_start_prefix(batch, slot, execution);
    pthread_mutex_lock(&batch->mutex);
    bool cancelled = slot->request->cancelled || batch->stopping;
    pthread_mutex_unlock(&batch->mutex);
    if (cancelled)
    {
        batch_finish_slot(batch, slot, false, "cancelled", NULL);
        return true;
    }
    batch_save_image_prefix(batch, slot, execution, rows);
    if (!last && !batch_capture_prompt(batch, slot, execution, error))
    {
        batch_finish_slot(batch, slot, false, "error", error);
        return true;
    }
    if (last)
    {
        RtxBatchRequest *request = slot->request;
        rtx_status_phase(request->options.status_request, RTX_STATUS_INFERENCE);
        uint64_t started = slot->first_token_started_us != 0 ? slot->first_token_started_us : batch_timing_start(request);
        uint32_t token;
        if (!select_target(batch->engine, execution->host_logits, request->options.temperature == 0 ? execution->host_greedy : NULL,
                &request->options, &request->state, &request->thinking, &token, error))
            return false;
        if (batch->engine->mtp != NULL &&
            (!pending_saved || request->options.temperature != 0 || token != execution->host_greedy->token))
        {
            /* The lane can be reused immediately after this function. The
             * pending token therefore uses its slot-owned device storage and
             * D's pinned staging, which the next synchronous round drains. */
            uint32_t index = (uint32_t)(slot - batch->slots);
            batch->host_ids[index] = token;
            if (!rtx_gpu_ok(cuMemcpyHtoDAsync(slot->pending, batch->host_ids + index, sizeof(uint32_t),
                    batch->engine->execution.stream), error, "save selected parallel pending token"))
                return false;
            if (!rtx_gpu_ok(cuStreamSynchronize(batch->engine->execution.stream), error, "finish initial pending token"))
                return false;
        }
        if (request->options.log != NULL)
        {
            batch_inference_record(request, started, rtx_request_log_now_us(), 1);
            batch_inference_end(request);
        }
        if (!batch_capture_prompt(batch, slot, execution, error))
        {
            batch_finish_slot(batch, slot, false, "error", error);
            return true;
        }
        if (request->result.cached_tokens != request->prompt_length && (request->options.resume == NULL || request->options.start_prefix_resume) &&
            request->options.capture == NULL && request->options.capture_prompt == NULL && request->options.image_count == 0)
        {
            rtx_status_phase(request->options.status_request, RTX_STATUS_OTHER);
            kv_cache_save(&batch->cache, request->prompt, request->prompt_length, NULL, 0, &request->options,
                slot->layers, slot->feedback, execution->stream, batch_cache_save_policy(batch, slot));
        }
        rtx_status_phase(request->options.status_request, RTX_STATUS_INFERENCE);
        slot->initial_selected = true;
        batch_append(batch, slot, token);
    }
    else
        rtx_status_phase(slot->request->options.status_request, RTX_STATUS_KV);
    return true;
}

static bool batch_prefill_chunk(RtxBatch *batch, RtxBatchSlot *slot, RtxError *error)
{
    if (slot->prefilled == 0 && (slot->request->checkpoint != NULL || slot->request->options.resume != NULL))
    {
        if (!batch_restore_prefix(batch, batch->engine, slot, &batch->engine->execution, error))
        {
            batch_finish_slot(batch, slot, false, "error", error);
            return true;
        }
        batch_record_cache_use(slot->request, slot->prefilled);
    }
    uint32_t rows = batch_prefill_rows(slot, PREFILL_ROWS);
    rtx_status_phase(slot->request->options.status_request, rows == 0 ? RTX_STATUS_INFERENCE : RTX_STATUS_KV);
    bool last = slot->prefilled + rows == slot->request->prompt_length;
    uint64_t started = batch_timing_start(slot->request);
    if (rows == 0)
        slot->first_token_started_us = started;
    bool success = batch_prefill_enqueue(batch->engine, slot, &batch->engine->execution, rows, last, false, error);
    CUresult completed = cuStreamSynchronize(batch->engine->execution.stream);
    if (rows != 0 && slot->request->options.log != NULL)
        rtx_request_log_add(slot->request->options.log, (RtxRequestAction){.kind = RTX_REQUEST_PREFILL, .gpu = RTX_REQUEST_GPU_DECODE,
            .start_us = started, .end_us = rtx_request_log_now_us(), .tokens = rows, .failed = !success || completed != CUDA_SUCCESS});
    if (completed == CUDA_SUCCESS) prefill_execution_release(&batch->engine->execution);
    return success && rtx_gpu_ok(completed, error, "finish parallel prefill chunk") &&
        batch_prefill_complete(batch, slot, &batch->engine->execution, rows, last, rows != 0, error);
}

static bool batch_forward_target(RtxBatch *batch, Layer *const *layers, const uint32_t *processed, uint32_t count, uint32_t span, RtxError *error)
{
    RtxEngine *engine = batch->engine;
    return engine->mtp != NULL ? forward_batch_rows(engine, layers, processed, count, span, batch->device_results, error) :
        forward_batch(engine, layers, processed, count, batch->device_results, error);
}

static bool batch_submit_target(RtxBatch *batch, Layer *const *layers, const uint32_t *processed, uint32_t count,
    uint32_t mask, uint32_t span, RtxError *error)
{
    RtxEngine *engine = batch->engine;
    CUstream stream = engine->execution.stream;
    uint32_t attention_key[8];
    batch_attention_key(engine, processed, count, span, attention_key);
    if (batch->executable != NULL && batch->graph_mask == mask && batch->graph_span == span &&
        memcmp(batch->graph_attention_key, attention_key, sizeof(attention_key)) == 0)
        return rtx_gpu_ok(cuGraphLaunch(batch->executable, stream), error, "launch parallel decode graph");

    batch_discard_graph(batch);
    if (!prepare_batch_descriptors(engine, layers, count, span, error))
        return false;
    if (batch->graph_retry_rounds != 0)
    {
        batch->graph_retry_rounds--;
        return batch_forward_target(batch, layers, processed, count, span, error);
    }
    if (!rtx_gpu_ok(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), error, "capture parallel decode"))
        return false;
    bool captured = batch_forward_target(batch, layers, processed, count, span, error);
    CUresult ended = cuStreamEndCapture(stream, &batch->graph);
    if (!captured || !rtx_gpu_ok(ended, error, "finish parallel decode capture"))
        goto failed;

    CUgraphExec executable = NULL;
    CUresult status = cuGraphInstantiateWithFlags(&executable, batch->graph, 0);
    if (status == CUDA_ERROR_OUT_OF_MEMORY)
    {
        /* Driver calls can surface an earlier asynchronous failure. Only
         * retry a captured round after the already queued inputs are sound. */
        if (!rtx_gpu_ok(cuStreamSynchronize(stream), error, "check parallel decode graph memory pressure"))
            goto failed;
        /* One idle eviction bounds interruption of the active decode round. */
        bool evicted;
        CUresult released = kv_cache_evict_one(&batch->cache, engine->context, false, NULL, &evicted, NULL);
        if (!rtx_gpu_ok(released, error, "release idle checkpoint for parallel decode graph"))
            goto failed;
        if (!evicted)
            goto direct;
        status = cuGraphInstantiateWithFlags(&executable, batch->graph, 0);
        if (status == CUDA_ERROR_OUT_OF_MEMORY)
            goto direct;
    }
    if (!rtx_gpu_ok(status, error, "instantiate parallel decode graph"))
        goto failed;
    batch->executable = executable;
    status = cuGraphUpload(executable, stream);
    if (status == CUDA_ERROR_OUT_OF_MEMORY)
    {
        if (!rtx_gpu_ok(cuStreamSynchronize(stream), error, "check parallel decode graph upload memory pressure"))
            goto failed;
        goto direct;
    }
    if (!rtx_gpu_ok(status, error, "upload parallel decode graph"))
        goto failed;

    batch->graph_mask = mask;
    batch->graph_span = span;
    memcpy(batch->graph_attention_key, attention_key, sizeof(attention_key));
    /* After launch was attempted, never submit the round a second time. */
    return rtx_gpu_ok(cuGraphLaunch(executable, stream), error, "launch parallel decode graph");

direct:
    batch_discard_graph(batch);
    batch->graph_retry_rounds = 32;
    return batch_forward_target(batch, layers, processed, count, span, error);

failed:
    batch_discard_graph(batch);
    return false;
}

static bool batch_decode(RtxBatch *batch, RtxBatchSlot *const *slots, uint32_t count, uint32_t mask, RtxError *error)
{
    uint64_t started = batch_round_start(slots, count);
    RtxEngine *engine = batch->engine;
    Layer *layers[8];
    uint32_t processed[8];
    uint32_t span = engine->mtp != NULL ? engine->mtp->drafts + 1 : 1;
    pthread_mutex_lock(&batch->mutex);
    for (uint32_t i = 0; i < count; i++)
    {
        size_t remaining = slots[i]->request->options.max_tokens - slots[i]->request->result.completion_tokens;
        if (span > remaining)
            span = (uint32_t)remaining;
    }
    pthread_mutex_unlock(&batch->mutex);
    RtxAssistantBatchSlot assistant_slots[8];
    for (uint32_t i = 0; i < count; i++)
    {
        if (slots[i]->request->options.temperature != 0 && batch->host_logits == NULL &&
            !rtx_gpu_ok(cuMemHostAlloc((void **)&batch->host_logits,
                    (size_t)batch->maximum * (engine->mtp != NULL ? engine->mtp->drafts + 1 : 1) * 262144 * sizeof(float),
                    CU_MEMHOSTALLOC_PORTABLE), error, "allocate parallel sampling logits"))
            return false;
        layers[i] = slots[i]->layers;
        processed[i] = slots[i]->processed;
        batch->host_ids[i] = slots[i]->token;
        batch->host_positions[i] = slots[i]->processed;
        assistant_slots[i] = (RtxAssistantBatchSlot){.layers = slots[i]->layers, .feedback = slots[i]->feedback,
            .pending = slots[i]->pending, .verify_ids = slots[i]->verify_ids, .processed = slots[i]->processed,
            .assistant_pins = slots[i]->request->options.assistant_pins,
            .assistant_pin_count = slots[i]->request->options.assistant_pin_count};
    }
    if (engine->mtp != NULL)
    {
        if (span > 1 && !rtx_assistant_batch_propose(batch->assistant, assistant_slots, count, span - 1, error))
            return false;
        for (uint32_t i = 0; i < count; i++)
            if (!rtx_gpu_ok(cuMemcpyDtoDAsync(engine->execution.ids + (CUdeviceptr)i * span * sizeof(uint32_t),
                    span > 1 ? slots[i]->verify_ids : slots[i]->pending, span * sizeof(uint32_t), engine->execution.stream),
                    error, "pack parallel verifier IDs"))
                return false;
    }
    else if (!rtx_gpu_ok(cuMemcpyHtoDAsync(engine->execution.ids, batch->host_ids, count * sizeof(uint32_t), engine->execution.stream),
            error, "upload parallel pending IDs"))
        return false;
    if (!rtx_gpu_ok(cuMemcpyHtoDAsync(engine->execution.positions, batch->host_positions, count * sizeof(uint32_t), engine->execution.stream),
            error, "upload parallel pending positions") ||
        !batch_submit_target(batch, layers, processed, count, mask, span, error) ||
        !rtx_gpu_ok(cuMemcpyDtoHAsync(batch->host_results, batch->device_results, count * span * sizeof(GreedyResult), engine->execution.stream),
            error, "download parallel greedy results"))
        return false;
    for (uint32_t i = 0; i < count; i++)
        if (slots[i]->request->options.temperature != 0 &&
            !rtx_gpu_ok(cuMemcpyDtoHAsync(batch->host_logits + (size_t)i * span * 262144,
                    engine->execution.logits + (CUdeviceptr)i * span * 262144 * sizeof(float),
                    (size_t)span * 262144 * sizeof(float), engine->execution.stream), error, "download parallel sampling logits"))
            return false;
    if (span > 1)
        for (uint32_t i = 0; i < count; i++)
            if (!rtx_gpu_ok(cuMemcpyDtoHAsync(batch->host_drafts + i * 4, rtx_assistant_batch_results(batch->assistant, i),
                    (span - 1) * sizeof(GreedyResult), engine->execution.stream), error, "download parallel assistant results"))
                return false;
    if (!rtx_gpu_ok(cuStreamSynchronize(engine->execution.stream), error, "finish parallel decode"))
        return false;
    for (uint32_t i = 0; i < count * span; i++)
        if (batch->host_results[i].invalid_index != UINT32_MAX || batch->host_results[i].token >= 262144)
        {
            rtx_error(error, "Non-finite parallel decode logits in row %u at token %u", i, batch->host_results[i].invalid_index);
            return false;
        }
    if (span > 1)
        for (uint32_t i = 0; i < count; i++)
            for (uint32_t j = 0; j + 1 < span; j++)
                if (batch->host_drafts[i * 4 + j].invalid_index != UINT32_MAX || batch->host_drafts[i * 4 + j].token >= 262144)
                {
                    rtx_error(error, "Non-finite parallel assistant logits in slot %u at draft %u", i, j);
                    return false;
                }
    uint32_t accepted[8];
    for (uint32_t i = 0; i < count; i++)
    {
        RtxBatchRequest *request = slots[i]->request;
        accepted[i] = 0;
        for (uint32_t j = 0; j < span; j++)
        {
            GreedyResult *result = batch->host_results + i * span + j;
            uint32_t token;
            if (!select_target(engine, request->options.temperature != 0 ?
                    batch->host_logits + (size_t)(i * span + j) * 262144 : NULL,
                    request->options.temperature == 0 ? result : NULL, &request->options,
                    &request->state, &request->thinking, &token, error))
                return false;
            result->token = token;
            accepted[i]++;
            if (!mtp_continue(token, j + 1 < span ? batch->host_drafts[i * 4 + j].token : 0, j, span, span - 1))
                break;
        }
    }
    if (engine->mtp != NULL)
    {
        uint32_t maximum = 0;
        for (uint32_t i = 0; i < count; i++)
        {
            batch->host_positions[i] = accepted[i];
            if (maximum < accepted[i])
                maximum = accepted[i];
        }
        void *commit[] = {&engine->batch_descriptors, &engine->execution.ids, &engine->execution.positions, &count};
        if (!rtx_gpu_ok(cuMemcpyHtoDAsync(engine->execution.ids, batch->host_positions, count * sizeof(uint32_t), engine->execution.stream),
                error, "upload parallel accepted prefix lengths") ||
            !rtx_gpu_launch(&engine->execution, engine->batch_commit_op, (maximum * 4096 + 255) / 256, 60, count, 256, commit, error))
            return false;
        for (uint32_t i = 0; i < count; i++)
        {
            uint32_t rows = accepted[i];
            batch->host_ids[i] = batch->host_results[i * span + rows - 1].token;
            CUdeviceptr feedback = engine->execution.norm + (CUdeviceptr)(i * span + rows - 1) * 5376 * 2;
            if (!rtx_gpu_ok(cuMemcpyDtoDAsync(slots[i]->feedback, feedback, 5376 * 2, engine->execution.stream),
                    error, "save parallel committed feedback") ||
                !rtx_gpu_ok(cuMemcpyHtoDAsync(slots[i]->pending, batch->host_ids + i, sizeof(uint32_t), engine->execution.stream),
                    error, "save parallel committed pending token"))
                return false;
        }
        if (!rtx_gpu_ok(cuStreamSynchronize(engine->execution.stream), error, "finish parallel MTP commit"))
            return false;
    }
    uint64_t ended = started != 0 ? rtx_request_log_now_us() : 0;
    for (uint32_t i = 0; i < count; i++)
    {
        batch_inference_record(slots[i]->request, started, ended, accepted[i]);
        slots[i]->processed += accepted[i];
        for (uint32_t j = 0; j < accepted[i]; j++)
            if (!batch_append(batch, slots[i], batch->host_results[i * span + j].token))
                break;
    }
    return true;
}

#include "dual_batch.c"

static void batch_fail_pending(RtxBatch *batch, const RtxError *error)
{
    pthread_mutex_lock(&batch->mutex);
    batch->stopping = true;
    while (batch->first != NULL)
    {
        RtxBatchRequest *request = batch->first;
        batch->first = request->next;
        if (request->destination == NULL)
        {
            rtx_status_phase(request->options.status_request, RTX_STATUS_OTHER);
            kv_cache_release(request->checkpoint);
            request->checkpoint = NULL;
            batch_finish_locked(batch, request, false, request->cancelled ? "cancelled" : "error", error);
        }
    }
    batch->last = NULL;
    batch_wake_locked(batch);
    pthread_mutex_unlock(&batch->mutex);
}

static bool batch_prepare(RtxBatch *batch, RtxError *error)
{
    RtxEngine *engine = batch->engine;
    if (!rtx_gpu_ok(cuCtxSetCurrent(engine->context), error, "activate parallel worker context"))
        return false;
    if (!prepare_batch_attention(engine, error))
        return false;
    uint32_t maximum_rows = engine->mtp != NULL ? 64 : 8;
    if (engine->mtp != NULL &&
        (!rtx_gpu_allocate(engine, &engine->execution.partials, (size_t)maximum_rows * 32 * 64 * 512 * sizeof(float), error) ||
         !rtx_gpu_allocate(engine, &engine->execution.stats, (size_t)maximum_rows * 32 * 64 * 2 * sizeof(float), error)))
        return false;
    if (engine->mtp != NULL && !rtx_gpu_allocate(engine, &engine->execution.logits, (size_t)maximum_rows * 262144 * sizeof(float), error))
        return false;
    if (!rtx_gpu_ok(cuMemsetD8Async(engine->execution.norm, 0, maximum_rows * 5376 * 2, engine->execution.stream),
            error, "initialize parallel head input"))
        return false;
    for (uint32_t rows = 8; rows <= maximum_rows; rows += 8)
        if (!rtx_gpu_matmul(&engine->execution, engine->embedding, engine->execution.norm, engine->execution.logits, 5376, 262144, rows, CUDA_R_16BF, error))
            return false;
    if (!rtx_gpu_ok(cuStreamSynchronize(engine->execution.stream), error, "prepare parallel head GEMMs"))
        return false;
    if (engine->mtp != NULL)
    {
        batch->assistant = rtx_assistant_batch_open(engine->mtp->assistant, batch->maximum, engine->assistant_window, error);
        /* Packed MTP lanes can change at every step. Reserve all possible
         * retained prompt indices before any request receives a KV slot. */
        if (batch->assistant == NULL || !rtx_assistant_batch_reserve(batch->assistant, 262144, error))
            return false;
    }
    return true;
}

static uint32_t batch_output_rows(RtxBatch *batch, const RtxBatchRequest *request)
{
    uint32_t rows = batch->engine->mtp != NULL ? batch->engine->mtp->drafts + 1 : 1;
    size_t remaining = request->options.max_tokens - request->result.completion_tokens;
    return remaining < rows ? (uint32_t)remaining : rows;
}

static void *batch_worker(void *argument)
{
    RtxBatch *batch = argument;
    RtxEngine *engine = batch->engine;
    RtxError error = {0};
    bool initialized = batch_prepare(batch, &error);
    pthread_mutex_lock(&batch->mutex);
    if (initialized && engine->prefill_engine != NULL)
    {
        if (pthread_create(&batch->prefill_worker, NULL, dual_prefill_worker, batch) != 0)
        {
            rtx_error(&error, "Cannot start separated prefill GPU worker");
            initialized = false;
        }
        else
        {
            batch->prefill_started = true;
            while (!batch->prefill_startup_done)
                pthread_cond_wait(&batch->changed, &batch->mutex);
            initialized = batch->prefill_startup_success;
            if (!initialized)
                error = batch->prefill_startup_error;
        }
    }
    batch->startup_done = true;
    batch->startup_success = initialized;
    batch->startup_error = error;
    batch_wake_locked(batch);
    pthread_mutex_unlock(&batch->mutex);
    bool fatal = !initialized;
    while (!fatal)
    {
        pthread_mutex_lock(&batch->mutex);
        bool stopping = batch->stopping;
        batch->decode_retry_at_ms = 0;
        if (batch->draining)
            batch_reject_unstarted_locked(batch);
        uint64_t wake_generation = batch->wake_generation;
        pthread_mutex_unlock(&batch->mutex);
        if (stopping)
            break;
        bool worked = false;
        if (engine->prefill_engine == NULL)
        {
            pthread_mutex_lock(&batch->mutex);
            for (RtxBatchRequest *request = batch->first; request != NULL;)
            {
                RtxBatchRequest *next = request->next;
                if (request->cancelled)
                    batch_finish_queued_locked(batch, request);
                request = next;
            }
            pthread_mutex_unlock(&batch->mutex);
        }
        for (uint32_t i = 0; i < batch->maximum; i++)
        {
            RtxBatchSlot *slot = &batch->slots[i];
            pthread_mutex_lock(&batch->mutex);
            bool cancelled = slot->request != NULL && slot->request->cancelled;
            pthread_mutex_unlock(&batch->mutex);
            if (cancelled && !slot->prefill_busy)
            {
                batch_finish_slot(batch, slot, false, "cancelled", NULL);
                worked = true;
            }
            if (engine->prefill_engine != NULL || slot->request != NULL)
                continue;
            pthread_mutex_lock(&batch->mutex);
            RtxBatchRequest *request = batch->stopping || batch->draining || batch->memory_wait ? NULL : batch->first;
            if (request != NULL && request->memory_retry.at_ms > dual_now_ms())
            {
                batch->decode_retry_at_ms = request->memory_retry.at_ms;
                request = NULL;
            }
            if (request != NULL)
            {
                rtx_status_phase(request->options.status_request, RTX_STATUS_OTHER);
                batch_wait_end(request);
                batch_remove_request_locked(batch, request);
                slot->request = request;
            }
            pthread_mutex_unlock(&batch->mutex);
            if (request == NULL)
                continue;
            batch_match_prefix(batch, request);
            RtxBatchMemoryPolicy policy = batch_has_other_slot(batch, slot) ? RTX_BATCH_RECLAIM_VRAM : RTX_BATCH_SPILL_VRAM;
            if (!batch_allocate_cache(batch, slot, policy, &error, &fatal, NULL))
            {
                bool active = false;
                for (uint32_t other = 0; other < batch->maximum; other++)
                    active = active || (other != i && batch->slots[other].request != NULL);
                if (!fatal && dual_defer_decode_oom(batch, request, active, false, &error))
                {
                    pthread_mutex_lock(&batch->mutex);
                    rtx_status_phase(request->options.status_request, RTX_STATUS_KV);
                    slot->request = NULL;
                    request->next = batch->first;
                    batch->first = request;
                    if (batch->last == NULL) batch->last = request;
                    batch->memory_wait = isinf(request->memory_retry.at_ms);
                    batch->decode_retry_at_ms = batch->memory_wait ? 0 : request->memory_retry.at_ms;
                    batch_wait_begin(request, RTX_REQUEST_WAIT_MEMORY, RTX_REQUEST_GPU_DECODE);
                    pthread_mutex_unlock(&batch->mutex);
                    break;
                }
                batch_finish_slot(batch, slot, false, request->reclaim_expired ? "unavailable" : "error", &error);
                if (fatal)
                    break;
            }
            else
                rtx_status_phase(request->options.status_request, RTX_STATUS_KV);
        }
        if (engine->prefill_engine != NULL && !dual_decode_dispatch(batch, &worked, &error))
            fatal = true;
        if (fatal)
            break;
        uint32_t prefill_start = batch->prefill_cursor;
        for (uint32_t j = 0; j < batch->maximum; j++)
        {
            uint32_t index = (prefill_start + j) % batch->maximum;
            RtxBatchSlot *slot = &batch->slots[index];
            if (slot->request == NULL || slot->prefill_busy || slot->initial_selected)
                continue;
            pthread_mutex_lock(&batch->mutex);
            bool cancelled = slot->request->cancelled || batch->stopping;
            pthread_mutex_unlock(&batch->mutex);
            if (cancelled)
                continue;
            if (!batch_prefill_chunk(batch, slot, &error)) fatal = true;
            batch->prefill_cursor = (index + 1) % batch->maximum;
            worked = true;
            break;
        }
        if (fatal)
            break;
        RtxBatchSlot *active[8];
        uint32_t count = 0, mask = 0;
        pthread_mutex_lock(&batch->mutex);
        if (!batch->stopping)
            for (uint32_t i = 0; i < batch->maximum; i++)
            {
                RtxBatchSlot *slot = &batch->slots[i];
                RtxBatchRequest *request = slot->request;
                if (request == NULL || slot->prefill_busy || request->cancelled || !slot->initial_selected)
                    continue;
                if (request->output_count <= 512 - batch_output_rows(batch, request))
                {
                    batch_wait_end(request);
                    active[count++] = slot;
                    mask |= 1u << i;
                }
                else if (request->wait_reason == RTX_REQUEST_WAIT_NONE && request->options.log != NULL)
                {
                    batch_inference_end(request);
                    batch_wait_begin(request, RTX_REQUEST_WAIT_OUTPUT, RTX_REQUEST_GPU_DECODE);
                }
            }
        pthread_mutex_unlock(&batch->mutex);
        if (count != 0)
        {
            worked = true;
            if (!batch_decode(batch, active, count, mask, &error))
                fatal = true;
        }
        if (!worked && !fatal)
        {
            pthread_mutex_lock(&batch->mutex);
            bool runnable = batch->stopping || batch->wake_generation != wake_generation;
            for (uint32_t i = 0; i < batch->maximum && !runnable; i++)
            {
                RtxBatchSlot *slot = &batch->slots[i];
                runnable = slot->request == NULL ? (engine->prefill_engine == NULL && !batch->memory_wait &&
                    batch->decode_retry_at_ms == 0 && batch->first != NULL) :
                    !slot->prefill_busy && (slot->request->cancelled || !slot->initial_selected ||
                        slot->request->output_count <= 512 - batch_output_rows(batch, slot->request));
            }
            if (!runnable)
            {
                if (batch->decode_retry_at_ms != 0)
                    dual_wait_until(&batch->changed, &batch->mutex, batch->decode_retry_at_ms);
                else
                    pthread_cond_wait(&batch->changed, &batch->mutex);
            }
            pthread_mutex_unlock(&batch->mutex);
        }
    }
    if (fatal)
        atomic_store(&engine->ready, false);
    else
        rtx_error(&error, "The inference engine is stopping");
    if (batch->prefill_started)
    {
        pthread_mutex_lock(&batch->mutex);
        batch->stopping = batch->prefill_stop = true;
        batch_wake_locked(batch);
        pthread_mutex_unlock(&batch->mutex);
        pthread_join(batch->prefill_worker, NULL);
    }
    batch_fail_pending(batch, &error);
    cuStreamSynchronize(engine->execution.stream);
    rtx_assistant_batch_close(batch->assistant);
    batch->assistant = NULL;
    for (uint32_t i = 0; i < batch->maximum; i++)
        if (batch->slots[i].request != NULL)
        {
            batch->slots[i].prefill_busy = false;
            batch_finish_slot(batch, &batch->slots[i], false, "error", &error);
        }
    batch_discard_graph(batch);
    return NULL;
}

void rtx_engine_begin_drain(RtxEngine *engine)
{
    RtxBatch *batch = engine != NULL ? engine->batch : NULL;
    if (batch == NULL)
        return;
    pthread_mutex_lock(&batch->mutex);
    batch->draining = true;
    batch_reject_unstarted_locked(batch);
    batch_wake_locked(batch);
    pthread_mutex_unlock(&batch->mutex);
}

void rtx_engine_stop(RtxEngine *engine)
{
    if (engine == NULL || engine->batch == NULL)
        return;
    RtxBatch *batch = engine->batch;
    pthread_mutex_lock(&batch->mutex);
    batch->stopping = true;
    for (RtxBatchRequest *request = batch->first; request != NULL; request = request->next)
    {
        request->cancelled = true;
        pthread_cond_signal(&request->changed);
    }
    for (uint32_t i = 0; i < batch->maximum; i++)
        if (batch->slots[i].request != NULL)
        {
            batch->slots[i].request->cancelled = true;
            pthread_cond_signal(&batch->slots[i].request->changed);
        }
    batch_wake_locked(batch);
    pthread_mutex_unlock(&batch->mutex);
}

static void close_batch(RtxEngine *engine)
{
    RtxBatch *batch = engine->batch;
    if (batch == NULL)
        return;
    if (batch->worker_started)
    {
        rtx_engine_stop(engine);
        pthread_join(batch->worker, NULL);
    }
    kv_cache_close(&batch->cache);
    rtx_assistant_batch_close(batch->assistant);
    if (batch->device_results != 0)
        cuMemFree(batch->device_results);
    if (batch->host_ids != NULL)
        cuMemFreeHost(batch->host_ids);
    if (batch->host_positions != NULL)
        cuMemFreeHost(batch->host_positions);
    if (batch->host_results != NULL)
        cuMemFreeHost(batch->host_results);
    if (batch->host_drafts != NULL)
        cuMemFreeHost(batch->host_drafts);
    if (batch->host_logits != NULL)
        cuMemFreeHost(batch->host_logits);
    if (batch->prefill_changed_initialized)
        pthread_cond_destroy(&batch->prefill_changed);
    if (batch->changed_initialized)
        pthread_cond_destroy(&batch->changed);
    if (batch->mutex_initialized)
        pthread_mutex_destroy(&batch->mutex);
    free(batch);
    engine->batch = NULL;
}

bool rtx_engine_enable_parallel(RtxEngine *engine, uint32_t maximum, RtxError *error)
{
    if (engine == NULL || maximum == 0 || maximum > 8 || engine->batch != NULL || !rtx_engine_ready(engine) ||
        (engine->parallel_slots != 0 && engine->parallel_slots != maximum) ||
        (engine->mtp != NULL && (engine->mtp->drafts == 0 || engine->mtp->drafts > 4)))
    {
        rtx_error(error, "Parallel inference requires a ready engine, one to eight slots and at most four MTP drafts");
        return false;
    }
    RtxBatch *batch = calloc(1, sizeof(*batch));
    if (batch == NULL)
    {
        rtx_error(error, "Cannot allocate parallel scheduler");
        return false;
    }
    engine->batch = batch;
    batch->engine = engine;
    atomic_init(&batch->checkpoint_pressure, false);
    atomic_init(&batch->checkpoint_reclaimable, false);
    batch->maximum = maximum;
    if (engine->prefill_engine != NULL)
    {
        batch->decode_pci_link = device_pci_bandwidth(engine->device);
        batch->prefill_pci_link = device_pci_bandwidth(engine->prefill_engine->device);
    }
    memcpy(batch->basis, engine->layers, sizeof(batch->basis));
    if (pthread_mutex_init(&batch->mutex, NULL) != 0)
    {
        rtx_error(error, "Cannot initialize parallel scheduler mutex");
        goto failed;
    }
    batch->mutex_initialized = true;
    if (pthread_cond_init(&batch->changed, NULL) != 0)
    {
        rtx_error(error, "Cannot initialize parallel scheduler condition");
        goto failed;
    }
    batch->changed_initialized = true;
    if (engine->prefill_engine != NULL)
    {
        if (pthread_cond_init(&batch->prefill_changed, NULL) != 0)
        {
            rtx_error(error, "Cannot initialize separated prefill scheduler condition");
            goto failed;
        }
        batch->prefill_changed_initialized = true;
    }
    if (!kv_cache_init(&batch->cache))
    {
        rtx_error(error, "Cannot initialize parallel prefix cache");
        goto failed;
    }
    if (!rtx_gpu_ok(cuMemHostAlloc((void **)&batch->host_ids, maximum * 5 * sizeof(uint32_t), CU_MEMHOSTALLOC_PORTABLE),
            error, "allocate parallel pinned IDs") ||
        !rtx_gpu_ok(cuMemHostAlloc((void **)&batch->host_positions, maximum * sizeof(uint32_t), CU_MEMHOSTALLOC_PORTABLE),
            error, "allocate parallel pinned positions") ||
        !rtx_gpu_ok(cuMemHostAlloc((void **)&batch->host_results, maximum * 5 * sizeof(GreedyResult), CU_MEMHOSTALLOC_PORTABLE),
            error, "allocate parallel pinned results") ||
        !rtx_gpu_ok(cuMemHostAlloc((void **)&batch->host_drafts, maximum * 4 * sizeof(GreedyResult), CU_MEMHOSTALLOC_PORTABLE),
            error, "allocate parallel pinned drafts") ||
        !rtx_gpu_ok(cuMemAlloc(&batch->device_results, maximum * 5 * sizeof(GreedyResult)), error, "allocate parallel device results"))
        goto failed;
    if (pthread_create(&batch->worker, NULL, batch_worker, batch) != 0)
    {
        rtx_error(error, "Cannot start parallel GPU worker");
        goto failed;
    }
    batch->worker_started = true;
    pthread_mutex_lock(&batch->mutex);
    while (!batch->startup_done)
        pthread_cond_wait(&batch->changed, &batch->mutex);
    bool success = batch->startup_success;
    if (!success && error != NULL)
        *error = batch->startup_error;
    pthread_mutex_unlock(&batch->mutex);
    if (success)
        return true;
failed:
    close_batch(engine);
    return false;
}

static bool batch_generate(RtxEngine *engine, const uint32_t *prompt, size_t prompt_length, const RtxGenerationOptions *options,
    RtxEmitTokens emit, void *user, RtxGenerationResult *result, RtxError *error)
{
    RtxBatch *batch = engine->batch;
    RtxBatchRequest request = {.prompt = prompt, .prompt_length = prompt_length, .options = *options,
        .state = options->seed + UINT64_C(0x9e3779b97f4a7c15),
        .start_prefix_restore_failed = options->start_prefix_resume && options->resume == NULL,
        .result = {.prompt_tokens = prompt_length, .finish_reason = "error"}};
    pcg32(&request.state);
    if (options->thinking_token_budget_set)
        thinking_initialize(&request.thinking, prompt, prompt_length, options->thinking_token_budget);
    if (pthread_cond_init(&request.changed, NULL) != 0)
    {
        rtx_error(error, "Cannot initialize parallel request condition");
        return false;
    }
    pthread_mutex_lock(&batch->mutex);
    if (batch->stopping || batch->draining || !rtx_engine_ready(engine) || batch->inflight >= 16)
    {
        bool draining = batch->draining;
        pthread_mutex_unlock(&batch->mutex);
        pthread_cond_destroy(&request.changed);
        if (draining)
        {
            result->finish_reason = "unavailable";
            rtx_error(error, "The inference engine is draining");
        }
        else
            rtx_error(error, "Parallel inference is stopping, unavailable or its request queue is full");
        return false;
    }
    batch->inflight++;
    request.sequence = ++batch->next_sequence;
    rtx_status_phase(options->status_request, RTX_STATUS_KV);
    batch_wait_begin(&request, RTX_REQUEST_WAIT_QUEUE, RTX_REQUEST_GPU_NONE);
    if (batch->last != NULL)
        batch->last->next = &request;
    else
        batch->first = &request;
    batch->last = &request;
    batch_wake_locked(batch);
    bool check_cancel = options->cancelled != NULL;
    while (!request.done || (request.output_count != 0 && !request.cancelled))
    {
        if (check_cancel && !request.cancelled)
        {
            check_cancel = false;
            pthread_mutex_unlock(&batch->mutex);
            bool cancelled = options->cancelled(options->cancel_user);
            pthread_mutex_lock(&batch->mutex);
            if (cancelled)
            {
                request.cancelled = true;
                request.output_count = 0;
                request.success = false;
                request.result.finish_reason = "cancelled";
                rtx_error(&request.error, "Generation cancelled by output consumer");
                batch_wake_locked(batch);
            }
        }
        else if (request.output_count != 0 && !request.cancelled)
        {
            uint32_t token = request.output[request.output_first];
            request.output_first = (request.output_first + 1) % 512;
            request.output_count--;
            batch_wake_decode_locked(batch);
            pthread_mutex_unlock(&batch->mutex);
            bool emitted = emit == NULL || emit(&token, 1, user);
            pthread_mutex_lock(&batch->mutex);
            if (!emitted)
            {
                request.cancelled = true;
                request.output_count = 0;
                request.success = false;
                request.result.finish_reason = "cancelled";
                rtx_error(&request.error, "Generation cancelled by output consumer");
                batch_wake_locked(batch);
            }
        }
        else if (!request.done)
        {
            struct timespec deadline;
            if (options->cancelled == NULL || request.cancelled || clock_gettime(CLOCK_REALTIME, &deadline) != 0)
                pthread_cond_wait(&request.changed, &batch->mutex);
            else
            {
                deadline.tv_nsec += 25000000;
                if (deadline.tv_nsec >= 1000000000) { deadline.tv_sec++; deadline.tv_nsec -= 1000000000; }
                check_cancel = pthread_cond_timedwait(&request.changed, &batch->mutex, &deadline) == ETIMEDOUT;
            }
        }
    }
    *result = request.result;
    if (error != NULL)
        *error = request.error;
    bool success = request.success;
    pthread_mutex_unlock(&batch->mutex);
    pthread_cond_destroy(&request.changed);
    if (success && options->capture != NULL)
        *options->capture = request.captured;
    else
        rtx_checkpoint_release(request.captured);
    if (success && options->capture_prompt != NULL)
        *options->capture_prompt = request.captured_prompt;
    else
        rtx_checkpoint_release(request.captured_prompt);
    return success;
}
