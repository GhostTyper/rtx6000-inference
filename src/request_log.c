#include "request_log.h"

#include <stdlib.h>
#include <time.h>

uint64_t rtx_request_log_now_us(void)
{
    struct timespec now;
    return clock_gettime(CLOCK_MONOTONIC, &now) == 0 ? (uint64_t)now.tv_sec * 1000000 + (uint64_t)now.tv_nsec / 1000 : 0;
}

void rtx_request_log_add(RtxRequestLog *log, RtxRequestAction action)
{
    if (log == NULL)
        return;
    while (atomic_exchange_explicit(&log->locked, true, memory_order_acquire))
        ;
    /* Keep room for completion events even when a very long decode fills the log. */
    if (log->count >= 4096 || (action.kind == RTX_REQUEST_INFERENCE && log->count >= 4032))
        log->omitted++;
    else
    {
        if (log->count == log->capacity)
        {
            size_t capacity = log->capacity == 0 ? 32 : log->capacity * 2;
            RtxRequestAction *actions = realloc(log->actions, capacity * sizeof(*actions));
            if (actions != NULL)
            {
                log->actions = actions;
                log->capacity = capacity;
            }
        }
        if (log->count == log->capacity)
            log->omitted++;
        else
            log->actions[log->count++] = action;
    }
    atomic_store_explicit(&log->locked, false, memory_order_release);
}

static int by_start(const void *left, const void *right)
{
    const RtxRequestAction *a = left, *b = right;
    if (a->start_us != b->start_us)
        return a->start_us < b->start_us ? -1 : 1;
    return (a->end_us > b->end_us) - (a->end_us < b->end_us);
}

json_mut_val *rtx_request_log_json(RtxRequestLog *log, json_mut_doc *doc)
{
    static const char *const kinds[] = {"wait", "prepare", "restore", "prefill", "transfer", "inference", "commit", "cleanup", "upload", "image"};
    static const char *const gpus[] = {NULL, "inference", "kv"};
    static const char *const sources[] = {NULL, "inference", "kv", "ram", "database"};
    static const char *const reasons[] = {NULL, "queue", "prefill_gpu", "decode_slot", "handoff", "prefill_turn", "output", "memory",
        "receive_slot", "image_slot"};

    json_mut_val *array = json_mut_arr(doc);
    if (array == NULL || log == NULL)
        return array;
    if (log->count > 1)
        qsort(log->actions, log->count, sizeof(*log->actions), by_start);
    for (size_t i = 0; i < log->count; i++)
    {
        const RtxRequestAction *action = log->actions + i;
        uint64_t start = action->start_us < log->origin_us ? 0 : action->start_us - log->origin_us;
        uint64_t elapsed = action->end_us >= action->start_us ? action->end_us - action->start_us : 0;
        RtxRequestSource destination = action->destination;
        if (destination == RTX_REQUEST_SOURCE_NONE && action->source != RTX_REQUEST_SOURCE_NONE)
            destination = action->gpu == RTX_REQUEST_GPU_DECODE ? RTX_REQUEST_SOURCE_DECODE :
                action->gpu == RTX_REQUEST_GPU_PREFILL ? RTX_REQUEST_SOURCE_PREFILL : RTX_REQUEST_SOURCE_NONE;
        json_mut_val *item = json_mut_obj(doc);
        if (item == NULL || !json_mut_obj_add_str(doc, item, "action", kinds[action->kind]) ||
            !json_mut_obj_add_uint(doc, item, "stamp", start) ||
            !json_mut_obj_add_uint(doc, item, "duration_us", elapsed) || !json_mut_obj_add_uint(doc, item, "tokens", action->tokens) ||
            !json_mut_obj_add_bool(doc, item, "success", !action->failed) ||
            (action->gpu != RTX_REQUEST_GPU_NONE && !json_mut_obj_add_str(doc, item, "gpu", gpus[action->gpu])) ||
            (action->source != RTX_REQUEST_SOURCE_NONE && !json_mut_obj_add_str(doc, item, "source", sources[action->source])) ||
            (destination != RTX_REQUEST_SOURCE_NONE && !json_mut_obj_add_str(doc, item, "destination", sources[destination])) ||
            (action->reason != RTX_REQUEST_WAIT_NONE && !json_mut_obj_add_str(doc, item, "reason", reasons[action->reason])) ||
            (action->bytes != 0 && !json_mut_obj_add_uint(doc, item, "bytes", action->bytes)) ||
            (action->bytes != 0 && elapsed != 0 && !action->failed &&
                !json_mut_obj_add_real(doc, item, "bytes_per_second", (double)action->bytes * 1000000 / elapsed)) ||
            (action->kind == RTX_REQUEST_INFERENCE && elapsed != 0 && !action->failed &&
                !json_mut_obj_add_real(doc, item, "tokens_per_second", (double)action->tokens * 1000000 / elapsed)) ||
            (action->rounds != 0 && (!json_mut_obj_add_uint(doc, item, "rounds", action->rounds) ||
                !json_mut_obj_add_uint(doc, item, "max_tokens_per_round", action->max_tokens_per_round))) ||
            (action->kind == RTX_REQUEST_IMAGE &&
                (!json_mut_obj_add_uint(doc, item, "index", action->image_index) ||
                    (action->image_mime && !json_mut_obj_add_str(doc, item, "mime", action->image_mime)) ||
                    (action->image_width && !json_mut_obj_add_uint(doc, item, "width", action->image_width)) ||
                    (action->image_height && !json_mut_obj_add_uint(doc, item, "height", action->image_height)) ||
                    (action->image_prepare_us && !json_mut_obj_add_uint(doc, item, "prepare_us", action->image_prepare_us)) ||
                    (action->image_encoder_us && !json_mut_obj_add_uint(doc, item, "encoder_us", action->image_encoder_us)))) ||
            !json_mut_arr_append(array, item))
            return NULL;
    }
    return array;
}

void rtx_request_log_close(RtxRequestLog *log)
{
    free(log->actions);
    log->actions = NULL;
    log->count = log->omitted = log->capacity = 0;
}
