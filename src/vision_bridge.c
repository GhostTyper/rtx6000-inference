#include "vision_bridge.h"
#include "vision.h"
#include "vision_shape.h"
#include "image_gpu.h"
#include "request_log.h"
#include "host_budget.h"

#include <assert.h>
#include <stdlib.h>

/* Each HTTP worker gets an independent upload stream. Only the encoder's shared
 * cuBLAS plans and scratch arena need exclusion. Prepared rows can wait in RAM
 * while the request waits for its KV allocation. */
static bool prepare_image(RtxEngine *engine, const char *mime, const char *data, size_t length, RtxImage *image, RtxError *error)
{
    RtxEngine *kv = engine->prefill_engine != NULL ? engine->prefill_engine : engine;
    if (kv->image_gpu == NULL || kv->vision == NULL)
    {
        rtx_error(error, "The model has no available vision encoder.");
        error->http_status = 503;
        return false;
    }
    if (!rtx_gpu_ok(cuCtxPushCurrent(kv->context), error, "activate image GPU"))
    {
        error->http_status = 500;
        return false;
    }
    CUstream stream = NULL;
    CUdeviceptr patches = 0;
    bool ok = false;
    error->http_status = 0;
    bool prepared = mime == NULL ?
        rtx_image_gpu_prepare(kv->image_gpu, data, length, 0, image, &patches, error) :
        rtx_image_gpu_prepare_base64(kv->image_gpu, mime, data, length, 0, image, &patches, error);
    if (!prepared)
    {
        if (error->http_status == 0)
            error->http_status = 400;
        goto done;
    }
    size_t bytes = (size_t)image->token_count * VISION_TEXT_WIDTH * sizeof(uint16_t);
    error->http_status = 500;
    if (!rtx_gpu_ok(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), error, "create image projection stream"))
        goto done;
    if (!rtx_host_budget_try_reserve_image(bytes))
    {
        rtx_error(error, "Insufficient available RAM for the prepared image.");
        error->http_status = 503;
        goto done;
    }
    image->embedding = malloc(bytes);
    if (image->embedding == NULL)
    {
        rtx_host_budget_release(bytes);
        rtx_error(error, "Could not allocate the prepared image embedding.");
        error->http_status = 503;
        goto done;
    }
    pthread_mutex_lock(&kv->vision_mutex);
    uint64_t start = rtx_request_log_now_us();
    ok = rtx_vision_encode_device(kv->vision, stream, image, patches, kv->image_projection, error);
    image->encoder_us = rtx_request_log_now_us() - start;
    if (ok)
        ok = rtx_gpu_ok(cuMemcpyDtoHAsync(image->embedding, kv->image_projection, bytes, stream), error, "read prepared image") &&
            rtx_gpu_ok(cuStreamSynchronize(stream), error, "finish prepared image");
    pthread_mutex_unlock(&kv->vision_mutex);
    rtx_host_budget_release(bytes);
done:
    if (patches != 0)
    {
        if (stream != NULL) cuMemFreeAsync(patches, stream);
        else cuMemFree(patches);
    }
    /* Stream-ordered frees can finish after the handle has been destroyed. */
    if (stream != NULL) cuStreamDestroy(stream);
    CUcontext popped;
    cuCtxPopCurrent(&popped);
    if (!ok)
        rtx_image_free(image);
    else
        error->http_status = 0;
    return ok;
}

bool rtx_engine_prepare_image(RtxEngine *engine, const char *url, size_t length, RtxImage *image, RtxError *error)
{
    return prepare_image(engine, NULL, url, length, image, error);
}

bool rtx_engine_prepare_image_base64(RtxEngine *engine, const char *mime, const char *data, size_t length,
    RtxImage *image, RtxError *error)
{
    return prepare_image(engine, mime, data, length, image, error);
}

bool rtx_vision_prompt_validate(const uint32_t *prompt, size_t prompt_length, const RtxGenerationOptions *options,
    uint32_t max_chunk_rows, RtxError *error)
{
    if (options->image_count == 0 && options->resume == NULL)
        return true;
    if ((options->image_count != 0 && options->images == NULL) || options->image_count > prompt_length / 3)
        goto invalid;

    size_t position = rtx_checkpoint_tokens(options->resume, NULL);
    for (size_t i = 0; i < options->image_count; i++)
    {
        const RtxGenerationImage *span = &options->images[i];
        const RtxImage *image = span->image;
        if (image == NULL || image->embedding == NULL || image->patch_columns < VISION_POOL || image->patch_columns > VISION_MAX_SIDE ||
            image->patch_rows < VISION_POOL || image->patch_rows > VISION_MAX_SIDE || image->patch_columns % VISION_POOL != 0 ||
            image->patch_rows % VISION_POOL != 0 || image->token_count <= 0 || image->token_count > VISION_SOFT_TOKENS ||
            image->patch_columns * image->patch_rows / (VISION_POOL * VISION_POOL) != image->token_count ||
            span->count != (uint32_t)image->token_count || span->count > max_chunk_rows || span->start <= position ||
            span->start >= prompt_length || span->count >= prompt_length - span->start ||
            prompt[span->start - 1] != 255999 || prompt[span->start + span->count] != 258882)
            goto invalid;

        for (; position < span->start; position++)
            if (prompt[position] == 258880)
                goto invalid;
        size_t end = span->start + span->count;
        for (; position < end; position++)
            if (prompt[position] != 258880)
                goto invalid;
        position++;
    }
    for (; position < prompt_length; position++)
        if (prompt[position] == 258880)
            goto invalid;
    return true;

invalid:
    rtx_error(error, "Image spans must be ordered, delimited, and match the prepared image tokens");
    return false;
}

uint32_t rtx_vision_prompt_chunk_rows(const RtxGenerationOptions *options, uint32_t position, uint32_t proposed)
{
    uint32_t end = position + proposed;
    for (size_t i = 0; i < options->image_count; i++)
    {
        const RtxGenerationImage *span = &options->images[i];
        if (span->start >= end)
            break;
        if (span->start + span->count > end)
        {
            /* The request validator ensures a complete image fits in an empty chunk. */
            assert(span->start > position);
            return span->start - position;
        }
    }
    return proposed;
}

size_t rtx_vision_prompt_chunk_images(const RtxGenerationOptions *options, uint32_t position, uint32_t rows,
    const RtxGenerationImage **images)
{
    *images = NULL;
    size_t first = 0;
    for (; first < options->image_count; first++)
        if (options->images[first].start + options->images[first].count > position)
            break;
    size_t last = first;
    uint32_t end = position + rows;
    for (; last < options->image_count; last++)
    {
        const RtxGenerationImage *span = &options->images[last];
        if (span->start >= end)
            break;
        assert(span->start >= position && span->start + span->count <= end);
    }
    if (first != last)
        *images = options->images + first;
    return last - first;
}

bool rtx_vision_embed_chunk(RtxEngine *engine, RtxExecution *execution, uint32_t position, uint32_t rows, RtxError *error)
{
    assert(engine->vision != NULL && execution->vision_mask != 0 && execution->vision_image_count != 0 && rows <= 8192);
    if (!rtx_gpu_ok(cuMemsetD32Async(execution->vision_mask, 0, rows, execution->stream), error, "clear image attention mask"))
        return false;
    for (size_t i = 0; i < execution->vision_image_count; i++)
    {
        const RtxGenerationImage *span = &execution->vision_images[i];
        uint32_t row = span->start - position;
        CUdeviceptr mask = execution->vision_mask + (CUdeviceptr)row * sizeof(uint32_t);
        CUdeviceptr embedding = execution->h + (CUdeviceptr)row * VISION_TEXT_WIDTH * sizeof(uint16_t);
        if (!rtx_gpu_ok(cuMemsetD32Async(mask, span->start + span->count, span->count, execution->stream), error, "set image attention span"))
            return false;
        if (!rtx_gpu_ok(cuMemcpyHtoDAsync(embedding, span->image->embedding, (size_t)span->count * VISION_TEXT_WIDTH * sizeof(uint16_t),
            execution->stream), error, "restore prepared vision embedding"))
            return false;
    }
    return true;
}
