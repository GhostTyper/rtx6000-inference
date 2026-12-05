#ifndef RTX_VISION_BRIDGE_H
#define RTX_VISION_BRIDGE_H

#include "engine_internal.h"

bool rtx_vision_prompt_validate(const uint32_t *prompt, size_t prompt_length, const RtxGenerationOptions *options,
    uint32_t max_chunk_rows, RtxError *error);
uint32_t rtx_vision_prompt_chunk_rows(const RtxGenerationOptions *options, uint32_t position, uint32_t proposed);
size_t rtx_vision_prompt_chunk_images(const RtxGenerationOptions *options, uint32_t position, uint32_t rows,
    const RtxGenerationImage **images);
bool rtx_vision_embed_chunk(RtxEngine *engine, RtxExecution *execution, uint32_t position, uint32_t rows, RtxError *error);

#endif
