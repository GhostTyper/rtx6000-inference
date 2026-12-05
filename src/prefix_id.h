#ifndef RTX_PREFIX_ID_H
#define RTX_PREFIX_ID_H

#include "model.h"

typedef struct
{
    uint32_t state[8];
    uint64_t length;
    uint8_t block[64];
} RtxSha256;

void rtx_sha256_init(RtxSha256 *sha);
void rtx_sha256_update(RtxSha256 *sha, const void *data, size_t length);
void rtx_sha256_finish(RtxSha256 *sha, uint8_t digest[32]);

/* Bind once before starting request threads, while the engine's target weights are mapped. */
bool rtx_prefix_bind_model(const RtxModel *model, RtxError *error);
bool rtx_prefix_id(const uint32_t *tokens, uint32_t count, char id[65]);

#endif
