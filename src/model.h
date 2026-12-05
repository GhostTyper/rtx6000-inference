#ifndef RTX_MODEL_H
#define RTX_MODEL_H

#include "rtx.h"

typedef enum
{
    RTX_DTYPE_BF16,
    RTX_DTYPE_FP8_E4M3
} RtxDtype;

typedef struct
{
    const char *name;
    RtxDtype dtype;
    size_t rank;
    size_t shape[4];
    size_t size;
    const void *data;
} RtxTensor;

typedef struct RtxModel RtxModel;
RtxModel *rtx_model_open(const char *directory, RtxError *error);
RtxModel *rtx_model_open_assistant(const char *directory, RtxError *error);
void rtx_model_close(RtxModel *model);
const RtxTensor *rtx_model_tensor(const RtxModel *model, const char *name);
/* Shard mappings are borrowed until the model closes and sorted by filename. */
size_t rtx_model_shard_count(const RtxModel *model);
const void *rtx_model_shard_at(const RtxModel *model, size_t index, const char **name, size_t *size);

#endif
