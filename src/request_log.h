#ifndef RTX_REQUEST_LOG_H
#define RTX_REQUEST_LOG_H

#include "json.h"

#include <stdatomic.h>

typedef enum
{
    RTX_REQUEST_WAIT,
    RTX_REQUEST_PREPARE,
    RTX_REQUEST_RESTORE,
    RTX_REQUEST_PREFILL,
    RTX_REQUEST_TRANSFER,
    RTX_REQUEST_INFERENCE,
    RTX_REQUEST_COMMIT,
    RTX_REQUEST_CLEANUP,
    RTX_REQUEST_UPLOAD,
    RTX_REQUEST_IMAGE
} RtxRequestActionKind;

typedef enum
{
    RTX_REQUEST_GPU_NONE,
    RTX_REQUEST_GPU_DECODE,
    RTX_REQUEST_GPU_PREFILL
} RtxRequestGpuRole;

typedef enum
{
    RTX_REQUEST_SOURCE_NONE,
    RTX_REQUEST_SOURCE_DECODE,
    RTX_REQUEST_SOURCE_PREFILL,
    RTX_REQUEST_SOURCE_HOST,
    RTX_REQUEST_SOURCE_DATABASE
} RtxRequestSource;

typedef enum
{
    RTX_REQUEST_WAIT_NONE,
    RTX_REQUEST_WAIT_QUEUE,
    RTX_REQUEST_WAIT_PREFILL_GPU,
    RTX_REQUEST_WAIT_DECODE_SLOT,
    RTX_REQUEST_WAIT_HANDOFF,
    RTX_REQUEST_WAIT_PREFILL_TURN,
    RTX_REQUEST_WAIT_OUTPUT,
    RTX_REQUEST_WAIT_MEMORY,
    RTX_REQUEST_WAIT_RECEIVE_SLOT,
    RTX_REQUEST_WAIT_IMAGE_SLOT
} RtxRequestWaitReason;

typedef struct
{
    RtxRequestActionKind kind;
    RtxRequestGpuRole gpu;
    RtxRequestSource source, destination;
    RtxRequestWaitReason reason;
    uint64_t start_us, end_us, bytes;
    uint32_t tokens, rounds, max_tokens_per_round;
    const char *image_mime;
    uint64_t image_prepare_us, image_encoder_us;
    uint32_t image_width, image_height, image_index;
    bool failed;
} RtxRequestAction;

typedef struct RtxRequestLog
{
    uint64_t origin_us;
    RtxRequestAction *actions;
    size_t count, omitted, capacity;
    atomic_bool locked;
} RtxRequestLog;

uint64_t rtx_request_log_now_us(void);
void rtx_request_log_add(RtxRequestLog *log, RtxRequestAction action);
/* Call after all producers have finished. The returned array belongs to doc. */
json_mut_val *rtx_request_log_json(RtxRequestLog *log, json_mut_doc *doc);
void rtx_request_log_close(RtxRequestLog *log);

#endif
