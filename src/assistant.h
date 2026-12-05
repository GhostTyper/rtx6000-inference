#ifndef RTX_ASSISTANT_H
#define RTX_ASSISTANT_H
#include "engine.h"
#include <cuda.h>
typedef struct RtxAssistant RtxAssistant;
typedef struct RtxAssistantBatch RtxAssistantBatch;
struct RtxLayer;
typedef struct
{
    const struct RtxLayer *layers;
    CUdeviceptr feedback, pending, verify_ids;
    uint32_t processed;
    const uint32_t *assistant_pins;
    size_t assistant_pin_count;
} RtxAssistantBatchSlot;
RtxAssistant *rtx_assistant_open(RtxEngine *engine, const char *directory, const char *kernel_directory, CUmodule helpers, RtxError *error);
void rtx_assistant_close(RtxAssistant *assistant);
/* The shared assistant and its engine own weights/modules and outlive the batch.
 * Each slot supplies layers[58/59] with private FP8 KV/scales, 5376 BF16 feedback
 * values, one pending u32, and drafts+1 verifier IDs. All slots use drafts1..4.
 * Propose enqueues on the shared engine stream. Inputs/output buffers must live
 * until that stream completes; callers serialize use of this batch and engine.
 * Stable bindings replay prepared graphs. A changed KV binding/slot count may
 * synchronize and recapture; no attention runs during graph preparation.
 * Linear proposals can enqueue the same work eagerly when graph preparation
 * runs out of memory, with bounded retry per slot and draft count.
 * Results are slot-local GreedyResult[drafts], with a fixed four-result stride. */
RtxAssistantBatch *rtx_assistant_batch_open(RtxAssistant *shared, uint32_t max_slots, uint32_t window, RtxError *error);
bool rtx_assistant_batch_reserve(RtxAssistantBatch *batch, size_t pin_count, RtxError *error);
bool rtx_assistant_batch_propose(RtxAssistantBatch *batch, const RtxAssistantBatchSlot *slots,
    uint32_t slot_count, uint32_t drafts, RtxError *error);
CUdeviceptr rtx_assistant_batch_results(const RtxAssistantBatch *batch, uint32_t slot);
void rtx_assistant_batch_close(RtxAssistantBatch *batch);
#endif
