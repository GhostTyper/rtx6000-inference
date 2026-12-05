#ifndef RTX_ENGINE_H
#define RTX_ENGINE_H

#include "rtx.h"
#include "tokenizer.h"
#include "image.h"

typedef struct RtxEngine RtxEngine;
typedef struct RtxCheckpoint RtxCheckpoint;
typedef struct RtxRequestLog RtxRequestLog;
struct RtxStatusRequest;

typedef struct
{
    uint32_t start, count;
    const RtxImage *image;
} RtxGenerationImage;

typedef struct
{
    size_t max_tokens;
    float temperature;
    float top_p;
    int top_k;
    uint64_t seed;
    bool thinking_token_budget_set;
    uint32_t thinking_token_budget;
    /* Sorted, unique prompt token indices; borrowed until rtx_engine_generate returns. */
    const uint32_t *assistant_pins;
    size_t assistant_pin_count;
    /* Optional cancellation probe, called on the generation caller's thread. */
    bool (*cancelled)(void *user);
    void *cancel_user;
    /* Sorted spans of image soft tokens, excluding delimiters. Borrowed through generation. */
    const RtxGenerationImage *images;
    size_t image_count;
    /* The full prompt must start with these checkpoint tokens. */
    RtxCheckpoint *resume;
    /* A system-prefix restore may fall back to fresh prefill. */
    bool start_prefix_resume;
    uint32_t start_prefix_tokens;
    /* At the exact prefill boundary, receives a borrowed standalone checkpoint or NULL on optional capture failure. */
    void (*start_prefix_ready)(void *user, RtxCheckpoint *checkpoint);
    void *start_prefix_user;
    /* Owned outputs on success. Only capture requires committing the final emitted token. */
    RtxCheckpoint **capture, **capture_prompt;
    /* Borrowed clean ancestor of resume when continuing an existing tool round. */
    RtxCheckpoint *capture_base;
    uint32_t capture_prompt_tokens;
    /* A validated pending tool round may retain raw backing under memory pressure. */
    bool allow_tool_checkpoint_fallback;
    RtxRequestLog *log;
    /* Optional request statistics, borrowed through generation. */
    struct RtxStatusRequest *status_request;
} RtxGenerationOptions;

typedef struct
{
    size_t prompt_tokens;
    size_t completion_tokens;
    const char *finish_reason;
    size_t cached_tokens;
    bool used_start_prefix;
} RtxGenerationResult;

typedef bool (*RtxEmitTokens)(const uint32_t *tokens, size_t count, void *user);

struct RtxModel;
/* GPU ordinals refer to visible CUDA devices; -1 selects automatically.
 * The hook receives the loaded target weights before their mappings are released. */
RtxEngine *rtx_engine_open_devices_with_model_hook(const char *model_directory, const char *tokenizer_directory, const char *kernel_directory,
    uint32_t parallel_slots, int decode_gpu, int prefill_gpu, bool (*model_hook)(const struct RtxModel *, RtxError *), RtxError *error);
bool rtx_engine_enable_mtp(RtxEngine *engine, const char *directory, const char *kernel_directory, uint32_t drafts, RtxError *error);
bool rtx_engine_enable_parallel(RtxEngine *engine, uint32_t slots, RtxError *error);
bool rtx_engine_configure_drafting(RtxEngine *engine, uint32_t strategy, uint32_t window, RtxError *error);
void rtx_engine_stop(RtxEngine *engine);
void rtx_engine_begin_drain(RtxEngine *engine);
void rtx_engine_close(RtxEngine *engine);
const RtxTokenizer *rtx_engine_tokenizer(const RtxEngine *engine);
bool rtx_engine_ready(const RtxEngine *engine);
/* Failed PCI queries leave the corresponding address empty. */
bool rtx_engine_status_pci(const RtxEngine *engine, char inference_pci[32], char kv_pci[32]);
bool rtx_engine_assistant_pins(const RtxEngine *engine);
bool rtx_engine_prepare_image(RtxEngine *engine, const char *url, size_t length, RtxImage *image, RtxError *error);
bool rtx_engine_prepare_image_base64(RtxEngine *engine, const char *mime, const char *data, size_t length,
    RtxImage *image, RtxError *error);
bool rtx_engine_generate(RtxEngine *engine, const uint32_t *prompt, size_t prompt_length, const RtxGenerationOptions *options,
    RtxEmitTokens emit, void *user, RtxGenerationResult *result, RtxError *error);

RtxCheckpoint *rtx_checkpoint_retain(RtxCheckpoint *checkpoint);
void rtx_checkpoint_release(RtxCheckpoint *checkpoint);
uint32_t rtx_checkpoint_tokens(const RtxCheckpoint *checkpoint, const uint32_t **ids);
bool rtx_checkpoint_on_device(RtxCheckpoint *checkpoint);
bool rtx_checkpoint_spill(RtxCheckpoint *checkpoint, RtxError *error);
bool rtx_engine_take_checkpoint_pressure(RtxEngine *engine);
void rtx_engine_set_checkpoint_reclaimable(RtxEngine *engine, bool reclaimable);
bool rtx_engine_try_reserve_host(RtxEngine *engine, uint64_t bytes);
uint64_t rtx_checkpoint_size(RtxCheckpoint *checkpoint);
uint64_t rtx_checkpoint_size_for_tokens(uint32_t count);
uint64_t rtx_checkpoint_max_pair_size(void);
/* Returns the materialized allocation size, or zero for invalid wire lengths.
 * A nonzero base length is the complete serialized clean checkpoint size. */
uint64_t rtx_checkpoint_import_bytes(uint64_t length, uint64_t base_length);
typedef bool (*RtxCheckpointWrite)(void *user, const void *buffer, size_t size);
/* The writer consumes each buffer before returning. A base selects suffix encoding. */
bool rtx_checkpoint_write_to(RtxCheckpoint *checkpoint, const RtxCheckpoint *base, RtxCheckpointWrite write, void *user, uint64_t *written,
    RtxError *error);
uint64_t rtx_checkpoint_suffix_size(const RtxCheckpoint *checkpoint, const RtxCheckpoint *base);
/* On success, releases the populated lane's bytes from the caller's reservation. */
RtxCheckpoint *rtx_checkpoint_read_reserved(RtxCheckpoint *base, int fd, uint64_t offset, uint64_t length,
    uint64_t *reserved, RtxError *error);

#endif
