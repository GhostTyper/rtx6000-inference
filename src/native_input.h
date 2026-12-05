#ifndef RTX_NATIVE_INPUT_H
#define RTX_NATIVE_INPUT_H

#include "engine.h"
#include "json.h"

typedef struct
{
    const char *data;
    size_t length;
    const char *mime;
} RtxNativeImageSource;

typedef struct
{
    RtxTokens tokens;
    uint32_t start_prefix_tokens;
    RtxGenerationOptions options;
    json_val *tools;
    RtxCheckpoint *resume;
    bool reasoning;
    bool reasoning_open;
    bool capture_clean;
    RtxTokenPins pins;
    RtxImage *image_data;
    RtxGenerationImage *images;
    json_doc *loaded;
    json_mut_doc *document;
    json_mut_val *history;
    const RtxTokenizer *tokenizer;
    bool (*prepare_images)(void *user, const RtxNativeImageSource *sources, size_t count, RtxImage *images, RtxError *error);
    void *prepare_images_user;
    bool retain_pins;
} RtxNativeInput;

/* The caller initializes input to zero, optionally setting options.cancelled and options.cancel_user.
   Image preparation consumes the borrowed sources before returning. The request JSON may be freed after preparation.
   Checkpoints are borrowed. A rejected request sets param, while internal failures leave it NULL. */
bool rtx_native_input_prepare(RtxNativeInput *input, json_val *root, bool continuation, const RtxTokenizer *tokenizer,
    RtxCheckpoint *raw, RtxCheckpoint *clean, const char *metadata, bool assistant_pins, const char **param, RtxError *error);

/* Visible events are ordered text or tool calls. Raw is optional without pending calls. The caller frees metadata. */
bool rtx_native_input_finish(const RtxNativeInput *input, const json_val *visible, const RtxCheckpoint *raw, char **metadata, RtxError *error);

void rtx_native_input_free(RtxNativeInput *input);

#endif
