#ifndef RTX_CHAT_H
#define RTX_CHAT_H

#include "rtx.h"
#include "tokenizer.h"
#include "json.h"

typedef struct
{
    RtxByteSpan marker;
    const char *url;
    size_t url_length;
} RtxChatImage;

/* Image spans are in prompt order. Caller frees the array. URLs borrow the input document. All detail values use the model processor. */
bool rtx_chat_render_multimodal(json_val *messages, json_val *tools, bool enable_thinking,
    char **prompt, size_t *length, RtxByteSpan **spans, size_t *span_count, RtxChatImage **images, size_t *image_count, RtxError *error);
/* For a single user turn, return the byte offset after the rendered system block, or zero when absent. */
bool rtx_chat_render_multimodal_prefix(json_val *messages, json_val *tools, bool enable_thinking,
    char **prompt, size_t *length, RtxByteSpan **spans, size_t *span_count, RtxChatImage **images, size_t *image_count,
    size_t *start_prefix_bytes, RtxError *error);
/* Native assistant parts carry ordered literal text and reasoning fragments between calls.
   last_user_bytes marks the end of the last user turn when present. */
bool rtx_chat_render_native(json_val *messages, json_val *tools, bool enable_thinking, char **prompt, size_t *length,
    RtxByteSpan **spans, size_t *span_count, RtxChatImage **images, size_t *image_count, RtxByteSpan **literal_spans,
    size_t *literal_count, size_t *start_prefix_bytes, size_t *last_user_bytes, RtxError *error);
/* One soft token count and start per image. Starts exclude the image delimiters. */
bool rtx_chat_tokenize_images_prefix(const RtxTokenizer *tokenizer, const char *prompt, size_t length, const RtxByteSpan *spans, size_t span_count,
    const RtxChatImage *images, size_t image_count, const uint32_t *soft_token_counts, uint32_t *soft_token_starts,
    RtxTokens *tokens, RtxTokenPins *pins, size_t start_prefix_bytes, uint32_t *start_prefix_tokens, RtxError *error);
bool rtx_chat_tokenize_native_prefix(const RtxTokenizer *tokenizer, const char *prompt, size_t length, const RtxByteSpan *spans, size_t span_count,
    const RtxByteSpan *literal_spans, size_t literal_count, const RtxChatImage *images, size_t image_count,
    const uint32_t *soft_token_counts, uint32_t *soft_token_starts, RtxTokens *tokens, RtxTokenPins *pins,
    size_t start_prefix_bytes, uint32_t *start_prefix_tokens, RtxError *error);
bool rtx_chat_validate_tools(json_val *tools, RtxError *error);

#endif
