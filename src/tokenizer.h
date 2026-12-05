#ifndef RTX_TOKENIZER_H
#define RTX_TOKENIZER_H

#include "rtx.h"

typedef struct RtxTokenizer RtxTokenizer;
typedef struct
{
    uint32_t *ids;
    size_t count;
} RtxTokens;

typedef struct
{
    size_t start;
    size_t end;
} RtxByteSpan;

typedef struct
{
    uint32_t *indices;
    size_t count;
} RtxTokenPins;

typedef struct
{
    RtxByteSpan marker;
    uint32_t count;
    uint32_t start;
} RtxImageTokens;

RtxTokenizer *rtx_tokenizer_open(const char *directory, RtxError *error);
void rtx_tokenizer_close(RtxTokenizer *tokenizer);
/* Nonempty half-open byte spans must be sorted by start. Overlap is allowed; pins are unique token indices in order. */
bool rtx_tokenizer_encode_pinned(const RtxTokenizer *tokenizer, const char *text, size_t length,
    const RtxByteSpan *spans, size_t span_count, RtxTokens *tokens, RtxTokenPins *pins, RtxError *error);
/* Expand ordered image markers and record the first soft token of each group. Other image markers are literal text. */
bool rtx_tokenizer_encode_images(const RtxTokenizer *tokenizer, const char *text, size_t length,
    const RtxByteSpan *spans, size_t span_count, RtxImageTokens *images, size_t image_count, RtxTokens *tokens, RtxTokenPins *pins, RtxError *error);
/* Added-token spellings that overlap literal spans stay ordinary text. */
bool rtx_tokenizer_encode_native(const RtxTokenizer *tokenizer, const char *text, size_t length,
    const RtxByteSpan *spans, size_t span_count, const RtxByteSpan *literal_spans, size_t literal_count,
    RtxImageTokens *images, size_t image_count, RtxTokens *tokens, RtxTokenPins *pins, RtxError *error);
/* Count tokens before the added token at start_prefix_bytes. Zero disables the boundary or reports it could not be observed. */
bool rtx_tokenizer_encode_native_prefix(const RtxTokenizer *tokenizer, const char *text, size_t length,
    const RtxByteSpan *spans, size_t span_count, const RtxByteSpan *literal_spans, size_t literal_count,
    RtxImageTokens *images, size_t image_count, RtxTokens *tokens, RtxTokenPins *pins,
    size_t start_prefix_bytes, uint32_t *start_prefix_tokens, RtxError *error);
bool rtx_tokenizer_piece(const RtxTokenizer *tokenizer, uint32_t id, const char **bytes, size_t *length, bool *special, bool *fallback);
bool rtx_tokenizer_decode(const RtxTokenizer *tokenizer, const uint32_t *ids, size_t count, bool skip_special, char **text, size_t *length, RtxError *error);
void rtx_tokens_free(RtxTokens *tokens);
void rtx_token_pins_free(RtxTokenPins *pins);

#endif
