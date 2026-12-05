#ifndef RTX_NATIVE_STREAM_H
#define RTX_NATIVE_STREAM_H

#include "engine.h"
#include "json.h"

typedef struct RtxNativeStream RtxNativeStream;
typedef bool (*RtxNativeStreamWrite)(const char *line, size_t length, void *user);

uint64_t rtx_native_stream_now(void);

/* The tokenizer, tool schemas and request ID remain borrowed until close. The callback receives one NDJSON line at a time. */
RtxNativeStream *rtx_native_stream_open(const RtxTokenizer *tokenizer, json_val *tools, const char *id,
    bool allow_reasoning, bool initial_reasoning, uint64_t started_ns, RtxNativeStreamWrite write, void *user, RtxError *error);
bool rtx_native_stream_emit(const uint32_t *tokens, size_t count, void *user);
bool rtx_native_stream_cancelled(const RtxNativeStream *stream);
bool rtx_native_stream_disconnected(const RtxNativeStream *stream);

/* Wait for confirmed tokens and their pending writes. Output data is then borrowed until close. */
bool rtx_native_stream_finish(RtxNativeStream *stream, RtxError *error);
const json_val *rtx_native_stream_calls(const RtxNativeStream *stream);
/* Visible assistant text and tool calls, in model order, with text coalesced between calls. */
const json_val *rtx_native_stream_visible(const RtxNativeStream *stream);

/* After finish, send exactly one terminal line from the HTTP request thread. Error also finalizes a failed generation. */
bool rtx_native_stream_done(RtxNativeStream *stream, const char *checkpoint_id, const RtxGenerationResult *result, const json_val *log);
bool rtx_native_stream_error(RtxNativeStream *stream, const char *code, const char *message, const json_val *log);
void rtx_native_stream_close(RtxNativeStream *stream);

#endif
