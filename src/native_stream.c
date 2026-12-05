#define _POSIX_C_SOURCE 200809L
#include "native_stream.h"
#include "tools.h"

#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct
{
    char *bytes;
    size_t length;
    size_t capacity;
} StreamText;

struct RtxNativeStream
{
    const RtxTokenizer *tokenizer;
    json_val *tools;
    const char *id;
    RtxNativeStreamWrite write;
    void *user;

    pthread_mutex_t mutex;
    pthread_cond_t changed;
    pthread_t worker;
    uint32_t tokens[512];
    size_t first, count;
    bool finishing, finished, closing;
    atomic_bool cancelled, disconnected;
    RtxError error;

    StreamText pending, visible, tool;
    json_mut_doc *events;
    json_mut_val *calls;
    uint64_t last_send;
    unsigned pending_tokens;
    size_t reasoning_tokens;
    size_t block, next_block;
    bool allow_reasoning, thought, header, in_tool, terminated, tool_waiting;
    bool channel_content, flush_next, token_thought;
    char channel[7];
    size_t channel_length;
    char utf8[4];
    size_t utf8_length;
};

uint64_t rtx_native_stream_now(void)
{
    struct timespec now;
    return clock_gettime(CLOCK_MONOTONIC, &now) == 0 ? (uint64_t)now.tv_sec * 1000000000 + (uint64_t)now.tv_nsec : 0;
}

static bool stream_append(StreamText *text, const char *bytes, size_t length)
{
    if (length >= SIZE_MAX - text->length)
        return false;
    size_t needed = text->length + length + 1;
    if (needed > text->capacity)
    {
        size_t capacity = text->capacity ? text->capacity : 256;
        while (capacity < needed)
            capacity = capacity <= SIZE_MAX / 2 ? capacity * 2 : needed;
        char *grown = realloc(text->bytes, capacity);
        if (!grown)
            return false;
        text->bytes = grown;
        text->capacity = capacity;
    }
    memcpy(text->bytes + text->length, bytes, length);
    text->length += length;
    text->bytes[text->length] = '\0';
    return true;
}

static bool stream_write(RtxNativeStream *stream, json_mut_doc *doc, json_mut_val *root)
{
    json_mut_doc_set_root(doc, root);
    size_t length;
    char *line = json_mut_write(doc, JSON_WRITE_NEWLINE_AT_END, &length);
    if (!line)
        return false;
    bool success = stream->write(line, length, stream->user);
    free(line);
    if (!success)
    {
        atomic_store(&stream->disconnected, true);
        atomic_store(&stream->cancelled, true);
        rtx_error(&stream->error, "The client disconnected while receiving generation output.");
        return false;
    }
    stream->last_send = rtx_native_stream_now();
    return true;
}

static bool stream_flush(RtxNativeStream *stream)
{
    stream->pending_tokens = 0;
    if (stream->pending.length == 0)
        return true;
    if (!stream->thought && !stream_append(&stream->visible, stream->pending.bytes, stream->pending.length))
        return false;
    json_mut_doc *doc = json_mut_doc_new(NULL);
    if (!doc)
        return false;
    json_mut_val *root = json_mut_obj(doc);
    bool success = root && json_mut_obj_add_str(doc, root, "type", stream->thought ? "reasoning" : "text") &&
        (!stream->thought || json_mut_obj_add_uint(doc, root, "block", stream->block)) &&
        json_mut_obj_add_strn(doc, root, "text", stream->pending.bytes, stream->pending.length) && stream_write(stream, doc, root);
    json_mut_doc_free(doc);
    stream->pending.length = 0;
    stream->flush_next = false;
    return success;
}

static bool stream_content(RtxNativeStream *stream, const char *bytes, size_t length)
{
    if (stream->thought && !stream->allow_reasoning)
        return true;
    if (stream->thought && !stream->channel_content)
        stream->block = stream->next_block++;
    stream->channel_content = true;
    return stream_append(&stream->pending, bytes, length);
}

static bool stream_data_byte(RtxNativeStream *stream, char byte)
{
    if (stream->header)
    {
        if (byte == '\n')
        {
            stream->thought = stream->channel_length == sizeof(stream->channel) && !memcmp(stream->channel, "thought", sizeof(stream->channel));
            stream->header = false;
        }
        else if (stream->channel_length < sizeof(stream->channel))
            stream->channel[stream->channel_length++] = byte;
        else
            stream->channel_length = sizeof(stream->channel) + 1;
        return true;
    }

    stream->token_thought |= stream->thought;
    if (stream->utf8_length != 0)
    {
        assert(stream->utf8_length < sizeof(stream->utf8));
        stream->utf8[stream->utf8_length++] = byte;
        size_t width = json_decode_utf8(stream->utf8, stream->utf8_length, NULL);
        if (width)
        {
            if (width != stream->utf8_length)
                return true;
            stream->utf8_length = 0;
            return stream_content(stream, stream->utf8, width);
        }
        stream->utf8_length = 0;
        if (!stream_content(stream, "\xef\xbf\xbd", 3))
            return false;
    }
    size_t width = json_decode_utf8(&byte, 1, NULL);
    if (width == 1)
        return stream_content(stream, &byte, 1);
    if (!width)
        return stream_content(stream, "\xef\xbf\xbd", 3);
    stream->utf8[0] = byte;
    stream->utf8_length = 1;
    return true;
}

static bool stream_boundary(RtxNativeStream *stream)
{
    if (stream->utf8_length)
    {
        stream->utf8_length = 0;
        if (!stream_content(stream, "\xef\xbf\xbd", 3))
            return false;
    }
    return stream_flush(stream);
}

static bool stream_events(RtxNativeStream *stream)
{
    if (!stream->events)
    {
        stream->events = json_mut_doc_new(NULL);
        json_mut_doc_set_root(stream->events, json_mut_arr(stream->events));
    }
    return json_is_arr(json_mut_doc_get_root(stream->events));
}

static bool stream_visible_text(RtxNativeStream *stream)
{
    if (!stream->visible.length)
        return true;
    if (!stream_events(stream))
        return false;
    json_mut_val *event = json_mut_obj(stream->events);
    if (!json_mut_obj_add_strncpy(stream->events, event, "text", stream->visible.bytes, stream->visible.length) ||
        !json_mut_arr_append(json_mut_doc_get_root(stream->events), event))
        return false;
    stream->visible.length = 0;
    return true;
}

static bool stream_tool_call(RtxNativeStream *stream)
{
    char *visible;
    size_t visible_length;
    json_mut_doc *parsed = rtx_tool_calls_parse(stream->tool.bytes, stream->tool.length, stream->tools, &visible, &visible_length, &stream->error);
    free(visible);
    stream->tool.length = 0;
    if (json_arr_size(json_doc_get_root(parsed)) != 1 || visible_length != 0)
    {
        json_doc_free(parsed);
        if (!stream->error.message[0])
            rtx_error(&stream->error, "The model produced a malformed tool call. Retry the request.");
        return false;
    }

    json_val *function = json_obj_get(json_arr_get(json_doc_get_root(parsed), 0), "function");
    json_val *name = json_obj_get(function, "name");
    json_val *encoded = json_obj_get(function, "arguments");
    json_doc *decoded = json_read(json_get_str(encoded), json_get_len(encoded), JSON_READ_BIGNUM_AS_RAW);
    json_val *arguments = json_doc_get_root(decoded);
    json_mut_doc *doc = json_mut_doc_new(NULL);
    bool success = false;
    if (doc && json_is_obj(arguments) && stream_visible_text(stream) && stream_events(stream))
    {
        if (!stream->calls)
            stream->calls = json_mut_arr(stream->events);
        json_mut_val *call = json_mut_obj(stream->events);
        json_mut_val *root = json_mut_obj(doc);
        char id[128];
        int length = snprintf(id, sizeof(id), "call-%s-%zu", stream->id, json_arr_size(stream->calls));
        success = call && root && length > 0 && (size_t)length < sizeof(id) &&
            json_mut_obj_add_strncpy(stream->events, call, "id", id, (size_t)length) &&
            json_mut_obj_add_val(stream->events, call, "name", json_val_mut_copy(stream->events, name)) &&
            json_mut_obj_add_val(stream->events, call, "arguments", json_val_mut_copy(stream->events, arguments)) &&
            json_mut_arr_append(stream->calls, call) && json_mut_arr_append(json_mut_doc_get_root(stream->events), call) &&
            json_mut_obj_add_str(doc, root, "type", "call") &&
            json_mut_obj_add_val(doc, root, "name", name) && json_mut_obj_add_val(doc, root, "arguments", arguments) && stream_write(stream, doc, root);
    }
    json_doc_free(doc);
    json_doc_free(decoded);
    json_doc_free(parsed);
    return success;
}

static bool stream_tool_complete(RtxNativeStream *stream)
{
    if (stream->in_tool || (json_arr_size(stream->calls) && !stream->tool_waiting))
    {
        rtx_error(&stream->error, "The model did not finish its tool round. Retry the request with a larger output limit.");
        return false;
    }
    return true;
}

static bool stream_control(RtxNativeStream *stream, uint32_t token, const char *bytes, size_t length)
{
    if (token == 1 || token == 50 || token == 106)
    {
        stream->terminated = true;
        stream->tool_waiting = token == 50;
        if (stream->tool_waiting && json_arr_size(stream->tools) && !json_arr_size(stream->calls) && !stream->in_tool)
        {
            rtx_error(&stream->error, "The model requested tool results without producing a tool call. Retry the request.");
            return false;
        }
        return stream_boundary(stream) && stream_tool_complete(stream);
    }
    if (stream->in_tool)
    {
        if (token == 52)
            return stream_append(&stream->tool, bytes, length);
        if (token == 49)
        {
            stream->in_tool = false;
            return stream_append(&stream->tool, bytes, length) && stream_tool_call(stream);
        }
        rtx_error(&stream->error, "The model interrupted a tool call with a control token. Retry the request.");
        return false;
    }
    if ((token == 48 || token == 49) && json_arr_size(stream->tools) == 0)
    {
        for (size_t i = 0; i < length; ++i)
            if (!stream_data_byte(stream, bytes[i]))
                return false;
    }
    else if (token == 48)
    {
        if (!stream_boundary(stream))
            return false;
        stream->channel_content = false;
        stream->thought = false;
        stream->header = false;
        stream->in_tool = true;
        return stream_append(&stream->tool, bytes, length);
    }
    else if (token == 49)
    {
        rtx_error(&stream->error, "The model closed a tool call without opening one. Retry the request.");
        return false;
    }
    else if (token == 100 || token == 101)
    {
        if (!stream_boundary(stream))
            return false;
        stream->flush_next |= stream->channel_content;
        stream->channel_content = false;
        stream->thought = false;
        stream->header = token == 100;
        stream->channel_length = 0;
    }
    return true;
}

static bool stream_token(RtxNativeStream *stream, uint32_t token)
{
    if (stream->terminated)
        return true;
    const char *bytes;
    size_t length;
    bool special;
    bool fallback;
    if (!rtx_tokenizer_piece(stream->tokenizer, token, &bytes, &length, &special, &fallback))
    {
        rtx_error(&stream->error, "Cannot decode generated token %u.", token);
        return false;
    }
    stream->token_thought = false;
    if (special && !fallback)
    {
        if (!stream_control(stream, token, bytes, length))
            return false;
    }
    else if (stream->in_tool)
    {
        if (!stream_append(&stream->tool, bytes, length))
            return false;
    }
    else
        for (size_t i = 0; i < length; ++i)
            if (!stream_data_byte(stream, bytes[i]))
                return false;
    stream->reasoning_tokens += stream->token_thought;
    ++stream->pending_tokens;
    return (stream->pending_tokens < 16 && !(stream->flush_next && stream->pending.length)) || stream_flush(stream);
}

static bool stream_finalize(RtxNativeStream *stream)
{
    return stream_boundary(stream) && stream_tool_complete(stream) && stream_visible_text(stream);
}

static void *stream_worker(void *user)
{
    RtxNativeStream *stream = user;
    uint32_t tokens[32];
    size_t capacity = sizeof(stream->tokens) / sizeof(stream->tokens[0]);
    bool success = true;
    pthread_mutex_lock(&stream->mutex);
    while (!stream->closing && success)
    {
        uint64_t deadline = stream->last_send + 500000000;
        if (stream->count)
        {
            size_t count = stream->count < sizeof(tokens) / sizeof(tokens[0]) ? stream->count : sizeof(tokens) / sizeof(tokens[0]);
            for (size_t i = 0; i < count; ++i)
                tokens[i] = stream->tokens[(stream->first + i) % capacity];
            stream->first = (stream->first + count) % capacity;
            stream->count -= count;
            pthread_cond_signal(&stream->changed);
            pthread_mutex_unlock(&stream->mutex);
            for (size_t i = 0; i < count && success; ++i)
            {
                if (stream->pending.length && rtx_native_stream_now() >= stream->last_send + 500000000)
                    success = stream_flush(stream);
                success = success && stream_token(stream, tokens[i]);
            }
            pthread_mutex_lock(&stream->mutex);
        }
        else if (stream->finishing)
        {
            pthread_mutex_unlock(&stream->mutex);
            success = stream_finalize(stream);
            pthread_mutex_lock(&stream->mutex);
            break;
        }
        else if (stream->pending.length)
        {
            struct timespec timeout = {.tv_sec = (time_t)(deadline / 1000000000), .tv_nsec = (long)(deadline % 1000000000)};
            int status = pthread_cond_timedwait(&stream->changed, &stream->mutex, &timeout);
            if (status == ETIMEDOUT)
            {
                pthread_mutex_unlock(&stream->mutex);
                success = stream_flush(stream);
                pthread_mutex_lock(&stream->mutex);
            }
            else if (status != 0)
                success = false;
        }
        else
            success = pthread_cond_wait(&stream->changed, &stream->mutex) == 0;
    }
    if (!success)
    {
        if (!stream->error.message[0])
            rtx_error(&stream->error, "Cannot prepare generation output.");
        atomic_store(&stream->cancelled, true);
    }
    stream->finished = true;
    pthread_cond_broadcast(&stream->changed);
    pthread_mutex_unlock(&stream->mutex);
    return NULL;
}

RtxNativeStream *rtx_native_stream_open(const RtxTokenizer *tokenizer, json_val *tools, const char *id,
    bool allow_reasoning, bool initial_reasoning, uint64_t started_ns, RtxNativeStreamWrite write, void *user, RtxError *error)
{
    RtxNativeStream *stream = calloc(1, sizeof(*stream));
    if (!stream)
        goto fail;
    stream->tokenizer = tokenizer;
    stream->tools = tools;
    stream->id = id;
    stream->write = write;
    stream->user = user;
    stream->allow_reasoning = allow_reasoning;
    stream->thought = initial_reasoning;
    stream->last_send = started_ns ? started_ns : rtx_native_stream_now();
    atomic_init(&stream->cancelled, false);
    atomic_init(&stream->disconnected, false);
    if (pthread_mutex_init(&stream->mutex, NULL) != 0)
        goto fail;
    pthread_condattr_t attr;
    if (pthread_condattr_init(&attr) != 0)
        goto fail_mutex;
    int status = pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
    if (status == 0)
        status = pthread_cond_init(&stream->changed, &attr);
    pthread_condattr_destroy(&attr);
    if (status != 0)
        goto fail_mutex;
    if (pthread_create(&stream->worker, NULL, stream_worker, stream) == 0)
        return stream;
    pthread_cond_destroy(&stream->changed);
fail_mutex:
    pthread_mutex_destroy(&stream->mutex);
fail:
    free(stream);
    rtx_error(error, "Cannot start the generation stream.");
    return NULL;
}

bool rtx_native_stream_emit(const uint32_t *tokens, size_t count, void *user)
{
    RtxNativeStream *stream = user;
    size_t capacity = sizeof(stream->tokens) / sizeof(stream->tokens[0]);
    pthread_mutex_lock(&stream->mutex);
    while (count && !stream->finished)
    {
        if (stream->count == capacity)
            pthread_cond_wait(&stream->changed, &stream->mutex);
        else
        {
            size_t offset = (stream->first + stream->count) % capacity;
            size_t available = capacity - stream->count;
            if (available > capacity - offset)
                available = capacity - offset;
            size_t added = count < available ? count : available;
            memcpy(stream->tokens + offset, tokens, added * sizeof(*tokens));
            stream->count += added;
            count -= added;
            tokens += added;
            pthread_cond_signal(&stream->changed);
        }
    }
    bool success = !stream->finished;
    pthread_mutex_unlock(&stream->mutex);
    return success;
}

bool rtx_native_stream_cancelled(const RtxNativeStream *stream)
{
    return atomic_load(&stream->cancelled);
}

bool rtx_native_stream_disconnected(const RtxNativeStream *stream)
{
    return atomic_load(&stream->disconnected);
}

bool rtx_native_stream_finish(RtxNativeStream *stream, RtxError *error)
{
    pthread_mutex_lock(&stream->mutex);
    stream->finishing = true;
    pthread_cond_signal(&stream->changed);
    while (!stream->finished)
        pthread_cond_wait(&stream->changed, &stream->mutex);
    pthread_mutex_unlock(&stream->mutex);
    bool success = !rtx_native_stream_cancelled(stream);
    if (!success && error)
        *error = stream->error;
    return success;
}

const json_val *rtx_native_stream_calls(const RtxNativeStream *stream)
{
    return stream->calls;
}

const json_val *rtx_native_stream_visible(const RtxNativeStream *stream)
{
    return json_doc_get_root(stream->events);
}

bool rtx_native_stream_done(RtxNativeStream *stream, const char *checkpoint_id, const RtxGenerationResult *result, const json_val *log)
{
    if (!rtx_native_stream_finish(stream, NULL))
        return false;
    json_mut_doc *doc = json_mut_doc_new(NULL);
    if (!doc)
        return false;
    json_mut_val *root = json_mut_obj(doc);
    json_mut_val *usage = json_mut_obj(doc);
    json_mut_val *prompt = json_mut_obj(doc);
    json_mut_val *completion = json_mut_obj(doc);
    const char *reason = result->finish_reason;
    if (json_arr_size(rtx_native_stream_calls(stream)) && !strcmp(reason, "stop"))
        reason = "calls";
    bool success = root && json_mut_obj_add_str(doc, root, "type", "done") &&
        json_mut_obj_add_str(doc, root, "checkpoint_id", checkpoint_id) && json_mut_obj_add_str(doc, root, "finish_reason", reason) &&
        json_mut_obj_add_val(doc, root, "usage", usage) && json_mut_obj_add_uint(doc, usage, "prompt_tokens", result->prompt_tokens) &&
        json_mut_obj_add_uint(doc, usage, "completion_tokens", result->completion_tokens) &&
        json_mut_obj_add_uint(doc, usage, "total_tokens", result->prompt_tokens + result->completion_tokens) &&
        json_mut_obj_add_val(doc, usage, "prompt_tokens_details", prompt) && json_mut_obj_add_uint(doc, prompt, "cached_tokens", result->cached_tokens) &&
        json_mut_obj_add_val(doc, usage, "completion_tokens_details", completion) &&
        json_mut_obj_add_uint(doc, completion, "reasoning_tokens", stream->reasoning_tokens) &&
        json_mut_obj_add_val(doc, root, "log", log ? json_val_mut_copy(doc, log) : json_mut_arr(doc)) && stream_write(stream, doc, root);
    json_doc_free(doc);
    return success;
}

bool rtx_native_stream_error(RtxNativeStream *stream, const char *code, const char *message, const json_val *log)
{
    rtx_native_stream_finish(stream, NULL);
    if (rtx_native_stream_disconnected(stream))
        return false;
    json_mut_doc *doc = json_mut_doc_new(NULL);
    if (!doc)
        return false;
    json_mut_val *root = json_mut_obj(doc);
    bool success = root && json_mut_obj_add_str(doc, root, "type", "error") && json_mut_obj_add_str(doc, root, "code", code) &&
        json_mut_obj_add_str(doc, root, "message", message) && json_mut_obj_add_val(doc, root, "log", log ? json_val_mut_copy(doc, log) : json_mut_arr(doc)) &&
        stream_write(stream, doc, root);
    json_doc_free(doc);
    return success;
}

void rtx_native_stream_close(RtxNativeStream *stream)
{
    if (!stream)
        return;
    pthread_mutex_lock(&stream->mutex);
    stream->closing = true;
    pthread_cond_signal(&stream->changed);
    pthread_mutex_unlock(&stream->mutex);
    pthread_join(stream->worker, NULL);
    pthread_cond_destroy(&stream->changed);
    pthread_mutex_destroy(&stream->mutex);
    json_doc_free(stream->events);
    free(stream->pending.bytes);
    free(stream->visible.bytes);
    free(stream->tool.bytes);
    free(stream);
}
