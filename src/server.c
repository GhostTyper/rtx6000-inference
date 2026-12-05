#define _GNU_SOURCE

#include "server_internal.h"
#include "chat.h"
#include "image.h"
#include "tools.h"
#include "json.h"
#include "request_log.h"

#include <errno.h>
#include <float.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <time.h>
#include <unistd.h>

typedef struct
{
    char *bytes;
    size_t length;
    size_t capacity;
} RtxText;

typedef struct
{
    RtxServer *server;
    struct mg_connection *connection;
    bool chat;
    bool stream;
    bool include_usage;
    bool return_token_ids;
    bool prompt_ids_sent;
    bool reasoning;
    bool channel_header;
    bool terminated;
    bool disconnected;
    bool failed;
    bool tool_mode;
    bool tool_region;
    bool parallel_tool_calls;
    const char *token_limit_param;
    json_val *tools;
    json_mut_doc *tool_calls;
    char id[80];
    uint64_t created;
    RtxText content;
    RtxText thought;
    RtxText tool_text;
    const RtxTokens *prompt;
    RtxTokens generated;
    size_t generated_capacity;
    const uint32_t *stream_tokens;
    size_t stream_token_count;
    RtxTokens fallback;
    size_t fallback_capacity;
    size_t fallback_limit;
    char marker[32];
    size_t marker_length;
    char channel[64];
    size_t channel_length;
    unsigned char utf8[4];
    size_t utf8_length;
    size_t utf8_expected;
    char segment[4096];
    size_t segment_length;
} RtxOutput;

typedef struct
{
    const char *message;
    const char *param;
} RtxInvalid;

enum
{
    RTX_HTTP_CONTEXT_TOKENS = 262144,
    RTX_HTTP_DEFAULT_OUTPUT = 65536,
    RTX_HTTP_MIN_DEFAULT_OUTPUT = 16384,
    RTX_HTTP_MIN_EXPLICIT_OUTPUT = 64,
    RTX_HTTP_NONIMAGE_BYTES = 32 * 1024 * 1024,
    RTX_HTTP_IMAGE_B64_BYTES = ((RTX_IMAGE_FILE_LIMIT + 2) / 3) * 4,
    RTX_HTTP_MULTIMODAL_BYTES = RTX_HTTP_NONIMAGE_BYTES + RTX_IMAGE_MAX_COUNT * RTX_HTTP_IMAGE_B64_BYTES,
};

_Static_assert(ATOMIC_BOOL_LOCK_FREE == 2 && ATOMIC_LLONG_LOCK_FREE == 2, "Shutdown signal atomics must be lock-free.");
atomic_bool rtx_server_stopping;
static atomic_ullong rtx_server_shutdown_ns;

static void rtx_server_signal(int number)
{
    (void)number;
    int saved_errno = errno;
    if (!atomic_exchange(&rtx_server_stopping, true))
    {
        struct timespec now = {0};
        clock_gettime(CLOCK_MONOTONIC, &now);
        /* Publish the timestamp after closing admission. Zero means unpublished. */
        atomic_store(&rtx_server_shutdown_ns, (uint64_t)now.tv_sec * 1000000000 + (uint64_t)now.tv_nsec + 1);
    }
    errno = saved_errno;
}

static bool rtx_generation_cancelled(void *user)
{
    RtxOutput *output = user;
    if (output->disconnected || output->failed)
        return true;
    if (output->connection != NULL && mg_connection_is_aborted(output->connection))
        output->disconnected = true;
    return output->disconnected;
}

static bool rtx_text_append(RtxText *text, const char *bytes, size_t length)
{
    if (length > SIZE_MAX - text->length - 1)
        return false;

    size_t needed = text->length + length + 1;
    if (needed > text->capacity)
    {
        size_t capacity = text->capacity == 0 ? 4096 : text->capacity;
        while (capacity < needed)
        {
            if (capacity > SIZE_MAX / 2)
            {
                capacity = needed;
                break;
            }
            capacity *= 2;
        }
        char *grown = realloc(text->bytes, capacity);
        if (grown == NULL)
            return false;
        text->bytes = grown;
        text->capacity = capacity;
    }
    memcpy(text->bytes + text->length, bytes, length);
    text->length += length;
    text->bytes[text->length] = '\0';
    return true;
}

bool rtx_write_all(struct mg_connection *connection, const char *bytes, size_t length)
{
    while (length != 0)
    {
        int written = mg_write(connection, bytes, length);
        if (written <= 0)
            return false;
        bytes += written;
        length -= (size_t)written;
    }
    return true;
}

static bool rtx_send_json(struct mg_connection *connection, int status, json_mut_doc *document)
{
    size_t length = 0;
    char *json = json_mut_write(document, 0, &length);
    if (json == NULL)
        return false;

    const char *reason = status == 200 ? "OK" : status == 400 ? "Bad Request" : status == 404 ? "Not Found" :
        status == 405 ? "Method Not Allowed" : status == 408 ? "Request Timeout" : status == 413 ? "Payload Too Large" :
        status == 422 ? "Unprocessable Content" : status == 429 ? "Too Many Requests" :
        status == 503 ? "Service Unavailable" : status == 507 ? "Insufficient Storage" : "Internal Server Error";
    char header[320];
    int count = snprintf(header, sizeof(header), "HTTP/1.1 %d %s\r\nContent-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n", status, reason, length);
    bool success = count > 0 && (size_t)count < sizeof(header) &&
        rtx_write_all(connection, header, (size_t)count) && rtx_write_all(connection, json, length);
    free(json);
    return success;
}

static json_mut_doc *rtx_error_document(const char *message, const char *type, const char *param, const char *code)
{
    json_mut_doc *document = json_mut_doc_new(NULL);
    if (document == NULL)
        return NULL;
    json_mut_val *root = json_mut_obj(document);
    json_mut_val *error = json_mut_obj(document);
    json_mut_doc_set_root(document, root);
    bool success = json_mut_obj_add_val(document, root, "error", error) &&
        json_mut_obj_add_str(document, error, "message", message) &&
        json_mut_obj_add_str(document, error, "type", type) &&
        (param == NULL ? json_mut_obj_add_null(document, error, "param") : json_mut_obj_add_str(document, error, "param", param)) &&
        json_mut_obj_add_str(document, error, "code", code);
    if (!success)
    {
        json_mut_doc_free(document);
        return NULL;
    }
    return document;
}

void rtx_send_error(struct mg_connection *connection, int status, const char *message, const char *param, const char *code)
{
    json_mut_doc *document = rtx_error_document(message, status >= 500 ? "server_error" : "invalid_request_error", param, code);
    if (document != NULL)
    {
        rtx_send_json(connection, status, document);
        json_mut_doc_free(document);
    }
    else
    {
        const char response[] = "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\n"
            "Connection: close\r\nContent-Length: 109\r\n\r\n"
            "{\"error\":{\"message\":\"Response allocation failed.\",\"type\":\"server_error\",\"param\":null,\"code\":\"out_of_memory\"}}";
        rtx_write_all(connection, response, sizeof(response) - 1);
    }
}

static bool rtx_sse_document(RtxOutput *output, json_mut_doc *document)
{
    size_t length = 0;
    char *json = json_mut_write(document, 0, &length);
    if (json == NULL)
    {
        output->failed = true;
        return false;
    }
    char *frame = length > UINT_MAX - 8 ? NULL : realloc(json, length + 8);
    if (frame == NULL)
    {
        free(json);
        output->failed = true;
        return false;
    }
    memmove(frame + 6, frame, length);
    memcpy(frame, "data: ", 6);
    memcpy(frame + 6 + length, "\n\n", 2);
    bool success = mg_send_chunk(output->connection, frame, (unsigned int)(length + 8)) > 0;
    free(frame);
    if (!success)
        output->disconnected = true;
    return success;
}

static bool rtx_add_usage(json_mut_doc *document, json_mut_val *root, const RtxGenerationResult *result)
{
    json_mut_val *usage = json_mut_obj(document);
    json_mut_val *prompt_details = json_mut_obj(document);
    return json_mut_obj_add_val(document, root, "usage", usage) &&
        json_mut_obj_add_uint(document, usage, "prompt_tokens", result->prompt_tokens) &&
        json_mut_obj_add_uint(document, usage, "completion_tokens", result->completion_tokens) &&
        json_mut_obj_add_uint(document, usage, "total_tokens", result->prompt_tokens + result->completion_tokens) &&
        json_mut_obj_add_val(document, usage, "prompt_tokens_details", prompt_details) &&
        json_mut_obj_add_uint(document, prompt_details, "cached_tokens", result->cached_tokens);
}

static bool rtx_add_token_ids(json_mut_doc *document, json_mut_val *object, const char *key, const uint32_t *ids, size_t count)
{
    json_mut_val *tokens = json_mut_arr_with_uint32(document, ids, count);
    return json_mut_obj_add_val(document, object, key, tokens);
}

static json_mut_doc *rtx_output_document(RtxOutput *output, json_mut_val **root, json_mut_val **choices)
{
    json_mut_doc *document = json_mut_doc_new(NULL);
    if (document == NULL)
        return NULL;
    *root = json_mut_obj(document);
    *choices = json_mut_arr(document);
    json_mut_doc_set_root(document, *root);
    if (!json_mut_obj_add_str(document, *root, "id", output->id) ||
        !json_mut_obj_add_str(document, *root, "object", output->chat ?
            (output->stream ? "chat.completion.chunk" : "chat.completion") : "text_completion") ||
        !json_mut_obj_add_uint(document, *root, "created", output->created) ||
        !json_mut_obj_add_str(document, *root, "model", output->server->model_name) ||
        !json_mut_obj_add_val(document, *root, "choices", *choices))
    {
        json_mut_doc_free(document);
        return NULL;
    }
    return document;
}

static bool rtx_stream_choice(RtxOutput *output, const char *bytes, size_t length, bool role, const char *finish)
{
    json_mut_val *root;
    json_mut_val *choices;
    json_mut_doc *document = rtx_output_document(output, &root, &choices);
    if (document == NULL)
    {
        output->failed = true;
        return false;
    }
    json_mut_val *choice = json_mut_obj(document);
    bool success = json_mut_arr_append(choices, choice) && json_mut_obj_add_uint(document, choice, "index", 0) &&
        (finish == NULL ? json_mut_obj_add_null(document, choice, "finish_reason") :
            json_mut_obj_add_str(document, choice, "finish_reason", finish));
    if (output->chat)
    {
        json_mut_val *delta = json_mut_obj(document);
        success = success && json_mut_obj_add_val(document, choice, "delta", delta);
        if (role)
            success = success && json_mut_obj_add_str(document, delta, "role", "assistant");
        if (length != 0)
            success = success && json_mut_obj_add_strn(document, delta, output->reasoning ? "reasoning_content" : "content", bytes, length);
    }
    else
        success = success && json_mut_obj_add_strn(document, choice, "text", bytes, length);
    if (output->return_token_ids)
    {
        if (!output->prompt_ids_sent)
            success = success && rtx_add_token_ids(document, output->chat ? root : choice, "prompt_token_ids",
                output->prompt->ids, output->prompt->count);
        if (output->stream_token_count != 0)
            success = success && rtx_add_token_ids(document, choice, "token_ids", output->stream_tokens, output->stream_token_count);
    }
    if (output->include_usage)
        success = success && json_mut_obj_add_null(document, root, "usage");
    if (!success)
        output->failed = true;
    else
        success = rtx_sse_document(output, document);
    if (success && output->return_token_ids)
    {
        output->prompt_ids_sent = true;
        if (output->stream_token_count != 0)
            output->stream_tokens += output->stream_token_count;
        output->stream_token_count = 0;
    }
    json_mut_doc_free(document);
    return success;
}

static bool rtx_output_flush(RtxOutput *output)
{
    if (output->segment_length == 0 && !(output->stream && output->return_token_ids && output->stream_token_count != 0))
        return true;
    bool success = output->stream ? rtx_stream_choice(output, output->segment, output->segment_length, false, NULL) :
        rtx_text_append(output->chat && output->reasoning ? &output->thought : &output->content,
            output->segment, output->segment_length);
    output->segment_length = 0;
    if (!success && !output->disconnected)
        output->failed = true;
    return success;
}

static bool rtx_output_bytes(RtxOutput *output, const char *bytes, size_t length)
{
    if (length > sizeof(output->segment) - output->segment_length && !rtx_output_flush(output))
        return false;
    memcpy(output->segment + output->segment_length, bytes, length);
    output->segment_length += length;
    return true;
}

static bool rtx_utf8_byte(RtxOutput *output, unsigned char byte)
{
    if (output->utf8_length != 0)
    {
        unsigned char first = output->utf8[0];
        bool valid = byte >= 0x80 && byte <= 0xbf && (output->utf8_length != 1 ||
            !((first == 0xe0 && byte < 0xa0) || (first == 0xed && byte > 0x9f) ||
              (first == 0xf0 && byte < 0x90) || (first == 0xf4 && byte > 0x8f)));
        if (valid)
        {
            output->utf8[output->utf8_length++] = byte;
            if (output->utf8_length != output->utf8_expected)
                return true;
            bool success = rtx_output_bytes(output, (const char *)output->utf8, output->utf8_length);
            output->utf8_length = 0;
            return success;
        }
        output->utf8_length = 0;
        if (!rtx_output_bytes(output, "\xef\xbf\xbd", 3))
            return false;
    }
    if (byte < 0x80)
    {
        char character = (char)byte;
        return rtx_output_bytes(output, &character, 1);
    }
    output->utf8_expected = byte >= 0xc2 && byte <= 0xdf ? 2 : byte >= 0xe0 && byte <= 0xef ? 3 :
        byte >= 0xf0 && byte <= 0xf4 ? 4 : 0;
    if (output->utf8_expected == 0)
        return rtx_output_bytes(output, "\xef\xbf\xbd", 3);
    output->utf8[0] = byte;
    output->utf8_length = 1;
    return true;
}

static bool rtx_output_boundary(RtxOutput *output)
{
    if (output->utf8_length != 0)
    {
        output->utf8_length = 0;
        if (!rtx_output_bytes(output, "\xef\xbf\xbd", 3))
            return false;
    }
    return rtx_output_flush(output);
}

static bool rtx_marker_byte(RtxOutput *output, unsigned char byte)
{
    static const char *const markers[] = {"<|channel>", "<channel|>", "<turn|>", "<eos>", "<|turn>", "<bos>", "<|tool_call>"};
    if (output->terminated)
        return true;
    if (output->tool_region)
        return rtx_text_append(&output->tool_text, (const char *)&byte, 1);
    if (output->channel_header)
    {
        if (byte == '\n')
        {
            output->reasoning = output->channel_length == 7 && memcmp(output->channel, "thought", 7) == 0;
            output->channel_header = false;
            output->channel_length = 0;
        }
        else if (output->channel_length < sizeof(output->channel))
            output->channel[output->channel_length++] = (char)byte;
        else
        {
            output->failed = true;
            return false;
        }
        return true;
    }
    if (output->marker_length == 0 && byte != '<')
        return rtx_utf8_byte(output, byte);

    output->marker[output->marker_length++] = (char)byte;
    while (output->marker_length != 0)
    {
        bool prefix = false;
        for (size_t i = 0; i < sizeof(markers) / sizeof(markers[0]); ++i)
        {
            size_t length = strlen(markers[i]);
            if (output->marker_length > length || memcmp(output->marker, markers[i], output->marker_length) != 0)
                continue;
            prefix = true;
            if (output->marker_length != length)
                continue;
            output->marker_length = 0;
            if (!rtx_output_boundary(output))
                return false;
            if (i == 0)
                output->channel_header = true;
            else if (i == 1)
                output->reasoning = false;
            else if (i == 6)
            {
                output->reasoning = false;
                if (output->tool_mode)
                {
                    output->tool_region = true;
                    return rtx_text_append(&output->tool_text, markers[i], length);
                }
                return rtx_output_bytes(output, markers[i], length);
            }
            else if (i != 5)
                output->terminated = true;
            return true;
        }
        if (prefix)
            return true;
        if (!rtx_utf8_byte(output, (unsigned char)output->marker[0]))
            return false;
        --output->marker_length;
        memmove(output->marker, output->marker + 1, output->marker_length);
    }
    return true;
}

static bool rtx_output_fallback(RtxOutput *output)
{
    if (output->fallback.count == 0)
        return true;

    char *bytes = NULL;
    size_t length = 0;
    bool success = rtx_tokenizer_decode(output->server->tokenizer, output->fallback.ids, output->fallback.count,
        true, &bytes, &length, NULL);
    output->fallback.count = 0;
    if (!success)
        output->failed = true;
    else
        for (size_t i = 0; i < length; ++i)
            if (!rtx_marker_byte(output, (unsigned char)bytes[i]))
            {
                success = false;
                break;
            }
    free(bytes);
    return success;
}

static bool rtx_output_tokens_append(RtxOutput *output, RtxTokens *tokens, size_t *capacity, const uint32_t *ids, size_t count)
{
    if (count > output->fallback_limit - tokens->count)
    {
        output->failed = true;
        return false;
    }
    size_t needed = tokens->count + count;
    if (needed > *capacity)
    {
        size_t grown_capacity = *capacity == 0 ? 16 : *capacity;
        while (grown_capacity < needed)
        {
            if (grown_capacity > output->fallback_limit / 2)
            {
                grown_capacity = output->fallback_limit;
                break;
            }
            grown_capacity *= 2;
        }
        if (grown_capacity > output->fallback_limit)
            grown_capacity = output->fallback_limit;
        size_t bytes;
        if (!rtx_size_mul(grown_capacity, sizeof(uint32_t), &bytes))
        {
            output->failed = true;
            return false;
        }
        uint32_t *grown = realloc(tokens->ids, bytes);
        if (grown == NULL)
        {
            output->failed = true;
            return false;
        }
        tokens->ids = grown;
        *capacity = grown_capacity;
    }
    if (count != 0)
        memcpy(tokens->ids + tokens->count, ids, count * sizeof(uint32_t));
    tokens->count = needed;
    return true;
}

static bool rtx_output_token(RtxOutput *output, uint32_t token)
{
    if (output->terminated)
        return true;
    if (token == 101 && output->channel_header)
    {
        if (!rtx_output_fallback(output))
            return false;
        output->channel_header = false;
        output->channel_length = 0;
        output->reasoning = false;
        return rtx_output_boundary(output);
    }
    const char *bytes;
    size_t length;
    bool special;
    bool fallback;
    if (!rtx_tokenizer_piece(output->server->tokenizer, token, &bytes, &length, &special, &fallback))
    {
        output->failed = true;
        return false;
    }
    if (output->tool_region && (token == 1 || token == 50 || token == 106))
    {
        if (!rtx_output_fallback(output))
            return false;
        output->terminated = true;
        return true;
    }
    if (special && !output->tool_region && token != 48 && token != 49 && token != 52 &&
        !(length == 10 && memcmp(bytes, "<|channel>", 10) == 0) &&
        !(length == 10 && memcmp(bytes, "<channel|>", 10) == 0) &&
        !(length == 7 && memcmp(bytes, "<turn|>", 7) == 0) &&
        !(length == 5 && memcmp(bytes, "<eos>", 5) == 0) &&
        !(length == 7 && memcmp(bytes, "<|turn>", 7) == 0))
        return true;
    if (fallback)
        return rtx_output_tokens_append(output, &output->fallback, &output->fallback_capacity, &token, 1);
    if (!rtx_output_fallback(output))
        return false;
    for (size_t i = 0; i < length; ++i)
        if (!rtx_marker_byte(output, (unsigned char)bytes[i]))
            return false;
    return true;
}

static bool rtx_emit_tokens(const uint32_t *tokens, size_t count, void *user)
{
    RtxOutput *output = user;
    if (rtx_generation_cancelled(output))
        return false;
    if (output->return_token_ids && !output->stream &&
        !rtx_output_tokens_append(output, &output->generated, &output->generated_capacity, tokens, count))
        return false;
    output->stream_tokens = tokens;
    for (size_t i = 0; i < count; ++i)
    {
        if (output->return_token_ids && output->stream)
            ++output->stream_token_count;
        if (!rtx_output_token(output, tokens[i]))
            return false;
    }
    bool success = rtx_output_flush(output);
    output->stream_tokens = NULL;
    return success;
}

static bool rtx_output_finish(RtxOutput *output)
{
    if (!rtx_output_fallback(output))
        return false;
    for (size_t i = 0; i < output->marker_length; ++i)
        if (!rtx_utf8_byte(output, (unsigned char)output->marker[i]))
            return false;
    output->marker_length = 0;
    if (!rtx_output_boundary(output))
        return false;
    if (output->tool_region)
    {
        RtxError error = {0};
        char *content = NULL;
        size_t length = 0;
        output->tool_calls = rtx_tool_calls_parse(output->tool_text.bytes, output->tool_text.length,
            output->tools, &content, &length, &error);
        output->tool_region = false;
        output->reasoning = false;
        if (!output->tool_calls && error.message[0])
        {
            output->failed = true;
            return false;
        }
        if (output->tool_calls && !output->parallel_tool_calls)
        {
            json_mut_val *calls = json_mut_doc_get_root(output->tool_calls);
            size_t count = json_mut_arr_size(calls);
            if (count > 1)
                json_mut_arr_remove_range(calls, 1, count - 1);
        }
        const char *bytes = output->tool_calls ? content : output->tool_text.bytes;
        size_t count = output->tool_calls ? length : output->tool_text.length;
        bool success = true;
        for (size_t i = 0; success && i < count; ++i)
            success = rtx_utf8_byte(output, (unsigned char)bytes[i]);
        free(content);
        if (!success || !rtx_output_boundary(output))
            return false;
    }
    return true;
}

static bool rtx_random_seed(uint64_t *seed)
{
    size_t read_length = 0;
    while (read_length != sizeof(*seed))
    {
        ssize_t count = getrandom((unsigned char *)seed + read_length, sizeof(*seed) - read_length, 0);
        if (count < 0 && errno == EINTR)
            continue;
        if (count <= 0)
            return false;
        read_length += (size_t)count;
    }
    return true;
}

static bool rtx_invalid(RtxInvalid *invalid, const char *param, const char *message)
{
    invalid->param = param;
    invalid->message = message;
    return false;
}

static bool rtx_single_bool(json_val *object, const char *field, bool *value, RtxInvalid *invalid, const char *param)
{
    if (!json_is_obj(object) || json_obj_size(object) > 1)
        return rtx_invalid(invalid, param, "Expected an object containing only the supported boolean option.");
    if (json_obj_size(object) == 0)
        return true;
    json_obj_iter iterator = json_obj_iter_with(object);
    json_val *key = json_obj_iter_next(&iterator);
    json_val *option = json_obj_iter_get_val(key);
    if (!json_equals_str(key, field) || !json_is_bool(option))
        return rtx_invalid(invalid, param, "Expected the supported boolean option.");
    *value = json_get_bool(option);
    return true;
}

static bool rtx_parse_request(json_val *root, RtxOutput *output, RtxGenerationOptions *options, bool *thinking, RtxInvalid *invalid)
{
    static const char *const fields[] = {"model", "prompt", "messages", "max_tokens", "temperature", "top_p", "top_k", "seed", "n",
        "stream", "stream_options", "chat_template_kwargs", "return_token_ids", "store", "tools", "tool_choice", "thinking_token_budget",
        "max_completion_tokens", "parallel_tool_calls"};
    const size_t field_count = sizeof(fields) / sizeof(fields[0]);
    json_val *values[sizeof(fields) / sizeof(fields[0])] = {0};
    if (!json_is_obj(root))
        return rtx_invalid(invalid, NULL, "The request body must be a JSON object.");
    json_obj_iter iterator = json_obj_iter_with(root);
    json_val *key;
    while ((key = json_obj_iter_next(&iterator)) != NULL)
    {
        size_t index = 0;
        while (index < field_count && !json_equals_str(key, fields[index]))
            ++index;
        if (index == field_count)
            return rtx_invalid(invalid, json_get_str(key), "Unsupported request field.");
        if (values[index] != NULL)
            return rtx_invalid(invalid, fields[index], "Duplicate request field.");
        values[index] = json_obj_iter_get_val(key);
    }
    if (!json_equals_str(values[0], output->server->model_name))
        return rtx_invalid(invalid, "model", "The model must exactly match the configured model name returned by /v1/models.");
    if (output->chat ? values[1] != NULL : values[2] != NULL)
        return rtx_invalid(invalid, output->chat ? "prompt" : "messages", "This field is not supported by this endpoint.");
    if (!output->chat && !json_is_str(values[1]))
        return rtx_invalid(invalid, "prompt", "The prompt must be a UTF-8 string.");
    if (output->chat && !json_is_arr(values[2]))
        return rtx_invalid(invalid, "messages", "Messages must be an array.");
    *options = (RtxGenerationOptions){.max_tokens = RTX_HTTP_DEFAULT_OUTPUT, .temperature = 1.0f, .top_p = 0.95f, .top_k = 64};
    if (values[17] != NULL && !output->chat)
        return rtx_invalid(invalid, "max_completion_tokens", "max_completion_tokens is supported only for chat completions.");
    if (values[17] != NULL && values[3] != NULL)
        return rtx_invalid(invalid, "max_completion_tokens", "Specify either max_tokens or max_completion_tokens.");
    json_val *limit = values[17] != NULL ? values[17] : values[3];
    if (limit != NULL)
    {
        output->token_limit_param = values[17] != NULL ? "max_completion_tokens" : "max_tokens";
        if (!json_is_uint(limit) || json_get_uint(limit) < RTX_HTTP_MIN_EXPLICIT_OUTPUT || json_get_uint(limit) > RTX_HTTP_CONTEXT_TOKENS)
            return rtx_invalid(invalid, output->token_limit_param, "The output limit must be an integer between 64 and 262144.");
        options->max_tokens = (size_t)json_get_uint(limit);
    }
    if (values[4] != NULL)
    {
        double value;
        if (!rtx_tool_number(values[4], &value, NULL) || !isfinite(value) || value < 0 || value > FLT_MAX)
            return rtx_invalid(invalid, "temperature", "temperature must be a finite nonnegative number representable as a float.");
        options->temperature = (float)value;
    }
    if (values[5] != NULL)
    {
        double value = json_get_num(values[5]);
        if (!json_is_num(values[5]) || !isfinite(value) || value <= 0 || value > 1 || (float)value == 0)
            return rtx_invalid(invalid, "top_p", "top_p must be greater than 0 and no greater than 1.");
        options->top_p = (float)value;
    }
    if (values[6] != NULL)
    {
        bool positive = json_is_uint(values[6]) && json_get_uint(values[6]) > 0 && json_get_uint(values[6]) <= INT_MAX;
        if (!positive && !(json_is_sint(values[6]) && json_get_sint(values[6]) == -1))
            return rtx_invalid(invalid, "top_k", "top_k must be -1 or a positive integer no greater than 2147483647.");
        options->top_k = positive ? (int)json_get_uint(values[6]) : -1;
    }
    if (values[7] != NULL)
    {
        if (!json_is_uint(values[7]))
            return rtx_invalid(invalid, "seed", "seed must be a nonnegative 64-bit integer.");
        options->seed = json_get_uint(values[7]);
    }
    if (values[8] != NULL && (!json_is_uint(values[8]) || json_get_uint(values[8]) != 1))
        return rtx_invalid(invalid, "n", "Only n=1 is supported.");
    if (values[9] != NULL)
    {
        if (!json_is_bool(values[9]))
            return rtx_invalid(invalid, "stream", "stream must be a boolean.");
        output->stream = json_get_bool(values[9]);
    }
    if (values[10] != NULL && (!output->stream ||
        !rtx_single_bool(values[10], "include_usage", &output->include_usage, invalid, "stream_options")))
        return invalid->message != NULL ? false : rtx_invalid(invalid, "stream_options", "stream_options requires stream=true.");
    if (values[11] != NULL && (!output->chat ||
        !rtx_single_bool(values[11], "enable_thinking", thinking, invalid, "chat_template_kwargs")))
        return invalid->message != NULL ? false : rtx_invalid(invalid, "chat_template_kwargs", "chat_template_kwargs is supported only for chat completions.");
    if (values[12] != NULL)
    {
        if (!json_is_bool(values[12]))
            return rtx_invalid(invalid, "return_token_ids", "return_token_ids must be a boolean.");
        output->return_token_ids = json_get_bool(values[12]);
    }
    if (values[13] != NULL && (!json_is_bool(values[13]) || json_get_bool(values[13])))
        return rtx_invalid(invalid, "store", "Only store=false is supported; this server does not store completions.");
    if (values[14] != NULL && (!output->chat || !json_is_arr(values[14]) || !json_arr_size(values[14])))
        return rtx_invalid(invalid, "tools", "tools requires chat completions and a nonempty array of function tools.");
    output->tools = values[14];
    output->tool_mode = output->chat && json_arr_size(output->tools) != 0;
    if (values[15] != NULL)
    {
        if (!output->chat || (!json_equals_str(values[15], "auto") && !json_equals_str(values[15], "none")))
            return rtx_invalid(invalid, "tool_choice", "Only tool_choice=auto or none is supported; required and named choices are unsupported.");
        if (json_equals_str(values[15], "auto") && !output->tool_mode)
            return rtx_invalid(invalid, "tool_choice", "tool_choice=auto requires function tools.");
        output->tool_mode = json_equals_str(values[15], "auto");
    }
    if (output->tools && !output->tool_mode)
    {
        RtxError error = {0};
        if (!rtx_chat_validate_tools(output->tools, &error))
            return rtx_invalid(invalid, "tools", "tools must contain valid function definitions and parameter schemas, including when tool_choice=none.");
    }
    if (values[18] != NULL && (!output->chat || !json_is_bool(values[18])))
        return rtx_invalid(invalid, "parallel_tool_calls", "parallel_tool_calls requires chat completions and a boolean value.");
    output->parallel_tool_calls = values[18] == NULL || json_get_bool(values[18]);
    if (values[16] != NULL && !json_is_null(values[16]))
    {
        if (json_is_uint(values[16]) || (json_is_sint(values[16]) && json_get_sint(values[16]) >= 0))
        {
            uint64_t budget = json_is_uint(values[16]) ? json_get_uint(values[16]) : (uint64_t)json_get_sint(values[16]);
            options->thinking_token_budget_set = true;
            options->thinking_token_budget = budget > INT32_MAX ? INT32_MAX : (uint32_t)budget;
        }
        else if (json_is_raw(values[16]))
        {
            const char *raw = json_get_raw(values[16]);
            size_t length = json_get_len(values[16]);
            for (size_t i = 0; i < length; ++i)
                if (raw[i] < '0' || raw[i] > '9')
                    return rtx_invalid(invalid, "thinking_token_budget", "thinking_token_budget must be null, -1 or a nonnegative integer; values above 2147483647 are clamped.");
            options->thinking_token_budget_set = true;
            options->thinking_token_budget = INT32_MAX;
        }
        else if (!json_is_sint(values[16]) || json_get_sint(values[16]) != -1)
            return rtx_invalid(invalid, "thinking_token_budget", "thinking_token_budget must be null, -1 or a nonnegative integer; values above 2147483647 are clamped.");
    }
    return true;
}

static bool rtx_request_output_limit(size_t prompt_tokens, const char *prompt_param, const char *limit_param,
    RtxGenerationOptions *options, RtxInvalid *invalid)
{
    if (prompt_tokens == 0 || prompt_tokens > RTX_HTTP_CONTEXT_TOKENS)
        return rtx_invalid(invalid, prompt_param, "The formatted input must contain between 1 and 262144 tokens.");
    size_t remaining = RTX_HTTP_CONTEXT_TOKENS - prompt_tokens;
    if (limit_param != NULL)
    {
        if (options->max_tokens > remaining)
            return rtx_invalid(invalid, limit_param, "The formatted input plus the requested output limit exceed the 262144-token context.");
    }
    else
    {
        if (remaining < RTX_HTTP_MIN_DEFAULT_OUTPUT)
            return rtx_invalid(invalid, prompt_param, "The formatted input leaves fewer than 16384 output tokens. Shorten the input or specify a fitting output limit of at least 64.");
        if (options->max_tokens > remaining)
            options->max_tokens = remaining;
    }
    return true;
}

static int rtx_server_acquire_slot(struct mg_connection *connection, atomic_uint *slots, unsigned limit, bool waiting_for_body)
{
    unsigned active = atomic_load_explicit(slots, memory_order_relaxed);
    for (;;)
    {
        while (active < limit)
            if (atomic_compare_exchange_weak_explicit(slots, &active, active + 1, memory_order_relaxed, memory_order_relaxed))
                return 200;
        if (atomic_load(&rtx_server_stopping))
            return 503;
        if (waiting_for_body)
        {
            enum mg_body_read_state state = mg_get_body_read_state(connection);
            if (state != MG_BODY_READ_OPEN)
                return state == MG_BODY_READ_TRUNCATED ? 400 : 499;
        }
        else if (mg_connection_is_aborted(connection))
            return 499;
        struct timespec pause = {.tv_nsec = 5000000};
        nanosleep(&pause, NULL);
        active = atomic_load_explicit(slots, memory_order_relaxed);
    }
}

bool rtx_image_preparation_acquire(RtxServer *server, struct mg_connection *connection)
{
    return rtx_server_acquire_slot(connection, &server->image_preparations, 2, false) == 200;
}

void rtx_image_preparation_release(RtxServer *server)
{
    atomic_fetch_sub_explicit(&server->image_preparations, 1, memory_order_relaxed);
}

int rtx_image_preparation_status(const RtxError *error)
{
    return error->http_status == 413 || error->http_status == 422 || error->http_status == 500 || error->http_status == 503 ?
        error->http_status : 400;
}

void rtx_request_body_free(RtxServer *server, RtxRequestBody *body)
{
    if (body->bytes != NULL)
        munmap(body->bytes, body->allocation);
    if (body->large)
        atomic_fetch_sub_explicit(&server->large_bodies, 1, memory_order_relaxed);
    *body = (RtxRequestBody){0};
}

static bool rtx_request_body_resize(RtxRequestBody *body, size_t capacity)
{
    /* Remapping a growing chunked upload keeps one copy of its payload. */
    void *bytes = body->bytes == NULL ? mmap(NULL, capacity, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) :
        mremap(body->bytes, body->allocation, capacity, MREMAP_MAYMOVE);
    if (bytes == MAP_FAILED)
        return false;
    body->bytes = bytes;
    body->allocation = capacity;
    return true;
}

int rtx_read_json_body(RtxServer *server, struct mg_connection *connection, bool allow_images, RtxRequestBody *body)
{
    *body = (RtxRequestBody){0};
    long long length = mg_get_request_info(connection)->content_length;
    size_t limit = allow_images ? RTX_HTTP_MULTIMODAL_BYTES : RTX_HTTP_NONIMAGE_BYTES;
    const char *too_large = allow_images ? "The request body exceeds the multimodal upload limit." : "The request body exceeds 32 MiB.";
    if (length > (long long)limit)
    {
        rtx_send_error(connection, 413, too_large, NULL, "request_too_large");
        return 413;
    }
    if (length == 0)
        return 200;

    uint64_t started = rtx_request_log_now_us(), waiting = started;
    bool receiving = false;
    int status = 200;
    if (length > RTX_HTTP_NONIMAGE_BYTES)
    {
        status = rtx_server_acquire_slot(connection, &server->large_bodies, 4, true);
        if (status != 200)
            goto finish;
        body->large = true;
    }
    status = rtx_server_acquire_slot(connection, &server->body_receivers, 2, true);
    if (status != 200)
        goto finish;
    receiving = true;
    body->wait_us = rtx_request_log_now_us() - waiting;
    waiting = 0;
    mg_set_body_limit(connection, limit);
    if (!rtx_request_body_resize(body, length > 0 ? (size_t)length + 1 : 65536))
    {
        status = 500;
        goto finish;
    }

    for (;;)
    {
        if (length >= 0 && body->length == (size_t)length)
            break;
        if (atomic_load(&rtx_server_stopping))
        {
            status = 503;
            break;
        }
        size_t body_limit = body->large ? limit : RTX_HTTP_NONIMAGE_BYTES;
        bool boundary = length < 0 && body->length == body_limit;
        if (!boundary && body->length + 1 == body->allocation)
        {
            size_t capacity = body->allocation * 2;
            if (!rtx_request_body_resize(body, capacity > body_limit ? body_limit + 1 : capacity))
            {
                status = 500;
                break;
            }
        }
        char next;
        errno = 0;
        int count = mg_read(connection, boundary ? &next : body->bytes + body->length,
            boundary ? 1 : body->allocation - body->length - 1);
        if (count <= 0)
        {
            if (count < 0)
                status = errno == EFBIG ? 413 : errno == ETIMEDOUT ? 408 : errno == ECONNRESET ? 499 : 400;
            else if (length >= 0)
                status = 400;
            break;
        }
        if (boundary)
        {
            if (body->length == limit)
            {
                status = 413;
                break;
            }
            /* A receiver paused by the retention limit leaves reception capacity for small requests. */
            waiting = rtx_request_log_now_us();
            atomic_fetch_sub_explicit(&server->body_receivers, 1, memory_order_relaxed);
            receiving = false;
            status = rtx_server_acquire_slot(connection, &server->large_bodies, 4, true);
            if (status != 200)
                break;
            body->large = true;
            status = rtx_server_acquire_slot(connection, &server->body_receivers, 2, true);
            if (status != 200)
                break;
            receiving = true;
            body->wait_us += rtx_request_log_now_us() - waiting;
            waiting = 0;
            if (!rtx_request_body_resize(body, 2 * body->allocation))
            {
                status = 500;
                break;
            }
            body->bytes[body->length] = next;
        }
        body->length += (size_t)count;
    }
    body->bytes[body->length] = '\0';
finish:
    if (receiving)
        atomic_fetch_sub_explicit(&server->body_receivers, 1, memory_order_relaxed);
    uint64_t finished = rtx_request_log_now_us();
    uint64_t wait_us = body->wait_us + (waiting != 0 ? finished - waiting : 0);
    if (status != 200)
        rtx_request_body_free(server, body);
    body->wait_us = wait_us;
    body->receive_us = finished - started - wait_us;

    if (status == 413)
        rtx_send_error(connection, status, too_large, NULL, "request_too_large");
    else if (status == 408)
        rtx_send_error(connection, status, "The request body upload timed out.", NULL, "request_timeout");
    else if (status == 400)
        rtx_send_error(connection, status, "The request body could not be read completely.", NULL, "invalid_body");
    else if (status == 503)
        rtx_server_reject_shutdown(connection);
    else if (status == 500)
        rtx_send_error(connection, status, "Request allocation failed.", NULL, "out_of_memory");
    return status;
}

json_doc *rtx_parse_json_body(const RtxRequestBody *body, json_read_err *error)
{
    return json_read_inplace_bounded(body->bytes, body->length, JSON_READ_BIGNUM_AS_RAW, 64 * 1024 * 1024, error);
}

bool rtx_request_body_nonimage_fits(const RtxRequestBody *body, size_t image_bytes)
{
    return body->length <= RTX_HTTP_NONIMAGE_BYTES ||
        (image_bytes <= body->length && body->length - image_bytes <= RTX_HTTP_NONIMAGE_BYTES);
}

size_t rtx_chat_image_payload_bytes(const json_val *messages)
{
    static const char *const prefixes[] = {"data:image/jpeg;base64,", "data:image/png;base64,", "data:image/webp;base64,"};
    size_t bytes = 0;
    for (size_t i = 0; i < json_arr_size(messages); ++i)
    {
        json_val *message = json_arr_get(messages, i);
        if (!json_equals_str(json_obj_get(message, "role"), "user"))
            continue;
        json_val *parts = json_obj_get(message, "content");
        for (size_t j = 0; j < json_arr_size(parts); ++j)
        {
            json_val *part = json_arr_get(parts, j);
            if (!json_equals_str(json_obj_get(part, "type"), "image_url"))
                continue;
            json_val *url = json_obj_get(json_obj_get(part, "image_url"), "url");
            const char *text = json_get_str(url);
            size_t length = json_get_len(url);
            for (size_t k = 0; text && k < sizeof(prefixes) / sizeof(*prefixes); ++k)
            {
                size_t prefix = strlen(prefixes[k]);
                if (length > prefix && strncasecmp(text, prefixes[k], prefix) == 0)
                {
                    if (length - prefix <= RTX_HTTP_IMAGE_B64_BYTES)
                        bytes += length - prefix;
                    break;
                }
            }
        }
    }
    return bytes;
}

static const char *rtx_output_reason(const RtxOutput *output, const RtxGenerationResult *result)
{
    return output->tool_calls && strcmp(result->finish_reason, "stop") == 0 ? "tool_calls" : result->finish_reason;
}

static json_mut_val *rtx_tool_call(RtxOutput *output, json_mut_doc *document, json_mut_val *source, size_t index, bool streaming)
{
    json_mut_val *call = json_mut_val_mut_copy(document, source);
    char id[128];
    int length = snprintf(id, sizeof(id), "call-%s-%zu", output->id, index);
    if (!call || length <= 0 || (size_t)length >= sizeof(id) ||
        !json_mut_obj_add_strncpy(document, call, "id", id, (size_t)length) ||
        (streaming && !json_mut_obj_add_uint(document, call, "index", index)))
        return NULL;
    return call;
}

static bool rtx_stream_tool_calls(RtxOutput *output)
{
    if (!output->tool_calls)
        return true;
    json_mut_val *calls = json_mut_doc_get_root(output->tool_calls);
    size_t i;
    size_t count;
    json_mut_val *source;
    json_mut_arr_foreach(calls, i, count, source)
    {
        json_mut_val *root;
        json_mut_val *choices;
        json_mut_doc *document = rtx_output_document(output, &root, &choices);
        if (!document)
            return false;
        json_mut_val *choice = json_mut_obj(document);
        json_mut_val *delta = json_mut_obj(document);
        json_mut_val *array = json_mut_arr(document);
        json_mut_val *call = rtx_tool_call(output, document, source, i, true);
        bool success = call && json_mut_arr_append(choices, choice) && json_mut_obj_add_uint(document, choice, "index", 0) &&
            json_mut_obj_add_null(document, choice, "finish_reason") && json_mut_obj_add_val(document, choice, "delta", delta) &&
            json_mut_obj_add_val(document, delta, "tool_calls", array) && json_mut_arr_append(array, call) &&
            (!output->include_usage || json_mut_obj_add_null(document, root, "usage"));
        if (success)
            success = rtx_sse_document(output, document);
        json_mut_doc_free(document);
        if (!success)
        {
            output->failed = !output->disconnected;
            return false;
        }
    }
    return true;
}

static bool rtx_nonstream_response(RtxOutput *output, const RtxGenerationResult *result)
{
    json_mut_val *root;
    json_mut_val *choices;
    json_mut_doc *document = rtx_output_document(output, &root, &choices);
    if (document == NULL)
        return false;
    json_mut_val *choice = json_mut_obj(document);
    bool success = json_mut_arr_append(choices, choice) && json_mut_obj_add_uint(document, choice, "index", 0) &&
        json_mut_obj_add_str(document, choice, "finish_reason", rtx_output_reason(output, result)) && rtx_add_usage(document, root, result);
    if (output->chat)
    {
        json_mut_val *message = json_mut_obj(document);
        success = success && json_mut_obj_add_val(document, choice, "message", message) &&
            json_mut_obj_add_str(document, message, "role", "assistant") &&
            (output->tool_calls && !output->content.length ? json_mut_obj_add_null(document, message, "content") :
                json_mut_obj_add_strn(document, message, "content", output->content.bytes == NULL ? "" : output->content.bytes, output->content.length));
        if (output->tool_calls)
        {
            json_mut_val *calls = json_mut_arr(document);
            success = success && json_mut_obj_add_val(document, message, "tool_calls", calls);
            size_t i;
            size_t count;
            json_mut_val *source;
            json_mut_arr_foreach(json_mut_doc_get_root(output->tool_calls), i, count, source)
            {
                json_mut_val *call = rtx_tool_call(output, document, source, i, false);
                success = success && call && json_mut_arr_append(calls, call);
            }
        }
        if (output->thought.length != 0)
            success = success && json_mut_obj_add_strn(document, message, "reasoning_content", output->thought.bytes, output->thought.length);
    }
    else
        success = success && json_mut_obj_add_strn(document, choice, "text", output->content.bytes == NULL ? "" : output->content.bytes,
            output->content.length);
    if (output->return_token_ids)
        success = success && rtx_add_token_ids(document, output->chat ? root : choice, "prompt_token_ids",
            output->prompt->ids, output->prompt->count) &&
            rtx_add_token_ids(document, choice, "token_ids", output->generated.ids, output->generated.count);
    if (success)
    {
        success = rtx_send_json(output->connection, 200, document);
        output->disconnected = !success;
    }
    json_mut_doc_free(document);
    return success;
}

static void rtx_stream_finish(RtxOutput *output, const RtxGenerationResult *result, const RtxError *error, bool success)
{
    if (output->disconnected)
        return;
    if (success)
    {
        if (!rtx_stream_tool_calls(output) || !rtx_stream_choice(output, "", 0, false, rtx_output_reason(output, result)))
            return;
        if (output->include_usage)
        {
            json_mut_val *root;
            json_mut_val *choices;
            json_mut_doc *document = rtx_output_document(output, &root, &choices);
            if (document == NULL || !rtx_add_usage(document, root, result))
            {
                json_mut_doc_free(document);
                output->failed = true;
                return;
            }
            bool sent = rtx_sse_document(output, document);
            json_mut_doc_free(document);
            if (!sent)
                return;
        }
    }
    else
    {
        const char *message = output->failed ? "Generation output could not be decoded or allocated." : error->message;
        json_mut_doc *document = rtx_error_document(message, "server_error", NULL, "generation_failed");
        if (document == NULL)
            return;
        bool sent = rtx_sse_document(output, document);
        json_mut_doc_free(document);
        if (!sent)
            return;
    }
    if (mg_send_chunk(output->connection, "data: [DONE]\n\n", 14) > 0)
        mg_send_chunk(output->connection, "", 0);
}

static int rtx_generate_request(RtxServer *server, struct mg_connection *connection, bool chat)
{
    int status = rtx_server_admit(connection, &server->active, false);
    if (status != 200)
        return status;
    RtxStatusRequest status_request;
    rtx_status_request_begin(&status_request, server->status);
    RtxRequestLog log = {0};
    if (server->sessions)
        log.origin_us = rtx_request_log_now_us();
    RtxRequestBody body = {0};
    char *rendered = NULL;
    size_t start_prefix_bytes = 0;
    uint32_t start_prefix_tokens = 0;
    RtxByteSpan *spans = NULL;
    size_t span_count = 0;
    RtxChatImage *images = NULL;
    size_t image_count = 0;
    RtxImage *image_data = NULL;
    RtxGenerationImage *generation_images = NULL;
    uint32_t *image_tokens = NULL;
    bool image_preparing = false;
    json_doc *document = NULL;
    json_mut_doc *tools_document = NULL;
    RtxTokens prompt = {0};
    RtxTokenPins assistant_pins = {0};
    RtxOutput output = {.server = server, .connection = connection, .chat = chat};
    output.created = (uint64_t)time(NULL);
    uint64_t number = atomic_fetch_add_explicit(&server->requests, 1, memory_order_relaxed);
    snprintf(output.id, sizeof(output.id), "%s-%" PRIx64 "-%lx-%" PRIx64, chat ? "chatcmpl" : "cmpl", output.created,
        (unsigned long)getpid(), number);
    RtxError error = {0};
    status = rtx_read_json_body(server, connection, chat, &body);
    if (status != 200)
        goto done;
    status = 400;
    json_read_err parse_error;
    document = rtx_parse_json_body(&body, &parse_error);
    if (document == NULL)
    {
        if (parse_error.code == JSON_READ_ERROR_MEMORY_ALLOCATION)
        {
            status = 500;
            rtx_send_error(connection, status, "Could not allocate the request's JSON document.", NULL, "out_of_memory");
        }
        else if (parse_error.code == JSON_READ_ERROR_MEMORY_LIMIT)
        {
            status = 413;
            rtx_send_error(connection, status, "The request's JSON structure is too large.", NULL, "request_too_large");
        }
        else
            rtx_send_error(connection, status, "The request body must contain valid UTF-8 JSON.", NULL, "invalid_json");
        goto done;
    }
    json_val *root = json_doc_get_root(document);
    if (!rtx_request_body_nonimage_fits(&body, 0) &&
        !rtx_request_body_nonimage_fits(&body, rtx_chat_image_payload_bytes(json_obj_get(root, "messages"))))
    {
        status = 413;
        rtx_send_error(connection, status, "The request body outside its inline image data exceeds 32 MiB.", NULL, "request_too_large");
        goto done;
    }
    RtxGenerationOptions options;
    RtxInvalid invalid = {0};
    bool thinking = false;
    if (!rtx_parse_request(root, &output, &options, &thinking, &invalid))
    {
        rtx_send_error(connection, 400, invalid.message, invalid.param, "invalid_parameter");
        goto done;
    }
    options.status_request = &status_request;
    if (json_obj_get(root, "seed") == NULL && !rtx_random_seed(&options.seed))
    {
        status = 500;
        rtx_send_error(connection, status, "Operating-system randomness is unavailable.", NULL, "randomness_unavailable");
        goto done;
    }
    if (output.stream && strcmp(mg_get_request_info(connection)->http_version, "1.1") != 0)
    {
        rtx_send_error(connection, 400, "Streaming responses require HTTP/1.1.", "stream", "invalid_parameter");
        goto done;
    }
    const char *text;
    size_t text_length;
    const char *prompt_param = chat ? "messages" : "prompt";
    if (chat)
    {
        bool retain = rtx_engine_assistant_pins(server->engine);
        if (!rtx_chat_render_multimodal_prefix(json_obj_get(root, "messages"), output.tool_mode ? output.tools : NULL,
            thinking, &rendered, &text_length, retain ? &spans : NULL, retain ? &span_count : NULL, &images, &image_count,
            server->sessions != NULL ? &start_prefix_bytes : NULL, &error))
        {
            rtx_send_error(connection, 400, error.message, "messages", "invalid_messages");
            goto done;
        }
        text = rendered;
        output.reasoning = text_length >= 18 && !memcmp(text + text_length - 18, "<|channel>thought\n", 18);
    }
    else
    {
        json_val *value = json_obj_get(root, "prompt");
        text = json_get_str(value);
        text_length = json_get_len(value);
    }
    if (image_count > RTX_IMAGE_MAX_COUNT)
    {
        rtx_send_error(connection, status, "A request may contain at most 32 images.", prompt_param, "invalid_image");
        goto done;
    }
    if (image_count != 0)
    {
        image_data = calloc(image_count, sizeof(*image_data));
        generation_images = calloc(image_count, sizeof(*generation_images));
        image_tokens = calloc(2 * image_count, sizeof(*image_tokens));
        if (!image_data || !generation_images || !image_tokens)
        {
            status = 500;
            rtx_send_error(connection, status, "Could not initialize image preparation.", prompt_param, "image_preparation_failed");
            goto done;
        }
        image_preparing = rtx_image_preparation_acquire(server, connection);
        if (!image_preparing)
        {
            status = rtx_generation_cancelled(&output) ? 499 : rtx_server_reject_shutdown(connection);
            goto done;
        }
        for (size_t i = 0; i < image_count; ++i)
        {
            if (rtx_generation_cancelled(&output))
                goto done;
            error = (RtxError){0};
            if (!rtx_engine_prepare_image(server->engine, images[i].url, images[i].url_length, &image_data[i], &error))
            {
                if (!rtx_generation_cancelled(&output))
                {
                    status = rtx_image_preparation_status(&error);
                    rtx_send_error(connection, status, error.message, prompt_param, status == 413 ? "request_too_large" : status == 422 ? "image_preparation_timeout" :
                        status >= 500 ? "image_preparation_failed" : "invalid_image");
                }
                goto done;
            }
            image_tokens[i] = (uint32_t)image_data[i].token_count;
        }
        rtx_image_preparation_release(server);
        image_preparing = false;
    }
    if (!(chat ? rtx_chat_tokenize_images_prefix(server->tokenizer, text, text_length, spans, span_count, images, image_count,
        image_tokens, image_count ? image_tokens + image_count : NULL, &prompt, &assistant_pins, start_prefix_bytes, &start_prefix_tokens, &error) :
        rtx_tokenizer_encode_pinned(server->tokenizer, text, text_length, NULL, 0, &prompt, &assistant_pins, &error)))
    {
        rtx_send_error(connection, 400, error.message, prompt_param, "tokenization_failed");
        goto done;
    }
    if (!rtx_request_output_limit(prompt.count, prompt_param, output.token_limit_param, &options, &invalid))
    {
        rtx_send_error(connection, 400, invalid.message, invalid.param, "context_length_exceeded");
        goto done;
    }
    for (size_t i = 0; i < image_count; ++i)
        generation_images[i] = (RtxGenerationImage){.start = image_tokens[image_count + i], .count = image_tokens[i], .image = &image_data[i]};
    options.images = generation_images;
    options.image_count = image_count;
    options.cancelled = rtx_generation_cancelled;
    options.cancel_user = &output;
    output.fallback_limit = options.max_tokens;
    output.prompt = &prompt;
    options.assistant_pins = assistant_pins.indices;
    options.assistant_pin_count = assistant_pins.count;
    if (output.tool_mode)
    {
        tools_document = json_mut_doc_new(NULL);
        output.tools = json_val_mut_copy(tools_document, output.tools);
        if (output.tools == NULL)
        {
            status = 500;
            rtx_send_error(connection, status, "Could not retain the tool definitions.", "tools", "out_of_memory");
            goto done;
        }
    }
    else
        output.tools = NULL;
    free(images);
    images = NULL;
    free(spans);
    spans = NULL;
    free(rendered);
    rendered = NULL;
    json_doc_free(document);
    document = NULL;
    rtx_request_body_free(server, &body);
    if (server->sessions)
    {
        options.log = &log;
        rtx_request_log_add(&log, (RtxRequestAction){.kind = RTX_REQUEST_PREPARE, .start_us = log.origin_us,
            .end_us = rtx_request_log_now_us(), .tokens = (uint32_t)prompt.count});
    }
    if (!rtx_engine_ready(server->engine))
    {
        status = 503;
        rtx_send_error(connection, status, "The inference engine is not ready.", NULL, "engine_unavailable");
        goto done;
    }
    if (rtx_generation_cancelled(&output))
        goto done;
    if (output.stream)
    {
        const char header[] = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\nX-Accel-Buffering: no\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        status = 200;
        if (!rtx_write_all(connection, header, sizeof(header) - 1) || (chat && !rtx_stream_choice(&output, "", 0, true, NULL)))
            goto done;
    }
    RtxPrefixLease *prefix = chat ? rtx_start_prefix_acquire(server->sessions, &prompt, start_prefix_tokens, &options) : NULL;
    if (chat && rtx_generation_cancelled(&output))
    {
        rtx_prefix_release(prefix, false);
        goto done;
    }
    RtxGenerationResult result = {0};
    bool success = rtx_engine_generate(server->engine, prompt.ids, prompt.count, &options, rtx_emit_tokens, &output, &result, &error);
    rtx_start_prefix_release(prefix, &options, &result);
    bool cancelled = rtx_generation_cancelled(&output);
    success = success && !cancelled && rtx_output_finish(&output);
    if (output.stream)
        rtx_stream_finish(&output, &result, &error, success);
    else if (success)
    {
        if (!rtx_nonstream_response(&output, &result) && !output.disconnected)
            rtx_send_error(connection, 500, "The response could not be allocated or sent.", NULL, "response_failed");
    }
    else if (!output.disconnected)
        rtx_send_error(connection, 500, output.failed ? "Generation output could not be decoded or allocated." : error.message,
            NULL, "generation_failed");
    status = output.stream || success ? 200 : 500;
done:
    if (image_preparing)
        rtx_image_preparation_release(server);
    free(output.content.bytes);
    free(output.thought.bytes);
    free(output.tool_text.bytes);
    json_mut_doc_free(output.tool_calls);
    json_mut_doc_free(tools_document);
    rtx_tokens_free(&output.fallback);
    rtx_tokens_free(&output.generated);
    rtx_tokens_free(&prompt);
    rtx_token_pins_free(&assistant_pins);
    if (image_data != NULL)
        for (size_t i = 0; i < image_count; ++i)
            rtx_image_free(&image_data[i]);
    free(image_tokens);
    free(generation_images);
    free(image_data);
    free(images);
    free(spans);
    free(rendered);
    json_doc_free(document);
    rtx_request_body_free(server, &body);
    if (server->sessions)
    {
        json_mut_doc *trace = json_mut_doc_new(NULL);
        json_mut_val *actions = trace ? rtx_request_log_json(&log, trace) : NULL;
        char *encoded = actions ? json_mut_val_write(actions, 0, NULL) : NULL;
        printf("inference request=%s origin_us=%" PRIu64 " status=%d log=%s\n", output.id, log.origin_us,
            output.disconnected ? 499 : status, encoded ? encoded : "[]");
        free(encoded);
        json_mut_doc_free(trace);
        rtx_request_log_close(&log);
    }
    rtx_status_request_end(&status_request);
    atomic_fetch_sub(&server->active, 1);
    return status;
}

static int rtx_request(struct mg_connection *connection)
{
    const struct mg_request_info *request = mg_get_request_info(connection);
    RtxServer *server = request->user_data;
    const char *path = request->local_uri;
    if (path == NULL)
        path = request->request_uri;
    bool health = strcmp(path, "/health") == 0;
    bool status_query = strcmp(path, "/status") == 0;
    if (atomic_load(&rtx_server_stopping) && !health && !status_query)
        return rtx_server_reject_shutdown(connection);
    if (server->sessions && (strcmp(path, "/inference") == 0 || strncmp(path, "/inference/", 11) == 0 ||
        strncmp(path, "/saveCheckpoint/", 16) == 0))
        return rtx_native_request(server, connection, path);
    bool models = strcmp(path, "/v1/models") == 0;
    bool completion = strcmp(path, "/v1/completions") == 0;
    bool chat = strcmp(path, "/v1/chat/completions") == 0;
    if (!health && !status_query && !models && !completion && !chat)
    {
        rtx_send_error(connection, 404, "Unknown endpoint.", NULL, "not_found");
        return 404;
    }
    if (strcmp(request->request_method, health || status_query || models ? "GET" : "POST") != 0)
    {
        rtx_send_error(connection, 405, "This HTTP method is not supported by this endpoint.", NULL, "method_not_allowed");
        return 405;
    }
    if (completion || chat)
        return rtx_generate_request(server, connection, chat);

    json_mut_doc *document = json_mut_doc_new(NULL);
    if (document == NULL)
    {
        rtx_send_error(connection, 500, "Response allocation failed.", NULL, "out_of_memory");
        return 500;
    }
    json_mut_val *root = json_mut_obj(document);
    json_mut_doc_set_root(document, root);
    int status = 200;
    bool success;
    if (health)
    {
        bool ready = rtx_engine_ready(server->engine) && !atomic_load(&rtx_server_stopping);
        status = ready ? 200 : 503;
        success = json_mut_obj_add_str(document, root, "status", ready ? "ok" : "unavailable");
    }
    else if (status_query)
    {
        json_mut_val *stats = rtx_status_stats_json(server->status, document);
        const char *state = atomic_load(&rtx_server_stopping) ? "shutting down" : "ready";
        success = stats != NULL && json_mut_obj_add_str(document, root, "state", state) &&
            json_mut_obj_add_val(document, root, "stats", stats);
    }
    else
    {
        json_mut_val *data = json_mut_arr(document);
        json_mut_val *model = json_mut_obj(document);
        success = json_mut_obj_add_str(document, root, "object", "list") &&
            json_mut_obj_add_val(document, root, "data", data) && json_mut_arr_append(data, model) &&
            json_mut_obj_add_str(document, model, "id", server->model_name) &&
            json_mut_obj_add_str(document, model, "object", "model") &&
            json_mut_obj_add_uint(document, model, "created", 0) &&
            json_mut_obj_add_str(document, model, "owned_by", "local");
    }
    if (success)
        rtx_send_json(connection, status, document);
    else
    {
        status = 500;
        rtx_send_error(connection, status, "Response allocation failed.", NULL, "out_of_memory");
    }
    json_mut_doc_free(document);
    return status;
}

int rtx_server_run_database(RtxEngine *engine, const char *checkpoint_ip, const char *prefix_ip, RtxError *error)
{
    if (engine == NULL)
    {
        rtx_error(error, "A loaded engine and model name are required to start the server.");
        return 1;
    }
    const char *model_name = "gemma4-31b-fp8";
    RtxServer server = {.engine = engine, .tokenizer = rtx_engine_tokenizer(engine), .model_name = model_name};
    atomic_init(&server.active, 0);
    atomic_init(&server.exports, 0);
    atomic_init(&server.body_receivers, 0);
    atomic_init(&server.large_bodies, 0);
    atomic_init(&server.image_preparations, 0);
    atomic_init(&server.requests, 0);
    struct mg_callbacks callbacks = {0};
    callbacks.begin_request = rtx_request;
    const char *options[] = {"listening_ports", "80", "num_threads", "32",
        "connection_queue", "16", "listen_backlog", "16", "request_timeout_ms", "30000", "enable_keep_alive", "no",
        "tcp_nodelay", "1", "enable_directory_listing", "no", NULL};
    struct sigaction action = {0};
    struct sigaction old_interrupt;
    struct sigaction old_terminate;
    struct sigaction old_pipe;
    action.sa_handler = rtx_server_signal;
    sigemptyset(&action.sa_mask);
    atomic_store(&rtx_server_shutdown_ns, 0);
    atomic_store(&rtx_server_stopping, false);
    if (sigaction(SIGINT, &action, &old_interrupt) != 0)
    {
        rtx_error(error, "Cannot install the SIGINT handler: %s", strerror(errno));
        return 1;
    }
    if (sigaction(SIGTERM, &action, &old_terminate) != 0)
    {
        rtx_error(error, "Cannot install the SIGTERM handler: %s", strerror(errno));
        sigaction(SIGINT, &old_interrupt, NULL);
        return 1;
    }
    action.sa_handler = SIG_IGN;
    if (sigaction(SIGPIPE, &action, &old_pipe) != 0)
    {
        rtx_error(error, "Cannot ignore SIGPIPE: %s", strerror(errno));
        sigaction(SIGINT, &old_interrupt, NULL);
        sigaction(SIGTERM, &old_terminate, NULL);
        return 1;
    }
    int status = 0;
    if (checkpoint_ip != NULL)
    {
        server.sessions = rtx_sessions_open(checkpoint_ip, prefix_ip, error);
        if (!server.sessions)
        {
            status = 1;
            goto restore_signals;
        }
        rtx_sessions_set_engine(server.sessions, engine);
        rtx_sessions_set_shutdown_flag(server.sessions, &rtx_server_stopping);
    }
    char inference_pci[32], kv_pci[32];
    rtx_engine_status_pci(engine, inference_pci, kv_pci);
    server.status = rtx_status_open(inference_pci[0] ? inference_pci : NULL, kv_pci[0] ? kv_pci : NULL,
        server.sessions ? rtx_sessions_status : NULL, server.sessions);
    if (server.status == NULL)
    {
        rtx_error(error, "Cannot initialize HTTP status statistics.");
        status = 1;
        goto close_sessions;
    }
    mg_init_library(0);
    struct mg_context *context = mg_start(&callbacks, &server, options);
    if (context == NULL)
    {
        rtx_error(error, "Cannot start the HTTP listener on %s.", options[1]);
        status = 1;
    }
    else
    {
        printf("Listening on %s for model %s\n", options[1], model_name);
        uint64_t shutdown_ns;
        while ((shutdown_ns = atomic_load(&rtx_server_shutdown_ns)) == 0)
        {
            struct timespec delay = {.tv_sec = 0, .tv_nsec = 100000000};
            nanosleep(&delay, NULL);
        }
        struct timespec not_before = {.tv_sec = (time_t)((shutdown_ns - 1) / 1000000000),
            .tv_nsec = (long)((shutdown_ns - 1) % 1000000000)};
        if (shutdown_ns == 1)
            clock_gettime(CLOCK_MONOTONIC, &not_before);
        not_before.tv_sec += 90;
        puts("Shutdown requested. Draining requests and exporting checkpoints.");
        if (server.sessions)
            rtx_sessions_begin_shutdown(server.sessions);
        while (atomic_load(&server.active) != 0 || atomic_load(&server.exports) != 0)
        {
            struct timespec pause = {.tv_nsec = 50000000};
            nanosleep(&pause, NULL);
        }
        if (server.sessions)
            rtx_sessions_finish_exports(server.sessions);
        while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &not_before, NULL) == EINTR)
            continue;
        mg_quiesce(context);
        rtx_engine_stop(engine);
        mg_stop(context);
    }
    mg_exit_library();
    rtx_status_close(server.status);
close_sessions:
    if (server.sessions && !rtx_sessions_close(server.sessions, error))
        status = 1;
restore_signals:
    sigaction(SIGPIPE, &old_pipe, NULL);
    sigaction(SIGTERM, &old_terminate, NULL);
    sigaction(SIGINT, &old_interrupt, NULL);
    return status;
}
