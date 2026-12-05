#define _POSIX_C_SOURCE 200809L

#include "server_internal.h"
#include "native_input.h"
#include "native_stream.h"
#include "request_log.h"
#include "sessions.h"

#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct
{
    RtxServer *server;
    struct mg_connection *connection;
    RtxNativeStream *stream;
    RtxRequestLog *log;
    bool headers_started;
} RtxNativeResponse;

static bool rtx_native_cancelled(void *user)
{
    RtxNativeResponse *response = user;
    return mg_connection_is_aborted(response->connection) ||
        (response->stream != NULL && rtx_native_stream_cancelled(response->stream));
}

static size_t rtx_native_image_bytes(const json_val *input)
{
    size_t bytes = 0;
    json_val *images = json_obj_get(input, "images");
    for (size_t i = 0; i < json_arr_size(images); ++i)
    {
        json_val *data = json_obj_get(json_arr_get(images, i), "data");
        if (json_is_str(data))
            bytes += json_get_len(data);
    }
    return bytes;
}

static bool rtx_native_prepare_images(void *user, const RtxNativeImageSource *sources, size_t count, RtxImage *images, RtxError *error)
{
    RtxNativeResponse *response = user;
    RtxServer *server = response->server;
    uint64_t start = rtx_request_log_now_us();
    bool acquired = rtx_image_preparation_acquire(server, response->connection);
    uint64_t end = rtx_request_log_now_us();
    rtx_request_log_add(response->log, (RtxRequestAction){.kind = RTX_REQUEST_WAIT, .reason = RTX_REQUEST_WAIT_IMAGE_SLOT,
        .start_us = start, .end_us = end, .failed = !acquired});
    if (!acquired)
    {
        rtx_error(error, "The server is shutting down. Please retry on another instance.");
        error->http_status = 503;
        return false;
    }

    bool success = true;
    for (size_t i = 0; i < count; ++i)
    {
        if (rtx_native_cancelled(response))
        {
            rtx_error(error, "Image preparation was cancelled.");
            success = false;
            break;
        }
        const RtxNativeImageSource *source = sources + i;
        RtxImage *image = images + i;
        start = rtx_request_log_now_us();
        success = rtx_engine_prepare_image_base64(server->engine, source->mime, source->data, source->length, image, error);
        rtx_request_log_add(response->log, (RtxRequestAction){.kind = RTX_REQUEST_IMAGE, .start_us = start,
            .end_us = rtx_request_log_now_us(), .tokens = (uint32_t)image->token_count, .failed = !success, .image_index = (uint32_t)i,
            .image_mime = source->mime, .image_width = image->original_width, .image_height = image->original_height,
            .image_prepare_us = image->prepare_us, .image_encoder_us = image->encoder_us});
        if (!success)
        {
            error->http_status = rtx_image_preparation_status(error);
            break;
        }
    }
    rtx_image_preparation_release(server);
    return success;
}

static bool rtx_native_write(const char *line, size_t length, void *user)
{
    RtxNativeResponse *response = user;
    if (!response->headers_started)
    {
        const char header[] = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson; charset=utf-8\r\n"
            "Cache-Control: no-store\r\nX-Accel-Buffering: no\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        response->headers_started = true;
        if (!rtx_write_all(response->connection, header, sizeof(header) - 1))
            return false;
    }
    return length <= UINT_MAX && mg_send_chunk(response->connection, line, (unsigned int)length) > 0;
}

static const char *rtx_native_session_error(int status, const char *fallback, RtxError *error)
{
    if (status == 404)
    {
        rtx_error(error, "The checkpoint was not found on this instance or in the database. Restart the conversation with its history.");
        return "checkpoint_not_found";
    }
    if (status == 503)
    {
        RtxError detail = *error;
        rtx_error(error, "The database request could not complete. Retry with the same checkpoint ID.%s%s",
            detail.message[0] ? " " : "", detail.message);
        return "database_unavailable";
    }
    if (status == 429)
        return "checkpoints_busy";
    if (status == 507)
        return "database_full";
    return fallback;
}

static int rtx_native_generate(RtxServer *server, struct mg_connection *connection, const char *id, uint64_t started_ns)
{
    RtxStatusRequest status_request;
    rtx_status_request_begin(&status_request, server->status);
    RtxRequestLog log = {.origin_us = started_ns / 1000};
    RtxNativeResponse response = {.server = server, .connection = connection, .log = &log};
    RtxNativeInput input = {.options = {.cancelled = rtx_native_cancelled, .cancel_user = &response, .log = &log, .status_request = &status_request},
        .prepare_images = rtx_native_prepare_images, .prepare_images_user = &response};
    RtxSession *parent = NULL;
    RtxCheckpoint *raw = NULL, *clean = NULL;
    RtxGenerationResult result = {0};
    RtxError error = {0};
    json_doc *document = NULL;
    RtxRequestBody body = {0};
    char *metadata = NULL;
    const char *param = NULL, *code = NULL;
    char checkpoint_id[33] = {0};
    char request_id[80];
    uint64_t number = atomic_fetch_add_explicit(&server->requests, 1, memory_order_relaxed);
    snprintf(request_id, sizeof(request_id), "native-%lx-%" PRIx64, (unsigned long)getpid(), number);

    uint64_t start = rtx_request_log_now_us();
    int status = rtx_read_json_body(server, connection, true, &body);
    uint64_t upload_start = start + body.wait_us;
    rtx_request_log_add(&log, (RtxRequestAction){.kind = RTX_REQUEST_WAIT, .reason = RTX_REQUEST_WAIT_RECEIVE_SLOT,
        .start_us = start, .end_us = upload_start, .failed = status != 200 && body.receive_us == 0});
    rtx_request_log_add(&log, (RtxRequestAction){.kind = RTX_REQUEST_UPLOAD, .start_us = upload_start,
        .end_us = upload_start + body.receive_us, .bytes = body.length, .failed = status != 200});
    if (status != 200)
        goto finish;
    json_read_err parse_error = {0};
    document = rtx_parse_json_body(&body, &parse_error);
    json_val *root = json_doc_get_root(document);
    if (!json_is_obj(root))
    {
        if (parse_error.code == JSON_READ_ERROR_MEMORY_LIMIT)
        {
            status = 413;
            code = "request_too_large";
            rtx_error(&error, "The request JSON exceeds the metadata size limit.");
        }
        else if (parse_error.code == JSON_READ_ERROR_MEMORY_ALLOCATION)
        {
            status = 500;
            code = "input_preparation_failed";
            rtx_error(&error, "Could not allocate the request JSON metadata.");
        }
        else
        {
            status = 400;
            code = "invalid_json";
            rtx_error(&error, "The request body must contain a valid UTF-8 JSON object.");
        }
        goto finish;
    }
    if (body.large)
    {
        size_t image_bytes = rtx_native_image_bytes(root);
        json_val *history = id ? NULL : json_obj_get(root, "history");
        for (size_t i = 0; i < json_arr_size(history); ++i)
            image_bytes += rtx_native_image_bytes(json_arr_get(history, i));
        if (!rtx_request_body_nonimage_fits(&body, image_bytes))
        {
            status = 413;
            code = "request_too_large";
            rtx_error(&error, "The request exceeds the non-image JSON size limit.");
            goto finish;
        }
    }
    if (rtx_native_cancelled(&response))
        goto finish;
    if (id != NULL)
    {
        status = rtx_session_acquire_logged(server->sessions, id, &parent, &log, &error);
        if (status == 200 || status == 404)
            rtx_status_lookup(&status_request, status == 200 ? RTX_STATUS_LOOKUP_HIT : RTX_STATUS_LOOKUP_MISS);
        if (status != 200)
        {
            code = rtx_native_session_error(status, "checkpoint_load_failed", &error);
            goto finish;
        }
    }

    RtxCheckpoint *parent_raw = parent != NULL ? rtx_session_raw(parent) : NULL;
    RtxCheckpoint *parent_clean = parent != NULL ? rtx_session_clean(parent) : NULL;
    const char *parent_metadata = parent != NULL ? rtx_session_meta(parent) : NULL;
    start = rtx_request_log_now_us();
    bool prepared = rtx_native_input_prepare(&input, root, id != NULL, server->tokenizer,
        parent_raw, parent_clean, parent_metadata, rtx_engine_assistant_pins(server->engine), &param, &error);
    rtx_request_log_add(&log, (RtxRequestAction){.kind = RTX_REQUEST_PREPARE, .start_us = start,
        .end_us = rtx_request_log_now_us(), .tokens = (uint32_t)input.tokens.count, .failed = !prepared});
    json_doc_free(document);
    document = NULL;
    rtx_request_body_free(server, &body);
    if (!prepared)
    {
        status = error.http_status != 0 ? error.http_status : param == NULL ? 500 : 400;
        code = status == 400 ? "invalid_parameter" : status == 413 ? "request_too_large" :
            status == 503 ? (atomic_load(&rtx_server_stopping) ? "server_shutting_down" : "image_preparation_unavailable") :
            error.http_status != 0 ? "image_preparation_failed" : "input_preparation_failed";
        goto finish;
    }
    if (rtx_native_cancelled(&response))
        goto finish;

    response.stream = rtx_native_stream_open(server->tokenizer, input.tools, request_id, input.reasoning,
        input.reasoning_open, started_ns, rtx_native_write, &response, &error);
    if (response.stream == NULL)
    {
        status = 500;
        code = "stream_initialization_failed";
        goto finish;
    }
    bool has_tools = json_arr_size(input.tools) != 0;
    if (!input.reasoning || !input.capture_clean || has_tools)
        input.options.capture = &raw;
    input.options.allow_tool_checkpoint_fallback = has_tools;
    if (input.capture_clean)
        input.options.capture_prompt = &clean;
    else if (input.reasoning)
        input.options.capture_base = parent_clean;
    RtxPrefixLease *prefix = id == NULL ?
        rtx_start_prefix_acquire(server->sessions, &input.tokens, input.start_prefix_tokens, &input.options) : NULL;
    if (id == NULL && rtx_native_cancelled(&response))
    {
        rtx_prefix_release(prefix, false);
        goto finish;
    }
    bool generated = rtx_engine_generate(server->engine, input.tokens.ids, input.tokens.count, &input.options,
        rtx_native_stream_emit, response.stream, &result, &error);
    rtx_start_prefix_release(prefix, &input.options, &result);
    if (parent != NULL && input.options.resume != NULL && result.cached_tokens != 0)
        rtx_session_mark_used(server->sessions, parent);
    RtxError stream_error = {0};
    if (!rtx_native_stream_finish(response.stream, &stream_error))
    {
        status = 500;
        code = "generation_output_failed";
        error = stream_error;
        goto finish;
    }
    if (!generated)
    {
        bool unavailable = result.finish_reason != NULL && strcmp(result.finish_reason, "unavailable") == 0;
        status = unavailable ? 503 : 500;
        code = unavailable ? "engine_unavailable" : "generation_failed";
        goto finish;
    }
    if (rtx_native_cancelled(&response))
        goto finish;

    start = rtx_request_log_now_us();
    if (!input.capture_clean && input.reasoning)
        clean = rtx_checkpoint_retain(parent_clean);
    const json_val *calls = rtx_native_stream_calls(response.stream);
    if ((input.options.capture != NULL && raw == NULL) || (input.reasoning && clean == NULL))
        rtx_error(&error, "The inference engine did not capture the checkpoints needed for a continuation.");
    else if (rtx_native_input_finish(&input, rtx_native_stream_visible(response.stream), raw, &metadata, &error) &&
        !rtx_native_cancelled(&response))
    {
        if (input.reasoning && json_arr_size(calls) == 0)
        {
            rtx_checkpoint_release(raw);
            raw = NULL;
        }
        status = rtx_session_commit(server->sessions, parent, raw, clean, metadata, strlen(metadata), checkpoint_id, &error);
        if (status == 200)
            raw = clean = NULL;
        else
            checkpoint_id[0] = '\0';
    }
    bool committed = checkpoint_id[0] != '\0';
    rtx_request_log_add(&log, (RtxRequestAction){.kind = RTX_REQUEST_COMMIT, .start_us = start,
        .end_us = rtx_request_log_now_us(), .failed = !committed});
    if (!committed)
    {
        if (status == 200)
            status = 500;
        code = "checkpoint_commit_failed";
    }

finish:;
    uint64_t cleanup = rtx_request_log_now_us();
    rtx_checkpoint_release(raw);
    rtx_checkpoint_release(clean);
    free(metadata);
    json_doc_free(document);
    rtx_request_body_free(server, &body);

    bool disconnected = mg_connection_is_aborted(connection) ||
        (response.stream != NULL && rtx_native_stream_disconnected(response.stream));
    if (!disconnected && code == NULL && status == 200 && checkpoint_id[0] == '\0')
    {
        status = 500;
        code = "generation_failed";
    }
    if (response.stream != NULL)
        rtx_request_log_add(&log, (RtxRequestAction){.kind = RTX_REQUEST_CLEANUP, .start_us = cleanup, .end_us = rtx_request_log_now_us()});
    json_mut_doc *log_document = json_mut_doc_new(NULL);
    json_mut_val *actions = log_document != NULL ? rtx_request_log_json(&log, log_document) : NULL;
    const char *message = error.message[0] != '\0' ? error.message : "The inference request could not be completed.";
    bool done_written = false;
    if (checkpoint_id[0] != '\0')
    {
        done_written = !disconnected && rtx_native_stream_done(response.stream, checkpoint_id, &result, actions);
        bool delivered = done_written && mg_send_chunk(connection, "", 0) > 0;
        rtx_session_publish(server->sessions, parent, checkpoint_id, delivered);
        if (!delivered)
        {
            code = "response_failed";
            message = "The completed inference response could not be sent.";
            status = 500;
            disconnected = disconnected || mg_connection_is_aborted(connection) || rtx_native_stream_disconnected(response.stream);
        }
    }
    if (parent != NULL)
        rtx_session_release(server->sessions, parent);
    if (!done_written && !disconnected && code != NULL)
    {
        if (response.headers_started)
        {
            if (rtx_native_stream_error(response.stream, code, message, actions))
                mg_send_chunk(connection, "", 0);
        }
        else
            rtx_send_error(connection, status, message, param, code);
    }
    if (response.headers_started)
        status = 200;
    else if (disconnected)
        status = 499;

    char *actions_json = actions != NULL ? json_mut_val_write(actions, 0, NULL) : NULL;
    printf("inference request=%s parent=%s checkpoint=%s origin_us=%" PRIu64 " status=%d outcome=%s omitted_actions=%zu log=%s\n", request_id,
        id != NULL ? id : "-", checkpoint_id[0] != '\0' ? checkpoint_id : "-", started_ns / 1000, status,
        disconnected ? "client_disconnected" : code != NULL ? code : status == 200 ? "complete" : "rejected",
        log.omitted, actions_json != NULL ? actions_json : "[]");
    fflush(stdout);
    free(actions_json);
    json_mut_doc_free(log_document);
    rtx_request_log_close(&log);
    if (response.stream != NULL)
        rtx_native_stream_close(response.stream);
    rtx_native_input_free(&input);
    rtx_status_request_end(&status_request);
    return status;
}

int rtx_native_request(RtxServer *server, struct mg_connection *connection, const char *path)
{
    uint64_t started_ns = rtx_native_stream_now();
    const struct mg_request_info *request = mg_get_request_info(connection);
    bool save = strncmp(path, "/saveCheckpoint/", sizeof("/saveCheckpoint/") - 1) == 0;
    const char *id = save ? path + sizeof("/saveCheckpoint/") - 1 :
        strcmp(path, "/inference") == 0 ? NULL : path + sizeof("/inference/") - 1;
    if (strcmp(request->request_method, save ? "GET" : "POST") != 0)
    {
        rtx_send_error(connection, 405, "This HTTP method is not supported by this endpoint.", NULL, "method_not_allowed");
        return 405;
    }
    if (id != NULL && !rtx_session_id_valid(id))
    {
        rtx_send_error(connection, 400, "The checkpoint ID must contain exactly 32 lowercase hexadecimal characters.",
            "checkpoint_id", "invalid_checkpoint_id");
        return 400;
    }
    if (!save && strcmp(request->http_version, "1.1") != 0)
    {
        rtx_send_error(connection, 400, "Streaming responses require HTTP/1.1.", NULL, "invalid_http_version");
        return 400;
    }
    if (save && request->content_length != 0)
    {
        rtx_send_error(connection, 400, "Checkpoint export does not accept a request body.", NULL, "invalid_body");
        return 400;
    }
    atomic_uint *active = save ? &server->exports : &server->active;
    int status = rtx_server_admit(connection, active, save);
    if (status != 200)
        return status;
    if (server->sessions == NULL || (!save && !rtx_engine_ready(server->engine)))
    {
        atomic_fetch_sub(active, 1);
        rtx_send_error(connection, 503, "The inference engine is not ready.", NULL, "engine_unavailable");
        return 503;
    }
    if (!save)
    {
        status = rtx_native_generate(server, connection, id, started_ns);
        atomic_fetch_sub(active, 1);
        return status;
    }
    RtxError error = {0};
    status = rtx_session_export(server->sessions, id, &error);
    if (status == 204)
    {
        const char header[] = "HTTP/1.1 204 No Content\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n";
        rtx_write_all(connection, header, sizeof(header) - 1);
    }
    else
    {
        const char *code = rtx_native_session_error(status, "checkpoint_export_failed", &error);
        rtx_send_error(connection, status, error.message, NULL, code);
    }
    printf("inference export checkpoint=%s origin_us=%" PRIu64 " status=%d duration_us=%" PRIu64 "\n", id, started_ns / 1000, status,
        (rtx_native_stream_now() - started_ns) / 1000);
    fflush(stdout);
    atomic_fetch_sub(active, 1);
    return status;
}
