#ifndef RTX_SERVER_INTERNAL_H
#define RTX_SERVER_INTERNAL_H

#include "server.h"
#include "http.h"
#include "json.h"
#include "prefix_id.h"
#include "sessions.h"
#include "status.h"
#include <stdatomic.h>

typedef struct
{
    RtxEngine *engine;
    const RtxTokenizer *tokenizer;
    const char *model_name;
    RtxSessions *sessions;
    RtxStatus *status;
    atomic_uint active;
    atomic_uint exports;
    atomic_uint body_receivers;
    atomic_uint large_bodies;
    atomic_uint image_preparations;
    atomic_uint_fast64_t requests;
} RtxServer;

typedef struct
{
    char *bytes;
    size_t length, allocation;
    bool large;
    uint64_t wait_us, receive_us;
} RtxRequestBody;

/* Leave a worker available for status even with generation and export capacity in use. */
enum { RTX_HTTP_ACCEPTED_REQUESTS = 16, RTX_HTTP_ACCEPTED_EXPORTS = 15 };

extern atomic_bool rtx_server_stopping;
bool rtx_write_all(struct mg_connection *connection, const char *bytes, size_t length);
int rtx_read_json_body(RtxServer *server, struct mg_connection *connection, bool allow_images, RtxRequestBody *body);
void rtx_request_body_free(RtxServer *server, RtxRequestBody *body);
json_doc *rtx_parse_json_body(const RtxRequestBody *body, json_read_err *error);
bool rtx_request_body_nonimage_fits(const RtxRequestBody *body, size_t image_bytes);
size_t rtx_chat_image_payload_bytes(const json_val *messages);
bool rtx_image_preparation_acquire(RtxServer *server, struct mg_connection *connection);
void rtx_image_preparation_release(RtxServer *server);
int rtx_image_preparation_status(const RtxError *error);
void rtx_send_error(struct mg_connection *connection, int status, const char *message, const char *param, const char *code);
int rtx_native_request(RtxServer *server, struct mg_connection *connection, const char *path);

static inline int rtx_server_reject_shutdown(struct mg_connection *connection)
{
    rtx_send_error(connection, 503, "The server is shutting down. Please retry on another instance.", NULL, "server_shutting_down");
    return 503;
}

static inline int rtx_server_admit(struct mg_connection *connection, atomic_uint *active, bool checkpoint_export)
{
    /* Register before checking the signal flag. A request that sees it unset is visible to the drain. */
    unsigned count = atomic_fetch_add(active, 1);
    bool stopping = atomic_load(&rtx_server_stopping);
    unsigned capacity = checkpoint_export ? RTX_HTTP_ACCEPTED_EXPORTS : RTX_HTTP_ACCEPTED_REQUESTS;
    if (!stopping && count < capacity)
        return 200;
    atomic_fetch_sub(active, 1);
    if (stopping)
        return rtx_server_reject_shutdown(connection);
    if (checkpoint_export)
    {
        rtx_send_error(connection, 503, "Too many checkpoint exports are active. Retry after an export completes.", NULL, "checkpoint_exports_busy");
        return 503;
    }
    rtx_send_error(connection, 429, "The generation queue is full. Retry after an active request completes.", NULL, "server_busy");
    return 429;
}

static inline RtxPrefixLease *rtx_start_prefix_acquire(RtxSessions *sessions, const RtxTokens *prompt, uint32_t count,
    RtxGenerationOptions *options)
{
    if (sessions == NULL || count < 8192)
        return NULL;

    char id[65];
    if (!rtx_prefix_id(prompt->ids, count, id))
        return NULL;
    RtxCheckpoint *resume = NULL;
    bool builder = false;
    RtxPrefixLease *lease = rtx_prefix_acquire(sessions, id, prompt->ids, count, &resume, &builder,
        options->log, options->cancelled, options->cancel_user);
    if (lease == NULL)
        return NULL;
    bool hit;
    if (rtx_prefix_cache_outcome(lease, &hit))
        rtx_status_lookup(options->status_request, hit ? RTX_STATUS_LOOKUP_HIT : RTX_STATUS_LOOKUP_PENDING_MISS);
    else
        rtx_status_lookup(options->status_request, RTX_STATUS_LOOKUP_ERROR);

    options->start_prefix_tokens = count;
    if (builder)
    {
        options->start_prefix_ready = rtx_prefix_ready;
        options->start_prefix_user = lease;
    }
    else
    {
        options->resume = resume;
        options->start_prefix_resume = true;
    }
    return lease;
}

static inline void rtx_start_prefix_release(RtxPrefixLease *lease, const RtxGenerationOptions *options, const RtxGenerationResult *result)
{
    if (lease != NULL)
        rtx_prefix_release(lease, options->start_prefix_resume && result->used_start_prefix);
}

#endif
