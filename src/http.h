#ifndef RTX_HTTP_H
#define RTX_HTTP_H

#include <stddef.h>

#define MG_MAX_HEADERS 64

struct mg_context;
struct mg_connection;

enum mg_body_read_state
{
    MG_BODY_READ_OPEN,
    MG_BODY_READ_TRUNCATED,
    MG_BODY_READ_ABORTED
};

struct mg_header
{
    const char *name;
    const char *value;
};

struct mg_request_info
{
    const char *request_method;
    const char *request_uri;
    const char *local_uri;
    const char *http_version;
    const char *query_string;
    long long content_length; /* -1 for chunked, 0 for an absent body. */
    void *user_data;
    int num_headers;
    struct mg_header http_headers[MG_MAX_HEADERS];
};

struct mg_callbacks
{
    int (*begin_request)(struct mg_connection *);
};

unsigned mg_init_library(unsigned features);
unsigned mg_exit_library(void);
struct mg_context *mg_start(const struct mg_callbacks *callbacks, void *user_data, const char **options);

/* The owner calls lifecycle methods; admitted callbacks retain I/O after quiesce. */
void mg_quiesce(struct mg_context *context);
void mg_stop(struct mg_context *context);
/* After timeout_ms, interrupt remaining socket I/O before joining the workers. */
void mg_stop_after(struct mg_context *context, int timeout_ms);

const struct mg_request_info *mg_get_request_info(const struct mg_connection *connection);
int mg_connection_is_aborted(const struct mg_connection *connection);
/* Include a graceful EOF when the remaining body cannot be received. */
enum mg_body_read_state mg_get_body_read_state(const struct mg_connection *connection);
/* Limit a request's decoded HTTP body. Oversized chunks fail before receiving their payload. */
void mg_set_body_limit(struct mg_connection *connection, size_t limit);
int mg_read(struct mg_connection *connection, void *buffer, size_t length);
int mg_write(struct mg_connection *connection, const void *buffer, size_t length);
/* Transfer exactly length bytes at the file's current offset. The caller ignores SIGPIPE. */
int mg_send_file_range(struct mg_connection *connection, int file, size_t length);
int mg_send_chunk(struct mg_connection *connection, const char *buffer, unsigned int length);

#endif
