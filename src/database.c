#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64

#include "database_client.h"
#include "http.h"
#include "stripe_store.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>

#define DATABASE_BUFFER_BYTES (1024u * 1024u)
#define DATABASE_CACHE_BYTES (UINT64_C(32) * 1024 * 1024 * 1024)
#define DATABASE_PORT 80
#define DATABASE_FLUSH_SECONDS 260

static int database_empty(struct mg_connection *connection, int status, const char *reason, const char *extra)
{
    char header[192];
    int bytes = snprintf(header, sizeof(header), "HTTP/1.1 %d %s\r\n%s%sConnection: close\r\n\r\n", status, reason,
        status == 204 || status == 304 ? "" : "Content-Length: 0\r\n", extra);
    assert(bytes >= 0 && (size_t)bytes < sizeof(header));
    mg_write(connection, header, (size_t)bytes);
    return status;
}

static bool database_has_header(const struct mg_request_info *request, const char *name, const char *value)
{
    for (int i = 0; i < request->num_headers; ++i)
    {
        const struct mg_header *header = &request->http_headers[i];
        if (strcasecmp(header->name, name) == 0 && (value == NULL || strcmp(header->value, value) == 0))
            return true;
    }
    return false;
}

static int database_error(struct mg_connection *connection, const char *id, const char *operation)
{
    printf("Cannot %s checkpoint %s: %s\n", operation, id, strerror(errno));
    return database_empty(connection, 500, "Internal Server Error", "");
}

static int database_retry(struct mg_connection *connection)
{
    return database_empty(connection, 503, "Service Unavailable", "Retry-After: 1\r\n");
}

static int database_put(struct mg_connection *connection, StripeStore *store, const struct mg_request_info *request, const char *id)
{
    if (request->content_length < 0 || !database_has_header(request, "Content-Length", NULL))
        return database_empty(connection, 411, "Length Required", "");
    uint64_t size = (uint64_t)request->content_length;
    if (size > RTX_DATABASE_MAX_BYTES) return database_empty(connection, 413, "Content Too Large", "");

    StripeUpload upload;
    enum StripeResult result = stripe_begin_upload(store, id, size, &upload);
    if (result != STRIPE_OK)
    {
        if (result == STRIPE_EXISTS)
            return database_has_header(request, "If-None-Match", "*") ? database_empty(connection, 412, "Precondition Failed", "") :
                database_empty(connection, 204, "No Content", "");
        if (result == STRIPE_BUSY) return database_empty(connection, 409, "Conflict", "");
        if (result == STRIPE_AGAIN) return database_retry(connection);
        if (result == STRIPE_NO_SPACE) return database_empty(connection, 507, "Insufficient Storage", "");
        return database_error(connection, id, "reserve space for");
    }

    uint64_t offset = 0;
    while (offset < size && !stripe_upload_cancelled(&upload))
    {
        size_t bytes = size - offset < DATABASE_BUFFER_BYTES ? (size_t)(size - offset) : DATABASE_BUFFER_BYTES;
        int count = mg_read(connection, upload.data + offset, bytes);
        if (count <= 0) break;
        offset += (uint64_t)count;
    }
    result = stripe_finish_upload(store, &upload, offset == size);
    if (result == STRIPE_CANCELLED) return database_empty(connection, 409, "Conflict", "");
    if (result != STRIPE_OK) return database_error(connection, id, "finish upload of");
    if (offset < size) return database_empty(connection, 400, "Bad Request", "");
    return database_empty(connection, 201, "Created", "");
}

static bool database_read_stripe(int part, uint64_t offset, unsigned char *data, size_t bytes)
{
    while (bytes != 0)
    {
        ssize_t count = pread(part, data, bytes, (off_t)offset);
        if (count < 0 && errno == EINTR) continue;
        if (count == 0) errno = EIO;
        if (count <= 0) return false;
        data += count;
        offset += (size_t)count;
        bytes -= (size_t)count;
    }
    return true;
}

static int database_get(struct mg_connection *connection, StripeStore *store, const struct mg_request_info *request, const char *id)
{
    bool probe = database_has_header(request, "If-None-Match", "*");
    StripeRead reader;
    enum StripeResult result = stripe_open_read(store, id, &reader, !probe);
    if (result == STRIPE_MISSING) return database_empty(connection, 404, "Not Found", "");
    if (result == STRIPE_AGAIN) return database_retry(connection);
    if (result != STRIPE_OK) return database_error(connection, id, "open");
    if (probe)
    {
        stripe_close_read(store, &reader, false);
        return database_empty(connection, 304, "Not Modified", "");
    }

    char header[192];
    int bytes = snprintf(header, sizeof(header), "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n"
        "Content-Length: %" PRIu64 "\r\nConnection: close\r\n\r\n", reader.size);
    assert(bytes >= 0 && (size_t)bytes < sizeof(header));
    bool prefetch = reader.part[0] >= 0 && stripe_store_spans_devices(store);
    bool complete = mg_write(connection, header, (size_t)bytes) == bytes;
    for (uint64_t offset = 0, stripe = 0; complete && offset < reader.size; ++stripe)
    {
        uint64_t remaining = reader.size - offset;
        size_t count = remaining < RTX_STRIPE_BYTES ? (size_t)remaining : RTX_STRIPE_BYTES;
        if (prefetch && remaining > count)
        {
            uint64_t next = remaining - count;
            if (next > RTX_STRIPE_BYTES) next = RTX_STRIPE_BYTES;
            posix_fadvise(reader.part[(stripe + 1) % 2], (off_t)((stripe + 1) / 2 * RTX_STRIPE_BYTES), (off_t)next, POSIX_FADV_WILLNEED);
        }
        if (reader.data == NULL)
            complete = mg_send_file_range(connection, reader.part[stripe % 2], count) == 0;
        else
            complete = (!reader.warming || database_read_stripe(reader.part[stripe % 2], stripe / 2 * RTX_STRIPE_BYTES, reader.data + offset, count)) &&
                mg_write(connection, reader.data + offset, count) == (int)count;
        if (!complete && errno != EPIPE && errno != ECONNRESET && errno != EAGAIN && errno != ETIMEDOUT)
            printf("Cannot stream checkpoint %s: %s\n", id, strerror(errno));
        offset += count;
    }

    stripe_close_read(store, &reader, complete);
    return 200;
}

static int database_request(struct mg_connection *connection)
{
    const struct mg_request_info *request = mg_get_request_info(connection);
    const char *path = request->request_uri;
    if (path[0] != '/' || request->query_string != NULL || !stripe_valid_id(path + 1))
        return database_empty(connection, 404, "Not Found", "");
    const char *id = path + 1;
    StripeStore *store = request->user_data;
    if (strcmp(request->request_method, "PUT") == 0)
        return database_put(connection, store, request, id);
    if (request->content_length != 0) return database_empty(connection, 400, "Bad Request", "");
    if (strcmp(request->request_method, "GET") == 0)
        return database_get(connection, store, request, id);
    if (strcmp(request->request_method, "DELETE") == 0)
    {
        enum StripeResult result = stripe_delete(store, id);
        if (result == STRIPE_OK) printf("Deleted checkpoint %s\n", id);
        if (result == STRIPE_ERROR) return database_error(connection, id, "delete");
        return database_empty(connection, 204, "No Content", "");
    }
    return database_empty(connection, 405, "Method Not Allowed", "Allow: PUT, GET, DELETE\r\n");
}

static void database_help(void)
{
    puts("Store inference checkpoints over HTTP in two existing directories.\n"
        "The service listens on port 80 and alternates 16 MiB stripes between the directories.\n"
        "Checkpoint IDs are 32 or 64 lowercase hex digits. The first two digits select a subdirectory in each root.\n"
        "Each checkpoint can contain up to 24 GiB.\n"
        "Uploads are acknowledged in RAM and saved to disk in the background.\n"
        "When disk space runs low, the service evicts the least recently used checkpoints.\n\n"
        "Usage: database <directory1> <directory2>\n"
        "Example: database /mnt/nvme0/checkpoints /mnt/nvme1/checkpoints");
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc == 1)
    {
        database_help();
        return 0;
    }
    if (argc != 3)
    {
        database_help();
        return 1;
    }

    sigset_t shutdown;
    sigemptyset(&shutdown);
    sigaddset(&shutdown, SIGINT);
    sigaddset(&shutdown, SIGTERM);
    int error = pthread_sigmask(SIG_BLOCK, &shutdown, NULL);
    if (error != 0)
    {
        printf("Cannot block shutdown signals: %s\n", strerror(error));
        return 1;
    }
    struct sigaction ignore = {.sa_handler = SIG_IGN};
    sigemptyset(&ignore.sa_mask);
    if (sigaction(SIGPIPE, &ignore, NULL) != 0)
    {
        printf("Cannot ignore SIGPIPE: %s\n", strerror(errno));
        return 1;
    }

    StripeStore *store = stripe_store_open(argv[1], argv[2], DATABASE_CACHE_BYTES);
    if (store == NULL)
    {
        printf("Cannot open checkpoint directories: %s\n", strerror(errno));
        return 1;
    }
    const struct mg_callbacks callbacks = {.begin_request = database_request};
    char port[6];
    snprintf(port, sizeof(port), "%d", DATABASE_PORT);
    const char *options[] = {"listening_ports", port, "num_threads", "16", "request_timeout_ms", "30000", NULL};
    struct mg_context *context = mg_start(&callbacks, store, options);
    if (context == NULL)
    {
        printf("Cannot start the checkpoint HTTP service on port %d\n", DATABASE_PORT);
        stripe_store_close(store, 0);
        return 1;
    }

    printf("Checkpoint database listening on port %d\n", DATABASE_PORT);
    int signal_number;
    error = sigwait(&shutdown, &signal_number);
    if (error == 0) puts("Draining active checkpoint requests before shutdown");
    else printf("Cannot wait for shutdown signals: %s\n", strerror(error));
    mg_quiesce(context);
    stripe_store_report_pending(store);
    mg_stop_after(context, 30000);
    bool flushed = stripe_store_close(store, DATABASE_FLUSH_SECONDS);
    puts(flushed ? "Checkpoint database stopped" : "Checkpoint database stopped with unflushed checkpoints");
    return error == 0 && flushed ? 0 : 1;
}
