#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "http.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <sys/sendfile.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

enum
{
    HTTP_BUFFER_SIZE = 16384,
    HTTP_CHUNK_LINE_SIZE = 4096,
    HTTP_MAX_WORKERS = 256,
    HTTP_MAX_QUEUE = 1024,
};

typedef struct
{
    int socket;
    int64_t deadline;
} HttpPending;

typedef struct
{
    struct mg_context *context;
    pthread_t thread;
    int socket;
    bool admitted;
} HttpWorker;

struct mg_context
{
    int listener, wake[2];
    int timeout_ms, tcp_nodelay;
    int (*begin_request)(struct mg_connection *);
    void *user_data;
    pthread_mutex_t lock;
    pthread_cond_t ready, space;
    pthread_t accept_thread;
    HttpWorker *workers;
    HttpPending *queue;
    size_t worker_count, queue_capacity, queue_head, queue_count, admitted_count;
    bool quiesced, accept_started;
};

struct mg_connection
{
    struct mg_request_info request;
    int socket, timeout_ms;
    bool expect_continue, chunked, chunk_end, chunk_crlf, read_failed, body_limited;
    atomic_bool write_failed;
    uint64_t remaining, wire_remaining, body_limit;
    size_t begin, end;
    char input[HTTP_BUFFER_SIZE];
};

static int64_t http_now(void)
{
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return (int64_t)time.tv_sec * 1000 + time.tv_nsec / 1000000;
}

static bool http_deadline_open(int64_t deadline)
{
    if (http_now() < deadline)
        return true;
    errno = ETIMEDOUT;
    return false;
}

static bool http_wait(int socket, short events, int64_t deadline)
{
    struct pollfd descriptor = {.fd = socket, .events = events};
    for (;;)
    {
        int64_t remaining = deadline - http_now();
        if (remaining <= 0)
            break;
        int result = poll(&descriptor, 1, (int)remaining);
        if (result > 0)
            return http_deadline_open(deadline);
        if (result == 0)
            break;
        if (errno != EINTR)
            return false;
    }
    errno = ETIMEDOUT;
    return false;
}

/* A zero deadline gives each new period without socket progress its own idle timeout. */
static bool http_retry(int socket, short events, int64_t *deadline, int timeout_ms)
{
    int error = errno;
    if (error != EINTR && error != EAGAIN)
        return false;
    if (*deadline == 0)
        *deadline = http_now() + timeout_ms;
    return error == EAGAIN ? http_wait(socket, events, *deadline) : http_deadline_open(*deadline);
}

static ssize_t http_receive(struct mg_connection *connection, void *buffer, size_t length, int64_t deadline)
{
    if (deadline != 0 && !http_deadline_open(deadline))
        return -1;

    for (;;)
    {
        ssize_t count = recv(connection->socket, buffer, length, 0);
        if (count >= 0)
            return count;
        if (!http_retry(connection->socket, POLLIN, &deadline, connection->timeout_ms))
            return -1;
    }
}

static int http_send(struct mg_connection *connection, struct iovec *buffers, size_t count)
{
    if (atomic_load_explicit(&connection->write_failed, memory_order_relaxed))
        return -1;

    int64_t deadline = 0;
    int total = 0;
    while (count != 0)
    {
        struct msghdr message = {.msg_iov = buffers, .msg_iovlen = count};
        ssize_t sent = sendmsg(connection->socket, &message, MSG_NOSIGNAL);
        if (sent <= 0)
        {
            if (sent < 0 && http_retry(connection->socket, POLLOUT, &deadline, connection->timeout_ms))
                continue;
            atomic_store_explicit(&connection->write_failed, true, memory_order_relaxed);
            return -1;
        }
        deadline = 0;
        total += (int)sent;
        size_t written = (size_t)sent;
        while (count != 0 && written >= buffers->iov_len)
        {
            written -= buffers->iov_len;
            ++buffers;
            --count;
        }
        if (written != 0)
        {
            buffers->iov_base = (char *)buffers->iov_base + written;
            buffers->iov_len -= written;
        }
    }
    return total;
}

int mg_write(struct mg_connection *connection, const void *buffer, size_t length)
{
    if (length == 0)
        return 0;
    struct iovec bytes = {.iov_base = (void *)buffer, .iov_len = length > INT_MAX ? INT_MAX : length};
    return http_send(connection, &bytes, 1);
}

int mg_send_file_range(struct mg_connection *connection, int file, size_t length)
{
    if (length == 0)
        return 0;
    if (atomic_load_explicit(&connection->write_failed, memory_order_relaxed))
    {
        errno = EPIPE;
        return -1;
    }

    int64_t deadline = 0;
    while (length != 0)
    {
        ssize_t written = sendfile(connection->socket, file, NULL, length);
        if (written > 0)
        {
            length -= (size_t)written;
            deadline = 0;
        }
        else if (written == 0 || !http_retry(connection->socket, POLLOUT, &deadline, connection->timeout_ms))
        {
            if (written == 0)
                errno = EIO;
            atomic_store_explicit(&connection->write_failed, true, memory_order_relaxed);
            return -1;
        }
    }
    return 0;
}

int mg_send_chunk(struct mg_connection *connection, const char *buffer, unsigned int length)
{
    if (length > INT_MAX - 16)
        return -1;
    char size[16];
    int size_length = snprintf(size, sizeof(size), "%x\r\n", length);
    struct iovec buffers[] = {{size, (size_t)size_length}, {(void *)buffer, length}, {"\r\n", 2}};
    return http_send(connection, buffers, 3);
}

static short http_connection_events(const struct mg_connection *connection, short interests)
{
    if (atomic_load_explicit(&connection->write_failed, memory_order_relaxed))
        return POLLERR;
    struct pollfd descriptor = {.fd = connection->socket, .events = interests};
    return poll(&descriptor, 1, 0) > 0 ? descriptor.revents : 0;
}

int mg_connection_is_aborted(const struct mg_connection *connection)
{
    /* A peer may close its write half after finishing the upload. */
    return (http_connection_events(connection, 0) & (POLLHUP | POLLERR | POLLNVAL)) != 0;
}

enum mg_body_read_state mg_get_body_read_state(const struct mg_connection *connection)
{
    short events = http_connection_events(connection, POLLRDHUP);
    if (connection->read_failed || (events & (POLLHUP | POLLERR | POLLNVAL)) != 0)
        return MG_BODY_READ_ABORTED;
    if ((events & POLLRDHUP) == 0)
        return MG_BODY_READ_OPEN;

    uint64_t remaining = connection->remaining;
    if (connection->chunked && !connection->chunk_end)
    {
        /* Minimum remaining framing is the data CRLF, if pending, and "0\r\n\r\n". */
        remaining += connection->chunk_crlf ? 7 : 5;
    }
    size_t buffered = connection->end - connection->begin;
    int queued;
    if (remaining > buffered && ioctl(connection->socket, FIONREAD, &queued) == 0 && (uint64_t)queued < remaining - buffered)
        return MG_BODY_READ_TRUNCATED;
    return MG_BODY_READ_OPEN;
}

const struct mg_request_info *mg_get_request_info(const struct mg_connection *connection)
{
    return &connection->request;
}

static bool http_token(unsigned char value)
{
    return (value >= '0' && value <= '9') || (value >= 'A' && value <= 'Z') || (value >= 'a' && value <= 'z') ||
        (value != 0 && strchr("!#$%&'*+-.^_`|~", value) != NULL);
}

static char *http_skip_ows(char *position)
{
    while (*position == ' ' || *position == '\t')
        ++position;
    return position;
}

static bool http_header(char *line, struct mg_header *header)
{
    char *position = line;
    while (http_token((unsigned char)*position))
        ++position;
    if (position == line || *position != ':')
        return false;
    *position++ = '\0';
    position = http_skip_ows(position);
    char *end = position;
    for (char *byte = position; *byte != '\0'; ++byte)
    {
        unsigned char value = (unsigned char)*byte;
        if ((value < 32 && value != '\t') || value == 127)
            return false;
        if (value != ' ' && value != '\t')
            end = byte + 1;
    }
    *end = '\0';
    *header = (struct mg_header){line, position};
    return true;
}

static bool http_decimal(const char *position, uint64_t maximum, uint64_t *result)
{
    uint64_t value = 0;
    if (*position < '0' || *position > '9')
        return false;
    for (; *position != '\0'; ++position)
    {
        if (*position < '0' || *position > '9')
            return false;
        unsigned digit = (unsigned)(*position - '0');
        if (value > maximum / 10 || (value == maximum / 10 && digit > maximum % 10))
            return false;
        value = value * 10 + digit;
    }
    *result = value;
    return true;
}

static int http_parse_headers(struct mg_connection *connection, char *headers, const char **parameter)
{
    struct mg_request_info *request = &connection->request;
    char *line_end = strstr(headers, "\r\n");
    *line_end = '\0';
    char *target = headers;
    while (http_token((unsigned char)*target))
        ++target;
    if (target == headers || *target != ' ')
        return 400;
    *target++ = '\0';
    if (*target != '/')
        return 400;
    char *version = target;
    while (*version != ' ')
    {
        unsigned char value = (unsigned char)*version++;
        if (value < 33 || value > 126 || value == '#')
            return 400;
    }
    *version++ = '\0';
    bool http11 = strcmp(version, "HTTP/1.1") == 0;
    if (!http11 && strcmp(version, "HTTP/1.0") != 0)
        return strncmp(version, "HTTP/", 5) == 0 ? 505 : 400;

    request->request_method = headers;
    request->request_uri = request->local_uri = target;
    request->http_version = version + 5;
    char *query = strchr(target, '?');
    if (query != NULL)
    {
        *query++ = '\0';
        request->query_string = query;
    }

    bool has_length = false, has_host = false;
    for (char *line = line_end + 2; memcmp(line, "\r\n", 2) != 0; line = line_end + 2)
    {
        if (request->num_headers == MG_MAX_HEADERS)
            return 431;
        line_end = strstr(line, "\r\n");
        *line_end = '\0';
        struct mg_header *header = &request->http_headers[request->num_headers++];
        if (!http_header(line, header))
            return 400;
        if (strcasecmp(header->name, "Content-Length") == 0)
        {
            if (has_length || connection->chunked || !http_decimal(header->value, LLONG_MAX, &connection->remaining))
            {
                *parameter = "Content-Length";
                return 400;
            }
            has_length = true;
        }
        else if (strcasecmp(header->name, "Transfer-Encoding") == 0)
        {
            if (has_length || connection->chunked || !http11 || strcasecmp(header->value, "chunked") != 0)
            {
                *parameter = "Transfer-Encoding";
                return 400;
            }
            connection->chunked = true;
        }
        else if (strcasecmp(header->name, "Host") == 0)
        {
            if (has_host || header->value[0] == '\0' || strpbrk(header->value, " \t,/@?#\\") != NULL)
                return 400;
            has_host = true;
        }
        else if (strcasecmp(header->name, "Expect") == 0)
        {
            if (connection->expect_continue || !http11 || strcasecmp(header->value, "100-continue") != 0)
                return 417;
            connection->expect_continue = true;
        }
    }
    if (http11 && !has_host)
        return 400;
    request->content_length = connection->chunked ? -1 : (long long)connection->remaining;
    connection->wire_remaining = LLONG_MAX;
    return 0;
}

static int http_read_headers(struct mg_connection *connection, char headers[HTTP_BUFFER_SIZE + 1], int64_t deadline)
{
    size_t scanned = 0;
    while (connection->end < sizeof(connection->input))
    {
        ssize_t count = http_receive(connection, connection->input + connection->end,
            sizeof(connection->input) - connection->end, deadline);
        if (count <= 0)
            return connection->end == 0 ? -1 : 400;
        connection->end += (size_t)count;
        char *end = memmem(connection->input + scanned, connection->end - scanned, "\r\n\r\n", 4);
        if (end != NULL)
        {
            connection->begin = (size_t)(end - connection->input) + 4;
            if (memchr(connection->input, '\0', connection->begin) != NULL)
                return 400;
            memcpy(headers, connection->input, connection->begin);
            headers[connection->begin] = '\0';
            return 0;
        }
        scanned = connection->end > 3 ? connection->end - 3 : 0;
    }
    return 431;
}

/* Lines in the chunk envelope consume the same signed wire-length budget as data. */
static int http_chunk_line(struct mg_connection *connection, char line[HTTP_CHUNK_LINE_SIZE + 1], int64_t deadline)
{
    size_t used = 0;
    for (;;)
    {
        if (connection->begin == connection->end)
        {
            ssize_t count = http_receive(connection, connection->input, sizeof(connection->input), deadline);
            if (count <= 0)
                return -1;
            connection->begin = 0;
            connection->end = (size_t)count;
        }
        const char *source = connection->input + connection->begin;
        size_t available = connection->end - connection->begin;
        const char *newline = memchr(source, '\n', available);
        size_t take = newline == NULL ? available : (size_t)(newline - source) + 1;
        if (take > HTTP_CHUNK_LINE_SIZE - used || take > connection->wire_remaining || memchr(source, '\0', take) != NULL)
            return -1;
        memcpy(line + used, source, take);
        connection->begin += take;
        connection->wire_remaining -= take;
        used += take;
        if (newline != NULL)
        {
            if (used < 2 || line[used - 2] != '\r')
                return -1;
            line[used - 2] = '\0';
            return (int)used;
        }
    }
}

static bool http_chunk_extensions(char *position)
{
    while (*position != '\0')
    {
        position = http_skip_ows(position);
        if (*position++ != ';')
            return false;
        position = http_skip_ows(position);
        if (!http_token((unsigned char)*position))
            return false;
        do
            ++position;
        while (http_token((unsigned char)*position));
        char *equals = http_skip_ows(position);
        if (*equals != '=')
            continue;
        position = http_skip_ows(equals + 1);
        if (*position == '"')
        {
            while (*++position != '"')
            {
                if (*position == '\\')
                    ++position;
                unsigned char value = (unsigned char)*position;
                if ((value < 32 && value != '\t') || value == 127)
                    return false;
            }
            ++position;
        }
        else
        {
            if (!http_token((unsigned char)*position))
                return false;
            do
                ++position;
            while (http_token((unsigned char)*position));
        }
    }
    return true;
}

static bool http_next_chunk(struct mg_connection *connection, int64_t deadline)
{
    char line[HTTP_CHUNK_LINE_SIZE + 1];
    if (connection->chunk_crlf && http_chunk_line(connection, line, deadline) != 2)
        return false;
    if (http_chunk_line(connection, line, deadline) <= 2)
        return false;

    uint64_t size = 0;
    char *position = line;
    for (;; ++position)
    {
        unsigned char value = (unsigned char)*position;
        unsigned char lower = value | 32;
        unsigned digit;
        if (value >= '0' && value <= '9')
            digit = value - '0';
        else if (lower >= 'a' && lower <= 'f')
            digit = lower - 'a' + 10;
        else
            break;
        if (size > (UINT64_MAX - digit) / 16)
            return false;
        size = size * 16 + digit;
    }
    if (position == line || !http_chunk_extensions(position))
        return false;
    if (size != 0)
    {
        /* Reserve the data CRLF, zero-size chunk and terminating empty trailer. */
        if (connection->wire_remaining < 7 || size > connection->wire_remaining - 7)
            return false;
        if (connection->body_limited && size > connection->body_limit)
        {
            errno = EFBIG;
            return false;
        }
        connection->remaining = size;
        connection->chunk_crlf = true;
        return true;
    }

    size_t trailer_bytes = 0;
    for (int count = 0; count <= MG_MAX_HEADERS; ++count)
    {
        int length = http_chunk_line(connection, line, deadline);
        if (length < 0 || (size_t)length > HTTP_BUFFER_SIZE - trailer_bytes)
            return false;
        if (length == 2)
        {
            connection->chunk_end = true;
            return true;
        }
        struct mg_header header;
        if (!http_header(line, &header) || strcasecmp(header.name, "Content-Length") == 0 ||
            strcasecmp(header.name, "Transfer-Encoding") == 0 || strcasecmp(header.name, "Host") == 0)
            return false;
        trailer_bytes += (size_t)length;
    }
    return false;
}

void mg_set_body_limit(struct mg_connection *connection, size_t limit)
{
    connection->body_limited = true;
    connection->body_limit = limit;
}

int mg_read(struct mg_connection *connection, void *buffer, size_t length)
{
    if (connection->read_failed)
        return -1;
    if (length == 0 || connection->chunk_end || (!connection->chunked && connection->remaining == 0))
        return 0;
    if (!connection->chunked && connection->body_limited && connection->remaining > connection->body_limit)
    {
        errno = EFBIG;
        connection->read_failed = true;
        return -1;
    }
    if (connection->expect_continue)
    {
        connection->expect_continue = false;
        static const char response[] = "HTTP/1.1 100 Continue\r\n\r\n";
        if (mg_write(connection, response, sizeof(response) - 1) < 0)
        {
            connection->read_failed = true;
            return -1;
        }
    }

    if (connection->chunked && connection->remaining == 0 && !http_next_chunk(connection, http_now() + connection->timeout_ms))
    {
        connection->read_failed = true;
        return -1;
    }
    if (connection->chunk_end)
        return 0;

    if (length > INT_MAX)
        length = INT_MAX;
    if (length > connection->remaining)
        length = (size_t)connection->remaining;
    if (connection->begin < connection->end)
    {
        size_t available = connection->end - connection->begin;
        if (length > available)
            length = available;
        memcpy(buffer, connection->input + connection->begin, length);
        connection->begin += length;
    }
    else
    {
        ssize_t count = http_receive(connection, buffer, length, 0);
        if (count <= 0)
        {
            connection->read_failed = true;
            return -1;
        }
        length = (size_t)count;
    }
    connection->remaining -= length;
    if (connection->body_limited)
        connection->body_limit -= length;
    if (connection->chunked)
        connection->wire_remaining -= length;
    return (int)length;
}

static void http_error(struct mg_connection *connection, int status, const char *parameter)
{
    const char *reason = status == 417 ? "Expectation Failed" : status == 431 ? "Request Header Fields Too Large" :
        status == 505 ? "HTTP Version Not Supported" : "Bad Request";
    char body[256], response[512];
    int length = snprintf(body, sizeof(body), "{\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\",\"param\":%s%s%s,\"code\":\"%s\"}}",
        reason, parameter == NULL ? "" : "\"", parameter == NULL ? "null" : parameter, parameter == NULL ? "" : "\"",
        parameter == NULL ? "invalid_request" : "invalid_framing");
    int size = snprintf(response, sizeof(response), "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\n"
        "Connection: close\r\n\r\n%s", status, reason, length, body);
    if (size > 0 && (size_t)size < sizeof(response))
        mg_write(connection, response, (size_t)size);
}

static void http_request(HttpWorker *worker, int64_t deadline)
{
    struct mg_context *context = worker->context;
    struct mg_connection connection = {.request.user_data = context->user_data, .socket = worker->socket, .timeout_ms = context->timeout_ms};
    char headers[HTTP_BUFFER_SIZE + 1];
    const char *parameter = NULL;
    int status = http_read_headers(&connection, headers, deadline);
    if (status == 0)
        status = http_parse_headers(&connection, headers, &parameter);

    pthread_mutex_lock(&context->lock);
    bool serve = !context->quiesced;
    if (serve && status == 0)
    {
        worker->admitted = true;
        ++context->admitted_count;
    }
    pthread_mutex_unlock(&context->lock);
    if (serve && status == 0)
        context->begin_request(&connection);
    else if (serve && status > 0)
        http_error(&connection, status, parameter);

    shutdown(connection.socket, SHUT_WR);
}

static void *http_worker(void *argument)
{
    HttpWorker *worker = argument;
    struct mg_context *context = worker->context;
    pthread_mutex_lock(&context->lock);
    while (!context->quiesced)
    {
        if (context->queue_count == 0)
        {
            pthread_cond_wait(&context->ready, &context->lock);
            continue;
        }
        HttpPending next = context->queue[context->queue_head];
        context->queue_head = (context->queue_head + 1) % context->queue_capacity;
        --context->queue_count;
        worker->socket = next.socket;
        pthread_cond_signal(&context->space);
        pthread_mutex_unlock(&context->lock);

        http_request(worker, next.deadline);

        pthread_mutex_lock(&context->lock);
        close(worker->socket);
        worker->socket = -1;
        if (worker->admitted)
        {
            worker->admitted = false;
            --context->admitted_count;
            if (context->quiesced && context->admitted_count == 0)
                pthread_cond_broadcast(&context->ready);
        }
    }
    pthread_mutex_unlock(&context->lock);
    return NULL;
}

static void *http_accept(void *argument)
{
    struct mg_context *context = argument;
    struct pollfd watch[] = {{.fd = context->wake[0], .events = POLLIN}, {.fd = context->listener, .events = POLLIN}};
    for (;;)
    {
        pthread_mutex_lock(&context->lock);
        while (!context->quiesced && context->queue_count == context->queue_capacity)
            pthread_cond_wait(&context->space, &context->lock);
        bool stop = context->quiesced;
        pthread_mutex_unlock(&context->lock);
        if (stop)
            break;

        int result = poll(watch, 2, -1);
        if (result < 0 && errno == EINTR)
            continue;
        if (result < 0 || watch[0].revents != 0 || (watch[1].revents & POLLIN) == 0)
            break;

        int socket = accept4(context->listener, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (socket < 0)
        {
            /* Back off while the process or host is out of descriptors or socket memory. */
            if (errno == EMFILE || errno == ENFILE || errno == ENOMEM || errno == ENOBUFS)
                poll(watch, 1, 100);
            continue;
        }
        if (context->tcp_nodelay != 0)
            setsockopt(socket, IPPROTO_TCP, TCP_NODELAY, &context->tcp_nodelay, sizeof(context->tcp_nodelay));
        HttpPending pending = {socket, http_now() + context->timeout_ms};

        pthread_mutex_lock(&context->lock);
        if (context->quiesced)
            close(socket);
        else
        {
            size_t tail = (context->queue_head + context->queue_count) % context->queue_capacity;
            context->queue[tail] = pending;
            ++context->queue_count;
            pthread_cond_signal(&context->ready);
        }
        pthread_mutex_unlock(&context->lock);
    }
    return NULL;
}

static int http_bind(const char *host, const char *port, int family, int backlog)
{
    struct addrinfo hints = {.ai_family = family, .ai_socktype = SOCK_STREAM, .ai_flags = AI_PASSIVE | AI_NUMERICSERV};
    struct addrinfo *addresses;
    if (getaddrinfo(host, port, &hints, &addresses) != 0)
    {
        errno = EAFNOSUPPORT;
        return -1;
    }

    int listener = -1, error = EAFNOSUPPORT;
    for (const struct addrinfo *address = addresses; address != NULL; address = address->ai_next)
    {
        listener = socket(address->ai_family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, address->ai_protocol);
        if (listener < 0)
        {
            error = errno;
            continue;
        }
        int enabled = 1;
        int ipv6_only = host != NULL;
        if ((address->ai_family != AF_INET6 || setsockopt(listener, IPPROTO_IPV6, IPV6_V6ONLY, &ipv6_only, sizeof(ipv6_only)) == 0) &&
            setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &enabled, sizeof(enabled)) == 0 &&
            bind(listener, address->ai_addr, address->ai_addrlen) == 0 && listen(listener, backlog) == 0)
            break;
        error = errno;
        close(listener);
        listener = -1;
    }
    freeaddrinfo(addresses);
    if (listener < 0)
        errno = error;
    return listener;
}

static int http_listen(const char *listen_address, int backlog)
{
    const char *port = strrchr(listen_address, ':');
    const char *host = NULL;
    char interface[256];
    if (port == NULL)
        port = listen_address;
    else
    {
        size_t length = (size_t)(port++ - listen_address);
        if (length > 2 && listen_address[0] == '[' && listen_address[length - 1] == ']')
        {
            ++listen_address;
            length -= 2;
        }
        else if (memchr(listen_address, ':', length) != NULL)
            return -1;
        if (length == 0 || length >= sizeof(interface))
            return -1;
        memcpy(interface, listen_address, length);
        interface[length] = '\0';
        host = interface;
    }
    uint64_t requested_port;
    if (!http_decimal(port, UINT16_MAX, &requested_port))
        return -1;

    int listener = http_bind(host, port, host == NULL ? AF_INET6 : AF_UNSPEC, backlog);
    if (listener < 0 && host == NULL &&
        (errno == EAFNOSUPPORT || errno == EPROTONOSUPPORT || errno == EADDRNOTAVAIL || errno == ENOPROTOOPT))
        listener = http_bind(NULL, port, AF_INET, backlog);
    return listener;
}

struct mg_context *mg_start(const struct mg_callbacks *callbacks, void *user_data, const char **options)
{
    if (callbacks == NULL || callbacks->begin_request == NULL)
        return NULL;

    const char *listen_address = "127.0.0.1:8080";
    uint64_t workers = 32, queue = 16, backlog = 16, timeout = 30000, tcp_nodelay = 1;
    for (const char **option = options; option != NULL && *option != NULL; option += 2)
    {
        const char *name = option[0], *value = option[1];
        if (value == NULL)
            return NULL;
        if (strcmp(name, "listening_ports") == 0)
            listen_address = value;
        else if (strcmp(name, "num_threads") == 0 && http_decimal(value, HTTP_MAX_WORKERS, &workers) && workers > 0)
            continue;
        else if (strcmp(name, "connection_queue") == 0 && http_decimal(value, HTTP_MAX_QUEUE, &queue) && queue > 0)
            continue;
        else if (strcmp(name, "listen_backlog") == 0 && http_decimal(value, INT_MAX, &backlog) && backlog > 0)
            continue;
        else if (strcmp(name, "request_timeout_ms") == 0 && http_decimal(value, INT_MAX, &timeout) && timeout > 0)
            continue;
        else if (strcmp(name, "tcp_nodelay") == 0 && http_decimal(value, 1, &tcp_nodelay))
            continue;
        else if ((strcmp(name, "enable_keep_alive") == 0 || strcmp(name, "enable_directory_listing") == 0) && strcmp(value, "no") == 0)
            continue;
        else
            return NULL;
    }

    struct mg_context *context = calloc(1, sizeof(*context));
    if (context == NULL)
        return NULL;
    context->listener = -1;
    context->wake[0] = context->wake[1] = -1;
    context->timeout_ms = (int)timeout;
    context->tcp_nodelay = (int)tcp_nodelay;
    context->begin_request = callbacks->begin_request;
    context->user_data = user_data;
    context->queue_capacity = (size_t)queue;
    if (pthread_mutex_init(&context->lock, NULL) != 0)
        goto free_context;
    if (pthread_cond_init(&context->ready, NULL) != 0)
        goto destroy_lock;
    if (pthread_cond_init(&context->space, NULL) != 0)
        goto destroy_ready;

    context->workers = calloc((size_t)workers, sizeof(*context->workers));
    context->queue = calloc((size_t)queue, sizeof(*context->queue));
    if (context->workers == NULL || context->queue == NULL || pipe2(context->wake, O_NONBLOCK | O_CLOEXEC) != 0)
        goto stop;
    context->listener = http_listen(listen_address, (int)backlog);
    if (context->listener < 0)
        goto stop;

    for (; context->worker_count < workers; ++context->worker_count)
    {
        HttpWorker *worker = &context->workers[context->worker_count];
        worker->context = context;
        worker->socket = -1;
        if (pthread_create(&worker->thread, NULL, http_worker, worker) != 0)
            goto stop;
    }
    if (pthread_create(&context->accept_thread, NULL, http_accept, context) != 0)
        goto stop;
    context->accept_started = true;
    return context;

stop:
    mg_stop(context);
    return NULL;
destroy_ready:
    pthread_cond_destroy(&context->ready);
destroy_lock:
    pthread_mutex_destroy(&context->lock);
free_context:
    free(context);
    return NULL;
}

void mg_quiesce(struct mg_context *context)
{
    if (context->quiesced)
        return;

    pthread_mutex_lock(&context->lock);
    context->quiesced = true;
    while (context->queue_count != 0)
    {
        close(context->queue[context->queue_head].socket);
        context->queue_head = (context->queue_head + 1) % context->queue_capacity;
        --context->queue_count;
    }
    for (size_t i = 0; i < context->worker_count; ++i)
    {
        HttpWorker *worker = &context->workers[i];
        if (worker->socket >= 0 && !worker->admitted)
            shutdown(worker->socket, SHUT_RDWR);
    }
    pthread_cond_broadcast(&context->ready);
    pthread_cond_signal(&context->space);
    pthread_mutex_unlock(&context->lock);

    if (context->accept_started)
    {
        close(context->wake[1]);
        context->wake[1] = -1;
        pthread_join(context->accept_thread, NULL);
    }
    if (context->listener >= 0)
    {
        close(context->listener);
        context->listener = -1;
    }
}

static void http_abort_admitted(struct mg_context *context)
{
    for (size_t i = 0; i < context->worker_count; ++i)
    {
        HttpWorker *worker = &context->workers[i];
        if (worker->socket >= 0 && worker->admitted)
            shutdown(worker->socket, SHUT_RDWR);
    }
}

void mg_stop_after(struct mg_context *context, int timeout_ms)
{
    mg_quiesce(context);
    if (timeout_ms >= 0)
    {
        int64_t until = http_now() + timeout_ms;
        struct timespec deadline = {.tv_sec = until / 1000, .tv_nsec = until % 1000 * 1000000};
        pthread_mutex_lock(&context->lock);
        while (context->admitted_count != 0 && pthread_cond_clockwait(&context->ready, &context->lock, CLOCK_MONOTONIC, &deadline) == 0)
            ;
        if (context->admitted_count != 0)
            http_abort_admitted(context);
        pthread_mutex_unlock(&context->lock);
    }

    for (size_t i = 0; i < context->worker_count; ++i)
        pthread_join(context->workers[i].thread, NULL);
    if (context->wake[0] >= 0)
        close(context->wake[0]);
    if (context->wake[1] >= 0)
        close(context->wake[1]);
    pthread_cond_destroy(&context->space);
    pthread_cond_destroy(&context->ready);
    pthread_mutex_destroy(&context->lock);
    free(context->workers);
    free(context->queue);
    free(context);
}

void mg_stop(struct mg_context *context)
{
    mg_stop_after(context, -1);
}

unsigned mg_init_library(unsigned features)
{
    (void)features;
    return 0;
}

unsigned mg_exit_library(void)
{
    return 0;
}
