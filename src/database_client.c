#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include "database_client.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum
{
    DB_CONNECT_MS = 3000,
    DB_IO_MS = 30000,
    DB_TRANSFER_BYTES = 256 * 1024
};

typedef struct
{
    char data[8192];
    size_t size;
    uint64_t length;
    int status;
    bool has_length;
} DbReply;

typedef struct
{
    uint64_t expected_length, expires_at;
    bool (*cancelled)(void *);
    void *user;
} DbPrefix;

typedef struct
{
    const atomic_uint_fast64_t *shutdown_deadline;
    const atomic_uint_fast64_t *start_deadline;
    const DbPrefix *prefix;
} DbGuard;

static int db_error(const char *method, const char *operation)
{
    if (errno != ECANCELED)
    {
        printf("Checkpoint database %s failed while %s: %s\n", method, operation, strerror(errno));
        fflush(stdout);
    }
    return 503;
}

static int64_t db_now_ms(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (int64_t)now.tv_sec * 1000 + now.tv_nsec / 1000000;
}

static int db_time_left(int64_t deadline, const DbGuard *guard)
{
    int64_t now = db_now_ms();
    if (guard->shutdown_deadline != NULL)
    {
        uint_fast64_t stop = atomic_load_explicit(guard->shutdown_deadline, memory_order_relaxed);
        /* There is no new generation to serve once draining starts. Native checkpoint I/O still drains. */
        if (stop != 0 && (guard->prefix != NULL || stop <= (uint64_t)now))
        {
            errno = ECANCELED;
            return 0;
        }
        if (stop != 0 && stop < (uint64_t)deadline)
            deadline = (int64_t)stop;
    }
    if (guard->start_deadline != NULL)
    {
        uint_fast64_t start = atomic_load_explicit(guard->start_deadline, memory_order_relaxed);
        if (start != 0 && start <= (uint64_t)now)
        {
            errno = ECANCELED;
            return 0;
        }
        if (start != 0 && start < (uint64_t)deadline)
            deadline = (int64_t)start;
    }
    if (guard->prefix != NULL)
    {
        const DbPrefix *prefix = guard->prefix;
        if (prefix->expires_at <= (uint64_t)now || (prefix->cancelled != NULL && prefix->cancelled(prefix->user)))
        {
            errno = ECANCELED;
            return 0;
        }
        if (prefix->expires_at < (uint64_t)deadline)
            deadline = (int64_t)prefix->expires_at;
    }
    if (deadline <= now)
    {
        errno = ETIMEDOUT;
        return 0;
    }
    return (int)(deadline - now);
}

static bool db_wait(int fd, short events, int64_t deadline, const DbGuard *guard)
{
    struct pollfd descriptor = {.fd = fd, .events = events};
    int interval = DB_IO_MS;
    if (guard->prefix != NULL && guard->prefix->cancelled != NULL)
        interval = 20;
    else if (guard->shutdown_deadline != NULL || guard->start_deadline != NULL)
        interval = 250;
    for (;;)
    {
        int remaining = db_time_left(deadline, guard);
        if (remaining == 0)
            return false;
        if (remaining > interval)
            remaining = interval;
        int ready = poll(&descriptor, 1, remaining);
        if (ready > 0)
            return true;
        if (ready < 0 && errno != EINTR)
            return false;
    }
}

static bool db_send(int fd, const char *data, size_t size, DbGuard *guard, bool payload, int64_t *idle_deadline)
{
    int64_t deadline = idle_deadline != NULL ? *idle_deadline : db_now_ms() + DB_IO_MS;
    while (size != 0)
    {
        if (db_time_left(deadline, guard) == 0)
            return false;
        ssize_t written = send(fd, data, size, MSG_DONTWAIT | MSG_NOSIGNAL);
        if (written > 0)
        {
            if (payload)
            {
                guard->start_deadline = NULL;
                payload = false;
            }
            data += written;
            size -= (size_t)written;
            if (size != 0 || idle_deadline != NULL)
                deadline = db_now_ms() + DB_IO_MS;
            if (idle_deadline != NULL)
                *idle_deadline = deadline;
            continue;
        }
        if (written == 0)
            errno = EPIPE;
        if ((errno != EINTR && errno != EAGAIN) || !db_wait(fd, POLLOUT, deadline, guard))
            return false;
    }
    return true;
}

static ssize_t db_receive(int fd, char *data, size_t size, int64_t deadline, const DbGuard *guard)
{
    while (db_time_left(deadline, guard) != 0)
    {
        ssize_t received = recv(fd, data, size, MSG_DONTWAIT);
        if (received >= 0 || (errno != EINTR && errno != EAGAIN))
            return received;
        if (!db_wait(fd, POLLIN, deadline, guard))
            break;
    }
    return -1;
}

/* Internal failures are negative HTTP statuses, disjoint from valid descriptors. */
static int db_open(const char *ip, const char *id, const char *method, const char *headers, DbGuard *guard)
{
    if (ip == NULL || id == NULL)
        return -400;
    size_t length = strspn(id, "0123456789abcdef");
    if ((length != 32 && length != 64) || id[length] != '\0')
        return -400;

    struct sockaddr_in ipv4 = {.sin_family = AF_INET, .sin_port = htons(80)};
    struct sockaddr_in6 ipv6 = {.sin6_family = AF_INET6, .sin6_port = htons(80)};
    const struct sockaddr *address = (const struct sockaddr *)&ipv4;
    socklen_t address_size = sizeof ipv4;
    int family = AF_INET;
    if (inet_pton(AF_INET, ip, &ipv4.sin_addr) != 1)
    {
        if (inet_pton(AF_INET6, ip, &ipv6.sin6_addr) != 1)
            return -400;
        address = (const struct sockaddr *)&ipv6;
        address_size = sizeof ipv6;
        family = AF_INET6;
    }

    int64_t deadline = db_now_ms() + DB_CONNECT_MS;
    if (db_time_left(deadline, guard) == 0)
        return -503;
    int fd = socket(family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0)
        return -db_error(method, "opening the socket");

    const char *operation = "connecting";
    if (connect(fd, address, address_size) < 0)
    {
        if (errno != EINPROGRESS || !db_wait(fd, POLLOUT, deadline, guard))
            goto fail;
        int error;
        socklen_t error_size = sizeof error;
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &error_size) < 0)
            goto fail;
        if (error != 0)
        {
            errno = error;
            goto fail;
        }
    }

    bool v6 = family == AF_INET6;
    char request[256];
    int size = snprintf(request, sizeof request, "%s /%s HTTP/1.1\r\nHost: %s%s%s\r\nConnection: close\r\n%s\r\n",
        method, id, v6 ? "[" : "", ip, v6 ? "]" : "", headers);
    if (size < 0 || (size_t)size >= sizeof request)
    {
        close(fd);
        return -400;
    }
    operation = "sending request headers";
    if (db_send(fd, request, (size_t)size, guard, false, NULL))
        return fd;

fail:
    db_error(method, operation);
    close(fd);
    return -503;
}

static bool db_parse_length(DbReply *reply, const char *value, const char *end)
{
    if (reply->has_length)
        return false;
    while (value < end && (*value == ' ' || *value == '\t'))
        value++;
    while (end > value && (end[-1] == ' ' || end[-1] == '\t'))
        end--;
    if (value == end)
        return false;

    uint64_t length = 0;
    for (; value < end; value++)
    {
        if (*value < '0' || *value > '9' || length > (UINT64_MAX - (uint64_t)(*value - '0')) / 10)
            return false;
        length = length * 10 + (uint64_t)(*value - '0');
    }
    reply->length = length;
    reply->has_length = true;
    return true;
}

static bool db_parse_reply(DbReply *reply, const char *end)
{
    const char *line = reply->data;
    const char *next = memmem(line, (size_t)(end + 2 - line), "\r\n", 2);
    if (next == NULL || next - line < 12 || memcmp(line, "HTTP/1.", 7) != 0 || (line[7] != '0' && line[7] != '1') ||
        line[8] != ' ' || line[9] < '1' || line[9] > '5' || line[10] < '0' || line[10] > '9' ||
        line[11] < '0' || line[11] > '9' || (next - line > 12 && line[12] != ' '))
        return false;
    reply->status = (line[9] - '0') * 100 + (line[10] - '0') * 10 + (line[11] - '0');
    reply->has_length = false;

    for (line = next + 2; line < end; line = next + 2)
    {
        next = memmem(line, (size_t)(end + 2 - line), "\r\n", 2);
        if (next == NULL)
            return false;
        const char *colon = memchr(line, ':', (size_t)(next - line));
        if (colon == NULL || colon == line || *line == ' ' || *line == '\t')
            return false;
        size_t name_size = (size_t)(colon - line);
        if (name_size == 17 && strncasecmp(line, "Transfer-Encoding", name_size) == 0)
            return false;
        if (name_size == 14 && strncasecmp(line, "Content-Length", name_size) == 0 && !db_parse_length(reply, colon + 1, next))
            return false;
    }
    const char *body = end + 4;
    reply->size -= (size_t)(body - reply->data);
    memmove(reply->data, body, reply->size);
    return true;
}

static bool db_read_reply(int fd, DbReply *reply, int64_t deadline, const DbGuard *guard)
{
    size_t search = 0;
    for (;;)
    {
        const char *end = memmem(reply->data + search, reply->size - search, "\r\n\r\n", 4);
        if (end != NULL)
        {
            if (db_parse_reply(reply, end))
                return true;
            break;
        }
        if (reply->size == sizeof reply->data)
            break;
        search = reply->size > 3 ? reply->size - 3 : 0;
        ssize_t count = db_receive(fd, reply->data + reply->size, sizeof reply->data - reply->size, deadline, guard);
        if (count < 0)
            return false;
        if (count == 0)
        {
            errno = ECONNRESET;
            return false;
        }
        reply->size += (size_t)count;
    }
    errno = EPROTO;
    return false;
}

typedef enum { DB_FILE, DB_STREAM, DB_PIPE } DbFileType;

static bool db_destination_type(int fd, DbFileType *type)
{
    struct stat info;
    if (fstat(fd, &info) < 0)
        return false;
    if (S_ISSOCK(info.st_mode))
    {
        *type = DB_STREAM;
        return true;
    }
    if (S_ISFIFO(info.st_mode))
    {
        int flags = fcntl(fd, F_GETFL);
        if (flags < 0)
            return false;
        if ((flags & (O_ACCMODE | O_NONBLOCK)) == (O_WRONLY | O_NONBLOCK))
        {
            *type = DB_PIPE;
            return true;
        }
    }
    if (S_ISREG(info.st_mode))
    {
        *type = DB_FILE;
        int flags = fcntl(fd, F_GETFL);
        if (flags < 0)
            return false;
        if ((flags & O_APPEND) == 0)
            return true;
    }
    errno = EINVAL;
    return false;
}

static bool db_write_at(int fd, const char *data, size_t size, uint64_t offset, bool stream, DbGuard *guard)
{
    if (stream)
        return db_send(fd, data, size, guard, false, NULL);
    while (size != 0)
    {
        ssize_t written = pwrite(fd, data, size, (off_t)offset);
        if (written < 0 && errno == EINTR)
            continue;
        if (written <= 0)
        {
            if (written == 0)
                errno = EIO;
            return false;
        }
        data += written;
        size -= (size_t)written;
        offset += (uint64_t)written;
    }
    return true;
}

static bool db_download_pipe(int socket_fd, const DbReply *reply, int dest_fd, const DbGuard *guard)
{
    /* write and splice cannot take MSG_NOSIGNAL. The decoder may close its end early. */
    sigset_t blocked, previous, pending;
    sigemptyset(&blocked);
    sigaddset(&blocked, SIGPIPE);
    int error = pthread_sigmask(SIG_BLOCK, &blocked, &previous);
    if (error != 0)
    {
        errno = error;
        return false;
    }
    if (sigpending(&pending) != 0)
    {
        error = errno;
        pthread_sigmask(SIG_SETMASK, &previous, NULL);
        errno = error;
        return false;
    }

    uint64_t offset = 0;
    int64_t deadline = db_now_ms() + DB_IO_MS;
    while (offset < reply->length && db_time_left(deadline, guard) != 0)
    {
        bool buffered = offset < reply->size;
        uint64_t left = (buffered ? reply->size : reply->length) - offset;
        size_t limit = left < 1024 * 1024 ? (size_t)left : 1024 * 1024;
        ssize_t count = buffered ? write(dest_fd, reply->data + offset, limit) :
            splice(socket_fd, NULL, dest_fd, NULL, limit, SPLICE_F_NONBLOCK);
        if (count > 0)
        {
            offset += (uint64_t)count;
            deadline = db_now_ms() + DB_IO_MS;
            continue;
        }
        if (count < 0 && errno == EPIPE && sigismember(&pending, SIGPIPE) == 0)
        {
            const struct timespec no_wait = {0};
            while (sigtimedwait(&blocked, NULL, &no_wait) < 0 && errno == EINTR) {}
            errno = EPIPE;
        }
        if (count == 0)
            errno = EPROTO;
        if (errno == EINTR)
            continue;
        if (errno != EAGAIN)
            break;

        /* EAGAIN can mean the TCP socket is empty or the pipe is full. */
        struct pollfd input = {.fd = socket_fd, .events = POLLIN};
        int readable = buffered ? 1 : poll(&input, 1, 0);
        if (readable < 0)
        {
            if (errno == EINTR)
                continue;
            break;
        }
        if (!(readable == 0 ? db_wait(socket_fd, POLLIN, deadline, guard) : db_wait(dest_fd, POLLOUT, deadline, guard)))
            break;
    }

    error = errno;
    pthread_sigmask(SIG_SETMASK, &previous, NULL);
    errno = error;
    return offset == reply->length;
}

static bool db_download(int socket_fd, const DbReply *reply, int dest_fd, DbGuard *guard)
{
    if (!reply->has_length || reply->size > reply->length || reply->length > RTX_DATABASE_MAX_BYTES ||
        (guard->prefix != NULL && reply->length != guard->prefix->expected_length))
    {
        errno = EPROTO;
        return false;
    }
    DbFileType type = DB_STREAM;
    if (guard->prefix == NULL && !db_destination_type(dest_fd, &type))
        return false;
    if (type == DB_PIPE)
        return db_download_pipe(socket_fd, reply, dest_fd, guard);
    bool stream = type == DB_STREAM;
    if (!db_write_at(dest_fd, reply->data, reply->size, 0, stream, guard))
        return false;

    char data[DB_TRANSFER_BYTES];
    uint64_t offset = reply->size;
    while (offset < reply->length)
    {
        uint64_t left = reply->length - offset;
        size_t limit = left < sizeof data ? (size_t)left : sizeof data;
        ssize_t received = db_receive(socket_fd, data, limit, db_now_ms() + DB_IO_MS, guard);
        if (received <= 0)
        {
            if (received == 0)
                errno = EPROTO;
            return false;
        }
        if (!db_write_at(dest_fd, data, (size_t)received, offset, stream, guard))
            return false;
        offset += (uint64_t)received;
    }
    if (guard->prefix != NULL)
        return db_time_left(db_now_ms() + DB_IO_MS, guard) != 0;
    return stream || ftruncate(dest_fd, (off_t)reply->length) == 0;
}

static int db_read_request(const char *ip, const char *id, const char *method, const char *headers, int dest_fd, uint64_t *length,
    DbGuard *guard)
{
    int fd = db_open(ip, id, method, headers, guard);
    if (fd < 0)
        return -fd;

    DbReply reply = {0};
    int status;
    if (!db_read_reply(fd, &reply, db_now_ms() + DB_IO_MS, guard) || reply.status < 200)
    {
        if (reply.status != 0 && reply.status < 200)
            errno = EPROTO;
        status = db_error(method, "reading response headers");
    }
    else
    {
        status = reply.status;
        if (status == 200 && length != NULL)
        {
            if (db_download(fd, &reply, dest_fd, guard))
                *length = reply.length;
            else
                status = db_error(method, "downloading checkpoint");
        }
    }
    close(fd);
    return status;
}

int rtx_database_get_until(const char *ip, const char *id, int dest_fd, uint64_t *length, const atomic_uint_fast64_t *deadline_ms)
{
    if (length == NULL)
        return 400;
    *length = 0;
    if (dest_fd < 0)
        return 400;
    DbGuard guard = {.shutdown_deadline = deadline_ms};
    return db_read_request(ip, id, "GET", "", dest_fd, length, &guard);
}

int rtx_database_get_prefix(const char *ip, const char *id, int dest_fd, uint64_t expected_length,
    const atomic_uint_fast64_t *shutdown_deadline, bool (*cancelled)(void *), void *user, uint64_t expires_at)
{
    int type;
    socklen_t type_size = sizeof type;
    if (expected_length > RTX_DATABASE_MAX_BYTES || expires_at == 0 ||
        getsockopt(dest_fd, SOL_SOCKET, SO_TYPE, &type, &type_size) != 0 || type != SOCK_STREAM)
        return 400;

    const DbPrefix prefix = {.expected_length = expected_length, .expires_at = expires_at, .cancelled = cancelled, .user = user};
    DbGuard guard = {.shutdown_deadline = shutdown_deadline, .prefix = &prefix};
    uint64_t length;
    return db_read_request(ip, id, "GET", "", dest_fd, &length, &guard);
}

int rtx_database_probe_with_cutoff(const char *ip, const char *id, const atomic_uint_fast64_t *cutoff,
    const atomic_uint_fast64_t *cancel_deadline)
{
    DbGuard guard = {.shutdown_deadline = cancel_deadline, .start_deadline = cutoff};
    return db_read_request(ip, id, "GET", "If-None-Match: *\r\n", -1, NULL, &guard);
}

int rtx_database_probe_until(const char *ip, const char *id, const atomic_uint_fast64_t *deadline_ms)
{
    return rtx_database_probe_with_cutoff(ip, id, NULL, deadline_ms);
}

int rtx_database_delete_until(const char *ip, const char *id, const atomic_uint_fast64_t *deadline_ms)
{
    DbGuard guard = {.shutdown_deadline = deadline_ms};
    return db_read_request(ip, id, "DELETE", "", -1, NULL, &guard);
}

typedef struct
{
    int fd, send_error;
    uint64_t remaining;
    int64_t body_deadline;
    DbGuard *guard;
} DbUpload;

static bool db_upload_write(void *writer, const void *buffer, size_t size)
{
    DbUpload *upload = writer;
    if (size > upload->remaining)
    {
        errno = EPROTO;
        return false;
    }
    const char *data = buffer;
    while (size != 0)
    {
        size_t chunk = size < 16 * 1024 * 1024 ? size : 16 * 1024 * 1024;
        if (!db_send(upload->fd, data, chunk, upload->guard, upload->guard->start_deadline != NULL, &upload->body_deadline))
        {
            upload->send_error = errno;
            return false;
        }
        upload->remaining -= chunk;
        data += chunk;
        size -= chunk;
    }
    return true;
}

int rtx_database_put_encode_until(const char *ip, const char *id, uint64_t length, RtxDatabaseEncode encode, void *user,
    const atomic_uint_fast64_t *start_deadline, const atomic_uint_fast64_t *cancel_deadline)
{
    if (encode == NULL || length == 0 || length > RTX_DATABASE_MAX_BYTES)
        return 400;
    char headers[80];
    snprintf(headers, sizeof headers, "Content-Length: %" PRIu64 "\r\nExpect: 100-continue\r\n", length);
    DbGuard guard = {.shutdown_deadline = cancel_deadline, .start_deadline = start_deadline};
    int fd = db_open(ip, id, "PUT", headers, &guard);
    if (fd < 0)
        return -fd;

    DbReply reply = {0};
    const char *operation = "reading response headers";
    if (!db_read_reply(fd, &reply, db_now_ms() + DB_IO_MS, &guard))
        goto fail;
    if (reply.status == 100 && !reply.has_length)
    {
        DbUpload upload = {.fd = fd, .remaining = length, .body_deadline = db_now_ms() + DB_IO_MS, .guard = &guard};
        bool success = encode(db_upload_write, &upload, user);
        if (!success || upload.remaining != 0)
        {
            if (upload.send_error != 0)
            {
                int error = upload.send_error;
                int64_t deadline = db_now_ms() + 1000;
                if (upload.body_deadline < deadline)
                    deadline = upload.body_deadline;
                if (error != ECANCELED && db_read_reply(fd, &reply, deadline, &guard) && reply.status >= 400)
                    goto done;
                errno = error;
                operation = "uploading checkpoint";
            }
            else
            {
                operation = "encoding checkpoint";
                errno = success ? EPROTO : EIO;
            }
            goto fail;
        }
        operation = "reading response headers";
        if (db_time_left(upload.body_deadline, &guard) == 0 || !db_read_reply(fd, &reply, upload.body_deadline, &guard))
            goto fail;
    }
    else if (reply.status == 201)
    {
        errno = EPROTO;
        goto fail;
    }
    if (reply.status < 200)
    {
        errno = EPROTO;
        goto fail;
    }
done:
    close(fd);
    return reply.status;

fail:
    db_error("PUT", operation);
    close(fd);
    return 503;
}
