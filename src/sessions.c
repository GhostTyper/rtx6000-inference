#define _GNU_SOURCE
#include "sessions.h"
#include "database_client.h"
#include "host_budget.h"
#include "request_log.h"

#include <arpa/inet.h>
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#define SESSION_META_LIMIT (128u * 1024 * 1024)
#define SESSION_HEADER_SIZE 24u
#define SESSION_EXPORT_RETRY_MS 80000

typedef struct RtxSessionSlot RtxSessionSlot;

struct RtxSession
{
    RtxSessionSlot *slot;
    RtxSession *next;
    RtxCheckpoint *raw, *clean;
    char *meta;
    size_t meta_len, refs;
    bool imported;
};

struct RtxSessionSlot
{
    RtxSessionSlot *older, *newer, *bucket_next;
    RtxSession *current, *payloads;
    RtxPrefixLease *builder;
    size_t prefix_refs;
    double hits;
    uint64_t heat_at, last_used, retry_at, spill_at;
    char id[65];
    char last_error[256];
    int prefix_lookup_status;
    bool loading, writing, spilling, deleting;
    bool retired, may_be_remote, publishing, observed;
    bool prefix, upload_attempted;
};

struct RtxPrefixLease
{
    RtxSessions *sessions;
    RtxSessionSlot *slot;
    const uint32_t *tokens;
    uint32_t count;
    int lookup_status;
};

struct RtxSessions
{
    pthread_mutex_t mutex;
    pthread_cond_t changed;
    pthread_t worker, prefix_worker;
    RtxEngine *engine;
    const atomic_bool *shutdown_flag;
    RtxSessionSlot *oldest, *newest, *prefix_preempted;
    RtxSessionSlot **buckets;
    size_t bucket_count, slot_count, loading, waiting_ram, delete_pending, prefix_pending;
    size_t shutdown_uploaded, shutdown_remote;
    uint64_t ram_target;
    atomic_uint_fast64_t deadline_ms, prefix_retry_until, prefix_upload_deadline_ms;
    bool shutting_down, closing, exports_finished, prefix_loading;
    char ip[INET6_ADDRSTRLEN], prefix_ip[INET6_ADDRSTRLEN];
};

typedef struct
{
    RtxSessions *sessions;
    RtxSession *payload;
    RtxError error;
    int fd, failure;
    uint64_t clean_size, raw_size, length;
    atomic_bool decoder_stopped;
    bool ok;
} SessionTransfer;

typedef struct
{
    const RtxPrefixLease *lease;
    RtxCheckpoint *checkpoint;
    uint64_t length, expires_at;
    int fd;
    atomic_bool stopped;
    bool ok;
} PrefixTransfer;

static uint64_t session_now(void)
{
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return (uint64_t)time.tv_sec * 1000 + (uint64_t)time.tv_nsec / 1000000;
}

static bool session_deadline_reached(const RtxSessions *sessions)
{
    uint64_t deadline = atomic_load_explicit(&sessions->deadline_ms, memory_order_relaxed);
    return deadline != 0 && session_now() >= deadline;
}

static bool session_shutting_down(const RtxSessions *sessions)
{
    return sessions->shutting_down || (sessions->shutdown_flag != NULL && atomic_load(sessions->shutdown_flag));
}

bool rtx_session_id_valid(const char *id)
{
    if (id == NULL)
        return false;
    for (size_t i = 0; i < 32; i++)
        if ((id[i] < '0' || id[i] > '9') && (id[i] < 'a' || id[i] > 'f'))
            return false;
    return id[32] == '\0';
}

static bool session_random_id(char id[33])
{
    unsigned char random[16];
    for (size_t i = 0; i < sizeof(random);)
    {
        ssize_t length = getrandom(random + i, sizeof(random) - i, 0);
        if (length < 0 && errno == EINTR)
            continue;
        if (length <= 0)
            return false;
        i += (size_t)length;
    }
    for (size_t i = 0; i < sizeof(random); i++)
    {
        id[2 * i] = "0123456789abcdef"[random[i] >> 4];
        id[2 * i + 1] = "0123456789abcdef"[random[i] & 15];
    }
    id[32] = '\0';
    return true;
}

static size_t session_bucket(const char *id, size_t count)
{
    uint32_t hash = 2166136261u;
    for (; *id != '\0'; id++)
        hash = (hash ^ (unsigned char)*id) * 16777619u;
    return hash & (count - 1);
}

static RtxSessionSlot *session_find(RtxSessions *sessions, const char *id)
{
    RtxSessionSlot *slot = sessions->buckets[session_bucket(id, sessions->bucket_count)];
    while (slot != NULL && strcmp(slot->id, id) != 0)
        slot = slot->bucket_next;
    return slot;
}

void rtx_sessions_status(void *argument, uint64_t *cache_ram, uint64_t *cache_sessions, uint64_t *cache_bootstraps)
{
    /* Distinct registries can retain the same checkpoint backing. */
    static pthread_mutex_t status_mutex = PTHREAD_MUTEX_INITIALIZER;
    static uint64_t visit;
    RtxSessions *sessions = argument;
    *cache_ram = *cache_sessions = *cache_bootstraps = 0;
    if (sessions == NULL)
        return;

    pthread_mutex_lock(&status_mutex);
    for (;;)
    {
        uint64_t ram = 0, checkpoints = 0, prefixes = 0;
        pthread_mutex_lock(&sessions->mutex);
        uint64_t version = rtx_checkpoint_status_version();
        uint64_t scan = ++visit;
        assert(scan != 0);
        for (RtxSessionSlot *slot = sessions->oldest; slot != NULL; slot = slot->newer)
        {
            if (slot->current != NULL && !slot->retired && !slot->publishing)
            {
                if (slot->prefix)
                    prefixes++;
                else
                    checkpoints++;
            }
            for (RtxSession *payload = slot->payloads; payload != NULL; payload = payload->next)
            {
                ram += sizeof(*payload);
                if (payload->meta != NULL)
                    ram += payload->meta_len + 1;
                ram += rtx_checkpoint_status_ram(payload->raw, scan);
                ram += rtx_checkpoint_status_ram(payload->clean, scan);
            }
        }
        /* GPU spill and backing changes run outside the registry mutex. */
        bool consistent = version == rtx_checkpoint_status_version();
        pthread_mutex_unlock(&sessions->mutex);
        if (consistent)
        {
            *cache_ram = ram;
            *cache_sessions = checkpoints;
            *cache_bootstraps = prefixes;
            break;
        }
    }
    pthread_mutex_unlock(&status_mutex);
}

static void session_unlink(RtxSessions *sessions, RtxSessionSlot *slot)
{
    if (slot->older != NULL)
        slot->older->newer = slot->newer;
    else
        sessions->oldest = slot->newer;
    if (slot->newer != NULL)
        slot->newer->older = slot->older;
    else
        sessions->newest = slot->older;
}

static void session_append(RtxSessions *sessions, RtxSessionSlot *slot)
{
    slot->older = sessions->newest;
    slot->newer = NULL;
    if (sessions->newest != NULL)
        sessions->newest->newer = slot;
    else
        sessions->oldest = slot;
    sessions->newest = slot;
}

static void session_insert(RtxSessions *sessions, RtxSessionSlot *slot)
{
    if (sessions->slot_count >= sessions->bucket_count && sessions->bucket_count <= SIZE_MAX / 2 / sizeof(*sessions->buckets))
    {
        size_t count = sessions->bucket_count * 2;
        RtxSessionSlot **buckets = calloc(count, sizeof(*buckets));
        if (buckets != NULL)
        {
            for (RtxSessionSlot *entry = sessions->oldest; entry != NULL; entry = entry->newer)
            {
                size_t bucket = session_bucket(entry->id, count);
                entry->bucket_next = buckets[bucket];
                buckets[bucket] = entry;
            }
            free(sessions->buckets);
            sessions->buckets = buckets;
            sessions->bucket_count = count;
        }
    }
    size_t bucket = session_bucket(slot->id, sessions->bucket_count);
    slot->bucket_next = sessions->buckets[bucket];
    sessions->buckets[bucket] = slot;
    sessions->slot_count++;
    session_append(sessions, slot);
}

static void session_reap(RtxSessions *sessions, RtxSessionSlot *slot)
{
    if (slot->payloads != NULL || slot->loading || slot->writing || slot->spilling || slot->deleting || slot->publishing ||
        slot->prefix_refs != 0 || (slot->retired && slot->may_be_remote))
        return;
    assert(slot->builder == NULL);
    RtxSessionSlot **link = &sessions->buckets[session_bucket(slot->id, sessions->bucket_count)];
    while (*link != slot)
        link = &(*link)->bucket_next;
    *link = slot->bucket_next;
    session_unlink(sessions, slot);
    sessions->slot_count--;
    free(slot);
}

static double session_heat(const RtxSessionSlot *slot, uint64_t now)
{
    return slot->hits == 0 ? 0 : slot->hits * exp2(-(double)(now - slot->heat_at) / 86400000.0);
}

static void session_hit(RtxSessionSlot *slot)
{
    uint64_t now = session_now();
    double hits = session_heat(slot, now) + 1;
    slot->hits = hits < 255 ? hits : 255;
    slot->last_used = slot->heat_at = now;
}

static bool session_checkpoint_gpu(RtxCheckpoint *checkpoint)
{
    return checkpoint != NULL && rtx_checkpoint_on_device(checkpoint);
}

static bool session_payload_gpu(RtxSession *payload)
{
    return session_checkpoint_gpu(payload->raw) || session_checkpoint_gpu(payload->clean);
}

static void session_dispose(RtxSession *payload)
{
    if (payload == NULL)
        return;
    rtx_checkpoint_release(payload->raw);
    rtx_checkpoint_release(payload->clean);
    free(payload->meta);
    free(payload);
}

static RtxSession *session_drop(RtxSession *payload)
{
    assert(payload->refs != 0);
    RtxSessionSlot *slot = payload->slot;
    payload->refs--;
    /* Imported copies serve overlapping readers. The next request revalidates against the database. */
    if (payload->refs == 1 && payload->imported && slot->current == payload)
    {
        slot->current = NULL;
        payload->refs--;
    }
    if (payload->refs != 0)
        return NULL;
    RtxSession **link = &slot->payloads;
    while (*link != payload)
        link = &(*link)->next;
    *link = payload->next;
    return payload;
}

static RtxSession *session_drop_current(RtxSessionSlot *slot)
{
    if (slot->current == NULL)
        return NULL;
    RtxSession *payload = slot->current;
    slot->current = NULL;
    return session_drop(payload);
}

static void session_wait(RtxSessions *sessions)
{
    uint64_t wake = session_now() + 250;
    struct timespec time = {.tv_sec = (time_t)(wake / 1000), .tv_nsec = (long)(wake % 1000) * 1000000};
    pthread_cond_timedwait(&sessions->changed, &sessions->mutex, &time);
}

static bool session_reserve_import(RtxSessions *sessions, uint64_t bytes, uint64_t expires_at, const atomic_bool *stopped)
{
    /* The socket body has a 30-second idle timeout. End admission first so it can report the cause. */
    if (expires_at == 0)
        expires_at = session_now() + 25000;
    pthread_mutex_lock(&sessions->mutex);
    RtxEngine *engine = sessions->engine;
    sessions->waiting_ram++;
    pthread_cond_broadcast(&sessions->changed);
    bool reserved = false;
    while (!session_deadline_reached(sessions) && session_now() < expires_at &&
        (stopped == NULL || !atomic_load_explicit(stopped, memory_order_relaxed)))
    {
        pthread_mutex_unlock(&sessions->mutex);
        reserved = rtx_engine_try_reserve_host(engine, bytes);
        pthread_mutex_lock(&sessions->mutex);
        if (reserved || (stopped != NULL && atomic_load_explicit(stopped, memory_order_relaxed)))
            break;
        session_wait(sessions);
    }
    sessions->waiting_ram--;
    pthread_mutex_unlock(&sessions->mutex);
    return reserved;
}

static bool session_read(int fd, void *buffer, size_t size)
{
    unsigned char *next = buffer;
    while (size != 0)
    {
        ssize_t received = read(fd, next, size);
        if (received < 0 && errno == EINTR)
            continue;
        if (received <= 0)
            return false;
        next += received;
        size -= (size_t)received;
    }
    return true;
}

static bool session_stream_finished(int fd)
{
    unsigned char extra;
    ssize_t end;
    do
        end = read(fd, &extra, sizeof(extra));
    while (end < 0 && errno == EINTR);
    return end == 0;
}

static void session_store_u64(unsigned char target[8], uint64_t value)
{
    for (size_t i = 0; i < 8; i++)
        target[i] = (unsigned char)(value >> (i * 8));
}

static uint64_t session_load_u64(const unsigned char source[8])
{
    uint64_t value = 0;
    for (size_t i = 0; i < 8; i++)
        value |= (uint64_t)source[i] << (i * 8);
    return value;
}

/* Envelope fields are little-endian; metadata, clean checkpoint, then raw checkpoint or suffix. */
static bool session_encode(RtxDatabaseWrite write, void *writer, void *argument)
{
    SessionTransfer *transfer = argument;
    RtxSession *payload = transfer->payload;
    unsigned char header[SESSION_HEADER_SIZE];
    session_store_u64(header, payload->meta_len);
    session_store_u64(header + 8, transfer->clean_size);
    session_store_u64(header + 16, transfer->raw_size);
    uint64_t written = 0;
    return write(writer, header, sizeof(header)) && write(writer, payload->meta, payload->meta_len) &&
        (transfer->clean_size == 0 || (rtx_checkpoint_write_to(payload->clean, NULL, write, writer, &written, &transfer->error) &&
            written == transfer->clean_size)) &&
        (transfer->raw_size == 0 || (rtx_checkpoint_write_to(payload->raw, payload->clean, write, writer, &written, &transfer->error) &&
            written == transfer->raw_size));
}

static void *session_decode(void *argument)
{
    SessionTransfer *transfer = argument;
    RtxSession *payload = transfer->payload;
    unsigned char header[SESSION_HEADER_SIZE];
    uint64_t reservation = 0;
    if (!session_read(transfer->fd, header, sizeof(header)))
        goto finished;

    uint64_t meta = session_load_u64(header), clean = session_load_u64(header + 8), raw = session_load_u64(header + 16);
    uint64_t clean_bytes = clean == 0 ? 0 : rtx_checkpoint_import_bytes(clean, 0);
    uint64_t raw_bytes = raw == 0 ? 0 : rtx_checkpoint_import_bytes(raw, clean);
    if (meta == 0 || meta > SESSION_META_LIMIT || clean > RTX_DATABASE_MAX_BYTES || raw > RTX_DATABASE_MAX_BYTES ||
        sizeof(header) + meta + clean + raw > RTX_DATABASE_MAX_BYTES || (clean == 0 && raw == 0) ||
        (clean != 0 && clean_bytes == 0) || (raw != 0 && raw_bytes == 0))
    {
        transfer->failure = 500;
        rtx_error(&transfer->error, "Invalid stored checkpoint lengths");
        goto finished;
    }
    transfer->length = sizeof(header) + meta + clean + raw;
    uint64_t memory = meta + 1 + clean_bytes + raw_bytes;
    if (!session_reserve_import(transfer->sessions, memory, 0, NULL))
    {
        if (session_deadline_reached(transfer->sessions))
        {
            transfer->failure = 503;
            rtx_error(&transfer->error, "The checkpoint registry is shutting down");
        }
        else
        {
            transfer->failure = 429;
            rtx_error(&transfer->error, "Timed out waiting for host memory to import the checkpoint. Please retry.");
        }
        goto finished;
    }
    reservation = memory;
    payload->meta = malloc((size_t)meta + 1);
    if (payload->meta == NULL)
    {
        transfer->failure = 500;
        rtx_error(&transfer->error, "Cannot allocate stored checkpoint metadata");
        goto finished;
    }
    if (!session_read(transfer->fd, payload->meta, (size_t)meta) || memchr(payload->meta, 0, (size_t)meta) != NULL)
    {
        transfer->failure = 500;
        rtx_error(&transfer->error, "Invalid stored checkpoint metadata");
        goto finished;
    }
    payload->meta_len = (size_t)meta;
    payload->meta[meta] = '\0';
    rtx_host_budget_release(meta + 1);
    reservation -= meta + 1;
    if (clean != 0)
    {
        payload->clean = rtx_checkpoint_read_reserved(NULL, transfer->fd, UINT64_MAX, clean, &reservation, &transfer->error);
        if (payload->clean == NULL)
        {
            transfer->failure = 500;
            goto finished;
        }
    }
    if (raw != 0)
    {
        payload->raw = rtx_checkpoint_read_reserved(payload->clean, transfer->fd, UINT64_MAX, raw, &reservation, &transfer->error);
        if (payload->raw == NULL)
        {
            transfer->failure = 500;
            goto finished;
        }
    }
    transfer->ok = session_stream_finished(transfer->fd);
    if (!transfer->ok)
    {
        transfer->failure = 500;
        rtx_error(&transfer->error, "Invalid data after stored checkpoint");
    }

finished:
    if (transfer->failure != 0)
        atomic_store_explicit(&transfer->decoder_stopped, true, memory_order_release);
    close(transfer->fd);
    if (reservation != 0)
        rtx_host_budget_release(reservation);
    return NULL;
}

static int session_put(RtxSessions *sessions, RtxSessionSlot *slot, RtxSession *payload, bool *uploaded, RtxError *error)
{
    SessionTransfer transfer = {.payload=payload};
    if (payload->clean != NULL)
        transfer.clean_size = rtx_checkpoint_size(payload->clean);
    if (payload->raw != NULL)
        transfer.raw_size = payload->clean == NULL ? rtx_checkpoint_size(payload->raw) : rtx_checkpoint_suffix_size(payload->raw, payload->clean);
    transfer.length = SESSION_HEADER_SIZE + payload->meta_len + transfer.clean_size + transfer.raw_size;
    if (transfer.length > RTX_DATABASE_MAX_BYTES)
    {
        rtx_error(error, "Checkpoint %.32s exceeds the database object limit", slot->id);
        return 503;
    }
    uint64_t start = rtx_request_log_now_us();
    int status = rtx_database_put_encode_until(sessions->ip, slot->id, transfer.length, session_encode, &transfer, &sessions->deadline_ms, NULL);
    uint64_t end = rtx_request_log_now_us();
    if (status == 204)
        return 204;
    if (status == 500)
    {
        rtx_error(error, "The checkpoint database reported an internal error while storing checkpoint %.32s. The checkpoint remains local.",
            slot->id);
        return 500;
    }
    if (status == 507)
    {
        rtx_error(error, "The checkpoint database has insufficient space. Checkpoint %.32s remains local.", slot->id);
        return 507;
    }
    if (status == 201)
    {
        *uploaded = true;
        printf("checkpoint saved id=%s start_us=%" PRIu64 " end_us=%" PRIu64 " bytes=%" PRIu64 "\n",
            slot->id, start, end, transfer.length);
        fflush(stdout);
        return 204;
    }
    rtx_error(error, "Cannot export checkpoint %.32s (database status %d)%s%s", slot->id, status,
        transfer.error.message[0] == '\0' ? "" : ": ", transfer.error.message);
    return 503;
}

static bool session_import_stream(int stream[2])
{
    int pipe_fd[2];
    if (pipe2(pipe_fd, O_CLOEXEC) == 0)
    {
        if (fcntl(pipe_fd[1], F_SETPIPE_SZ, 1024 * 1024) >= 1024 * 1024 && fcntl(pipe_fd[1], F_SETFL, O_NONBLOCK) == 0)
        {
            stream[0] = pipe_fd[1];
            stream[1] = pipe_fd[0];
            return true;
        }
        close(pipe_fd[0]);
        close(pipe_fd[1]);
    }
    return socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, stream) == 0;
}

static int session_get(RtxSessions *sessions, RtxSessionSlot *slot, RtxSession *payload, RtxRequestLog *log, RtxError *error)
{
    SessionTransfer transfer = {.sessions=sessions, .payload=payload};
    int stream[2];
    if (!session_import_stream(stream))
    {
        rtx_error(error, "Cannot open a checkpoint import stream: %s", strerror(errno));
        return 500;
    }
    pthread_t decoder;
    transfer.fd = stream[1];
    atomic_init(&transfer.decoder_stopped, false);
    int started = pthread_create(&decoder, NULL, session_decode, &transfer);
    if (started != 0)
    {
        close(stream[0]);
        close(stream[1]);
        rtx_error(error, "Cannot start checkpoint decoder: %s", strerror(started));
        return 500;
    }
    uint64_t length = 0, start = rtx_request_log_now_us();
    int status = rtx_database_get_until(sessions->ip, slot->id, stream[0], &length, &sessions->deadline_ms);
    /* Closing our endpoint delivers EOF to the decoder. Only a rejection already
     * observed here could have caused the database client's downstream write to fail. */
    bool decoder_stopped = atomic_load_explicit(&transfer.decoder_stopped, memory_order_acquire);
    close(stream[0]);
    pthread_join(decoder, NULL);
    bool ok = status == 200 && transfer.ok && transfer.length == length;
    if (log != NULL)
    {
        const uint32_t *ids;
        RtxCheckpoint *visible = payload->raw != NULL ? payload->raw : payload->clean;
        rtx_request_log_add(log, (RtxRequestAction){.kind=RTX_REQUEST_RESTORE, .source=RTX_REQUEST_SOURCE_DATABASE,
            .destination=RTX_REQUEST_SOURCE_HOST, .start_us=start, .end_us=rtx_request_log_now_us(),
            .tokens=ok ? rtx_checkpoint_tokens(visible, &ids) : 0, .bytes=length, .failed=!ok});
    }
    if (ok)
        return 200;
    if (status == 404)
    {
        rtx_error(error, "Checkpoint %.32s was not found", slot->id);
        return 404;
    }
    if (status == 500)
    {
        rtx_error(error, "The checkpoint database reported an internal error while reading checkpoint %.32s", slot->id);
        return 500;
    }
    if (status != 200 && !decoder_stopped)
    {
        rtx_error(error, "Cannot download checkpoint %.32s from the database (status %d)", slot->id, status);
        return 503;
    }
    rtx_error(error, "Cannot import checkpoint %.32s: %s", slot->id,
        transfer.error.message[0] != '\0' ? transfer.error.message : "Invalid checkpoint envelope");
    return transfer.failure != 0 ? transfer.failure : 500;
}

static bool prefix_match(const RtxPrefixLease *lease, const RtxCheckpoint *checkpoint)
{
    const uint32_t *tokens;
    return rtx_checkpoint_tokens(checkpoint, &tokens) == lease->count &&
        memcmp(tokens, lease->tokens, (size_t)lease->count * sizeof(*tokens)) == 0;
}

static void *prefix_decode(void *argument)
{
    PrefixTransfer *transfer = argument;
    unsigned char data;
    ssize_t received;
    do
        received = recv(transfer->fd, &data, sizeof(data), MSG_PEEK);
    while (received < 0 && errno == EINTR);
    uint64_t reservation = 0;
    if (received > 0)
    {
        uint64_t bytes = rtx_checkpoint_import_bytes(transfer->length, 0);
        if (bytes != 0 && session_reserve_import(transfer->lease->sessions, bytes, transfer->expires_at, &transfer->stopped))
        {
            reservation = bytes;
            transfer->checkpoint = rtx_checkpoint_read_reserved(NULL, transfer->fd, UINT64_MAX, transfer->length, &reservation, NULL);
            transfer->ok = transfer->checkpoint != NULL && prefix_match(transfer->lease, transfer->checkpoint) &&
                session_stream_finished(transfer->fd);
        }
    }
    close(transfer->fd);
    if (reservation != 0)
        rtx_host_budget_release(reservation);
    return NULL;
}

static int prefix_get(const RtxPrefixLease *lease, uint64_t expected, uint64_t expires_at, RtxRequestLog *log,
    bool (*cancelled)(void *), void *cancel_user, RtxCheckpoint **checkpoint)
{
    int stream[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, stream) != 0)
        return 503;
    PrefixTransfer transfer = {.lease=lease, .length=expected, .expires_at=expires_at, .fd=stream[1]};
    atomic_init(&transfer.stopped, false);
    pthread_t decoder;
    if (pthread_create(&decoder, NULL, prefix_decode, &transfer) != 0)
    {
        close(stream[0]);
        close(stream[1]);
        return 503;
    }
    uint64_t start = rtx_request_log_now_us();
    RtxSessions *sessions = lease->sessions;
    int status = rtx_database_get_prefix(sessions->prefix_ip, lease->slot->id, stream[0], expected, &sessions->deadline_ms,
        cancelled, cancel_user, expires_at);
    if (status != 200)
    {
        pthread_mutex_lock(&sessions->mutex);
        atomic_store_explicit(&transfer.stopped, true, memory_order_relaxed);
        pthread_cond_broadcast(&sessions->changed);
        pthread_mutex_unlock(&sessions->mutex);
    }
    close(stream[0]);
    pthread_join(decoder, NULL);
    bool ok = status == 200 && transfer.ok;
    if (log != NULL && status == 200)
        rtx_request_log_add(log, (RtxRequestAction){.kind=RTX_REQUEST_RESTORE, .source=RTX_REQUEST_SOURCE_DATABASE,
            .destination=RTX_REQUEST_SOURCE_HOST, .start_us=start, .end_us=rtx_request_log_now_us(),
            .tokens=ok ? lease->count : 0, .bytes=expected, .failed=!ok});
    if (ok)
    {
        *checkpoint = transfer.checkpoint;
        return 200;
    }
    if (status == 200)
    {
        printf("Shared prefix %s could not be decoded or its tokens differ\n", lease->slot->id);
        fflush(stdout);
    }
    rtx_checkpoint_release(transfer.checkpoint);
    return status == 404 ? 404 : 503;
}

static void prefix_insert_payload(RtxSessionSlot *slot, RtxSession *payload)
{
    assert(slot->current == NULL && slot->payloads == NULL);
    payload->slot = slot;
    payload->refs = 1;
    slot->current = slot->payloads = payload;
}

RtxPrefixLease *rtx_prefix_acquire(RtxSessions *sessions, const char id[65], const uint32_t *tokens, uint32_t count,
    RtxCheckpoint **resume, bool *builder, RtxRequestLog *log, bool (*cancelled)(void *), void *cancel_user)
{
    *resume = NULL;
    *builder = false;
    if (sessions == NULL || id == NULL || tokens == NULL || count < 8192 || strspn(id, "0123456789abcdef") != 64 || id[64] != '\0')
        return NULL;
    uint64_t expected = rtx_checkpoint_size_for_tokens(count);
    if (expected == 0 || expected > RTX_DATABASE_MAX_BYTES)
        return NULL;
    RtxPrefixLease *lease = malloc(sizeof(*lease));
    if (lease == NULL)
        return NULL;
    *lease = (RtxPrefixLease){.sessions=sessions, .tokens=tokens, .count=count};
    /* Bound optional waits while allowing larger restores time to stream over the network. */
    uint64_t expires_at = session_now() + 4000 + 4000 * ((expected + (UINT64_C(1) << 30) - 1) >> 30);

    for (;;)
    {
        if (cancelled != NULL && cancelled(cancel_user))
            break;
        pthread_mutex_lock(&sessions->mutex);
        if (atomic_load_explicit(&sessions->deadline_ms, memory_order_relaxed) != 0)
        {
            pthread_mutex_unlock(&sessions->mutex);
            break;
        }
        RtxSessionSlot *slot = lease->slot;
        if (slot == NULL)
        {
            slot = session_find(sessions, id);
            if (slot == NULL)
            {
                slot = calloc(1, sizeof(*slot));
                if (slot == NULL)
                {
                    pthread_mutex_unlock(&sessions->mutex);
                    break;
                }
                memcpy(slot->id, id, sizeof(slot->id));
                slot->prefix = true;
                session_insert(sessions, slot);
            }
            slot->prefix_refs++;
            lease->slot = slot;
        }
        if (slot->current != NULL)
        {
            RtxCheckpoint *checkpoint = slot->current->raw;
            pthread_mutex_unlock(&sessions->mutex);
            if (prefix_match(lease, checkpoint))
            {
                lease->lookup_status = 200;
                *resume = checkpoint;
                return lease;
            }
            break;
        }
        bool can_fetch = slot->prefix_lookup_status == 0 && session_now() < expires_at;
        if (slot->loading || slot->builder != NULL || (can_fetch && (sessions->prefix_loading || sessions->loading >= 2)))
        {
            session_wait(sessions);
            pthread_mutex_unlock(&sessions->mutex);
            continue;
        }
        if (!can_fetch)
        {
            if (slot->prefix_lookup_status == 0)
                slot->prefix_lookup_status = 503;
            lease->lookup_status = slot->prefix_lookup_status;
            slot->builder = lease;
            *builder = true;
            pthread_mutex_unlock(&sessions->mutex);
            return lease;
        }
        slot->loading = true;
        sessions->prefix_loading = true;
        sessions->loading++;
        pthread_mutex_unlock(&sessions->mutex);

        RtxSession *payload = calloc(1, sizeof(*payload));
        int status = payload != NULL ? prefix_get(lease, expected, expires_at, log, cancelled, cancel_user, &payload->raw) : 503;
        if (status != 200)
        {
            free(payload);
            payload = NULL;
        }
        bool abandoned = payload == NULL && cancelled != NULL && cancelled(cancel_user);
        pthread_mutex_lock(&sessions->mutex);
        sessions->loading--;
        sessions->prefix_loading = false;
        slot->loading = false;
        slot->prefix_lookup_status = abandoned ? 0 : status;
        if (payload != NULL)
        {
            slot->may_be_remote = true;
            prefix_insert_payload(slot, payload);
        }
        pthread_cond_broadcast(&sessions->changed);
        pthread_mutex_unlock(&sessions->mutex);
        if (abandoned)
            break;
    }
    rtx_prefix_release(lease, false);
    return NULL;
}

bool rtx_prefix_cache_outcome(const RtxPrefixLease *lease, bool *hit)
{
    if (lease == NULL || (lease->lookup_status != 200 && lease->lookup_status != 404))
        return false;
    *hit = lease->lookup_status == 200;
    return true;
}

void rtx_prefix_ready(void *argument, RtxCheckpoint *checkpoint)
{
    RtxPrefixLease *lease = argument;
    RtxSessions *sessions = lease->sessions;
    RtxSessionSlot *slot = lease->slot;
    RtxSession *payload = prefix_match(lease, checkpoint) ? calloc(1, sizeof(*payload)) : NULL;
    pthread_mutex_lock(&sessions->mutex);
    if (slot->builder == lease)
    {
        slot->builder = NULL;
        if (payload != NULL && !session_deadline_reached(sessions))
        {
            payload->raw = rtx_checkpoint_retain(checkpoint);
            prefix_insert_payload(slot, payload);
            sessions->prefix_pending++;
            if (sessions->engine != NULL && rtx_checkpoint_on_device(checkpoint))
                rtx_engine_set_checkpoint_reclaimable(sessions->engine, true);
            payload = NULL;
        }
        pthread_cond_broadcast(&sessions->changed);
    }
    pthread_mutex_unlock(&sessions->mutex);
    free(payload);
}

void rtx_prefix_release(RtxPrefixLease *lease, bool used)
{
    if (lease == NULL)
        return;
    if (lease->slot != NULL)
    {
        RtxSessions *sessions = lease->sessions;
        RtxSessionSlot *slot = lease->slot;
        pthread_mutex_lock(&sessions->mutex);
        if (slot->builder == lease)
            slot->builder = NULL;
        if (used && lease->lookup_status == 200)
            session_hit(slot);
        assert(slot->prefix_refs != 0);
        slot->prefix_refs--;
        session_reap(sessions, slot);
        pthread_cond_broadcast(&sessions->changed);
        pthread_mutex_unlock(&sessions->mutex);
    }
    free(lease);
}

int rtx_session_acquire_logged(RtxSessions *sessions, const char *id, RtxSession **result, RtxRequestLog *log, RtxError *error)
{
    *result = NULL;
    if (!rtx_session_id_valid(id))
    {
        rtx_error(error, "Checkpoint ID must contain 32 lowercase hexadecimal characters");
        return 400;
    }
    pthread_mutex_lock(&sessions->mutex);
    for (;;)
    {
        if (atomic_load_explicit(&sessions->deadline_ms, memory_order_relaxed) != 0)
        {
            pthread_mutex_unlock(&sessions->mutex);
            rtx_error(error, "The checkpoint registry is shutting down");
            return 503;
        }
        RtxSessionSlot *slot = session_find(sessions, id);
        if (slot != NULL && slot->retired)
        {
            pthread_mutex_unlock(&sessions->mutex);
            rtx_error(error, "Checkpoint %.32s was not found", id);
            return 404;
        }
        if (slot != NULL && slot->current != NULL)
        {
            slot->observed = true;
            slot->current->refs++;
            *result = slot->current;
            pthread_mutex_unlock(&sessions->mutex);
            return 200;
        }
        if ((slot != NULL && slot->loading) || sessions->loading == 2)
        {
            session_wait(sessions);
            continue;
        }
        RtxSession *payload = calloc(1, sizeof(*payload));
        bool new_slot = slot == NULL;
        if (new_slot)
            slot = calloc(1, sizeof(*slot));
        if (payload == NULL || slot == NULL)
        {
            free(payload);
            if (new_slot)
                free(slot);
            pthread_mutex_unlock(&sessions->mutex);
            rtx_error(error, "Cannot allocate a checkpoint registry record");
            return 500;
        }
        if (new_slot)
        {
            memcpy(slot->id, id, 33);
            session_insert(sessions, slot);
        }
        slot->loading = true;
        sessions->loading++;
        pthread_mutex_unlock(&sessions->mutex);

        int status = session_get(sessions, slot, payload, log, error);
        pthread_mutex_lock(&sessions->mutex);
        sessions->loading--;
        slot->loading = false;
        if (status == 200 && !slot->retired)
        {
            payload->slot = slot;
            payload->refs = 2;
            payload->imported = true;
            payload->next = slot->payloads;
            slot->payloads = payload;
            slot->may_be_remote = true;
            slot->current = payload;
            *result = payload;
        }
        else
        {
            if (status == 200)
            {
                status = 404;
                rtx_error(error, "Checkpoint %.32s was not found", id);
            }
            session_reap(sessions, slot);
        }
        pthread_cond_broadcast(&sessions->changed);
        pthread_mutex_unlock(&sessions->mutex);
        if (status != 200)
            session_dispose(payload);
        return status;
    }
}

void rtx_session_mark_used(RtxSessions *sessions, RtxSession *payload)
{
    if (payload == NULL)
        return;
    pthread_mutex_lock(&sessions->mutex);
    session_hit(payload->slot);
    pthread_mutex_unlock(&sessions->mutex);
}

void rtx_session_release(RtxSessions *sessions, RtxSession *payload)
{
    if (payload == NULL)
        return;
    pthread_mutex_lock(&sessions->mutex);
    RtxSessionSlot *slot = payload->slot;
    RtxSession *dispose = session_drop(payload);
    session_reap(sessions, slot);
    pthread_cond_broadcast(&sessions->changed);
    pthread_mutex_unlock(&sessions->mutex);
    session_dispose(dispose);
}

RtxCheckpoint *rtx_session_raw(RtxSession *session)
{
    return session->raw;
}

RtxCheckpoint *rtx_session_clean(RtxSession *session)
{
    return session->clean;
}

const char *rtx_session_meta(RtxSession *session)
{
    return session->meta;
}

int rtx_session_commit(RtxSessions *sessions, RtxSession *parent, RtxCheckpoint *raw, RtxCheckpoint *clean,
    const char *meta, size_t meta_len, char id[33], RtxError *error)
{
    if ((raw == NULL && clean == NULL) || meta == NULL || meta_len == 0 || meta_len > SESSION_META_LIMIT ||
        memchr(meta, 0, meta_len) != NULL)
    {
        rtx_error(error, "Cannot commit a checkpoint without valid session metadata and state");
        return 500;
    }
    if (clean != NULL && raw != NULL && rtx_checkpoint_suffix_size(raw, clean) == 0)
    {
        rtx_error(error, "The raw checkpoint must extend its clean checkpoint");
        return 500;
    }
    if (!rtx_host_budget_try_reserve(meta_len + 1))
    {
        rtx_error(error, "Insufficient host memory to commit checkpoint metadata");
        return 503;
    }
    RtxSessionSlot *slot = calloc(1, sizeof(*slot));
    RtxSession *payload = calloc(1, sizeof(*payload));
    char *copy = malloc(meta_len + 1);
    if (slot == NULL || payload == NULL || copy == NULL)
    {
        free(slot);
        free(payload);
        free(copy);
        rtx_host_budget_release(meta_len + 1);
        rtx_error(error, "Cannot allocate checkpoint session metadata");
        return 503;
    }
    memcpy(copy, meta, meta_len);
    copy[meta_len] = '\0';
    rtx_host_budget_release(meta_len + 1);
    *payload = (RtxSession){.slot=slot, .raw=raw, .clean=clean, .meta=copy, .meta_len=meta_len, .refs=1};
    for (;;)
    {
        if (!session_random_id(slot->id))
        {
            rtx_error(error, "Cannot generate a checkpoint ID: %s", strerror(errno));
            break;
        }
        pthread_mutex_lock(&sessions->mutex);
        if (session_deadline_reached(sessions) || sessions->closing)
        {
            pthread_mutex_unlock(&sessions->mutex);
            rtx_error(error, "The checkpoint registry is shutting down");
            break;
        }
        if (session_find(sessions, slot->id) != NULL)
        {
            pthread_mutex_unlock(&sessions->mutex);
            continue;
        }
        slot->current = payload;
        slot->payloads = payload;
        slot->publishing = true;
        assert(parent == NULL || session_find(sessions, parent->slot->id) == parent->slot);
        session_insert(sessions, slot);
        memcpy(id, slot->id, 33);
        if (sessions->engine != NULL && ((raw != NULL && rtx_checkpoint_on_device(raw)) || (clean != NULL && rtx_checkpoint_on_device(clean))))
            rtx_engine_set_checkpoint_reclaimable(sessions->engine, true);
        pthread_cond_broadcast(&sessions->changed);
        pthread_mutex_unlock(&sessions->mutex);
        return 200;
    }
    free(payload);
    free(copy);
    free(slot);
    return 503;
}

static RtxSession *session_retire(RtxSessions *sessions, RtxSessionSlot *slot)
{
    if (slot->retired)
        return NULL;
    slot->retired = true;
    slot->retry_at = 0;
    if (slot->may_be_remote)
        sessions->delete_pending++;
    RtxSession *dispose = session_drop_current(slot);
    session_reap(sessions, slot);
    return dispose;
}

void rtx_session_publish(RtxSessions *sessions, RtxSession *parent, const char *successor_id, bool delivered)
{
    pthread_mutex_lock(&sessions->mutex);
    RtxSessionSlot *successor = session_find(sessions, successor_id);
    assert(successor != NULL && successor->publishing);
    RtxSession *dispose = NULL;
    if (delivered && parent != NULL)
    {
        uint64_t now = session_now();
        double heat = session_heat(successor, now) + session_heat(parent->slot, now);
        successor->hits = heat < 255 ? heat : 255;
        successor->heat_at = now;
        if (successor->last_used < parent->slot->last_used)
            successor->last_used = parent->slot->last_used;
        dispose = session_retire(sessions, parent->slot);
    }
    if (!delivered && !successor->observed)
        dispose = session_retire(sessions, successor);
    successor->publishing = false;
    session_reap(sessions, successor);
    pthread_cond_broadcast(&sessions->changed);
    pthread_mutex_unlock(&sessions->mutex);
    session_dispose(dispose);
}

static int session_confirm_remote(RtxSessions *sessions, const char *id, RtxError *error)
{
    int status = rtx_database_probe_until(sessions->ip, id, &sessions->deadline_ms);
    switch (status)
    {
        case 304:
            return 204;
        case 404:
            rtx_error(error, "Checkpoint %.32s was not found", id);
            return 404;
        case 500:
            rtx_error(error, "The checkpoint database reported an internal error while checking checkpoint %.32s", id);
            return 500;
        default:
            rtx_error(error, "Cannot check checkpoint %.32s in the database (status %d)", id, status);
            return 503;
    }
}

static int session_write(RtxSessions *sessions, RtxSessionSlot *slot, RtxSession *payload, RtxError *error)
{
    bool uploaded = false;
    RtxError last_error = {0};
    /* Another instance can retire this ID. An imported read copy cannot publish it again. */
    int status = payload->imported ? session_confirm_remote(sessions, slot->id, &last_error) :
        session_put(sessions, slot, payload, &uploaded, &last_error);
    if (error != NULL)
        *error = last_error;
    pthread_mutex_lock(&sessions->mutex);
    slot->writing = false;
    if (status == 204 || status == 404)
    {
        if (slot->current == payload)
        {
            RtxSession *discard = session_drop_current(slot);
            assert(discard == NULL);
            (void)discard;
            if (sessions->closing)
            {
                atomic_store_explicit(&sessions->deadline_ms, session_now() + SESSION_EXPORT_RETRY_MS, memory_order_relaxed);
                if (status == 204)
                {
                    if (uploaded)
                        sessions->shutdown_uploaded++;
                    else
                        sessions->shutdown_remote++;
                }
            }
        }
    }
    else if (!slot->retired)
    {
        slot->retry_at = session_now() + 1000;
        snprintf(slot->last_error, sizeof(slot->last_error), "%.255s", last_error.message);
    }
    RtxSession *dispose = session_drop(payload);
    bool retired = slot->retired;
    session_reap(sessions, slot);
    pthread_cond_broadcast(&sessions->changed);
    pthread_mutex_unlock(&sessions->mutex);
    session_dispose(dispose);
    if (retired)
    {
        rtx_error(error, "Checkpoint was superseded while being exported");
        return 404;
    }
    return status;
}

int rtx_session_export(RtxSessions *sessions, const char *id, RtxError *error)
{
    if (!rtx_session_id_valid(id))
    {
        rtx_error(error, "Checkpoint ID must contain 32 lowercase hexadecimal characters");
        return 400;
    }
    pthread_mutex_lock(&sessions->mutex);
    for (;;)
    {
        if (session_deadline_reached(sessions) || sessions->closing)
        {
            pthread_mutex_unlock(&sessions->mutex);
            rtx_error(error, "The checkpoint registry is shutting down");
            return 503;
        }
        RtxSessionSlot *slot = session_find(sessions, id);
        if (slot != NULL && slot->retired)
            break;
        if (slot == NULL || (slot->current == NULL && !slot->loading))
        {
            pthread_mutex_unlock(&sessions->mutex);
            return session_confirm_remote(sessions, id, error);
        }
        if (slot->writing || slot->spilling || slot->loading)
        {
            session_wait(sessions);
            continue;
        }
        slot->writing = slot->may_be_remote = true;
        slot->observed = true;
        RtxSession *payload = slot->current;
        payload->refs++;
        pthread_mutex_unlock(&sessions->mutex);
        return session_write(sessions, slot, payload, error);
    }
    pthread_mutex_unlock(&sessions->mutex);
    rtx_error(error, "Checkpoint %.32s was not found", id);
    return 404;
}

static void session_delete(RtxSessions *sessions, RtxSessionSlot *slot)
{
    int status = rtx_database_delete_until(sessions->ip, slot->id, &sessions->deadline_ms);
    pthread_mutex_lock(&sessions->mutex);
    slot->deleting = false;
    if (status == 204 || status == 404)
    {
        sessions->delete_pending--;
        slot->may_be_remote = false;
        if (sessions->closing)
            atomic_store_explicit(&sessions->deadline_ms, session_now() + SESSION_EXPORT_RETRY_MS, memory_order_relaxed);
    }
    else
    {
        slot->retry_at = session_now() + 1000;
        snprintf(slot->last_error, sizeof(slot->last_error), "Database DELETE returned status %d", status);
    }
    session_reap(sessions, slot);
    pthread_cond_broadcast(&sessions->changed);
    pthread_mutex_unlock(&sessions->mutex);
}

static bool session_spill_checkpoint(RtxCheckpoint *checkpoint)
{
    return checkpoint == NULL || !rtx_checkpoint_on_device(checkpoint) || rtx_checkpoint_spill(checkpoint, NULL);
}

static bool session_spill(RtxSessions *sessions, RtxSessionSlot *slot, RtxSession *payload)
{
    bool raw = session_spill_checkpoint(payload->raw);
    bool clean = session_spill_checkpoint(payload->clean);
    pthread_mutex_lock(&sessions->mutex);
    slot->spilling = false;
    if (!raw || !clean)
        slot->spill_at = session_now() + 1000;
    RtxSession *dispose = session_drop(payload);
    session_reap(sessions, slot);
    pthread_cond_broadcast(&sessions->changed);
    pthread_mutex_unlock(&sessions->mutex);
    session_dispose(dispose);
    return raw && clean;
}

static bool session_gpu_reclaimable(RtxSessions *sessions)
{
    for (RtxSessionSlot *slot = sessions->oldest; slot != NULL; slot = slot->newer)
        for (RtxSession *payload = slot->payloads; payload != NULL; payload = payload->next)
            if (session_payload_gpu(payload))
                return true;
    return false;
}

typedef enum
{
    SESSION_NO_WORK,
    SESSION_DELETE,
    SESSION_SPILL,
    SESSION_EXPORT,
    SESSION_PREEMPT_PREFIX,
    SESSION_DROP_PREFIX
} SessionWork;

static void *session_worker(void *argument)
{
    RtxSessions *sessions = argument;
    bool gpu_pressure = false;
    for (;;)
    {
        uint64_t available = rtx_host_budget_available();
        pthread_mutex_lock(&sessions->mutex);
        uint64_t now = session_now();
        uint64_t deadline = atomic_load_explicit(&sessions->deadline_ms, memory_order_relaxed);
        if (deadline != 0 && now >= deadline)
        {
            pthread_mutex_unlock(&sessions->mutex);
            break;
        }
        if (sessions->engine != NULL)
        {
            bool reclaimable = session_gpu_reclaimable(sessions);
            rtx_engine_set_checkpoint_reclaimable(sessions->engine, reclaimable);
            gpu_pressure = (rtx_engine_take_checkpoint_pressure(sessions->engine) || gpu_pressure) && reclaimable;
        }
        if (sessions->prefix_preempted != NULL && !sessions->prefix_preempted->writing && (!gpu_pressure || deadline != 0))
        {
            sessions->prefix_preempted = NULL;
            pthread_cond_broadcast(&sessions->changed);
        }
        bool host_pressure = available < sessions->ram_target || sessions->waiting_ram != 0;
        RtxSessionSlot *candidate = NULL;
        RtxSession *payload = NULL;
        SessionWork work = SESSION_NO_WORK;
        double lowest_heat = 0;
        bool fallback = false, pending = sessions->delete_pending != 0;
        if (pending || deadline != 0 || host_pressure || gpu_pressure)
            for (RtxSessionSlot *slot = sessions->oldest; slot != NULL; slot = slot->newer)
            {
                if (slot->retired)
                {
                    if (slot->may_be_remote && !slot->writing && !slot->loading && !slot->deleting && now >= slot->retry_at &&
                        (deadline == 0 || candidate == NULL || slot->retry_at < candidate->retry_at))
                    {
                        candidate = slot;
                        work = SESSION_DELETE;
                        if (deadline == 0 || slot->retry_at == 0)
                            break;
                    }
                }
                RtxSession *current = slot->current;
                pending = pending || (!slot->prefix && current != NULL);
                if (slot->spilling || (slot->writing && !slot->prefix))
                    continue;
                SessionWork action = SESSION_NO_WORK;
                bool unsaved = false;
                RtxSession *entry = current;
                if (slot->prefix)
                {
                    if (deadline != 0 || current == NULL)
                        continue;
                    bool on_gpu = session_payload_gpu(current);
                    if (gpu_pressure && on_gpu && (!host_pressure || slot->prefix_refs != 0) && now >= slot->spill_at)
                        action = SESSION_SPILL;
                    else if (slot->prefix_refs == 0 && (slot->may_be_remote || (!session_shutting_down(sessions) && (slot->upload_attempted || slot->writing))) &&
                        (on_gpu ? gpu_pressure : host_pressure))
                    {
                        action = SESSION_DROP_PREFIX;
                        unsaved = !slot->may_be_remote;
                    }
                    if (slot->writing)
                    {
                        if (action == SESSION_NO_WORK || !on_gpu || !gpu_pressure || sessions->prefix_preempted == slot)
                            continue;
                        action = SESSION_PREEMPT_PREFIX;
                    }
                }
                else
                {
                    if (deadline == 0 && gpu_pressure && now >= slot->spill_at)
                        for (RtxSession *it = slot->payloads; it != NULL; it = it->next)
                            if ((!host_pressure || it != current || it->refs != 1) && session_payload_gpu(it))
                            {
                                action = SESSION_SPILL;
                                entry = it;
                                break;
                            }
                    if (action == SESSION_NO_WORK && current != NULL && current->refs == 1 && !slot->publishing && now >= slot->retry_at)
                    {
                        bool raw_gpu = session_checkpoint_gpu(current->raw), clean_gpu = session_checkpoint_gpu(current->clean);
                        bool on_host = (current->raw != NULL && !raw_gpu) || (current->clean != NULL && !clean_gpu);
                        if (deadline != 0 || (gpu_pressure && (raw_gpu || clean_gpu)) || (host_pressure && on_host))
                            action = SESSION_EXPORT;
                    }
                }
                if (action == SESSION_NO_WORK)
                    continue;
                double heat = session_heat(slot, now);
                if (candidate == NULL || (deadline != 0 ? slot->retry_at < candidate->retry_at :
                    (fallback && !unsaved) || (fallback == unsaved &&
                    (heat < lowest_heat || (heat == lowest_heat && slot->last_used < candidate->last_used)))))
                {
                    candidate = slot;
                    payload = entry;
                    work = action;
                    lowest_heat = heat;
                    fallback = unsaved;
                    if (deadline != 0 && slot->retry_at == 0)
                        break;
                }
            }
        /* Its encoder owns a GPU read pin until the cancelled stream has unwound. */
        if (sessions->prefix_preempted != NULL && sessions->prefix_preempted->writing && deadline == 0 && work != SESSION_DELETE)
        {
            session_wait(sessions);
            pthread_mutex_unlock(&sessions->mutex);
            continue;
        }
        if (candidate == NULL)
        {
            if (sessions->closing && !pending)
            {
                pthread_mutex_unlock(&sessions->mutex);
                break;
            }
            session_wait(sessions);
            pthread_mutex_unlock(&sessions->mutex);
            continue;
        }
        if (work == SESSION_PREEMPT_PREFIX)
        {
            sessions->prefix_preempted = candidate;
            atomic_store_explicit(&sessions->prefix_upload_deadline_ms, now, memory_order_relaxed);
            pthread_mutex_unlock(&sessions->mutex);
            continue;
        }
        if (sessions->prefix_preempted == candidate)
            sessions->prefix_preempted = NULL;
        if (work == SESSION_DROP_PREFIX)
        {
            char discarded[65] = {0};
            if (!candidate->may_be_remote)
            {
                if (session_shutting_down(sessions))
                {
                    pthread_mutex_unlock(&sessions->mutex);
                    continue;
                }
                sessions->prefix_pending--;
                memcpy(discarded, candidate->id, sizeof(discarded));
            }
            bool reclaiming = gpu_pressure && session_payload_gpu(payload);
            RtxSession *dispose = session_drop_current(candidate);
            assert(dispose == payload);
            session_reap(sessions, candidate);
            pthread_cond_broadcast(&sessions->changed);
            pthread_mutex_unlock(&sessions->mutex);
            session_dispose(dispose);
            if (reclaiming)
                gpu_pressure = false;
            if (*discarded != '\0')
            {
                printf("Evicted shared prefix %s after its database upload failed\n", discarded);
                fflush(stdout);
            }
            continue;
        }
        if (work == SESSION_DELETE)
            candidate->deleting = true;
        else
        {
            payload->refs++;
            if (work == SESSION_SPILL)
                candidate->spilling = true;
            else
                candidate->writing = candidate->may_be_remote = true;
        }
        pthread_mutex_unlock(&sessions->mutex);
        if (work == SESSION_DELETE)
            session_delete(sessions, candidate);
        else if (work == SESSION_SPILL)
            gpu_pressure = !session_spill(sessions, candidate, payload);
        else
        {
            bool reclaiming = gpu_pressure && session_payload_gpu(payload);
            if (session_write(sessions, candidate, payload, NULL) == 204 && reclaiming)
                gpu_pressure = false;
        }
    }
    return NULL;
}

static bool prefix_encode(RtxDatabaseWrite write, void *writer, void *argument)
{
    PrefixTransfer *transfer = argument;
    uint64_t written = 0;
    return rtx_checkpoint_write_to(transfer->checkpoint, NULL, write, writer, &written, NULL) && written == transfer->length;
}

static int prefix_put(RtxSessions *sessions, RtxSessionSlot *slot, RtxCheckpoint *checkpoint)
{
    PrefixTransfer transfer = {.checkpoint=checkpoint, .length=rtx_checkpoint_size(checkpoint)};
    if (transfer.length == 0 || transfer.length > RTX_DATABASE_MAX_BYTES)
        return 503;
    int status = rtx_database_put_encode_until(sessions->prefix_ip, slot->id, transfer.length, prefix_encode, &transfer,
        &sessions->prefix_retry_until, &sessions->prefix_upload_deadline_ms);
    if (status == 409 && rtx_database_probe_with_cutoff(sessions->prefix_ip, slot->id,
        &sessions->prefix_retry_until, &sessions->prefix_upload_deadline_ms) == 304)
        return 204;
    if (status == 201)
    {
        printf("shared prefix saved id=%s bytes=%" PRIu64 "\n", slot->id, transfer.length);
        fflush(stdout);
    }
    return status;
}

static void *prefix_worker(void *argument)
{
    RtxSessions *sessions = argument;
    pthread_mutex_lock(&sessions->mutex);
    for (;;)
    {
        uint64_t now = session_now();
        if (sessions->closing && now >= atomic_load_explicit(&sessions->prefix_retry_until, memory_order_relaxed))
            break;
        if (sessions->prefix_pending == 0)
        {
            if (sessions->closing)
                break;
            pthread_cond_wait(&sessions->changed, &sessions->mutex);
            continue;
        }
        RtxSessionSlot *candidate = NULL;
        for (RtxSessionSlot *slot = sessions->oldest; slot != NULL; slot = slot->newer)
            if (slot->prefix && slot->current != NULL && !slot->may_be_remote && !slot->spilling &&
                slot != sessions->prefix_preempted && now >= slot->retry_at && (candidate == NULL || slot->retry_at < candidate->retry_at))
            {
                candidate = slot;
                if (candidate->retry_at == 0)
                    break;
            }
        if (candidate == NULL)
        {
            session_wait(sessions);
            continue;
        }
        bool first = !candidate->upload_attempted;
        candidate->writing = true;
        atomic_store_explicit(&sessions->prefix_upload_deadline_ms, 0, memory_order_relaxed);
        RtxCheckpoint *checkpoint = candidate->current->raw;
        pthread_mutex_unlock(&sessions->mutex);
        int status = prefix_put(sessions, candidate, checkpoint);
        bool saved = status == 201 || status == 204;
        uint64_t deadline = atomic_load_explicit(&sessions->prefix_upload_deadline_ms, memory_order_relaxed);
        if (!saved && first && status != 409 && (deadline == 0 || session_now() < deadline))
        {
            printf("Cannot upload shared prefix %s to the database (status %d)\n", candidate->id, status);
            fflush(stdout);
        }
        pthread_mutex_lock(&sessions->mutex);
        candidate->upload_attempted = true;
        candidate->writing = false;
        if (saved)
        {
            candidate->may_be_remote = true;
            sessions->prefix_pending--;
            if (sessions->closing)
                atomic_store_explicit(&sessions->prefix_retry_until, session_now() + SESSION_EXPORT_RETRY_MS, memory_order_relaxed);
        }
        else
        {
            candidate->retry_at = session_now() + 1000;
            snprintf(candidate->last_error, sizeof(candidate->last_error), "Database PUT returned status %d", status);
        }
        pthread_cond_broadcast(&sessions->changed);
    }
    pthread_mutex_unlock(&sessions->mutex);
    return NULL;
}

RtxSessions *rtx_sessions_open(const char *checkpoint_ip, const char *prefix_ip, RtxError *error)
{
    unsigned char address[16];
    if (checkpoint_ip == NULL || (inet_pton(AF_INET, checkpoint_ip, address) != 1 && inet_pton(AF_INET6, checkpoint_ip, address) != 1))
    {
        rtx_error(error, "Checkpoint database address must be a literal IPv4 or IPv6 address");
        return NULL;
    }
    if (prefix_ip == NULL || (inet_pton(AF_INET, prefix_ip, address) != 1 && inet_pton(AF_INET6, prefix_ip, address) != 1))
    {
        rtx_error(error, "Prefix database address must be a literal IPv4 or IPv6 address");
        return NULL;
    }
    RtxSessions *sessions = calloc(1, sizeof(*sessions));
    if (sessions == NULL)
    {
        rtx_error(error, "Cannot allocate checkpoint registry");
        return NULL;
    }
    strcpy(sessions->ip, checkpoint_ip);
    strcpy(sessions->prefix_ip, prefix_ip);
    sessions->bucket_count = 64;
    sessions->buckets = calloc(sessions->bucket_count, sizeof(*sessions->buckets));
    if (sessions->buckets == NULL)
    {
        free(sessions);
        rtx_error(error, "Cannot allocate checkpoint registry index");
        return NULL;
    }
    atomic_init(&sessions->deadline_ms, 0);
    atomic_init(&sessions->prefix_retry_until, 0);
    atomic_init(&sessions->prefix_upload_deadline_ms, 0);
    sessions->ram_target = rtx_host_budget_export_target(SESSION_HEADER_SIZE + SESSION_META_LIMIT + rtx_checkpoint_max_pair_size());
    int status = pthread_mutex_init(&sessions->mutex, NULL);
    if (status == 0)
    {
        pthread_condattr_t attributes;
        status = pthread_condattr_init(&attributes);
        if (status == 0)
        {
            status = pthread_condattr_setclock(&attributes, CLOCK_MONOTONIC);
            if (status == 0)
                status = pthread_cond_init(&sessions->changed, &attributes);
            pthread_condattr_destroy(&attributes);
        }
        if (status == 0)
        {
            status = pthread_create(&sessions->worker, NULL, session_worker, sessions);
            if (status == 0)
            {
                status = pthread_create(&sessions->prefix_worker, NULL, prefix_worker, sessions);
                if (status == 0)
                    return sessions;
                pthread_mutex_lock(&sessions->mutex);
                sessions->closing = true;
                pthread_cond_broadcast(&sessions->changed);
                pthread_mutex_unlock(&sessions->mutex);
                pthread_join(sessions->worker, NULL);
            }
            pthread_cond_destroy(&sessions->changed);
        }
        pthread_mutex_destroy(&sessions->mutex);
    }
    free(sessions->buckets);
    free(sessions);
    rtx_error(error, "Cannot start checkpoint registry: %s", strerror(status));
    return NULL;
}

void rtx_sessions_set_engine(RtxSessions *sessions, RtxEngine *engine)
{
    pthread_mutex_lock(&sessions->mutex);
    sessions->engine = engine;
    pthread_mutex_unlock(&sessions->mutex);
}

void rtx_sessions_set_shutdown_flag(RtxSessions *sessions, const atomic_bool *stopping)
{
    pthread_mutex_lock(&sessions->mutex);
    sessions->shutdown_flag = stopping;
    pthread_mutex_unlock(&sessions->mutex);
}

void rtx_sessions_begin_shutdown(RtxSessions *sessions)
{
    if (sessions == NULL)
        return;
    pthread_mutex_lock(&sessions->mutex);
    sessions->shutting_down = true;
    pthread_mutex_unlock(&sessions->mutex);
}

void rtx_sessions_finish_exports(RtxSessions *sessions)
{
    if (sessions == NULL)
        return;
    pthread_mutex_lock(&sessions->mutex);
    if (sessions->closing)
    {
        while (!sessions->exports_finished)
            pthread_cond_wait(&sessions->changed, &sessions->mutex);
        pthread_mutex_unlock(&sessions->mutex);
        return;
    }
    sessions->shutting_down = sessions->closing = true;
    sessions->prefix_preempted = NULL;
    uint64_t deadline = session_now() + SESSION_EXPORT_RETRY_MS;
    atomic_store_explicit(&sessions->deadline_ms, deadline, memory_order_relaxed);
    atomic_store_explicit(&sessions->prefix_retry_until, deadline, memory_order_relaxed);
    pthread_cond_broadcast(&sessions->changed);
    pthread_mutex_unlock(&sessions->mutex);
    pthread_join(sessions->worker, NULL);
    pthread_join(sessions->prefix_worker, NULL);
    pthread_mutex_lock(&sessions->mutex);
    sessions->exports_finished = true;
    pthread_cond_broadcast(&sessions->changed);
    pthread_mutex_unlock(&sessions->mutex);
}

bool rtx_sessions_close(RtxSessions *sessions, RtxError *error)
{
    if (sessions == NULL)
        return true;
    rtx_sessions_finish_exports(sessions);
    if (sessions->engine != NULL)
        rtx_engine_set_checkpoint_reclaimable(sessions->engine, false);
    size_t unsaved = 0, unsaved_prefixes = 0, undeleted = 0;
    for (RtxSessionSlot *slot = sessions->oldest; slot != NULL;)
    {
        RtxSessionSlot *next = slot->newer;
        if (slot->prefix)
        {
            assert(slot->prefix_refs == 0 && slot->builder == NULL && !slot->loading && !slot->writing);
            if (slot->current != NULL && !slot->may_be_remote)
            {
                unsaved_prefixes++;
                printf("Shared prefix %s could not be persisted before shutdown: %s\n", slot->id,
                    slot->last_error[0] == '\0' ? "Shutdown deadline reached" : slot->last_error);
            }
            session_dispose(slot->current);
            free(slot);
            slot = next;
            continue;
        }
        if (slot->current != NULL)
        {
            unsaved++;
            printf("Checkpoint %s could not be persisted before shutdown: %s\n", slot->id,
                slot->last_error[0] == '\0' ? "Shutdown deadline reached" : slot->last_error);
            assert(slot->current->refs == 1 && slot->payloads == slot->current && slot->current->next == NULL);
            session_dispose(slot->current);
        }
        if (slot->retired && slot->may_be_remote)
        {
            undeleted++;
            printf("Superseded checkpoint %s could not be deleted before shutdown: %s\n", slot->id,
                slot->last_error[0] == '\0' ? "Shutdown deadline reached" : slot->last_error);
        }
        free(slot);
        slot = next;
    }
    pthread_cond_destroy(&sessions->changed);
    pthread_mutex_destroy(&sessions->mutex);
    printf("Checkpoint shutdown total=%zu already_remote=%zu uploaded=%zu failed=%zu pending_deletions=%zu failed_prefixes=%zu\n",
        sessions->shutdown_remote + sessions->shutdown_uploaded + unsaved, sessions->shutdown_remote, sessions->shutdown_uploaded,
        unsaved, undeleted, unsaved_prefixes);
    fflush(stdout);
    free(sessions->buckets);
    free(sessions);
    if (unsaved != 0 || unsaved_prefixes != 0 || undeleted != 0)
    {
        rtx_error(error, "Checkpoint shutdown failed: %zu unsaved checkpoints, %zu unsaved shared prefixes and %zu superseded objects pending deletion",
            unsaved, unsaved_prefixes, undeleted);
        return false;
    }
    return true;
}
