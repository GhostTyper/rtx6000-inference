#ifndef RTX_DATABASE_CLIENT_H
#define RTX_DATABASE_CLIENT_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define RTX_DATABASE_MAX_BYTES (UINT64_C(24) * 1024 * 1024 * 1024)

/* The database uses port 80, a literal IP and IDs of 32 or 64 lowercase hex digits.
 * Returns the HTTP status, 400 for invalid arguments or 503 for I/O and protocol errors.
 * GET sets length only on 200. Regular files start at offset zero and keep their current offsets.
 * Stream sockets are read or written sequentially. GET also accepts a nonblocking pipe
 * write descriptor. The caller owns the descriptor. */

/* Optional deadline in CLOCK_MONOTONIC milliseconds. A zero value uses the I/O timeouts.
 * The caller can set or update this atomic value while I/O is in progress. */
int rtx_database_get_until(const char *ip, const char *id, int dest_fd, uint64_t *length, const atomic_uint_fast64_t *deadline_ms);
int rtx_database_probe_until(const char *ip, const char *id, const atomic_uint_fast64_t *deadline_ms);
int rtx_database_delete_until(const char *ip, const char *id, const atomic_uint_fast64_t *deadline_ms);

/* Applies start_deadline until the first payload byte is sent, then uses normal I/O timeouts.
 * cancel_deadline remains active for the entire exchange. Both deadlines are optional. */
typedef bool (*RtxDatabaseWrite)(void *writer, const void *buffer, size_t size);
typedef bool (*RtxDatabaseEncode)(RtxDatabaseWrite write, void *writer, void *user);
/* Invokes the encoder synchronously after 100 Continue. The encoder must write exactly
 * length bytes and return false once a write fails. The same PUT deadlines apply. */
int rtx_database_put_encode_until(const char *ip, const char *id, uint64_t length, RtxDatabaseEncode encode, void *user,
    const atomic_uint_fast64_t *start_deadline, const atomic_uint_fast64_t *cancel_deadline);
/* Both deadlines remain active until the probe returns. */
int rtx_database_probe_with_cutoff(const char *ip, const char *id, const atomic_uint_fast64_t *cutoff,
    const atomic_uint_fast64_t *cancel_deadline);

/* Download to a stream socket only when Content-Length matches. expires_at is an absolute
 * CLOCK_MONOTONIC deadline in milliseconds. A nonzero shutdown_deadline cancels this optional fetch
 * immediately. The cancellation callback is optional and must not block. */
int rtx_database_get_prefix(const char *ip, const char *id, int dest_fd, uint64_t expected_length,
    const atomic_uint_fast64_t *shutdown_deadline, bool (*cancelled)(void *), void *user, uint64_t expires_at);

#endif
