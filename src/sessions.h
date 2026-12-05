#ifndef RTX_SESSIONS_H
#define RTX_SESSIONS_H

#include "engine.h"
#include <stdatomic.h>

typedef struct RtxSessions RtxSessions;
typedef struct RtxSession RtxSession;
typedef struct RtxPrefixLease RtxPrefixLease;
typedef struct RtxRequestLog RtxRequestLog;

RtxSessions *rtx_sessions_open(const char *checkpoint_ip, const char *prefix_ip, RtxError *error);
void rtx_sessions_set_engine(RtxSessions *sessions, RtxEngine *engine);
/* The flag remains valid until the registry closes. */
void rtx_sessions_set_shutdown_flag(RtxSessions *sessions, const atomic_bool *stopping);
bool rtx_session_id_valid(const char *id);
int rtx_session_acquire_logged(RtxSessions *sessions, const char *id, RtxSession **session, RtxRequestLog *log, RtxError *error);
/* Call while holding the session after a successful restore. */
void rtx_session_mark_used(RtxSessions *sessions, RtxSession *session);
void rtx_session_release(RtxSessions *sessions, RtxSession *session);
RtxCheckpoint *rtx_session_raw(RtxSession *session);
RtxCheckpoint *rtx_session_clean(RtxSession *session);
const char *rtx_session_meta(RtxSession *session);
/* On 200, takes ownership of raw and clean and makes the successor available. Keep the parent pinned through publish. */
int rtx_session_commit(RtxSessions *sessions, RtxSession *parent, RtxCheckpoint *raw, RtxCheckpoint *clean,
    const char *meta, size_t meta_len, char id[33], RtxError *error);
/* Retires the parent after a successful final response. A failed response retracts an unobserved successor. */
void rtx_session_publish(RtxSessions *sessions, RtxSession *parent, const char *successor_id, bool delivered);
int rtx_session_export(RtxSessions *sessions, const char *id, RtxError *error);
void rtx_sessions_status(void *sessions, uint64_t *cache_ram, uint64_t *cache_sessions, uint64_t *cache_bootstraps);
/* Protects unsaved prefixes while admitted requests drain. */
void rtx_sessions_begin_shutdown(RtxSessions *sessions);
/* After admitted requests return, drain exports until complete or 80 seconds without a confirmation. */
void rtx_sessions_finish_exports(RtxSessions *sessions);
/* Call after all session users have returned, before destroying the engine. Always frees sessions. */
bool rtx_sessions_close(RtxSessions *sessions, RtxError *error);

/* The lease borrows tokens until release. A hit borrows resume from the lease. A miss may elect a builder. */
RtxPrefixLease *rtx_prefix_acquire(RtxSessions *sessions, const char id[65], const uint32_t *tokens, uint32_t count,
    RtxCheckpoint **resume, bool *builder, RtxRequestLog *log, bool (*cancelled)(void *), void *cancel_user);
/* Reports a usable hit or a confirmed miss. Operational failures leave hit untouched. */
bool rtx_prefix_cache_outcome(const RtxPrefixLease *lease, bool *hit);
/* Publishes a builder's checkpoint immediately and schedules its asynchronous export. */
void rtx_prefix_ready(void *lease, RtxCheckpoint *checkpoint);
void rtx_prefix_release(RtxPrefixLease *lease, bool used);

/* RAM accounting for serialized registry snapshots. Use a fresh, nonzero visit number for every scan. */
uint64_t rtx_checkpoint_status_ram(RtxCheckpoint *checkpoint, uint64_t visit);
uint64_t rtx_checkpoint_status_version(void);

#endif
