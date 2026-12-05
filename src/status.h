#ifndef RTX_STATUS_H
#define RTX_STATUS_H

#include "json.h"

typedef struct RtxStatus RtxStatus;

typedef enum
{
    RTX_STATUS_OTHER,
    RTX_STATUS_KV,
    RTX_STATUS_INFERENCE
} RtxStatusPhase;

typedef enum
{
    RTX_STATUS_LOOKUP_NONE,
    RTX_STATUS_LOOKUP_PENDING_MISS,
    RTX_STATUS_LOOKUP_ERROR,
    RTX_STATUS_LOOKUP_MISS,
    RTX_STATUS_LOOKUP_HIT
} RtxStatusLookup;

typedef struct RtxStatusRequest
{
    RtxStatus *status;
    RtxStatusPhase phase;
    RtxStatusLookup lookup;
} RtxStatusRequest;

/* The cache reader runs on the sampler thread. Keep cache_user alive until close returns. */
RtxStatus *rtx_status_open(const char *inference_pci, const char *kv_pci,
    void (*read_cache)(void *, uint64_t *bytes, uint64_t *sessions, uint64_t *bootstraps), void *cache_user);
void rtx_status_close(RtxStatus *status);

/* Begin and end bracket all updates to this request, including worker callbacks. */
void rtx_status_request_begin(RtxStatusRequest *request, RtxStatus *status);
void rtx_status_phase(RtxStatusRequest *request, RtxStatusPhase phase);
void rtx_status_token(RtxStatusRequest *request);
/* A pending miss can become a hit, or be suppressed by an operational error. */
void rtx_status_lookup(RtxStatusRequest *request, RtxStatusLookup outcome);
void rtx_status_lookup_finish(RtxStatusRequest *request);
void rtx_status_request_end(RtxStatusRequest *request);

/* Completed UTC seconds carry exact event counts. Pending or missed gauge readings use the previous observation. */
json_mut_val *rtx_status_stats_json(RtxStatus *status, json_mut_doc *doc);

#endif
