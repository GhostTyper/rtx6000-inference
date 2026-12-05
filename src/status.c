#define _POSIX_C_SOURCE 200809L
#include "status.h"

#include <assert.h>
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { STATUS_HISTORY_SECONDS = 90, STATUS_RING_CAPACITY = STATUS_HISTORY_SECONDS + 1 };

typedef struct nvmlDevice_st *NvmlDevice;

/* ABI of the unversioned NVML memory query. */
typedef struct
{
    unsigned long long total, free, used;
} NvmlMemory;

typedef struct
{
    unsigned int version;
    unsigned long long total, reserved, free, used;
} NvmlMemoryV2;

typedef struct
{
    uint64_t stamp, tokens, hits, misses;
} StatusCounts;

typedef struct
{
    uint64_t active[3];
    uint64_t inference_vram, kv_vram;
    uint64_t cache_ram, cache_sessions, cache_bootstraps;
    bool inference_vram_valid, kv_vram_valid;
} StatusGauges;

typedef struct
{
    uint64_t stamp;
    StatusGauges gauges;
} StatusObservation;

typedef struct
{
    StatusCounts counts;
    StatusGauges gauges;
} StatusSample;

struct RtxStatus
{
    pthread_mutex_t lock;
    pthread_cond_t wake;
    pthread_t thread;
    bool stopping;
    uint64_t second, first_stamp, last_boundary, timeline;
    uint64_t active[3];
    /* Retain the current second as well as the full reporting window. */
    StatusCounts counts[STATUS_RING_CAPACITY];
    /* Retain actual gauge observations in order, including the one before the window. */
    StatusObservation observations[STATUS_RING_CAPACITY];
    size_t observation_next, observation_count;
    StatusGauges initial_gauges;
    void (*read_cache)(void *, uint64_t *, uint64_t *, uint64_t *);
    void *cache_user;
    void *nvml;
    NvmlDevice inference_gpu, kv_gpu;
    int (*nvml_memory)(NvmlDevice, NvmlMemory *);
    int (*nvml_memory_v2)(NvmlDevice, NvmlMemoryV2 *);
    int (*nvml_shutdown)(void);
};

static void nvml_symbol(void *library, const char *name, void *function)
{
    _Static_assert(sizeof(void *) == sizeof(void (*)(void)), "POSIX dlsym pointer representation");
    void *symbol = dlsym(library, name);
    memcpy(function, &symbol, sizeof(symbol));
}

static void nvml_open(RtxStatus *status, const char *inference_pci, const char *kv_pci)
{
    if (inference_pci == NULL && kv_pci == NULL)
        return;
    void *library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (library == NULL)
        return;

    int (*init)(void);
    int (*shutdown)(void);
    int (*device_by_pci)(const char *, NvmlDevice *);
    nvml_symbol(library, "nvmlInit_v2", &init);
    nvml_symbol(library, "nvmlShutdown", &shutdown);
    nvml_symbol(library, "nvmlDeviceGetHandleByPciBusId_v2", &device_by_pci);
    nvml_symbol(library, "nvmlDeviceGetMemoryInfo", &status->nvml_memory);
    nvml_symbol(library, "nvmlDeviceGetMemoryInfo_v2", &status->nvml_memory_v2);
    if (init == NULL || shutdown == NULL || device_by_pci == NULL ||
        (status->nvml_memory == NULL && status->nvml_memory_v2 == NULL) || init() != 0)
    {
        dlclose(library);
        return;
    }

    status->nvml = library;
    status->nvml_shutdown = shutdown;
    if (inference_pci != NULL && device_by_pci(inference_pci, &status->inference_gpu) != 0)
        status->inference_gpu = NULL;
    if (kv_pci != NULL && device_by_pci(kv_pci, &status->kv_gpu) != 0)
        status->kv_gpu = NULL;
}

static bool nvml_read(RtxStatus *status, NvmlDevice device, uint64_t *used)
{
    if (device == NULL)
        return false;
    if (status->nvml_memory_v2 != NULL)
    {
        NvmlMemoryV2 memory = {.version = sizeof(memory) | (2u << 24)};
        if (status->nvml_memory_v2(device, &memory) != 0 || memory.free > memory.total)
            return false;
        *used = memory.total - memory.free;
        return true;
    }
    NvmlMemory memory;
    if (status->nvml_memory(device, &memory) != 0 || memory.free > memory.total)
        return false;
    *used = memory.total - memory.free;
    return true;
}

static void nvml_close(RtxStatus *status)
{
    if (status->nvml != NULL)
    {
        status->nvml_shutdown();
        dlclose(status->nvml);
    }
}

static bool status_clock(struct timespec *now)
{
    return clock_gettime(CLOCK_REALTIME, now) == 0 && now->tv_sec >= 0;
}

static void status_start_timeline(RtxStatus *status, const struct timespec *now)
{
    status->second = (uint64_t)now->tv_sec;
    status->first_stamp = status->second + (now->tv_nsec != 0 || status->second == 0);
    status->last_boundary = status->first_stamp;
}

/* Call with the lock held. A backwards wall-clock step starts a new timeline. */
static void status_observe(RtxStatus *status, const struct timespec *now)
{
    uint64_t second = (uint64_t)now->tv_sec;
    if (second < status->second)
    {
        memset(status->counts, 0, sizeof(status->counts));
        if (status->observation_count != 0)
        {
            size_t latest = (status->observation_next + STATUS_RING_CAPACITY - 1) % STATUS_RING_CAPACITY;
            status->initial_gauges = status->observations[latest].gauges;
        }
        memcpy(status->initial_gauges.active, status->active, sizeof(status->active));
        status->observation_count = 0;
        status_start_timeline(status, now);
        ++status->timeline;
    }
    status->second = second;
}

static StatusCounts *status_counts(RtxStatus *status, uint64_t stamp)
{
    StatusCounts *counts = &status->counts[stamp % STATUS_RING_CAPACITY];
    if (counts->stamp != stamp)
        *counts = (StatusCounts){.stamp = stamp};
    return counts;
}

/* Call with the lock held. The slow reads run while request updates can proceed. */
static void status_sample(RtxStatus *status, const struct timespec *now)
{
    status_observe(status, now);
    uint64_t second = status->second;
    if (second <= status->last_boundary)
        return;

    status->last_boundary = second;
    uint64_t timeline = status->timeline;
    StatusObservation observation = {.stamp = second - 1};
    StatusGauges *gauges = &observation.gauges;
    memcpy(gauges->active, status->active, sizeof(gauges->active));
    pthread_mutex_unlock(&status->lock);

    if (status->read_cache != NULL)
        status->read_cache(status->cache_user, &gauges->cache_ram, &gauges->cache_sessions, &gauges->cache_bootstraps);
    gauges->inference_vram_valid = nvml_read(status, status->inference_gpu, &gauges->inference_vram);
    if (status->kv_gpu == status->inference_gpu)
    {
        gauges->kv_vram_valid = gauges->inference_vram_valid;
        gauges->kv_vram = gauges->inference_vram;
    }
    else
        gauges->kv_vram_valid = nvml_read(status, status->kv_gpu, &gauges->kv_vram);

    pthread_mutex_lock(&status->lock);
    if (status->timeline == timeline)
    {
        status->observations[status->observation_next] = observation;
        status->observation_next = (status->observation_next + 1) % STATUS_RING_CAPACITY;
        if (status->observation_count < STATUS_RING_CAPACITY)
            ++status->observation_count;
    }
}

static void *status_sampler(void *user)
{
    RtxStatus *status = user;
    pthread_mutex_lock(&status->lock);
    while (!status->stopping)
    {
        struct timespec deadline, now;
        if (clock_gettime(CLOCK_MONOTONIC, &deadline) != 0)
            break;
        long remaining = 1000000000L;
        if (status_clock(&now))
        {
            remaining -= now.tv_nsec;
            status_sample(status, &now);
        }
        deadline.tv_nsec += remaining;
        if (deadline.tv_nsec >= 1000000000L)
        {
            deadline.tv_nsec -= 1000000000L;
            ++deadline.tv_sec;
        }
        if (status->stopping)
            break;
        int result = pthread_cond_timedwait(&status->wake, &status->lock, &deadline);
        if (result != 0 && result != ETIMEDOUT)
            break;
    }
    pthread_mutex_unlock(&status->lock);
    return NULL;
}

RtxStatus *rtx_status_open(const char *inference_pci, const char *kv_pci,
    void (*read_cache)(void *, uint64_t *, uint64_t *, uint64_t *), void *cache_user)
{
    RtxStatus *status = calloc(1, sizeof(*status));
    if (status == NULL)
        return NULL;
    if (pthread_mutex_init(&status->lock, NULL) != 0)
        goto free_status;

    pthread_condattr_t attributes;
    if (pthread_condattr_init(&attributes) != 0)
        goto destroy_lock;
    int result = pthread_condattr_setclock(&attributes, CLOCK_MONOTONIC);
    if (result == 0)
        result = pthread_cond_init(&status->wake, &attributes);
    pthread_condattr_destroy(&attributes);
    if (result != 0)
        goto destroy_lock;

    status->read_cache = read_cache;
    status->cache_user = cache_user;
    nvml_open(status, inference_pci, kv_pci);
    struct timespec now;
    if (!status_clock(&now))
        goto destroy_resources;
    status_start_timeline(status, &now);
    if (pthread_create(&status->thread, NULL, status_sampler, status) == 0)
        return status;

destroy_resources:
    nvml_close(status);
    pthread_cond_destroy(&status->wake);
destroy_lock:
    pthread_mutex_destroy(&status->lock);
free_status:
    free(status);
    return NULL;
}

void rtx_status_close(RtxStatus *status)
{
    if (status == NULL)
        return;
    pthread_mutex_lock(&status->lock);
    status->stopping = true;
    pthread_cond_signal(&status->wake);
    pthread_mutex_unlock(&status->lock);
    pthread_join(status->thread, NULL);

    nvml_close(status);
    pthread_cond_destroy(&status->wake);
    pthread_mutex_destroy(&status->lock);
    free(status);
}

void rtx_status_request_begin(RtxStatusRequest *request, RtxStatus *status)
{
    if (request == NULL)
        return;
    *request = (RtxStatusRequest){.status = status, .phase = RTX_STATUS_OTHER};
    if (status == NULL)
        return;
    pthread_mutex_lock(&status->lock);
    ++status->active[RTX_STATUS_OTHER];
    pthread_mutex_unlock(&status->lock);
}

void rtx_status_phase(RtxStatusRequest *request, RtxStatusPhase phase)
{
    if (request == NULL || request->status == NULL)
        return;
    assert(phase == RTX_STATUS_OTHER || phase == RTX_STATUS_KV || phase == RTX_STATUS_INFERENCE);
    RtxStatus *status = request->status;
    pthread_mutex_lock(&status->lock);
    if (request->phase != phase)
    {
        --status->active[request->phase];
        ++status->active[phase];
        request->phase = phase;
    }
    pthread_mutex_unlock(&status->lock);
}

void rtx_status_token(RtxStatusRequest *request)
{
    if (request == NULL || request->status == NULL)
        return;
    RtxStatus *status = request->status;
    pthread_mutex_lock(&status->lock);
    struct timespec now;
    if (status_clock(&now))
    {
        status_observe(status, &now);
        ++status_counts(status, status->second)->tokens;
    }
    pthread_mutex_unlock(&status->lock);
}

static void status_commit_lookup(RtxStatusRequest *request, RtxStatusLookup outcome)
{
    RtxStatus *status = request->status;
    struct timespec now;
    request->lookup = outcome;
    if (status_clock(&now))
    {
        status_observe(status, &now);
        StatusCounts *counts = status_counts(status, status->second);
        if (outcome == RTX_STATUS_LOOKUP_HIT)
            ++counts->hits;
        else
            ++counts->misses;
    }
}

void rtx_status_lookup(RtxStatusRequest *request, RtxStatusLookup outcome)
{
    if (request == NULL || request->status == NULL)
        return;
    assert(outcome != RTX_STATUS_LOOKUP_NONE);
    RtxStatus *status = request->status;
    pthread_mutex_lock(&status->lock);
    if (request->lookup != RTX_STATUS_LOOKUP_HIT && request->lookup != RTX_STATUS_LOOKUP_MISS)
    {
        if (outcome == RTX_STATUS_LOOKUP_HIT || outcome == RTX_STATUS_LOOKUP_MISS)
            status_commit_lookup(request, outcome);
        else if (outcome == RTX_STATUS_LOOKUP_ERROR || request->lookup == RTX_STATUS_LOOKUP_NONE)
            request->lookup = outcome;
    }
    pthread_mutex_unlock(&status->lock);
}

void rtx_status_lookup_finish(RtxStatusRequest *request)
{
    if (request == NULL || request->status == NULL)
        return;
    RtxStatus *status = request->status;
    pthread_mutex_lock(&status->lock);
    if (request->lookup == RTX_STATUS_LOOKUP_PENDING_MISS)
        status_commit_lookup(request, RTX_STATUS_LOOKUP_MISS);
    pthread_mutex_unlock(&status->lock);
}

void rtx_status_request_end(RtxStatusRequest *request)
{
    if (request == NULL || request->status == NULL)
        return;
    RtxStatus *status = request->status;
    pthread_mutex_lock(&status->lock);
    if (request->lookup == RTX_STATUS_LOOKUP_PENDING_MISS)
        status_commit_lookup(request, RTX_STATUS_LOOKUP_MISS);
    --status->active[request->phase];
    request->status = NULL;
    pthread_mutex_unlock(&status->lock);
}

json_mut_val *rtx_status_stats_json(RtxStatus *status, json_mut_doc *doc)
{
    if (doc == NULL)
        return NULL;
    json_mut_val *array = json_mut_arr(doc);
    if (status == NULL || array == NULL)
        return array;

    StatusSample samples[STATUS_HISTORY_SECONDS];
    size_t count = 0;
    pthread_mutex_lock(&status->lock);
    struct timespec now;
    if (status_clock(&now))
        status_observe(status, &now);
    uint64_t boundary = status->second;
    uint64_t first = status->first_stamp;
    if (boundary > STATUS_HISTORY_SECONDS && first < boundary - STATUS_HISTORY_SECONDS)
        first = boundary - STATUS_HISTORY_SECONDS;
    size_t remaining = status->observation_count;
    size_t index = (status->observation_next + STATUS_RING_CAPACITY - remaining) % STATUS_RING_CAPACITY;
    const StatusGauges *gauges = &status->initial_gauges;
    for (uint64_t stamp = first; stamp < boundary; ++stamp)
    {
        while (remaining != 0 && status->observations[index].stamp <= stamp)
        {
            gauges = &status->observations[index].gauges;
            index = (index + 1) % STATUS_RING_CAPACITY;
            --remaining;
        }
        StatusCounts counts = status->counts[stamp % STATUS_RING_CAPACITY];
        if (counts.stamp != stamp)
            counts = (StatusCounts){.stamp = stamp};
        samples[count++] = (StatusSample){.counts = counts, .gauges = *gauges};
    }
    pthread_mutex_unlock(&status->lock);

    for (size_t i = 0; i < count; ++i)
    {
        const StatusCounts *counts = &samples[i].counts;
        const StatusGauges *gauges = &samples[i].gauges;
        json_mut_val *inference_vram = gauges->inference_vram_valid ? json_mut_uint(doc, gauges->inference_vram) : json_mut_null(doc);
        json_mut_val *kv_vram = gauges->kv_vram_valid ? json_mut_uint(doc, gauges->kv_vram) : json_mut_null(doc);
        json_mut_val *entry = json_mut_obj(doc);
        if (entry == NULL ||
            !json_mut_obj_add_uint(doc, entry, "stamp", counts->stamp) ||
            !json_mut_obj_add_uint(doc, entry, "tps", counts->tokens) ||
            !json_mut_obj_add_uint(doc, entry, "sessions_inference", gauges->active[RTX_STATUS_INFERENCE]) ||
            !json_mut_obj_add_uint(doc, entry, "sessions_kv", gauges->active[RTX_STATUS_KV]) ||
            !json_mut_obj_add_uint(doc, entry, "sessions_other", gauges->active[RTX_STATUS_OTHER]) ||
            !json_mut_obj_add_uint(doc, entry, "cache_hits", counts->hits) ||
            !json_mut_obj_add_uint(doc, entry, "cache_misses", counts->misses) ||
            !json_mut_obj_add_val(doc, entry, "gpu_inference_vram", inference_vram) ||
            !json_mut_obj_add_val(doc, entry, "gpu_kv_vram", kv_vram) ||
            !json_mut_obj_add_uint(doc, entry, "cache_ram", gauges->cache_ram) ||
            !json_mut_obj_add_uint(doc, entry, "cache_sessions", gauges->cache_sessions) ||
            !json_mut_obj_add_uint(doc, entry, "cache_bootstraps", gauges->cache_bootstraps) ||
            !json_mut_arr_append(array, entry))
            return NULL;
    }
    return array;
}
