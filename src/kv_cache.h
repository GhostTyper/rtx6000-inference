#ifndef RTX_KV_CACHE_H
#define RTX_KV_CACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <pthread.h>

typedef struct RtxKvEntry RtxKvEntry;

typedef struct
{
    RtxKvEntry *newest, *oldest;
    pthread_mutex_t mutex;
    size_t host_bytes;
    bool initialized;
} RtxKvCache;

#endif
