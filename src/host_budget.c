#include "host_budget.h"

#include <assert.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>

static pthread_mutex_t host_budget_mutex = PTHREAD_MUTEX_INITIALIZER;
static uint64_t host_pending;

static uint64_t host_available(uint64_t *total)
{
    FILE *file = fopen("/proc/meminfo", "r");
    if (file == NULL)
        return 0;
    char line[256];
    uint64_t kib = 0, total_kib = 0;
    while (fgets(line, sizeof(line), file) != NULL)
    {
        if (total != NULL && sscanf(line, "MemTotal: %" SCNu64 " kB", &total_kib) == 1)
            *total = total_kib <= UINT64_MAX / 1024 ? total_kib * 1024 : UINT64_MAX;
        if (sscanf(line, "MemAvailable: %" SCNu64 " kB", &kib) == 1)
            break;
    }
    fclose(file);
    uint64_t physical = kib <= UINT64_MAX / 1024 ? kib * 1024 : UINT64_MAX;
    return physical > host_pending ? physical - host_pending : 0;
}

static uint64_t host_floor(uint64_t total)
{
    uint64_t floor = UINT64_C(32) << 30;
    return total != 0 && total / 2 < floor ? total / 2 : floor;
}

uint64_t rtx_host_budget_image_capacity(void)
{
    uint64_t total = 0;
    pthread_mutex_lock(&host_budget_mutex);
    host_available(&total);
    pthread_mutex_unlock(&host_budget_mutex);
    return total == 0 ? 0 : total - host_floor(total);
}

static bool host_reserve(uint64_t bytes, bool image)
{
    pthread_mutex_lock(&host_budget_mutex);
    uint64_t total = 0;
    uint64_t available = host_available(image ? &total : NULL);
    uint64_t floor = host_floor(total);
    bool ok = available >= floor && bytes <= available - floor;
    if (ok)
        host_pending += bytes;
    pthread_mutex_unlock(&host_budget_mutex);
    return ok;
}

bool rtx_host_budget_try_reserve(uint64_t bytes)
{
    return host_reserve(bytes, false);
}

bool rtx_host_budget_try_reserve_image(uint64_t bytes)
{
    return host_reserve(bytes, true);
}

void rtx_host_budget_release(uint64_t bytes)
{
    pthread_mutex_lock(&host_budget_mutex);
    assert(host_pending >= bytes);
    host_pending -= bytes;
    pthread_mutex_unlock(&host_budget_mutex);
}

uint64_t rtx_host_budget_available(void)
{
    pthread_mutex_lock(&host_budget_mutex);
    uint64_t available = host_available(NULL);
    pthread_mutex_unlock(&host_budget_mutex);
    return available;
}

uint64_t rtx_host_budget_export_target(uint64_t maximum_object_bytes)
{
    const uint64_t floor = UINT64_C(32) << 30, minimum = UINT64_C(20) << 30;
    if (maximum_object_bytes > (UINT64_MAX - floor) / 2)
        return UINT64_MAX;
    uint64_t headroom = 2 * maximum_object_bytes;
    return floor + (headroom > minimum ? headroom : minimum);
}
