#ifndef RTX_HOST_BUDGET_H
#define RTX_HOST_BUDGET_H

#include <stdbool.h>
#include <stdint.h>

/* Reserve before allocating. Release after the allocation has been populated
 * or freed, when Linux MemAvailable alone accounts for its physical pages. */
bool rtx_host_budget_try_reserve(uint64_t bytes);
bool rtx_host_budget_try_reserve_image(uint64_t bytes);
uint64_t rtx_host_budget_image_capacity(void);
void rtx_host_budget_release(uint64_t bytes);

/* Physical memory still available after in-flight reservations. */
uint64_t rtx_host_budget_available(void);
uint64_t rtx_host_budget_export_target(uint64_t maximum_object_bytes);

#endif
