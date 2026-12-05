#ifndef RTX_H
#define RTX_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct
{
    char message[768];
    int http_status; /* Optional classification at the request boundary. */
} RtxError;

void rtx_error(RtxError *error, const char *format, ...);
bool rtx_size_mul(size_t a, size_t b, size_t *result);
char *rtx_read_file(const char *path, size_t *length, RtxError *error);

#endif
