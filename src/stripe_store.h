#ifndef RTX_STRIPE_STORE_H
#define RTX_STRIPE_STORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define RTX_STRIPE_BYTES (16u * 1024u * 1024u)

typedef struct StripeStore StripeStore;
typedef struct StripeEntry StripeEntry;

typedef struct
{
    StripeEntry *entry;
    unsigned char *data;
} StripeUpload;

typedef struct
{
    StripeEntry *entry;
    int part[2];
    uint64_t size;
    unsigned char *data;
    bool warming;
} StripeRead;

enum StripeResult
{
    STRIPE_OK,
    STRIPE_MISSING,
    STRIPE_EXISTS,
    STRIPE_BUSY,
    STRIPE_CANCELLED,
    STRIPE_NO_SPACE,
    STRIPE_AGAIN,
    STRIPE_ERROR
};

bool stripe_valid_id(const char *id);
StripeStore *stripe_store_open(const char *first, const char *second, uint64_t cache_limit);
void stripe_store_report_pending(StripeStore *store);
bool stripe_store_close(StripeStore *store, int drain_seconds);
bool stripe_store_spans_devices(const StripeStore *store);

enum StripeResult stripe_begin_upload(StripeStore *store, const char *id, uint64_t size, StripeUpload *upload);
bool stripe_upload_cancelled(const StripeUpload *upload);
enum StripeResult stripe_finish_upload(StripeStore *store, StripeUpload *upload, bool complete);
enum StripeResult stripe_open_read(StripeStore *store, const char *id, StripeRead *reader, bool warm);
void stripe_close_read(StripeStore *store, StripeRead *reader, bool complete);
enum StripeResult stripe_delete(StripeStore *store, const char *id);

#endif
