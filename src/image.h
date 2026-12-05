#ifndef RTX_IMAGE_H
#define RTX_IMAGE_H

#include "rtx.h"

enum
{
    RTX_IMAGE_PATCH_SIZE = 16,
    RTX_IMAGE_PATCH_VALUES = 16 * 16 * 3,
    RTX_IMAGE_POOL_SIZE = 3,
    RTX_IMAGE_MAX_TOKENS = 1120,
    RTX_IMAGE_MAX_COUNT = 32,
    RTX_IMAGE_FILE_LIMIT = 32 * 1024 * 1024
};

typedef struct
{
    int patch_columns;
    int patch_rows;
    int token_count;
    uint16_t *embedding;
    int original_width;
    int original_height;
    uint64_t prepare_us;
    uint64_t encoder_us;
} RtxImage;

typedef struct RtxImageTiming RtxImageTiming;

typedef struct
{
    void *user;
    bool (*begin)(void *, int original_width, int original_height, int decoded_width, int decoded_height, int orientation,
        RtxImageTiming *, RtxError *);
    uint8_t *(*acquire)(void *, int first_row, int *rows, RtxError *);
    bool (*commit)(void *, int first_row, int rows, RtxError *);
} RtxImageSink;

typedef struct
{
    int first;
    int count;
} RtxImageResizeSpan;

bool rtx_image_geometry(int original_width, int original_height, int *patch_columns, int *patch_rows);
int rtx_image_resize_max_taps(int source, int target);
bool rtx_image_resize_axis_weights(int source, int target, int max_taps, RtxImageResizeSpan *spans, int16_t *coefficients,
    int *precision, uint64_t deadline_ms, RtxError *error);
uint64_t rtx_image_deadline(uint64_t deadline_ms);
uint64_t rtx_image_work_deadline(const RtxImageTiming *timing);
uint64_t rtx_image_host_reserved(const RtxImageTiming *timing);
bool rtx_image_admission_retry(RtxImageTiming *timing);

/* Begin receives the EXIF orientation and a timing handle valid during the callback.
   The sink receives tightly packed RGB8 strips in source order. Acquire may reduce the requested row count. */
bool rtx_image_decode_url(const char *url, size_t length, uint64_t deadline_ms, const RtxImageSink *sink, int *orientation, RtxError *error);
bool rtx_image_decode_base64(const char *mime, const char *data, size_t length, uint64_t deadline_ms, const RtxImageSink *sink,
    int *orientation, RtxError *error);

void rtx_image_free(RtxImage *image);

#endif
