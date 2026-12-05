#ifndef RTX_IMAGE_CODEC_H
#define RTX_IMAGE_CODEC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct
{
    uint64_t workspace_bytes;
    int32_t status;
    int32_t original_width;
    int32_t original_height;
    int32_t width;
    int32_t height;
    int32_t orientation;
} ImageWebpHeader;

static inline int image_native_scale(int width, int height)
{
    int short_side = width < height ? width : height;
    if (short_side > 25344)
        return 8;
    if (short_side > 12672)
        return 4;
    return short_side > 6336 ? 2 : 1;
}

static inline uint32_t image_exif_int(const uint8_t *data, size_t length, bool little_endian)
{
    uint32_t value = 0;
    for (size_t i = 0; i < length; i++)
        value = (value << 8) | data[little_endian ? length - 1 - i : i];
    return value;
}

static inline int image_exif_orientation(const uint8_t *data, size_t length)
{
    if (length >= 6 && memcmp(data, "Exif\0\0", 6) == 0)
    {
        data += 6;
        length -= 6;
    }
    if (length < 8 || (memcmp(data, "II", 2) != 0 && memcmp(data, "MM", 2) != 0))
        return 1;
    bool little = data[0] == 'I';
    if (image_exif_int(data + 2, 2, little) != 42)
        return 1;
    uint32_t offset = image_exif_int(data + 4, 4, little);
    if (offset > length - 2)
        return 1;
    uint32_t entries = image_exif_int(data + offset, 2, little);
    if (entries > (length - offset - 2) / 12)
        return 1;
    const uint8_t *entry = data + offset + 2;
    for (uint32_t i = 0; i < entries; i++, entry += 12)
        if (image_exif_int(entry, 2, little) == 0x0112 && image_exif_int(entry + 2, 2, little) == 3
            && image_exif_int(entry + 4, 4, little) == 1)
        {
            uint32_t orientation = image_exif_int(entry + 8, 2, little);
            return orientation >= 1 && orientation <= 8 ? (int)orientation : 1;
        }
    return 1;
}

static inline uint64_t image_webp_input_reserve(uint32_t length)
{
    /* Encoded data, demux metadata, and the worker's executable and libraries. */
    return ((uint64_t)16 << 20) + (uint64_t)length * 5;
}

#endif
