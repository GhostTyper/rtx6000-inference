#define _POSIX_C_SOURCE 200809L

#include "image.h"
#include "image_codec.h"

#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <unistd.h>
#include <webp/decode.h>
#include <webp/demux.h>

static bool webp_memory_limit(uint64_t bytes)
{
    struct rlimit limit;
    if (getrlimit(RLIMIT_AS, &limit) != 0 || bytes > (uint64_t)limit.rlim_max)
        return false;
    limit.rlim_cur = (rlim_t)bytes;
    return setrlimit(RLIMIT_AS, &limit) == 0;
}

static bool webp_write(const void *bytes, size_t length)
{
    return fwrite(bytes, 1, length, stdout) == length;
}

static int webp_decode_static(const WebPData *data, const ImageWebpHeader *header)
{
    WebPDecoderConfig config;
    if (!WebPInitDecoderConfig(&config))
        return 500;
    size_t stride = (size_t)header->width * 3;
    size_t bytes = stride * header->height;
    uint8_t *rgb = malloc(bytes);
    if (rgb == NULL)
        return 500;
    config.output.colorspace = MODE_RGB;
    config.output.is_external_memory = 1;
    config.output.u.RGBA.rgba = rgb;
    config.output.u.RGBA.stride = (int)stride;
    config.output.u.RGBA.size = bytes;
    config.options.use_scaling = header->width != header->original_width || header->height != header->original_height;
    config.options.scaled_width = header->width;
    config.options.scaled_height = header->height;
    VP8StatusCode result = WebPDecode(data->bytes, data->size, &config);
    if (result == VP8_STATUS_OK && (config.output.width != header->width || config.output.height != header->height))
        result = VP8_STATUS_BITSTREAM_ERROR;
    WebPFreeDecBuffer(&config.output);
    int32_t status = result == VP8_STATUS_OK ? 0 : result == VP8_STATUS_OUT_OF_MEMORY ? 500 : 400;
    if (!webp_write(&status, sizeof(status)) || (status == 0 && !webp_write(rgb, bytes)))
        status = 500;
    free(rgb);
    return status;
}

static int webp_decode_animation(const WebPData *data, const ImageWebpHeader *header)
{
    WebPAnimDecoder *decoder = WebPAnimDecoderNew(data, NULL);
    WebPAnimInfo info;
    uint8_t *rgba;
    int timestamp;
    bool decoded = decoder != NULL && WebPAnimDecoderGetInfo(decoder, &info) &&
        info.canvas_width == (uint32_t)header->width && info.canvas_height == (uint32_t)header->height &&
        WebPAnimDecoderGetNext(decoder, &rgba, &timestamp);
    int32_t status = decoded ? 0 : 400;
    size_t stride = (size_t)header->width * 3;
    uint8_t *row = status == 0 ? malloc(stride) : NULL;
    if (status == 0 && row == NULL)
        status = 500;
    if (!webp_write(&status, sizeof(status)))
        status = 500;
    for (int y = 0; status == 0 && y < header->height; y++)
    {
        const uint8_t *source = rgba + (size_t)y * header->width * 4;
        for (int x = 0; x < header->width; x++)
            memcpy(row + (size_t)x * 3, source + (size_t)x * 4, 3);
        if (!webp_write(row, stride))
            status = 500;
    }
    free(row);
    WebPAnimDecoderDelete(decoder);
    return status;
}

int main(void)
{
    pid_t parent = getppid();
    if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() != parent)
        return 1;
    uint32_t length;
    if (fread(&length, sizeof(length), 1, stdin) != 1 || length == 0 || length > RTX_IMAGE_FILE_LIMIT)
        return 1;
    uint64_t input_bytes = image_webp_input_reserve(length);
    ImageWebpHeader header = {.status = 500, .orientation = 1};
    uint8_t *bytes = webp_memory_limit(input_bytes) ? malloc(length) : NULL;
    if (bytes == NULL || fread(bytes, 1, length, stdin) != length)
    {
        webp_write(&header, sizeof(header));
        free(bytes);
        return 1;
    }

    WebPData data = {bytes, length};
    WebPBitstreamFeatures features;
    WebPDemuxer *demux = NULL;
    header.status = 400;
    if (WebPGetFeatures(bytes, length, &features) == VP8_STATUS_OK)
        demux = WebPDemux(&data);
    if (demux != NULL && features.width > 0 && features.height > 0)
    {
        WebPChunkIterator exif;
        if (WebPDemuxGetChunk(demux, "EXIF", 1, &exif))
        {
            header.orientation = image_exif_orientation(exif.chunk.bytes, exif.chunk.size);
            WebPDemuxReleaseChunkIterator(&exif);
        }
        int scale = features.has_animation ? 1 : image_native_scale(features.width, features.height);
        header.original_width = features.width;
        header.original_height = features.height;
        header.width = 1 + (features.width - 1) / scale;
        header.height = 1 + (features.height - 1) / scale;
        uint64_t original_pixels = (uint64_t)features.width * features.height;
        uint64_t output_pixels = (uint64_t)header.width * header.height;
        /* Bound the canvas, codec pixel intermediates, output and row workspaces. */
        uint64_t internal_bpp = features.has_animation ? 16 : features.format == 2 ? 8 : features.has_alpha ? 5 : 1;
        if (header.width <= INT_MAX / 4 && output_pixels <= SIZE_MAX / 4 && original_pixels <= PTRDIFF_MAX / 16)
        {
            header.workspace_bytes = ((uint64_t)8 << 20) + original_pixels * internal_bpp + output_pixels * 3 + (uint64_t)features.width * 256;
            header.status = 0;
        }
        else
            header.status = 413;
    }
    WebPDemuxDelete(demux);
    if (!webp_write(&header, sizeof(header)) || fflush(stdout) == EOF || header.status != 0 || fgetc(stdin) != 1)
    {
        free(bytes);
        return 1;
    }

    int status;
    if (!webp_memory_limit(input_bytes + header.workspace_bytes))
    {
        int32_t failure = 500;
        webp_write(&failure, sizeof(failure));
        status = failure;
    }
    else if (features.has_animation)
        status = webp_decode_animation(&data, &header);
    else
        status = webp_decode_static(&data, &header);
    free(bytes);
    return fflush(stdout) == 0 && status == 0 ? 0 : 1;
}
