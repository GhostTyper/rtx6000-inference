#define _GNU_SOURCE

#include "image.h"
#include "host_budget.h"
#include "image_codec.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <png.h>
#include <poll.h>
#include <setjmp.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>

#include <jpeglib.h>
#include <jerror.h>

enum { IMAGE_TIMEOUT_MS = 4000, IMAGE_ADMISSION_MS = 4000 };
typedef enum { IMAGE_UNKNOWN, IMAGE_JPEG, IMAGE_PNG, IMAGE_WEBP } ImageFormat;

struct RtxImageTiming
{
    uint64_t deadline;
    uint64_t request_deadline;
    uint64_t waited_ms;
    size_t reserved;
};

typedef struct
{
    struct jpeg_decompress_struct decoder;
    struct jpeg_error_mgr errors;
    struct jpeg_progress_mgr progress;
    jmp_buf abort;
    RtxImageTiming *timing;
    size_t reserved;
    uint8_t *cmyk_row;
    unsigned progress_calls;
    unsigned progress_mask;
} ImageJpeg;

typedef struct
{
    const uint8_t *data;
    size_t length;
    RtxImageTiming *timing;
    size_t reserved;
    uint8_t *raster;
    bool out_of_memory;
} ImagePngInput;

static uint64_t image_now_ms(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
        return UINT64_MAX;
    return (uint64_t)now.tv_sec * 1000 + (uint64_t)now.tv_nsec / 1000000;
}

uint64_t rtx_image_deadline(uint64_t deadline_ms)
{
    uint64_t now = image_now_ms();
    if (now == UINT64_MAX || (deadline_ms != 0 && deadline_ms <= now))
        return 0;
    uint64_t deadline = now + IMAGE_TIMEOUT_MS;
    return deadline_ms != 0 && deadline_ms < deadline ? deadline_ms : deadline;
}

static bool image_timed_out(uint64_t deadline)
{
    return deadline == 0 || image_now_ms() >= deadline;
}

static bool image_error(RtxError *error, int status, const char *message)
{
    rtx_error(error, "%s", message);
    if (error != NULL)
        error->http_status = status;
    return false;
}

static bool image_timeout(RtxError *error)
{
    return image_error(error, 422, "image processing deadline exceeded");
}

static RtxImageTiming image_timing(uint64_t request_deadline)
{
    return (RtxImageTiming){.deadline = rtx_image_deadline(request_deadline), .request_deadline = request_deadline};
}

uint64_t rtx_image_work_deadline(const RtxImageTiming *timing)
{
    return timing->deadline;
}

uint64_t rtx_image_host_reserved(const RtxImageTiming *timing)
{
    return timing->reserved;
}

bool rtx_image_admission_retry(RtxImageTiming *timing)
{
    uint64_t before = image_now_ms();
    if (timing->deadline == 0 || before >= timing->deadline || timing->waited_ms >= IMAGE_ADMISSION_MS)
        return false;
    uint64_t remaining = IMAGE_ADMISSION_MS - timing->waited_ms;
    if (timing->request_deadline != 0 && timing->request_deadline - before < remaining)
        remaining = timing->request_deadline - before;
    struct timespec delay = {.tv_nsec = (long)(remaining < 5 ? remaining : 5) * 1000000};
    nanosleep(&delay, NULL);
    uint64_t after = image_now_ms();
    uint64_t elapsed = after - before;
    if (after == UINT64_MAX || elapsed >= remaining)
        return false;
    timing->waited_ms += elapsed;
    timing->deadline += elapsed;
    if (timing->request_deadline != 0 && timing->deadline > timing->request_deadline)
        timing->deadline = timing->request_deadline;
    return true;
}

static bool image_memory_size(size_t reserve, size_t held, RtxError *error)
{
    if (held > PTRDIFF_MAX || reserve > PTRDIFF_MAX - held)
        return image_error(error, 413, "decoded image exceeds addressable memory");
    uint64_t capacity = rtx_host_budget_image_capacity();
    return capacity == 0 || (uint64_t)reserve + held <= capacity ||
        image_error(error, 413, "image buffers exceed usable host memory");
}

static bool image_admit(RtxImageTiming *timing, size_t bytes, RtxError *error)
{
    if (image_timed_out(timing->deadline))
        return image_timeout(error);
    if (!image_memory_size(bytes, timing->reserved, error))
        return false;
    while (!rtx_host_budget_try_reserve_image(bytes))
        if (!rtx_image_admission_retry(timing))
            return image_error(error, 503, "image processing memory is temporarily unavailable");
    timing->reserved += bytes;
    return true;
}

static void image_release(RtxImageTiming *timing, size_t bytes)
{
    assert(timing->reserved >= bytes);
    timing->reserved -= bytes;
    rtx_host_budget_release(bytes);
}

static bool image_raster_size(size_t width, size_t height, size_t channels, size_t *bytes, RtxError *error)
{
    return (width != 0 && height != 0 && rtx_size_mul(width, channels, bytes) &&
           rtx_size_mul(*bytes, height, bytes) && *bytes <= PTRDIFF_MAX) ||
        image_error(error, 413, "image dimensions exceed addressable memory");
}

static int image_base64_value(unsigned char ch)
{
    if (ch >= 'A' && ch <= 'Z')
        return ch - 'A';
    if (ch >= 'a' && ch <= 'z')
        return ch - 'a' + 26;
    if (ch >= '0' && ch <= '9')
        return ch - '0' + 52;
    if (ch == '+')
        return 62;
    return ch == '/' ? 63 : -1;
}

static ImageFormat image_format(const uint8_t *bytes, size_t length)
{
    if (length >= 3 && bytes[0] == 0xff && bytes[1] == 0xd8 && bytes[2] == 0xff)
        return IMAGE_JPEG;
    if (length >= 8 && png_sig_cmp(bytes, 0, 8) == 0)
        return IMAGE_PNG;
    if (length >= 12 && memcmp(bytes, "RIFF", 4) == 0 && memcmp(bytes + 8, "WEBP", 4) == 0)
        return IMAGE_WEBP;
    return IMAGE_UNKNOWN;
}

static int image_jpeg_orientation(const uint8_t *bytes, size_t length, uint64_t deadline)
{
    const uint8_t *cursor = bytes + 2;
    const uint8_t *end = bytes + length;
    while (cursor < end)
    {
        if (image_timed_out(deadline))
            return 0;
        const uint8_t *marker = memchr(cursor, 0xff, (size_t)(end - cursor));
        if (marker == NULL)
            break;
        cursor = marker + 1;
        while (cursor < end && *cursor == 0xff)
            cursor++;
        if (cursor == end)
            break;
        uint8_t type = *cursor++;
        if (type == 0xd9)
            break;
        if (type == 0 || type == 1 || (type >= 0xd0 && type <= 0xd8))
            continue;
        if (end - cursor < 2)
            break;
        size_t segment = ((size_t)cursor[0] << 8) | cursor[1];
        if (segment < 2 || segment > (size_t)(end - cursor))
            break;
        if (type == 0xe1 && segment >= 8 && memcmp(cursor + 2, "Exif\0\0", 6) == 0)
            return image_exif_orientation(cursor + 2, segment - 2);
        cursor += segment;
    }
    return 1;
}

static int image_png_orientation(const uint8_t *bytes, size_t length, uint64_t deadline)
{
    size_t cursor = 8;
    while (length - cursor >= 12)
    {
        if (image_timed_out(deadline))
            return 0;
        size_t chunk_length = image_exif_int(bytes + cursor, 4, false);
        if (chunk_length > length - cursor - 12)
            break;
        const uint8_t *type = bytes + cursor + 4;
        const uint8_t *data = type + 4;
        if (memcmp(type, "IEND", 4) == 0)
            break;
        if (chunk_length >= 2 && memcmp(type, "eXIf", 4) == 0 &&
            (memcmp(data, "II", 2) == 0 || memcmp(data, "MM", 2) == 0) &&
            crc32(0, type, (uInt)chunk_length + 4) == image_exif_int(data + chunk_length, 4, false))
            return image_exif_orientation(data, chunk_length);
        cursor += chunk_length + 12;
    }
    return 1;
}

static uint8_t *image_acquire(const RtxImageSink *sink, int first, int *rows, uint64_t deadline, RtxError *error)
{
    if (image_timed_out(deadline))
    {
        image_timeout(error);
        return NULL;
    }
    int maximum = *rows;
    uint8_t *output = sink->acquire(sink->user, first, rows, error);
    if (output != NULL && (*rows <= 0 || *rows > maximum))
    {
        image_error(error, 500, "image sink returned an invalid strip length");
        return NULL;
    }
    return output;
}

static void image_jpeg_abort(j_common_ptr decoder)
{
    ImageJpeg *jpeg = decoder->client_data;
    longjmp(jpeg->abort, 1);
}

static void image_jpeg_message(j_common_ptr decoder, int level)
{
    if (level < 0)
        image_jpeg_abort(decoder);
}

static void image_jpeg_progress(j_common_ptr decoder)
{
    ImageJpeg *jpeg = decoder->client_data;
    if ((jpeg->progress_calls++ & jpeg->progress_mask) == 0 && image_timed_out(jpeg->timing->deadline))
        image_jpeg_abort(decoder);
}

static bool image_decode_jpeg_rows(ImageJpeg *jpeg, const RtxImageSink *sink, int orientation, RtxError *error)
{
    j_decompress_ptr decoder = &jpeg->decoder;
    bool cmyk = decoder->jpeg_color_space == JCS_CMYK || decoder->jpeg_color_space == JCS_YCCK;
    decoder->out_color_space = cmyk ? JCS_CMYK : JCS_RGB;
    decoder->scale_num = 1;
    decoder->scale_denom = image_native_scale((int)decoder->image_width, (int)decoder->image_height);
    jpeg_calc_output_dimensions(decoder);

    /* Sequential decode needs only MCU rows. Progressive or multiscan JPEG also keeps coefficients. */
    size_t reserve = ((size_t)1 << 20) + (size_t)decoder->image_width * 256;
    bool multiple_scans = jpeg_has_multiple_scans(decoder);
    if (multiple_scans)
        for (int i = 0; i < decoder->num_components; i++)
        {
            jpeg_component_info *component = decoder->comp_info + i;
            size_t block_columns = (size_t)component->width_in_blocks + component->h_samp_factor - 1;
            size_t block_rows = (size_t)component->height_in_blocks + component->v_samp_factor - 1;
            size_t blocks_per_row;
            size_t coefficient_bytes;
            if (!rtx_size_mul(block_columns, sizeof(JBLOCK), &blocks_per_row) ||
                !rtx_size_mul(blocks_per_row + sizeof(JBLOCKROW), block_rows, &coefficient_bytes) ||
                coefficient_bytes > LONG_MAX - reserve)
                return image_error(error, 413, "JPEG coefficients exceed addressable memory");
            reserve += coefficient_bytes;
        }
    if (!image_admit(jpeg->timing, reserve, error))
        return false;
    jpeg->reserved = reserve;
    decoder->mem->max_memory_to_use = (long)reserve;

    int width = (int)decoder->output_width;
    int height = (int)decoder->output_height;
    if (!sink->begin(sink->user, (int)decoder->image_width, (int)decoder->image_height, width, height, orientation, jpeg->timing, error))
        return false;
    if (cmyk)
    {
        jpeg->cmyk_row = malloc((size_t)width * 4);
        if (jpeg->cmyk_row == NULL)
            return image_error(error, 500, "cannot allocate JPEG color conversion row");
    }
    /* A narrow sequential image does little work between scanline reads.
       Keep the per-callback check for wider rows and scan-level progress. */
    jpeg->progress_mask = decoder->image_width <= 1024 && !multiple_scans ? 63 : 0;
    jpeg_start_decompress(decoder);
    bool inverted = decoder->saw_Adobe_marker;
    size_t stride = (size_t)width * 3;
    for (int first = 0; first < height;)
    {
        int rows = height - first;
        uint8_t *output = image_acquire(sink, first, &rows, jpeg->timing->deadline, error);
        if (output == NULL)
            return false;
        for (int y = 0; y < rows; y++)
        {
            uint8_t *target = output + (size_t)y * stride;
            JSAMPROW row = cmyk ? jpeg->cmyk_row : target;
            if (jpeg_read_scanlines(decoder, &row, 1) != 1)
                image_jpeg_abort((j_common_ptr)decoder);
            if (cmyk)
                for (int x = 0; x < width; x++)
                {
                    int black = inverted ? row[4 * x + 3] : 255 - row[4 * x + 3];
                    for (int c = 0; c < 3; c++)
                    {
                        int color = inverted ? row[4 * x + c] : 255 - row[4 * x + c];
                        target[3 * x + c] = (uint8_t)((color * black + 127) / 255);
                    }
                }
        }
        if (!sink->commit(sink->user, first, rows, error))
            return false;
        first += rows;
    }
    jpeg_finish_decompress(decoder);
    return true;
}

static bool image_decode_jpeg(const uint8_t *bytes, size_t length, RtxImageTiming *timing, const RtxImageSink *sink, int orientation, RtxError *error)
{
    ImageJpeg *jpeg = calloc(1, sizeof(*jpeg));
    if (jpeg == NULL)
        return image_error(error, 500, "cannot allocate JPEG decoder");
    j_decompress_ptr decoder = &jpeg->decoder;
    decoder->err = jpeg_std_error(&jpeg->errors);
    decoder->client_data = jpeg;
    jpeg->errors.error_exit = image_jpeg_abort;
    jpeg->errors.emit_message = image_jpeg_message;
    jpeg->timing = timing;
    bool decoded = false;
    if (setjmp(jpeg->abort))
    {
        if (image_timed_out(timing->deadline))
            image_timeout(error);
        else if (jpeg->errors.msg_code == JERR_IMAGE_TOO_BIG)
            image_error(error, 413, "JPEG dimensions exceed decoder limits");
        else if (jpeg->errors.msg_code == JERR_OUT_OF_MEMORY || jpeg->errors.msg_code == JERR_NO_BACKING_STORE)
            image_error(error, 500, "JPEG decoder memory allocation failed");
        else
            image_error(error, 400, "invalid JPEG image");
    }
    else
    {
        jpeg_create_decompress(decoder);
        decoder->progress = &jpeg->progress;
        jpeg->progress.progress_monitor = image_jpeg_progress;
        jpeg_mem_src(decoder, bytes, (unsigned long)length);
        jpeg_read_header(decoder, TRUE);
        decoded = image_decode_jpeg_rows(jpeg, sink, orientation, error);
    }
    jpeg_destroy_decompress(decoder);
    free(jpeg->cmyk_row);
    if (jpeg->reserved != 0)
        image_release(timing, jpeg->reserved);
    free(jpeg);
    return decoded;
}

static void image_png_abort(png_structp decoder, png_const_charp message)
{
    ImagePngInput *input = png_get_error_ptr(decoder);
    input->out_of_memory = strstr(message, "memory") != NULL;
    png_longjmp(decoder, 1);
}

static void image_png_warning(png_structp decoder, png_const_charp message)
{
    (void)decoder;
    (void)message;
}

static void image_png_read(png_structp decoder, png_bytep out, png_size_t count)
{
    ImagePngInput *input = png_get_io_ptr(decoder);
    if (count > input->length || image_timed_out(input->timing->deadline))
        png_error(decoder, "incomplete PNG input");
    memcpy(out, input->data, count);
    input->data += count;
    input->length -= count;
}

static void image_png_gray16(uint8_t *row, size_t width)
{
    for (size_t x = width; x-- > 0;)
    {
        uint8_t channel = row[2 * x] ? 255 : row[2 * x + 1];
        row[3 * x] = row[3 * x + 1] = row[3 * x + 2] = channel;
    }
}

static bool image_decode_png_rows(png_structp decoder, png_infop info, ImagePngInput *input, const RtxImageSink *sink, int orientation,
    RtxError *error)
{
    png_set_read_fn(decoder, input, image_png_read);
    png_set_user_limits(decoder, PNG_UINT_31_MAX, PNG_UINT_31_MAX);
    png_set_chunk_cache_max(decoder, 32);
    png_set_chunk_malloc_max(decoder, RTX_IMAGE_FILE_LIMIT);
    png_set_keep_unknown_chunks(decoder, PNG_HANDLE_CHUNK_NEVER, (png_const_bytep)"iCCP\0iTXt\0tEXt\0zTXt\0eXIf\0", 5);
    png_read_info(decoder, info);
    int width = (int)png_get_image_width(decoder, info);
    int height = (int)png_get_image_height(decoder, info);
    bool interlaced = png_get_interlace_type(decoder, info) == PNG_INTERLACE_ADAM7;
    size_t stride, raster = 0, workspace;
    if (!image_raster_size((size_t)width, 1, 3, &stride, error) ||
        (interlaced && !image_raster_size((size_t)width, (size_t)height, 3, &raster, error)))
        return false;
    /* Two internal rows in the largest channel format, with space for decode and metadata state. */
    if (!rtx_size_mul((size_t)width, 16, &workspace) || workspace > PTRDIFF_MAX - ((size_t)1 << 20) ||
        raster > PTRDIFF_MAX - (workspace + ((size_t)1 << 20)))
        return image_error(error, 413, "PNG decode buffers exceed addressable memory");
    workspace += ((size_t)1 << 20) + raster;
    if (!image_admit(input->timing, workspace, error))
        return false;
    input->reserved = workspace;

    int color = png_get_color_type(decoder, info);
    int depth = png_get_bit_depth(decoder, info);
    bool gray16 = color == PNG_COLOR_TYPE_GRAY && depth == 16;
    if (color == PNG_COLOR_TYPE_PALETTE)
        png_set_palette_to_rgb(decoder);
    if (color == PNG_COLOR_TYPE_GRAY && depth < 8)
        png_set_expand_gray_1_2_4_to_8(decoder);
    if (!gray16)
    {
        if (depth == 16)
            png_set_strip_16(decoder);
        if (color == PNG_COLOR_TYPE_GRAY || color == PNG_COLOR_TYPE_GRAY_ALPHA)
            png_set_gray_to_rgb(decoder);
    }
    png_set_strip_alpha(decoder);
    int passes = png_set_interlace_handling(decoder);
    png_read_update_info(decoder, info);
    if (png_get_rowbytes(decoder, info) != (size_t)width * (gray16 ? 2 : 3))
        png_error(decoder, "invalid PNG pixel layout");
    if (!sink->begin(sink->user, width, height, width, height, orientation, input->timing, error))
        return false;

    if (interlaced)
    {
        input->raster = calloc(1, raster);
        if (input->raster == NULL)
            return image_error(error, 500, "cannot allocate interlaced PNG pixels");
        for (int pass = 0; pass < passes; pass++)
            for (int y = 0; y < height; y++)
            {
                if (image_timed_out(input->timing->deadline))
                    return image_timeout(error);
                png_read_row(decoder, input->raster + (size_t)y * stride, NULL);
            }
        png_read_end(decoder, info);
        /* The complete raster is resident and now reflected in MemAvailable. */
        image_release(input->timing, raster);
        input->reserved -= raster;
    }
    int progress_mask = stride <= 16 * 1024 ? 63 : 0;
    for (int first = 0; first < height;)
    {
        int rows = height - first;
        uint8_t *target = image_acquire(sink, first, &rows, input->timing->deadline, error);
        if (target == NULL)
            return false;
        if (interlaced)
            memcpy(target, input->raster + (size_t)first * stride, (size_t)rows * stride);
        for (int y = 0; y < rows && (!interlaced || gray16); y++)
        {
            if ((y & progress_mask) == 0 && image_timed_out(input->timing->deadline))
                return image_timeout(error);
            uint8_t *row = target + (size_t)y * stride;
            if (!interlaced)
                png_read_row(decoder, row, NULL);
            if (gray16)
                image_png_gray16(row, (size_t)width);
        }
        if (!sink->commit(sink->user, first, rows, error))
            return false;
        first += rows;
    }
    if (!interlaced)
        png_read_end(decoder, info);
    return true;
}

static bool image_decode_png(const uint8_t *bytes, size_t length, RtxImageTiming *timing, const RtxImageSink *sink, int orientation, RtxError *error)
{
    ImagePngInput *input = calloc(1, sizeof(*input));
    if (input == NULL)
        return image_error(error, 500, "cannot allocate PNG decoder");
    *input = (ImagePngInput){.data = bytes, .length = length, .timing = timing};
    png_structp decoder = png_create_read_struct(PNG_LIBPNG_VER_STRING, input, image_png_abort, image_png_warning);
    png_infop info = decoder == NULL ? NULL : png_create_info_struct(decoder);
    bool decoded = false;
    if (info == NULL)
        image_error(error, 500, "cannot allocate PNG decoder");
    else if (setjmp(png_jmpbuf(decoder)))
    {
        if (image_timed_out(timing->deadline))
            image_timeout(error);
        else if (input->out_of_memory)
            image_error(error, 500, "PNG decoder memory allocation failed");
        else
            image_error(error, 400, "invalid PNG image");
    }
    else
        decoded = image_decode_png_rows(decoder, info, input, sink, orientation, error);
    if (decoder != NULL)
        png_destroy_read_struct(&decoder, &info, NULL);
    free(input->raster);
    if (input->reserved != 0)
        image_release(timing, input->reserved);
    free(input);
    return decoded;
}

static int image_webp_socket(pid_t *child)
{
    char path[PATH_MAX];
    static const char name[] = "/image-webp";
    ssize_t length = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (length <= 0 || (size_t)length == sizeof(path) - 1)
        return -1;
    path[length] = '\0';
    char *slash = strrchr(path, '/');
    if (slash == NULL || (size_t)(slash - path) > sizeof(path) - sizeof(name))
        return -1;
    memcpy(slash, name, sizeof(name));

    int sockets[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sockets) != 0)
        return -1;
    for (int i = 0; i < 2; i++)
        if (sockets[i] < 3)
        {
            int replacement = fcntl(sockets[i], F_DUPFD_CLOEXEC, 3);
            if (replacement < 0)
                goto fail;
            close(sockets[i]);
            sockets[i] = replacement;
        }

    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions) != 0)
        goto fail;
    char *const arguments[] = {path, NULL};
    char *const environment[] = {NULL};
    int result = posix_spawn_file_actions_adddup2(&actions, sockets[1], STDIN_FILENO);
    if (result == 0)
        result = posix_spawn_file_actions_adddup2(&actions, sockets[1], STDOUT_FILENO);
    if (result == 0)
        result = posix_spawn_file_actions_addclosefrom_np(&actions, 3);
    if (result == 0)
        result = posix_spawn(child, path, &actions, NULL, arguments, environment);
    posix_spawn_file_actions_destroy(&actions);
    if (result != 0)
        goto fail;
    close(sockets[1]);
    return sockets[0];

fail:
    close(sockets[0]);
    close(sockets[1]);
    return -1;
}

static bool image_webp_transfer(int fd, void *bytes, size_t length, bool sending, uint64_t deadline, RtxError *error)
{
    uint8_t *buffer = bytes;
    size_t transferred = 0;
    do
    {
        uint64_t now = image_now_ms();
        if (now >= deadline)
            return image_timeout(error);
        ssize_t count = sending ? send(fd, buffer + transferred, length - transferred, MSG_DONTWAIT | MSG_NOSIGNAL) :
            recv(fd, buffer + transferred, length - transferred, MSG_DONTWAIT);
        if (count > 0)
        {
            transferred += (size_t)count;
            continue;
        }
        if (count == 0)
            return image_error(error, 500, "WebP decoder exited before completing its output");
        if (errno == EINTR)
            continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK)
            return image_error(error, 500, "WebP decoder communication failed");
        struct pollfd descriptor = {.fd = fd, .events = sending ? POLLOUT : POLLIN};
        int ready = poll(&descriptor, 1, (int)(deadline - now));
        if (ready == 0)
            return image_timeout(error);
        if (ready < 0 && errno != EINTR)
            return image_error(error, 500, "cannot wait for WebP decoder");
    } while (transferred < length);
    return true;
}

static bool image_webp_status(int status, RtxError *error)
{
    if (status == 0)
        return true;
    if (status == 413)
        return image_error(error, 413, "WebP decode buffers exceed addressable memory");
    if (status == 400)
        return image_error(error, 400, "invalid WebP image");
    return image_error(error, 500, "WebP decoder memory allocation failed");
}

static bool image_webp_stream(int fd, const ImageWebpHeader *header, const RtxImageSink *sink, RtxImageTiming *timing, RtxError *error)
{
    if (header->original_width <= 0 || header->original_height <= 0 || header->width <= 0 || header->height <= 0 ||
        header->orientation < 1 || header->orientation > 8)
        return image_error(error, 500, "WebP decoder returned invalid dimensions");
    if (!sink->begin(sink->user, header->original_width, header->original_height, header->width, header->height, header->orientation, timing, error))
        return false;
    uint64_t deadline = timing->deadline;
    uint8_t proceed = 1;
    int32_t status;
    if (!image_webp_transfer(fd, &proceed, sizeof(proceed), true, deadline, error) ||
        !image_webp_transfer(fd, &status, sizeof(status), false, deadline, error) || !image_webp_status(status, error))
        return false;
    size_t stride = (size_t)header->width * 3;
    for (int first = 0; first < header->height;)
    {
        int rows = header->height - first;
        uint8_t *output = image_acquire(sink, first, &rows, deadline, error);
        if (output == NULL || !image_webp_transfer(fd, output, stride * rows, false, deadline, error) ||
            !sink->commit(sink->user, first, rows, error))
            return false;
        first += rows;
    }
    return true;
}

static bool image_webp_wait(int fd, pid_t child, bool decoded, uint64_t deadline, RtxError *error)
{
    /* A complete raster is followed by EOF from the exiting helper. */
    if (decoded)
    {
        bool exited = false;
        while (!exited)
        {
            uint64_t now = image_now_ms();
            if (now >= deadline)
            {
                decoded = image_timeout(error);
                break;
            }
            uint8_t extra;
            ssize_t count = recv(fd, &extra, 1, MSG_DONTWAIT);
            if (count == 0)
                exited = true;
            else if (count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
            {
                struct pollfd descriptor = {.fd = fd, .events = POLLIN};
                int ready = poll(&descriptor, 1, (int)(deadline - now));
                if (ready == 0)
                {
                    decoded = image_timeout(error);
                    break;
                }
                if (ready < 0 && errno != EINTR)
                {
                    decoded = image_error(error, 500, "cannot wait for WebP decoder");
                    break;
                }
            }
            else if (count > 0 || errno != EINTR)
            {
                decoded = image_error(error, 500, "WebP decoder returned an invalid raster");
                break;
            }
        }
    }
    close(fd);
    if (!decoded)
        kill(child, SIGKILL);
    int status;
    pid_t waited;
    do
        waited = waitpid(child, &status, 0);
    while (waited < 0 && errno == EINTR);
    return decoded && ((waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 0) ||
        image_error(error, 500, "WebP decoder exited unsuccessfully"));
}

static bool image_decode_webp(const uint8_t *bytes, size_t length, RtxImageTiming *timing, const RtxImageSink *sink, int *orientation, RtxError *error)
{
    uint32_t encoded_size = (uint32_t)length;
    size_t input_reserve = (size_t)image_webp_input_reserve(encoded_size);
    if (!image_admit(timing, input_reserve, error))
        return false;
    pid_t child;
    int fd = image_webp_socket(&child);
    if (fd < 0)
    {
        image_release(timing, input_reserve);
        return image_error(error, 500, "cannot launch the WebP decoder");
    }
    ImageWebpHeader header;
    size_t reserve = 0;
    bool decoded = image_webp_transfer(fd, &encoded_size, sizeof(encoded_size), true, timing->deadline, error) &&
        image_webp_transfer(fd, (void *)bytes, length, true, timing->deadline, error) &&
        image_webp_transfer(fd, &header, sizeof(header), false, timing->deadline, error) && image_webp_status(header.status, error);
    if (decoded && (header.workspace_bytes > PTRDIFF_MAX || header.workspace_bytes == 0))
        decoded = image_error(error, 413, "WebP decode buffers exceed addressable memory");
    if (decoded && image_admit(timing, (size_t)header.workspace_bytes, error))
    {
        reserve = (size_t)header.workspace_bytes;
        decoded = image_webp_stream(fd, &header, sink, timing, error);
    }
    else
        decoded = false;
    decoded = image_webp_wait(fd, child, decoded, timing->deadline, error);
    image_release(timing, input_reserve + reserve);
    if (decoded)
        *orientation = header.orientation;
    return decoded;
}

static bool image_decode(const uint8_t *bytes, size_t length, ImageFormat expected, RtxImageTiming *timing, const RtxImageSink *sink,
    int *orientation, RtxError *error)
{
    if (image_timed_out(timing->deadline))
        return image_timeout(error);
    if (length > RTX_IMAGE_FILE_LIMIT)
        return image_error(error, 413, "encoded image exceeds 32 MiB");
    if (bytes == NULL || length == 0)
        return image_error(error, 400, "encoded image data is empty");
    if (sink == NULL || sink->begin == NULL || sink->acquire == NULL || sink->commit == NULL || orientation == NULL)
        return image_error(error, 500, "image sink is incomplete");
    ImageFormat format = image_format(bytes, length);
    if (format == IMAGE_UNKNOWN || (expected != IMAGE_UNKNOWN && format != expected))
        return image_error(error, 400, "expected JPEG, PNG or WebP image data matching its declared media type");
    *orientation = 1;
    bool decoded;
    switch (format)
    {
        case IMAGE_JPEG:
            *orientation = image_jpeg_orientation(bytes, length, timing->deadline);
            decoded = *orientation != 0 ? image_decode_jpeg(bytes, length, timing, sink, *orientation, error) : image_timeout(error);
            break;
        case IMAGE_PNG:
            *orientation = image_png_orientation(bytes, length, timing->deadline);
            decoded = *orientation != 0 ? image_decode_png(bytes, length, timing, sink, *orientation, error) : image_timeout(error);
            break;
        default:
            decoded = image_decode_webp(bytes, length, timing, sink, orientation, error);
            break;
    }
    return decoded && (!image_timed_out(timing->deadline) || image_timeout(error));
}

static bool image_decode_base64(const char *encoded, size_t length, ImageFormat format, RtxImageTiming *timing, const RtxImageSink *sink,
    int *orientation, RtxError *error)
{
    if (image_timed_out(timing->deadline))
        return image_timeout(error);
    if (length > (size_t)((RTX_IMAGE_FILE_LIMIT + 2) / 3) * 4)
        return image_error(error, 413, "encoded image exceeds 32 MiB");
    if (encoded == NULL || length < 4 || length % 4 != 0)
        return image_error(error, 400, "invalid base64 image data");
    size_t padding = encoded[length - 1] == '=' ? 1 + (encoded[length - 2] == '=') : 0;
    size_t decoded_length = length / 4 * 3 - padding;
    if (decoded_length > RTX_IMAGE_FILE_LIMIT)
        return image_error(error, 413, "encoded image exceeds 32 MiB");
    if (!image_admit(timing, decoded_length, error))
        return false;
    uint8_t *bytes = malloc(decoded_length);
    bool decoded = false;
    if (bytes == NULL)
        image_error(error, 500, "cannot allocate encoded image buffer");
    else
    {
        size_t i = 0, j = 0;
        for (; i < length; i += 4)
        {
            if (i % 65536 == 0 && image_timed_out(timing->deadline))
            {
                image_timeout(error);
                break;
            }
            int a = image_base64_value(encoded[i]);
            int b = image_base64_value(encoded[i + 1]);
            int c = i + 2 < length - padding ? image_base64_value(encoded[i + 2]) : 0;
            int d = i + 3 < length - padding ? image_base64_value(encoded[i + 3]) : 0;
            if ((a | b | c | d) < 0 || (i + 4 == length && ((padding == 2 && (b & 15)) || (padding == 1 && (c & 3)))))
            {
                image_error(error, 400, "invalid base64 image data");
                break;
            }
            bytes[j++] = (uint8_t)((a << 2) | (b >> 4));
            if (j < decoded_length)
                bytes[j++] = (uint8_t)((b << 4) | (c >> 2));
            if (j < decoded_length)
                bytes[j++] = (uint8_t)((c << 6) | d);
        }
        if (i == length)
            decoded = image_decode(bytes, decoded_length, format, timing, sink, orientation, error);
    }
    free(bytes);
    image_release(timing, decoded_length);
    return decoded;
}

bool rtx_image_decode_base64(const char *mime, const char *data, size_t length, uint64_t deadline_ms, const RtxImageSink *sink,
    int *orientation, RtxError *error)
{
    static const char *const types[] = {"image/jpeg", "image/png", "image/webp"};
    RtxImageTiming timing = image_timing(deadline_ms);
    if (image_timed_out(timing.deadline))
        return image_timeout(error);
    for (size_t i = 0; mime != NULL && i < sizeof(types) / sizeof(types[0]); i++)
        if (strcasecmp(mime, types[i]) == 0)
            return image_decode_base64(data, length, (ImageFormat)(IMAGE_JPEG + i), &timing, sink, orientation, error);
    return image_error(error, 400, "image media type must be image/jpeg, image/png or image/webp");
}

static bool image_decode_url(const char *url, size_t length, RtxImageTiming *timing, const RtxImageSink *sink, int *orientation, RtxError *error)
{
    static const char *const prefixes[] = {"data:image/jpeg;base64,", "data:image/png;base64,", "data:image/webp;base64,"};
    if (image_timed_out(timing->deadline))
        return image_timeout(error);
    for (size_t i = 0; url != NULL && i < sizeof(prefixes) / sizeof(prefixes[0]); i++)
    {
        size_t prefix_length = strlen(prefixes[i]);
        if (length >= prefix_length && strncasecmp(url, prefixes[i], prefix_length) == 0)
            return image_decode_base64(url + prefix_length, length - prefix_length, (ImageFormat)(IMAGE_JPEG + i),
                timing, sink, orientation, error);
    }
    return image_error(error, 400, "image URL must be a base64 JPEG, PNG or WebP data URL");
}

bool rtx_image_decode_url(const char *url, size_t length, uint64_t deadline_ms, const RtxImageSink *sink, int *orientation, RtxError *error)
{
    RtxImageTiming timing = image_timing(deadline_ms);
    return image_decode_url(url, length, &timing, sink, orientation, error);
}

bool rtx_image_geometry(int original_width, int original_height, int *patch_columns, int *patch_rows)
{
    if (original_width <= 0 || original_height <= 0 || patch_columns == NULL || patch_rows == NULL)
        return false;
    int short_side = original_width < original_height ? original_width : original_height;
    int budget = short_side >= 1584 ? 1120 : short_side >= 1104 ? 560 : short_side >= 768 ? 280 : short_side >= 528 ? 140 : 70;
    int columns = (int)sqrt((double)budget * original_width / original_height);
    int rows = (int)sqrt((double)budget * original_height / original_width);
    if (columns == 0)
    {
        columns = 1;
        rows = original_height / original_width;
    }
    else if (rows == 0)
    {
        rows = 1;
        columns = original_width / original_height;
    }
    *patch_columns = (columns > budget ? budget : columns) * RTX_IMAGE_POOL_SIZE;
    *patch_rows = (rows > budget ? budget : rows) * RTX_IMAGE_POOL_SIZE;
    return true;
}

static double image_bicubic(double distance)
{
    double x = fabs(distance);
    if (x < 1)
        return 1 + x * x * (1.5 * x - 2.5);
    if (x < 2)
        return -0.5 * (x - 1) * (x - 2) * (x - 2);
    return 0;
}

int rtx_image_resize_max_taps(int source, int target)
{
    if (source <= 0 || target <= 0)
        return 0;
    double filter_scale = fmax(1.0, (double)source / target);
    return (int)fmin(source, ceil(2 * filter_scale) * 2 + 1);
}

bool rtx_image_resize_axis_weights(int source, int target, int max_taps, RtxImageResizeSpan *spans, int16_t *coefficients,
    int *precision, uint64_t deadline, RtxError *error)
{
    if (max_taps <= 0 || max_taps < rtx_image_resize_max_taps(source, target) || target <= 0 || source <= 0)
        return image_error(error, 500, "invalid image resize dimensions");
    size_t normalizer_bytes;
    if (!rtx_size_mul((size_t)target, sizeof(double), &normalizer_bytes) || normalizer_bytes > PTRDIFF_MAX)
        return image_error(error, 413, "image resize coefficients exceed addressable memory");
    double *normalizers = malloc(normalizer_bytes);
    if (normalizers == NULL)
        return image_error(error, 500, "cannot allocate image resize normalizers");
    double scale = (double)source / target;
    double filter_scale = fmax(1.0, scale);
    double support = 2 * filter_scale;
    double max_weight = 0;
    bool prepared = false;
    for (int t = 0; t < target; t++)
    {
        double center = (t + 0.5) * scale;
        int first = (int)fmax(0, floor(center - support + 0.5));
        int last = (int)fmin(source, floor(center + support + 0.5));
        int taps = last - first;
        double total = 0;
        for (int i = 0; i < taps; i++)
        {
            if (i % 65536 == 0 && image_timed_out(deadline))
                goto done;
            total += image_bicubic((first + i + 0.5 - center) / filter_scale);
        }
        spans[t] = (RtxImageResizeSpan){first, taps};
        normalizers[t] = total;
        int nearest = (int)fmin(source - 1, floor(center));
        double largest = image_bicubic((nearest + 0.5 - center) / filter_scale);
        max_weight = fmax(max_weight, largest / total);
    }
    /* Match the Gemma 4 Torchvision processor's uint8 bicubic coefficient precision for each axis. */
    *precision = 0;
    while (*precision < 22 && ldexp(max_weight, *precision + 1) < INT16_MAX + 0.5)
        (*precision)++;
    int fixed_scale = 1 << *precision;
    for (int t = 0; t < target; t++)
    {
        double center = (t + 0.5) * scale;
        for (int i = 0; i < spans[t].count; i++)
        {
            if (i % 65536 == 0 && image_timed_out(deadline))
                goto done;
            size_t index = (size_t)t * max_taps + i;
            double weight = image_bicubic((spans[t].first + i + 0.5 - center) / filter_scale);
            coefficients[index] = (int16_t)lround(weight / normalizers[t] * fixed_scale);
        }
    }
    prepared = true;
done:
    free(normalizers);
    return prepared || image_timeout(error);
}

void rtx_image_free(RtxImage *image)
{
    if (image)
    {
        free(image->embedding);
        *image = (RtxImage){0};
    }
}
