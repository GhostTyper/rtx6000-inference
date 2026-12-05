#include <cuda_runtime.h>

struct ResizeSpan
{
    int first;
    int count;
};

static __device__ __forceinline__ unsigned char resize_channel(int sum, int precision)
{
    return (unsigned char)min(255, max(0, sum >> precision));
}

extern "C" __global__ void image_resize_horizontal_tile(const unsigned char *__restrict__ source,
    unsigned char *__restrict__ output, const ResizeSpan *__restrict__ spans, const short *__restrict__ coefficients,
    int max_taps, int precision, size_t source_pitch, int width, int first_row, int rows, unsigned pixel_vectors)
{
    extern __shared__ uint4 pixels[];
    uint4 *pixel_row = pixels + threadIdx.y * pixel_vectors;
    short *weights = (short *)(pixels + blockDim.y * pixel_vectors);
    int tile_x = blockIdx.x * blockDim.x;
    int tile_width = min((int)blockDim.x, width - tile_x);
    int stripe_y = blockIdx.y * blockDim.y + threadIdx.y;
    int lane = threadIdx.y * blockDim.x + threadIdx.x;
    int threads = blockDim.y * blockDim.x;
    for (int i = lane; i < tile_width * max_taps; i += threads)
        weights[i] = coefficients[(size_t)tile_x * max_taps + i];

    // Load only the source interval touched by this tile, rounded to aligned vector boundaries.
    // RGB rows are packed tightly; adjacent rows and the padded end may share one vector load.
    ResizeSpan last = spans[tile_x + tile_width - 1];
    size_t row_offset = (size_t)stripe_y * source_pitch;
    size_t from = (row_offset + (size_t)spans[tile_x].first * 3) / sizeof(uint4);
    size_t to = (row_offset + (size_t)(last.first + last.count) * 3 + sizeof(uint4) - 1) / sizeof(uint4);
    if (stripe_y < rows)
    {
        const uint4 *row = (const uint4 *)source + from;
        for (size_t i = threadIdx.x; i < to - from; i += blockDim.x)
            pixel_row[i] = row[i];
    }
    __syncthreads();
    if ((int)threadIdx.x >= tile_width || stripe_y >= rows)
        return;

    int x = tile_x + threadIdx.x;
    ResizeSpan span = spans[x];
    const unsigned char *p = (const unsigned char *)pixel_row + (row_offset + (size_t)span.first * 3 - from * sizeof(uint4));
    const short *w = weights + threadIdx.x * max_taps;
    int red = (1 << precision) / 2;
    int green = red;
    int blue = red;
    #pragma unroll 4
    for (int i = 0; i < span.count; ++i)
    {
        int weight = w[i];
        red += p[i * 3] * weight;
        green += p[i * 3 + 1] * weight;
        blue += p[i * 3 + 2] * weight;
    }
    unsigned char *dst = output + ((size_t)(first_row + stripe_y) * width + x) * 3;
    dst[0] = resize_channel(red, precision);
    dst[1] = resize_channel(green, precision);
    dst[2] = resize_channel(blue, precision);
}

extern "C" __global__ void image_resize_horizontal_wide(const unsigned char *__restrict__ source,
    unsigned char *__restrict__ output, const ResizeSpan *__restrict__ spans, const short *__restrict__ coefficients,
    int max_taps, int precision, size_t source_pitch, int width, int first_row)
{
    int warps = blockDim.x / warpSize;
    int x = blockIdx.x * warps + threadIdx.x / warpSize;
    if (x >= width)
        return;
    int lane = threadIdx.x % warpSize;
    ResizeSpan span = spans[x];
    const short *w = coefficients + (size_t)x * max_taps;
    int stripe_y = blockIdx.y;
    const unsigned char *p = source + (size_t)stripe_y * source_pitch + (size_t)span.first * 3;
    int red = 0;
    int green = 0;
    int blue = 0;
    #pragma unroll 2
    for (int i = lane; i < span.count; i += warpSize)
    {
        int weight = w[i];
        red += p[(size_t)i * 3] * weight;
        green += p[(size_t)i * 3 + 1] * weight;
        blue += p[(size_t)i * 3 + 2] * weight;
    }
    red = __reduce_add_sync(0xffffffffu, red);
    green = __reduce_add_sync(0xffffffffu, green);
    blue = __reduce_add_sync(0xffffffffu, blue);
    if (lane == 0)
    {
        unsigned char *dst = output + ((size_t)(first_row + stripe_y) * width + x) * 3;
        int round = (1 << precision) / 2;
        dst[0] = resize_channel(red + round, precision);
        dst[1] = resize_channel(green + round, precision);
        dst[2] = resize_channel(blue + round, precision);
    }
}

extern "C" __global__ void image_resize_vertical(const unsigned char *__restrict__ horizontal,
    unsigned char *__restrict__ output, const ResizeSpan *__restrict__ spans, const short *__restrict__ coefficients,
    int max_taps, int precision, int width)
{
    int tile_x = blockIdx.x * blockDim.x;
    int tile_width = min((int)blockDim.x, width - tile_x);
    if ((int)threadIdx.x >= tile_width)
        return;
    int y = blockIdx.y;
    int pitch = width * 3;
    int byte_x = tile_x * 3 + threadIdx.x;
    ResizeSpan span = spans[y];
    const unsigned char *p = horizontal + (size_t)span.first * pitch + byte_x;
    const short *w = coefficients + (size_t)y * max_taps;
    int first = (1 << precision) / 2;
    int second = first;
    int third = first;
    // Neighboring lanes process consecutive RGB bytes at each tap.
    #pragma unroll 4
    for (int i = 0; i < span.count; ++i)
    {
        int weight = w[i];
        const unsigned char *row = p + (size_t)i * pitch;
        first += row[0] * weight;
        second += row[tile_width] * weight;
        third += row[2 * tile_width] * weight;
    }
    unsigned char *dst = output + (size_t)y * pitch + byte_x;
    dst[0] = resize_channel(first, precision);
    dst[tile_width] = resize_channel(second, precision);
    dst[2 * tile_width] = resize_channel(third, precision);
}

extern "C" __global__ void image_resize_vertical_strip(const unsigned char *__restrict__ source, unsigned char *__restrict__ output,
    int *__restrict__ previous, int *__restrict__ next, const ResizeSpan *__restrict__ spans, const short *__restrict__ coefficients,
    int max_taps, int precision, int width, int first_row, int rows, int first_output, int pending_rows)
{
    int tile_x = blockIdx.x * blockDim.x;
    int tile_width = min((int)blockDim.x, width - tile_x);
    if ((int)threadIdx.x >= tile_width)
        return;
    int y = first_output + blockIdx.y;
    size_t pitch = (size_t)width * 3;
    size_t byte_x = (size_t)tile_x * 3 + threadIdx.x;
    ResizeSpan span = spans[y];
    int begin = max(span.first, first_row);
    int end = min(span.first + span.count, first_row + rows);
    int round = (1 << precision) / 2;
    int first = round;
    int second = round;
    int third = round;
    size_t partial = pending_rows == 0 ? 0 : (size_t)(y % pending_rows) * pitch + byte_x;
    if (span.first < first_row)
    {
        first = previous[partial];
        second = previous[partial + tile_width];
        third = previous[partial + 2 * tile_width];
    }
    const unsigned char *p = source + (size_t)(begin - first_row) * pitch + byte_x;
    const short *w = coefficients + (size_t)y * max_taps + (begin - span.first);
    #pragma unroll 4
    for (int i = 0; i < end - begin; ++i)
    {
        int weight = w[i];
        const unsigned char *row = p + (size_t)i * pitch;
        first += row[0] * weight;
        second += row[tile_width] * weight;
        third += row[2 * tile_width] * weight;
    }
    if (end == span.first + span.count)
    {
        unsigned char *dst = output + (size_t)y * pitch + byte_x;
        dst[0] = resize_channel(first, precision);
        dst[tile_width] = resize_channel(second, precision);
        dst[2 * tile_width] = resize_channel(third, precision);
    }
    else
    {
        next[partial] = first;
        next[partial + tile_width] = second;
        next[partial + 2 * tile_width] = third;
    }
}

extern "C" __global__ void image_pack_bf16(const unsigned char *__restrict__ resized,
    unsigned short *__restrict__ patches, int width, int height, int columns, int valid_patches, int orientation)
{
    int patch = blockIdx.x;
    unsigned short *dst = patches + patch * (16 * 16 * 3);
    if (patch >= valid_patches)
    {
        for (int i = threadIdx.x; i < 16 * 16 * 3; i += blockDim.x)
            dst[i] = 0;
        return;
    }

    int patch_x = (patch % columns) * 16;
    int patch_y = (patch / columns) * 16;
    bool flip_x = orientation == 2 || orientation == 3 || orientation == 7 || orientation == 8;
    bool flip_y = orientation == 3 || orientation == 4 || orientation == 6 || orientation == 7;
    for (int i = threadIdx.x; i < 16 * 16 * 3; i += blockDim.x)
    {
        int x = patch_x + (i / 3) % 16;
        int y = patch_y + i / (16 * 3);
        int src_x = orientation >= 5 ? y : x;
        int src_y = orientation >= 5 ? x : y;
        src_x = width == 1 ? 0 : flip_x ? width - 1 - src_x : src_x;
        src_y = height == 1 ? 0 : flip_y ? height - 1 - src_y : src_y;
        float unit = __fmul_rn(resized[((size_t)src_y * width + src_x) * 3 + i % 3], 1.0f / 255.0f);
        float normalized = 2.0f * __fsub_rn(unit, 0.5f);
        unsigned int bits = __float_as_uint(normalized);
        dst[i] = (unsigned short)((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
    }
}
