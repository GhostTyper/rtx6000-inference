#include <cuda_bf16.h>
#include <math_constants.h>

#include "../src/vision_shape.h"

typedef __nv_bfloat16 Bf16;

static __device__ float warp_sum(float value)
{
    for (int offset = 16; offset != 0; offset /= 2)
        value += __shfl_xor_sync(0xffffffff, value, offset);
    return value;
}

static __device__ float block_sum(float value, float *warp_values)
{
    value = warp_sum(value);
    if (threadIdx.x % 32 == 0)
        warp_values[threadIdx.x / 32] = value;
    __syncthreads();

    if (threadIdx.x < 32)
    {
        value = warp_sum(threadIdx.x < blockDim.x / 32 ? warp_values[threadIdx.x] : 0.0f);
        if (threadIdx.x == 0)
            warp_values[0] = value;
    }
    __syncthreads();
    return warp_values[0];
}

static __device__ float warp_max(float value)
{
    for (int offset = 16; offset != 0; offset /= 2)
        value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, offset));
    return value;
}

static __device__ float block_max(float value, float *warp_values)
{
    value = warp_max(value);
    if (threadIdx.x % 32 == 0)
        warp_values[threadIdx.x / 32] = value;
    __syncthreads();

    if (threadIdx.x < 32)
    {
        value = warp_max(threadIdx.x < blockDim.x / 32 ? warp_values[threadIdx.x] : -CUDART_INF_F);
        if (threadIdx.x == 0)
            warp_values[0] = value;
    }
    __syncthreads();
    return warp_values[0];
}

extern "C" __global__ void vision_position(Bf16 *hidden, const Bf16 *positions, int columns)
{
    const int patch = blockIdx.x;
    const int x = patch % columns, y = patch / columns;
    for (int channel = threadIdx.x; channel < VISION_WIDTH; channel += blockDim.x)
    {
        Bf16 position = __hadd(positions[x * VISION_WIDTH + channel],
            positions[(VISION_POSITION_COUNT + y) * VISION_WIDTH + channel]);
        int index = patch * VISION_WIDTH + channel;
        hidden[index] = __hadd(hidden[index], position);
    }
}

extern "C" __global__ void vision_norm(Bf16 *output, const Bf16 *input, const Bf16 *weight, const Bf16 *residual)
{
    __shared__ float warp_values[32];
    const int row = blockIdx.x * VISION_WIDTH;
    float sum = 0.0f;
    for (int channel = threadIdx.x; channel < VISION_WIDTH; channel += blockDim.x)
    {
        float value = __bfloat162float(input[row + channel]);
        sum = fmaf(value, value, sum);
    }
    float inverse = rsqrtf(block_sum(sum, warp_values) / VISION_WIDTH + 1.0e-6f);
    for (int channel = threadIdx.x; channel < VISION_WIDTH; channel += blockDim.x)
    {
        int index = row + channel;
        float value = __bfloat162float(input[index]) * inverse;
        if (weight != nullptr)
            value *= __bfloat162float(weight[channel]);
        Bf16 rounded = __float2bfloat16_rn(value);
        if (residual != nullptr)
            rounded = __hadd(rounded, residual[index]);
        output[index] = rounded;
    }
}

/* Normalize each head separately, rotate Q/K along x and y, and transpose to head-major storage. */
extern "C" __global__ void vision_heads(Bf16 *heads, const Bf16 *qkv, const Bf16 *q_weight, const Bf16 *k_weight,
    const Bf16 *rope, int rows, int columns, int valid_rows)
{
    __shared__ Bf16 normalized[4][VISION_HEAD_DIM];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int patch = blockIdx.x;
    const int head = blockIdx.y * 4 + warp;
    const int kind = blockIdx.z;
    const Bf16 *source = qkv + patch * (3 * VISION_WIDTH) + kind * VISION_WIDTH + head * VISION_HEAD_DIM;
    Bf16 *target = heads + ((kind * VISION_HEADS + head) * rows + patch) * VISION_HEAD_DIM;

    float values[3] = {0.0f, 0.0f, 0.0f};
    float square_sum = 0.0f;
#pragma unroll
    for (int part = 0; part < 3; ++part)
    {
        int channel = lane + part * 32;
        if (channel < VISION_HEAD_DIM)
        {
            values[part] = __bfloat162float(source[channel]);
            square_sum = fmaf(values[part], values[part], square_sum);
        }
    }
    float inverse = rsqrtf(warp_sum(square_sum) / VISION_HEAD_DIM + 1.0e-6f);
    if (kind == 2)
    {
#pragma unroll
        for (int part = 0; part < 3; ++part)
        {
            int channel = lane + part * 32;
            if (channel < VISION_HEAD_DIM)
                target[channel] = __float2bfloat16_rn(values[part] * inverse);
        }
        return;
    }

    const Bf16 *weights = kind == 0 ? q_weight : k_weight;
#pragma unroll
    for (int part = 0; part < 3; ++part)
    {
        int channel = lane + part * 32;
        if (channel < VISION_HEAD_DIM)
            normalized[warp][channel] = __float2bfloat16_rn(values[part] * inverse * __bfloat162float(weights[channel]));
    }
    __syncwarp();

    const int position_patch = patch < valid_rows ? patch : 0;
    const int positions[2] = {position_patch % columns, position_patch / columns};
#pragma unroll
    for (int part = 0; part < 3; ++part)
    {
        int channel = lane + part * 32;
        if (channel >= VISION_HEAD_DIM)
            continue;
        int quadrant = channel / VISION_QUARTER_HEAD;
        int frequency = channel % VISION_QUARTER_HEAD;
        int position = positions[quadrant / 2];
        int pair = (position * VISION_QUARTER_HEAD + frequency) * 2;
        bool second_half = quadrant % 2 != 0;
        Bf16 rotated = second_half ? normalized[warp][channel - VISION_QUARTER_HEAD]
            : __hneg(normalized[warp][channel + VISION_QUARTER_HEAD]);
        target[channel] = __hadd_rn(__hmul_rn(normalized[warp][channel], rope[pair]), __hmul_rn(rotated, rope[pair + 1]));
    }
}

extern "C" __global__ void vision_softmax(Bf16 *scores, int rows, int valid_rows, int query_rows, int first_query)
{
    __shared__ float warp_values[32];
    Bf16 *row = scores + (blockIdx.y * query_rows + blockIdx.x) * rows;
    if (first_query + (int)blockIdx.x >= valid_rows)
    {
        for (int key = threadIdx.x; key < rows; key += blockDim.x)
            row[key] = __float2bfloat16_rn(0.0f);
        return;
    }
    float maximum = -CUDART_INF_F;
    for (int key = threadIdx.x; key < valid_rows; key += blockDim.x)
        maximum = fmaxf(maximum, __bfloat162float(row[key]));
    maximum = block_max(maximum, warp_values);
    __syncthreads();

    float sum = 0.0f;
    for (int key = threadIdx.x; key < valid_rows; key += blockDim.x)
        sum += __expf(__bfloat162float(row[key]) - maximum);
    float inverse = 1.0f / block_sum(sum, warp_values);
    for (int key = threadIdx.x; key < rows; key += blockDim.x)
        row[key] = __float2bfloat16_rn(key < valid_rows ? __expf(__bfloat162float(row[key]) - maximum) * inverse : 0.0f);
}

extern "C" __global__ void vision_merge_heads(Bf16 *output, const Bf16 *input, int rows)
{
    const int patch = blockIdx.x, head = blockIdx.y, channel = threadIdx.x;
    if (channel < VISION_HEAD_DIM)
        output[(patch * VISION_HEADS + head) * VISION_HEAD_DIM + channel] = input[(head * rows + patch) * VISION_HEAD_DIM + channel];
}

extern "C" __global__ void vision_gate(Bf16 *output, const Bf16 *gate_up)
{
    const int row = blockIdx.x;
    const Bf16 *gate = gate_up + row * (2 * VISION_FFN);
    const Bf16 *up = gate + VISION_FFN;
    for (int channel = threadIdx.x; channel < VISION_FFN; channel += blockDim.x)
    {
        float g = __bfloat162float(gate[channel]);
        float activation = 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g)));
        output[row * VISION_FFN + channel] = __hmul(__float2bfloat16_rn(activation), up[channel]);
    }
}

extern "C" __global__ void vision_pool(Bf16 *output, const Bf16 *hidden, const Bf16 *bias, const Bf16 *scale, int columns)
{
    const int token = blockIdx.x;
    const int pooled_columns = columns / VISION_POOL;
    const int patch = (token / pooled_columns * columns + token % pooled_columns) * VISION_POOL;
    for (int channel = threadIdx.x; channel < VISION_WIDTH; channel += blockDim.x)
    {
        float sum = 0.0f;
        for (int y = 0; y < VISION_POOL; ++y)
            for (int x = 0; x < VISION_POOL; ++x)
            {
                float value = __bfloat162float(hidden[(patch + y * columns + x) * VISION_WIDTH + channel]);
                sum = fmaf(value, 1.0f / (VISION_POOL * VISION_POOL), sum);
            }
        float standardized = (__bfloat162float(__float2bfloat16_rn(sum)) * sqrtf((float)VISION_WIDTH)
            - __bfloat162float(bias[channel])) * __bfloat162float(scale[channel]);
        output[token * VISION_WIDTH + channel] = __float2bfloat16_rn(standardized);
    }
}
