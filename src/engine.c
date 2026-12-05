#define _POSIX_C_SOURCE 200809L
#define PREFILL_ROWS 8192
#include "engine_internal.h"
#include "model.h"
#include "gpu_ops.h"
#include "assistant.h"
#include "vision.h"
#include "vision_shape.h"
#include "image_gpu.h"
#include "vision_bridge.h"
#include "status.h"

#include <cublasLt.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <errno.h>
#include <time.h>

typedef struct RtxMtp
{
    RtxAssistant *assistant;
    CUmodule helpers, verify_module;
    CUfunction verify_attention, wide_attention;
    uint32_t drafts;
} RtxMtp;

static void close_mtp(RtxMtp *mtp);
static void close_batch(RtxEngine *engine);

static uint32_t padded_rows(uint32_t rows)
{
    return (rows + 7) / 8 * 8;
}

static uint32_t prefill_plan_rows(uint32_t rows)
{
    const uint32_t sizes[] = {1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768,
        1024, 1536, 2048, 3072, 4096, 6144, 8192};
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++)
        if (rows <= sizes[i])
            return sizes[i];
    return PREFILL_ROWS;
}

static uint32_t prefill_gemm_rows(uint32_t rows)
{
    assert(rows > 0 && rows <= PREFILL_ROWS);
    return rows > 32 ? rows : prefill_plan_rows(rows);
}

bool rtx_gpu_ok(CUresult status, RtxError *error, const char *operation)
{
    if (status == CUDA_SUCCESS)
        return true;
    const char *name = NULL;
    const char *description = NULL;
    cuGetErrorName(status, &name);
    cuGetErrorString(status, &description);
    rtx_error(error, "%s: %s (%s)", operation, name != NULL ? name : "CUDA error", description != NULL ? description : "unknown");
    return false;
}

static bool blas_ok(cublasStatus_t status, RtxError *error, const char *operation)
{
    if (status == CUBLAS_STATUS_SUCCESS)
        return true;
    rtx_error(error, "%s: cuBLAS status %d", operation, (int)status);
    return false;
}

bool rtx_gpu_allocate(RtxEngine *engine, CUdeviceptr *pointer, size_t bytes, RtxError *error)
{
    if (engine->allocation_count == engine->allocation_capacity)
    {
        size_t capacity = engine->allocation_capacity == 0 ? 256 : engine->allocation_capacity * 2;
        CUdeviceptr *allocations = realloc(engine->allocations, capacity * sizeof(*allocations));
        if (allocations == NULL)
        {
            rtx_error(error, "Cannot allocate device allocation table");
            return false;
        }
        engine->allocations = allocations;
        engine->allocation_capacity = capacity;
    }
    if (!rtx_gpu_ok(cuMemAlloc(pointer, bytes), error, "cuMemAlloc"))
        return false;
    engine->allocations[engine->allocation_count++] = *pointer;
    return true;
}

bool rtx_gpu_upload(RtxEngine *engine, CUdeviceptr *pointer, const void *data, size_t bytes, RtxError *error)
{
    return rtx_gpu_allocate(engine, pointer, bytes, error) && rtx_gpu_ok(cuMemcpyHtoD(*pointer, data, bytes), error, "cuMemcpyHtoD");
}

static float bf16_float(uint16_t value)
{
    uint32_t bits = (uint32_t)value << 16;
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

const RtxTensor *rtx_gpu_tensor(const RtxModel *model, const char *name, RtxDtype dtype, size_t rows, size_t columns, RtxError *error)
{
    const RtxTensor *value = rtx_model_tensor(model, name);
    size_t rank = columns == 0 ? 1 : 2;
    if (value == NULL || value->dtype != dtype || value->rank != rank || value->shape[0] != rows || (columns != 0 && value->shape[1] != columns))
    {
        rtx_error(error, "Missing or incompatible tensor %s", name);
        return NULL;
    }
    return value;
}

bool rtx_gpu_load_vector(RtxEngine *engine, const RtxModel *model, const char *name, size_t width, CUdeviceptr *pointer, RtxError *error)
{
    const RtxTensor *value = rtx_gpu_tensor(model, name, RTX_DTYPE_BF16, width, 0, error);
    return value != NULL && rtx_gpu_upload(engine, pointer, value->data, value->size, error);
}

static bool load_matrix_group(RtxEngine *engine, const RtxModel *model, int layer, const char *const suffixes[], int input,
    const int outputs[], Matrix *const matrices[], size_t count, Matrix *group, RtxError *error)
{
    int output = 0;
    for (size_t i = 0; i < count; i++)
        output += outputs[i];
    float *values = malloc((size_t)output * sizeof(*values));
    if (values == NULL)
    {
        rtx_error(error, "Cannot allocate grouped weight scales");
        return false;
    }
    bool success = rtx_gpu_allocate(engine, &group->weight, (size_t)input * output, error);
    int offset = 0;
    for (size_t i = 0; success && i < count; i++)
    {
        char name[256];
        snprintf(name, sizeof(name), "model.language_model.layers.%d.%s.weight", layer, suffixes[i]);
        const RtxTensor *weight = rtx_gpu_tensor(model, name, RTX_DTYPE_FP8_E4M3, (size_t)outputs[i], (size_t)input, error);
        if (weight == NULL)
        {
            success = false;
            break;
        }
        snprintf(name, sizeof(name), "model.language_model.layers.%d.%s.weight_scale", layer, suffixes[i]);
        const RtxTensor *scale = rtx_gpu_tensor(model, name, RTX_DTYPE_BF16, (size_t)outputs[i], 1, error);
        if (scale == NULL)
        {
            success = false;
            break;
        }
        for (int j = 0; j < outputs[i]; j++)
        {
            uint16_t bits;
            memcpy(&bits, (const unsigned char *)scale->data + (size_t)j * 2, 2);
            values[offset + j] = bf16_float(bits);
            if (!isfinite(values[offset + j]) || values[offset + j] <= 0)
            {
                rtx_error(error, "Invalid weight scale %s[%d]", name, j);
                success = false;
                break;
            }
        }
        if (success)
            success = rtx_gpu_ok(cuMemcpyHtoD(group->weight + (CUdeviceptr)offset * input, weight->data, weight->size), error, "cuMemcpyHtoD grouped weights");
        offset += outputs[i];
    }
    if (success)
        success = rtx_gpu_upload(engine, &group->scales, values, (size_t)output * sizeof(*values), error);
    free(values);
    if (!success)
        return false;
    group->input = input;
    group->output = output;
    offset = 0;
    /* Only the group allocations enter the owner table; views alias their rows. */
    for (size_t i = 0; i < count; i++)
    {
        matrices[i]->weight = group->weight + (CUdeviceptr)offset * input;
        matrices[i]->scales = group->scales + (CUdeviceptr)offset * sizeof(float);
        matrices[i]->input = input;
        matrices[i]->output = outputs[i];
        offset += outputs[i];
    }
    return true;
}

static bool load_matrix(RtxEngine *engine, const RtxModel *model, int layer, const char *suffix, int input, int output, Matrix *matrix, RtxError *error)
{
    const char *suffixes[] = {suffix};
    Matrix *matrices[] = {matrix};
    return load_matrix_group(engine, model, layer, suffixes, input, &output, matrices, 1, matrix, error);
}

bool rtx_gpu_launch(RtxExecution *execution, CUfunction function, unsigned x, unsigned y, unsigned z, unsigned threads, void **arguments, RtxError *error)
{
    return rtx_gpu_ok(cuLaunchKernel(function, x, y, z, threads, 1, 1, 0, execution->stream, arguments, NULL), error, "cuLaunchKernel");
}

bool rtx_gpu_norm(RtxEngine *engine, RtxExecution *execution, CUdeviceptr output, CUdeviceptr input, CUdeviceptr weight, uint32_t rows, uint32_t width, RtxError *error)
{
    void *arguments[] = {&output, &input, &weight, &rows, &width};
    return rtx_gpu_launch(execution, engine->norm_op, rows, 1, 1, 256, arguments, error);
}

static GemmPlan *find_gemm_plan(GemmPlan *plans, size_t count, int input, int output, int rows, cudaDataType type)
{
    for (size_t i = 0; i < count; i++)
        if (plans[i].input == input && plans[i].output == output && plans[i].rows == rows && plans[i].type == type)
            return &plans[i];
    return NULL;
}

static void close_gemm_plan(GemmPlan *plan)
{
    if (plan->operation != NULL) cublasLtMatmulDescDestroy(plan->operation);
    if (plan->a != NULL) cublasLtMatrixLayoutDestroy(plan->a);
    if (plan->b != NULL) cublasLtMatrixLayoutDestroy(plan->b);
    if (plan->d != NULL) cublasLtMatrixLayoutDestroy(plan->d);
    memset(plan, 0, sizeof(*plan));
}

static bool create_gemm_plan(RtxExecution *execution, GemmPlan *plan, int input, int output, int rows,
    cudaDataType type, RtxError *error)
{
    memset(plan, 0, sizeof(*plan));
    plan->input = input;
    plan->output = output;
    plan->rows = rows;
    plan->type = type;
    cublasLtMatmulPreference_t preference = NULL;
    cublasOperation_t transpose = CUBLAS_OP_T;
    int8_t fast = 1;
    if (!blas_ok(cublasLtMatmulDescCreate(&plan->operation, CUBLAS_COMPUTE_32F, CUDA_R_32F), error, "matmul descriptor") ||
        !blas_ok(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)), error, "matmul transpose") ||
        !blas_ok(cublasLtMatrixLayoutCreate(&plan->a, type, (uint64_t)input, (uint64_t)output, input), error, "weight layout") ||
        !blas_ok(cublasLtMatrixLayoutCreate(&plan->b, type, (uint64_t)input, (uint64_t)rows, input), error, "input layout") ||
        !blas_ok(cublasLtMatrixLayoutCreate(&plan->d, CUDA_R_32F, (uint64_t)output, (uint64_t)rows, output), error, "output layout") ||
        !blas_ok(cublasLtMatmulPreferenceCreate(&preference), error, "matmul preference"))
        goto fail;
    if (type == CUDA_R_8F_E4M3 && !blas_ok(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast)), error, "FP8 accumulation mode"))
        goto fail;
    if (!blas_ok(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &execution->workspace_size, sizeof(execution->workspace_size)), error, "matmul workspace"))
        goto fail;
    cublasLtMatmulHeuristicResult_t heuristics[8];
    int count = 0;
    int requested = type == CUDA_R_8F_E4M3 && (rows == 8 || rows == 32) ? 8 : 1;
    if (!blas_ok(cublasLtMatmulAlgoGetHeuristic(execution->blas, plan->operation, plan->a, plan->b, plan->d, plan->d,
            preference, requested, heuristics, &count), error, "GEMM algorithm selection"))
        goto fail;
    int selected = -1;
    for (int i = 0; i < count; i++)
        if (heuristics[i].state == CUBLAS_STATUS_SUCCESS)
        {
            selected = i;
            break;
        }
    if (selected < 0)
    {
        rtx_error(error, "No supported GEMM algorithm for %dx%d, rows=%d, dtype=%d", output, input, rows, (int)type);
        goto fail;
    }
    if (requested == 8)
    {
        /* Small-batch measurements on this SM120/CUDA13 platform. Keep the
         * library's eligible result (and workspace), not an opaque saved algo. */
        static const struct {int rows, input, output, tile, stages, split, reduction, swizzle;} choices[] = {
            {32, 8192, 5376, 13, 17, 1, 0, 0},
            {32, 16384, 5376, 15, 18, 4, 2, 0},
            {32, 5376, 16384, 15, 18, 1, 0, 0},
            {32, 5376, 18432, 15, 18, 1, 0, 0},
            {32, 21504, 5376, 15, 18, 4, 2, 0},
            {8, 5376, 16384, 15, 18, 1, 0, 0},
            {8, 5376, 18432, 15, 18, 1, 0, 1},
            {8, 5376, 43008, 18, 16, 1, 0, 1},
            {8, 8192, 5376, 13, 17, 1, 0, 0},
            {8, 16384, 5376, 15, 18, 4, 2, 0},
            {8, 21504, 5376, 18, 16, 4, 2, 0}
        };
        const cublasLtMatmulAlgoConfigAttributes_t attributes[] = {CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID,
            CUBLASLT_ALGO_CONFIG_STAGES_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
            CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION};
        for (size_t i = 0; i < sizeof(choices) / sizeof(choices[0]); i++)
        {
            if (choices[i].rows != rows || choices[i].input != input || choices[i].output != output)
                continue;
            int wanted[] = {35, choices[i].tile, choices[i].stages, choices[i].split, choices[i].reduction, choices[i].swizzle, 0};
            for (int j = 0; j < count; j++)
            {
                if (heuristics[j].state != CUBLAS_STATUS_SUCCESS)
                    continue;
                bool matches = true;
                for (size_t k = 0; k < sizeof(attributes) / sizeof(attributes[0]); k++)
                {
                    int value = -1;
                    size_t written = 0;
                    if (cublasLtMatmulAlgoConfigGetAttribute(&heuristics[j].algo, attributes[k], &value, sizeof(value), &written) !=
                            CUBLAS_STATUS_SUCCESS || written != sizeof(value) || value != wanted[k])
                    {
                        matches = false;
                        break;
                    }
                }
                if (matches)
                {
                    selected = j;
                    break;
                }
            }
            break;
        }
    }
    plan->algorithm = heuristics[selected].algo;
    plan->workspace = heuristics[selected].workspaceSize;
    cublasLtMatmulPreferenceDestroy(preference);
    return true;
fail:
    if (preference != NULL) cublasLtMatmulPreferenceDestroy(preference);
    close_gemm_plan(plan);
    return false;
}

GemmPlan *rtx_gpu_gemm_plan(RtxExecution *execution, int input, int output, int rows, cudaDataType type, RtxError *error)
{
    GemmPlan *plan = find_gemm_plan(execution->plans, execution->plan_count, input, output, rows, type);
    if (plan != NULL)
        return plan;
    if (execution->prefill_active)
    {
        if (execution->prefill_plans != NULL)
            plan = find_gemm_plan(execution->prefill_plans->plans, 6, input, output, rows, type);
        if (plan == NULL)
            rtx_error(error, "Prefill GEMM was not prepared: %dx%d, rows=%d, dtype=%d", output, input, rows, (int)type);
        return plan;
    }
    if (execution->plan_count == sizeof(execution->plans) / sizeof(execution->plans[0]))
    {
        rtx_error(error, "GEMM plan table exhausted");
        return NULL;
    }
    plan = &execution->plans[execution->plan_count];
    if (!create_gemm_plan(execution, plan, input, output, rows, type, error))
        return NULL;
    execution->plan_count++;
    return plan;
}

/* The caller owns this execution and has observed completion of its previous
 * prefill. Acquire every variable-row plan before submitting the next chunk. */
static bool prefill_execution_prepare(RtxEngine *engine, RtxExecution *execution, uint32_t rows, RtxError *error)
{
    assert(!execution->prefill_active && execution->prefill_plans == NULL);
    assert(rows > 0 && rows <= PREFILL_ROWS);
    if (execution->prefill_active)
    {
        rtx_error(error, "Prefill execution is still in use");
        return false;
    }
    if (rows > 1)
    {
        const Matrix *matrices[] = {&engine->layers[0].qkv, &engine->layers[5].qkv, &engine->layers[0].gate_up,
            &engine->layers[0].o, &engine->layers[5].o, &engine->layers[0].down};
        bool permanent = true;
        for (size_t i = 0; i < 6; i++)
            permanent = permanent && find_gemm_plan(execution->plans, execution->plan_count,
                matrices[i]->input, matrices[i]->output, (int)rows, CUDA_R_8F_E4M3) != NULL;
        if (!permanent)
        {
            for (size_t i = 0; i < 16; i++)
                if (execution->prefill_groups[i].rows == rows)
                {
                    execution->prefill_plans = &execution->prefill_groups[i];
                    break;
                }
            if (execution->prefill_plans == NULL)
            {
                PrefillGemmPlans *group = &execution->prefill_groups[execution->prefill_next];
                group->rows = 0;
                for (size_t i = 0; i < 6; i++)
                    close_gemm_plan(&group->plans[i]);
                for (size_t i = 0; i < 6; i++)
                    if (!create_gemm_plan(execution, &group->plans[i], matrices[i]->input, matrices[i]->output,
                            (int)rows, CUDA_R_8F_E4M3, error))
                    {
                        for (size_t j = 0; j < 6; j++)
                            close_gemm_plan(&group->plans[j]);
                        return false;
                    }
                group->rows = rows;
                execution->prefill_next = (execution->prefill_next + 1) % 16;
                execution->prefill_plans = group;
            }
        }
    }
    execution->prefill_active = true;
    return true;
}

static void prefill_execution_release(RtxExecution *execution)
{
    execution->prefill_plans = NULL;
    execution->prefill_active = false;
}

bool rtx_gpu_matmul(RtxExecution *execution, CUdeviceptr weight, CUdeviceptr input, CUdeviceptr output, int width, int outputs, int rows, cudaDataType type, RtxError *error)
{
    GemmPlan *plan = rtx_gpu_gemm_plan(execution, width, outputs, rows, type, error);
    if (plan == NULL)
        return false;
    assert(plan->workspace <= execution->workspace_size);
    float alpha = 1.0f;
    float beta = 0.0f;
    return blas_ok(cublasLtMatmul(execution->blas, plan->operation, &alpha, (const void *)(uintptr_t)weight, plan->a,
        (const void *)(uintptr_t)input, plan->b, &beta, (const void *)(uintptr_t)output, plan->d,
        (void *)(uintptr_t)output, plan->d, &plan->algorithm, (void *)(uintptr_t)execution->workspace, plan->workspace, execution->stream), error, "matrix multiplication");
}

static bool quantize_input(RtxEngine *engine, RtxExecution *execution, CUdeviceptr input, uint32_t rows, uint32_t gemm_rows, uint32_t width, RtxError *error)
{
    void *arguments[] = {&execution->xq, &execution->xs, &input, &rows, &gemm_rows, &width};
    unsigned threads = rows <= 32 && width >= 8192 ? 1024 : 256;
    return rtx_gpu_launch(execution, engine->padded_quant_op, gemm_rows, 1, 1, threads, arguments, error);
}

static bool norm_quantize_input(RtxEngine *engine, RtxExecution *execution, CUdeviceptr input, CUdeviceptr weight, uint32_t rows, uint32_t gemm_rows,
    uint32_t width, RtxError *error)
{
    void *arguments[] = {&execution->xq, &execution->xs, &input, &weight, &rows, &gemm_rows, &width};
    return rtx_gpu_launch(execution, engine->norm_quant_op, gemm_rows, 1, 1, 256, arguments, error);
}

static bool residual_projection(RtxEngine *engine, RtxExecution *execution, const Matrix *matrix, CUdeviceptr input, CUdeviceptr branch_weight,
    CUdeviceptr next_weight, CUdeviceptr scalar, uint32_t rows, uint32_t gemm_rows, RtxError *error)
{
    if (!quantize_input(engine, execution, input, rows, gemm_rows, (uint32_t)matrix->input, error))
        return false;
    if (rows == 1 && gemm_rows == 1)
    {
        uint32_t input_width = (uint32_t)matrix->input;
        uint32_t output_width = (uint32_t)matrix->output;
        CUdeviceptr weight = matrix->weight;
        CUdeviceptr scales = matrix->scales;
        void *linear[] = {&execution->output, &weight, &scales, &execution->xq, &execution->xs, &input_width, &output_width, &rows};
        if (!rtx_gpu_launch(execution, engine->scalar_linear_op, output_width, 1, 1, 256, linear, error))
            return false;
        void *residual[] = {&execution->xq, &execution->xs, &execution->h, &execution->output, &branch_weight, &next_weight, &scalar,
            &rows, &gemm_rows};
        return rtx_gpu_launch(execution, engine->residual_norm_quant_op, gemm_rows, 1, 1, 256, residual, error);
    }
    if (!rtx_gpu_matmul(execution, matrix->weight, execution->xq, execution->raw, matrix->input, matrix->output, (int)gemm_rows, CUDA_R_8F_E4M3, error))
        return false;
    CUdeviceptr weight_scales = matrix->scales;
    void *residual[] = {&execution->xq, &execution->xs, &execution->h, &execution->raw, &weight_scales, &branch_weight, &next_weight,
        &scalar, &rows, &gemm_rows};
    return rtx_gpu_launch(execution, engine->residual_raw_norm_quant_op, gemm_rows, 1, 1, 256, residual, error);
}

static uint32_t attention_splits(uint32_t end, bool global, uint32_t rows)
{
    uint32_t visible = global || end < 1024 ? end : 1024;
    uint32_t size = global ? 64 : 32;
    uint32_t splits = (visible + size - 1) / size;
    uint32_t maximum = global ? 64 : 32;
    if (global && rows == 1 && end >= 131072)
        maximum = 128;
    if (splits > maximum) splits = maximum;
    if (rows == 1 && splits < 4) splits = 4;
    return splits == 0 ? 1 : splits;
}

static uint32_t decode_attention_kind(uint32_t end)
{
    return end >= 1024 ? 2 : end >= 32 ? 1 : 0;
}

/* cuLaunchKernel reads these argument values; its void ** ABI predates const. */
static bool attention(RtxEngine *engine, RtxExecution *execution, const Layer *layer, uint32_t rows, CUdeviceptr position, uint32_t split_end, bool provisional, uint32_t offset, RtxError *error)
{
    CUdeviceptr query = execution->q + (CUdeviceptr)offset * 32 * layer->dim * 2;
    CUdeviceptr output = execution->attention + (CUdeviceptr)offset * 32 * layer->dim * 2;
    CUdeviceptr new_k = provisional ? layer->staged_k : execution->kq + (CUdeviceptr)offset * layer->heads * layer->dim;
    CUdeviceptr new_v = provisional ? layer->staged_v : execution->vq + (CUdeviceptr)offset * layer->heads * layer->dim;
    CUdeviceptr new_ks = provisional ? layer->staged_ks : execution->ks + (CUdeviceptr)offset * layer->heads * sizeof(float);
    CUdeviceptr new_vs = provisional ? layer->staged_vs : execution->vs + (CUdeviceptr)offset * layer->heads * sizeof(float);
    uint32_t q_heads = 32;
    bool vision = layer->window != 0 && execution->vision_image_count != 0;
    if (rows >= 32 || vision)
    {
        void *arguments[] = {&output, &query,
            (void *)&layer->cache_k, (void *)&layer->cache_v, (void *)&layer->cache_ks, (void *)&layer->cache_vs,
            &new_k, &new_v, &new_ks, &new_vs,
            &rows, &q_heads, (void *)&layer->heads, (void *)&layer->dim, &position, (void *)&layer->capacity, (void *)&layer->window,
            &execution->vision_mask};
        unsigned shared = 192 * layer->dim;
        bool short_prompt = !vision && rows == 32 && split_end == 32;
        CUfunction function = vision ? engine->vision_prefill_op : short_prompt ? engine->prefill_short_op : engine->prefill_op;
        unsigned threads = short_prompt ? 256 : 512;
        if (!rtx_gpu_ok(cuLaunchKernel(function, (rows + 63) / 64, q_heads, 1, threads, 1, 1,
                shared, execution->stream, arguments, NULL), error, "prefill attention"))
            return false;
    }
    else
    {
        uint32_t splits = attention_splits(split_end, layer->window == 0, rows);
        void *arguments[] = {&execution->partials, &execution->stats, &query,
            (void *)&layer->cache_k, (void *)&layer->cache_v, (void *)&layer->cache_ks, (void *)&layer->cache_vs,
            &new_k, &new_v, &new_ks, &new_vs,
            &rows, &q_heads, (void *)&layer->heads, (void *)&layer->dim, &position, (void *)&layer->capacity, (void *)&layer->window, &splits};
        uint32_t kind = rows == 1 ? decode_attention_kind(split_end) : 0;
        bool grouped = kind == 2;
        bool tensor_core = grouped && layer->window == 0;
        unsigned heads = grouped ? layer->heads : q_heads;
        unsigned threads = tensor_core ? 512 : grouped ? 32 * (q_heads / layer->heads) : kind == 1 ? 256 : 32;
        unsigned shared = tensor_core ? 81920 : grouped ? 64 * layer->dim + 128 : kind == 1 ? 32 * layer->dim + 64 : 0;
        CUfunction function = tensor_core ? engine->tc_attention_op : grouped ? engine->grouped_attention_op :
            kind == 1 ? engine->parallel_attention_op : engine->attention_op;
        if (!rtx_gpu_ok(cuLaunchKernel(function, splits, heads, rows, threads, 1, 1, shared, execution->stream, arguments, NULL),
                error, "decode attention"))
            return false;
        void *merge[] = {&output, &execution->partials, &execution->stats, &rows, &q_heads, (void *)&layer->dim, &splits};
        if (!rtx_gpu_launch(execution, engine->merge_op, q_heads, rows, 1, 32, merge, error))
            return false;
    }
    if (rows == 1 || provisional)
        return true;
    void *commit[] = {(void *)&layer->cache_k, (void *)&layer->cache_v, (void *)&layer->cache_ks, (void *)&layer->cache_vs,
        &new_k, &new_v, &new_ks, &new_vs,
        &rows, (void *)&layer->heads, (void *)&layer->dim, &position, (void *)&layer->capacity, (void *)&layer->window};
    uint32_t count = rows * layer->heads * layer->dim;
    return rtx_gpu_launch(execution, engine->commit_op, (count + 255) / 256, 1, 1, 256, commit, error);
}

static bool forward_head(RtxEngine *engine, RtxExecution *execution, CUdeviceptr norm, bool greedy_head, RtxError *error)
{
    uint32_t hidden = 5376, count = 262144;
    if (greedy_head)
    {
        void *head[] = {&execution->logits, &norm, &engine->embedding, &engine->head_packed, &engine->head_escapes,
            &engine->head_meta, &hidden, &count};
        if (!rtx_gpu_launch(execution, engine->head_gemv_op, (count + 3) / 4, 1, 1, 128, head, error))
            return false;
    }
    else if (!rtx_gpu_matmul(execution, engine->embedding, norm, execution->logits, 5376, 262144, 1, CUDA_R_16BF, error))
        return false;
    void *cap[] = {&execution->logits, &count};
    return rtx_gpu_launch(execution, engine->softcap_op, (count + 255) / 256, 1, 1, 256, cap, error);
}

static bool forward_core(RtxEngine *engine, RtxExecution *execution, const Layer layers[60], CUdeviceptr ids, uint32_t rows, uint32_t gemm_rows, CUdeviceptr position,
    uint32_t split_end, bool logits, bool greedy_head, CUdeviceptr continuation, RtxError *error)
{
    assert(continuation == 0 || !logits);
    uint32_t hidden = 5376;
    void *embedding[] = {&execution->h, &ids, &engine->embedding, &rows, &hidden};
    if (!rtx_gpu_launch(execution, engine->embedding_op, rows, 1, 1, 256, embedding, error))
        return false;
    if (execution->vision_image_count != 0 && !rtx_vision_embed_chunk(engine, execution, split_end - rows, rows, error))
        return false;
    if (!norm_quantize_input(engine, execution, execution->h, layers[0].input_norm, rows, gemm_rows, hidden, error))
        return false;
    for (int i = 0; i < 60; i++)
    {
        const Layer *layer = &layers[i];
        uint32_t global = layer->window == 0;
        if (rows == 1)
        {
            uint32_t q_width = (uint32_t)layer->q.output;
            uint32_t k_width = (uint32_t)layer->k.output;
            uint32_t v_width = (uint32_t)layer->v.output;
            void *qkv[] = {&execution->q, &execution->k, &execution->v, (void *)&layer->qkv.weight, (void *)&layer->qkv.scales,
                &execution->xq, &execution->xs, &hidden, &q_width, &k_width, &v_width, &rows};
            if (!rtx_gpu_launch(execution, engine->qkv_scalar_op, ((uint32_t)layer->qkv.output + 3) / 4, 1, 1, 128, qkv, error))
                return false;
        }
        else
        {
            if (!rtx_gpu_matmul(execution, layer->qkv.weight, execution->xq, execution->raw, layer->qkv.input, layer->qkv.output,
                    (int)gemm_rows, CUDA_R_8F_E4M3, error))
                return false;
            uint32_t q_width = (uint32_t)layer->q.output;
            uint32_t k_width = (uint32_t)layer->k.output;
            uint32_t v_width = (uint32_t)layer->v.output;
            void *qkv[] = {&execution->q, &execution->k, &execution->v, &execution->raw, &execution->xs, (void *)&layer->qkv.scales,
                &rows, &q_width, &k_width, &v_width};
            if (!rtx_gpu_launch(execution, engine->qkv_scale_split_op, (rows * (uint32_t)layer->qkv.output + 1023) / 1024,
                    1, 1, 256, qkv, error))
                return false;
        }
        uint32_t q_heads = 32;
        uint32_t commit_cache = rows == 1;
        CUdeviceptr new_k = execution->kq;
        CUdeviceptr new_v = execution->vq;
        CUdeviceptr new_ks = execution->ks;
        CUdeviceptr new_vs = execution->vs;
        CUdeviceptr value_input = global ? execution->k : execution->v;
        void *norm_rope[] = {&execution->q, &new_k, &new_v, &new_ks, &new_vs,
            &execution->q, &execution->k, &value_input, (void *)&layer->q_norm, (void *)&layer->k_norm,
            (void *)&layer->cache_k, (void *)&layer->cache_v, (void *)&layer->cache_ks, (void *)&layer->cache_vs,
            &rows, &q_heads, (void *)&layer->heads, (void *)&layer->dim, &position, &global, (void *)&layer->capacity, (void *)&layer->window, &commit_cache};
        if (!rtx_gpu_launch(execution, engine->qkv_norm_rope_quant_op, q_heads + layer->heads, rows, 1, 256, norm_rope, error))
            return false;
        if (i == 59)
        {
            if (rows > 1)
            {
                void *commit[] = {(void *)&layer->cache_k, (void *)&layer->cache_v, (void *)&layer->cache_ks, (void *)&layer->cache_vs,
                    &new_k, &new_v, &new_ks, &new_vs,
                    &rows, (void *)&layer->heads, (void *)&layer->dim, &position, (void *)&layer->capacity, (void *)&layer->window};
                uint32_t count = rows * layer->heads * layer->dim;
                if (!rtx_gpu_launch(execution, engine->commit_op, (count + 255) / 256, 1, 1, 256, commit, error))
                    return false;
            }
            if (!logits && continuation == 0)
                return true;
            size_t last = rows - 1;
            size_t q_bytes = (size_t)q_heads * layer->dim * 2;
            size_t kv_bytes = (size_t)layer->heads * layer->dim;
            size_t scale_bytes = (size_t)layer->heads * sizeof(float);
            if ((last != 0 &&
                    (!rtx_gpu_ok(cuMemcpyDtoDAsync(execution->h, execution->h + last * hidden * 2,
                        hidden * 2, execution->stream), error, "retain final prefill hidden row") ||
                     !rtx_gpu_ok(cuMemcpyDtoDAsync(execution->q, execution->q + last * q_bytes,
                        q_bytes, execution->stream), error, "retain final prefill query row") ||
                     !rtx_gpu_ok(cuMemcpyDtoDAsync(new_k, new_k + last * kv_bytes,
                        kv_bytes, execution->stream), error, "retain final prefill K row") ||
                     !rtx_gpu_ok(cuMemcpyDtoDAsync(new_v, new_v + last * kv_bytes,
                        kv_bytes, execution->stream), error, "retain final prefill V row") ||
                     !rtx_gpu_ok(cuMemcpyDtoDAsync(new_ks, new_ks + last * scale_bytes,
                        scale_bytes, execution->stream), error, "retain final prefill K scales") ||
                     !rtx_gpu_ok(cuMemcpyDtoDAsync(new_vs, new_vs + last * scale_bytes,
                        scale_bytes, execution->stream), error, "retain final prefill V scales"))) ||
                !rtx_gpu_ok(cuMemsetD32Async(execution->decode_position, split_end - 1, 1, execution->stream),
                    error, "set final prefill query position"))
                return false;
            position = execution->decode_position;
            rows = 1;
            gemm_rows = 8;
        }
        if (!attention(engine, execution, layer, rows, position, split_end, false, 0, error))
            return false;
        if (!residual_projection(engine, execution, &layer->o, execution->attention, layer->post_attention_norm, layer->pre_ffn_norm,
                0, rows, gemm_rows, error))
            return false;
        if (rows == 1 && gemm_rows == 1)
        {
            uint32_t width = (uint32_t)layer->gate.output;
            void *gate_up[] = {&execution->gate, (void *)&layer->gate.weight, (void *)&layer->gate.scales, (void *)&layer->up.weight, (void *)&layer->up.scales,
                &execution->xq, &execution->xs, &hidden, &width, &rows};
            if (!rtx_gpu_launch(execution, engine->gate_up_linear_op, (width + 3) / 4, 1, 1, 128, gate_up, error))
                return false;
        }
        else
        {
            if (!rtx_gpu_matmul(execution, layer->gate_up.weight, execution->xq, execution->raw, layer->gate_up.input, layer->gate_up.output,
                    (int)gemm_rows, CUDA_R_8F_E4M3, error))
                return false;
            uint32_t width = (uint32_t)layer->gate.output;
            void *gate_up[] = {&execution->gate, &execution->raw, &execution->xs, (void *)&layer->gate_up.scales, &rows, &width};
            if (!rtx_gpu_launch(execution, engine->gate_up_scale_op, (rows * width + 1023) / 1024, 1, 1, 256, gate_up, error))
                return false;
        }
        CUdeviceptr next_weight = i + 1 < 60 ? layers[i + 1].input_norm : 0;
        if (!residual_projection(engine, execution, &layer->down, execution->gate, layer->post_ffn_norm, next_weight, layer->scalar,
                rows, gemm_rows, error))
            return false;
    }
    if (!logits && continuation == 0)
        return true;
    CUdeviceptr last = execution->h + (CUdeviceptr)(rows - 1) * hidden * 2;
    CUdeviceptr norm = continuation != 0 ? continuation : execution->norm;
    return rtx_gpu_norm(engine, execution, norm, last, engine->final_norm, 1, hidden, error) &&
        (!logits || forward_head(engine, execution, norm, greedy_head, error));
}

static bool forward_prefill_core(RtxEngine *engine, RtxExecution *execution, const Layer layers[60], CUdeviceptr ids, uint32_t rows,
    uint32_t gemm_rows, CUdeviceptr position, uint32_t split_end, bool logits, bool greedy_head, CUdeviceptr continuation,
    const RtxGenerationOptions *options, RtxError *error)
{
    assert(execution->vision_image_count == 0);
    if (options->image_count == 0)
        return forward_core(engine, execution, layers, ids, rows, gemm_rows, position, split_end, logits, greedy_head, continuation, error);
    execution->vision_image_count = rtx_vision_prompt_chunk_images(options, split_end - rows, rows, &execution->vision_images);
    bool success = forward_core(engine, execution, layers, ids, rows, gemm_rows, position, split_end, logits, greedy_head, continuation, error);
    execution->vision_images = NULL;
    execution->vision_image_count = 0;
    return success;
}

static bool greedy_result(RtxEngine *engine, RtxExecution *execution, uint32_t advance, RtxError *error)
{
    uint32_t count = 262144;
    uint32_t partial_count = (count + 1023) / 1024;
    void *partial[] = {&execution->greedy_partials, &execution->logits, &count};
    void *finish[] = {&execution->greedy_result, &execution->decode_id, &execution->decode_position,
        &execution->greedy_partials, &partial_count, &advance};
    return rtx_gpu_launch(execution, engine->argmax_partial_op, partial_count, 1, 1, 256, partial, error) &&
        rtx_gpu_launch(execution, engine->argmax_finish_op, 1, 1, 1, 256, finish, error) &&
        rtx_gpu_ok(cuMemcpyDtoHAsync(execution->host_greedy, execution->greedy_result, sizeof(*execution->host_greedy), execution->stream), error, "download greedy token");
}

static bool greedy_rows(RtxEngine *engine, uint32_t rows, CUdeviceptr results, RtxError *error)
{
    uint32_t vocabulary = 262144, partial_count = 256, advance = UINT32_MAX;
    void *partial[] = {&engine->execution.greedy_partials, &engine->execution.logits, &vocabulary};
    void *finish[] = {&results, &engine->execution.decode_id, &engine->execution.decode_position,
        &engine->execution.greedy_partials, &partial_count, &advance};
    return rtx_gpu_launch(&engine->execution, engine->argmax_partial_op, partial_count, rows, 1, 256, partial, error) &&
        rtx_gpu_launch(&engine->execution, engine->argmax_finish_op, 1, rows, 1, 256, finish, error);
}

static bool prepare_plans(RtxEngine *engine, RtxExecution *execution, uint32_t capacity, RtxError *error)
{
    for (uint32_t rows = 2; rows <= capacity; rows = rows < capacity ? prefill_plan_rows(rows + 1) : capacity + 1)
        for (size_t i = 0; i < 60; i++)
        {
            Layer *layer = &engine->layers[i];
            Matrix *matrices[] = {&layer->qkv, &layer->gate_up, &layer->o, &layer->down};
            for (size_t j = 0; j < sizeof(matrices) / sizeof(matrices[0]); j++)
                if (rtx_gpu_gemm_plan(execution, matrices[j]->input, matrices[j]->output,
                        (int)rows, CUDA_R_8F_E4M3, error) == NULL)
                    return false;
        }
    for (uint32_t rows = 8; rows <= 128; rows += 8)
        for (size_t i = 0; i < 60; i++)
        {
            Layer *layer = &engine->layers[i];
            Matrix *matrices[] = {&layer->qkv, &layer->gate_up, &layer->o, &layer->down};
            for (size_t j = 0; j < sizeof(matrices) / sizeof(matrices[0]); j++)
                if (rtx_gpu_gemm_plan(execution, matrices[j]->input, matrices[j]->output,
                        (int)rows, CUDA_R_8F_E4M3, error) == NULL)
                    return false;
        }
    if (rtx_gpu_gemm_plan(execution, 5376, 262144, 1, CUDA_R_16BF, error) == NULL ||
        !rtx_gpu_ok(cuMemsetD8Async(execution->xq, 0, (size_t)capacity * 21504, execution->stream), error, "initialize graph input") ||
        !rtx_gpu_ok(cuMemsetD8Async(execution->norm, 0, 5376 * 2, execution->stream), error, "initialize graph head"))
        return false;
    /* Initialize cuBLAS outside capture using the same workspace and stream. */
    for (size_t i = 0; i < 6; i += 5)
    {
        Layer *layer = &engine->layers[i];
        Matrix *matrices[] = {&layer->qkv, &layer->gate_up, &layer->o, &layer->down};
        for (size_t j = 0; j < sizeof(matrices) / sizeof(matrices[0]); j++)
            if (!rtx_gpu_matmul(execution, matrices[j]->weight, execution->xq, execution->raw,
                    matrices[j]->input, matrices[j]->output, 32, CUDA_R_8F_E4M3, error))
                return false;
    }
    return rtx_gpu_matmul(execution, engine->embedding, execution->norm, execution->logits, 5376, 262144, 1, CUDA_R_16BF, error) &&
        rtx_gpu_ok(cuStreamSynchronize(execution->stream), error, "initialize graph GEMMs");
}

static void close_mtp(RtxMtp *mtp)
{
    if (mtp == NULL)
        return;
    rtx_assistant_close(mtp->assistant);
    if (mtp->verify_module != NULL) cuModuleUnload(mtp->verify_module);
    if (mtp->helpers != NULL) cuModuleUnload(mtp->helpers);
    free(mtp);
}

bool rtx_engine_enable_mtp(RtxEngine *engine, const char *directory, const char *kernel_directory, uint32_t drafts, RtxError *error)
{
    if (drafts == 0 || drafts > 15)
    {
        rtx_error(error, "MTP draft count must be between 1 and 15");
        return false;
    }
    if (engine->mtp != NULL || engine->batch != NULL)
    {
        rtx_error(error, "MTP must be configured once before parallel inference is enabled");
        return false;
    }
    RtxMtp *mtp = calloc(1, sizeof(*mtp));
    if (mtp == NULL)
    {
        rtx_error(error, "Cannot allocate MTP state");
        return false;
    }
    mtp->drafts = drafts;
    engine->mtp = mtp;
    atomic_store(&engine->ready, false);
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/mtp.cubin", kernel_directory) >= (int)sizeof(path) ||
        !rtx_gpu_ok(cuModuleLoad(&mtp->helpers, path), error, "load mtp.cubin"))
        return false;
    if (snprintf(path, sizeof(path), "%s/verify_attention.cubin", kernel_directory) >= (int)sizeof(path) ||
        !rtx_gpu_ok(cuModuleLoad(&mtp->verify_module, path), error, "load verify_attention.cubin") ||
        !rtx_gpu_ok(cuModuleGetFunction(&mtp->verify_attention, mtp->verify_module, "verify_attention_partial"), error, "verify_attention_partial") ||
        !rtx_gpu_ok(cuFuncSetAttribute(mtp->verify_attention, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 81920), error, "verifier shared memory") ||
        !rtx_gpu_ok(cuModuleGetFunction(&mtp->wide_attention, mtp->verify_module, "verify_attention_wide_partial"), error, "verify_attention_wide_partial") ||
        !rtx_gpu_ok(cuFuncSetAttribute(mtp->wide_attention, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 98304), error, "wide verifier shared memory"))
        return false;
    uint32_t gemm_rows = 1;
    while (gemm_rows < drafts + 1) gemm_rows *= 2;
    if (!rtx_gpu_ok(cuMemsetD8Async(engine->execution.norm, 0, gemm_rows * 5376 * 2, engine->execution.stream), error, "initialize verifier head input"))
        return false;
    for (uint32_t rows = 2; rows <= gemm_rows; rows *= 2)
    {
        for (size_t i = 0; i < 6; i += 5)
        {
            Layer *layer = &engine->layers[i];
            Matrix *matrices[] = {&layer->qkv, &layer->gate_up, &layer->o, &layer->down};
            for (size_t j = 0; j < sizeof(matrices) / sizeof(matrices[0]); j++)
                if (!rtx_gpu_matmul(&engine->execution, matrices[j]->weight, engine->execution.xq, engine->execution.raw,
                        matrices[j]->input, matrices[j]->output, rows, CUDA_R_8F_E4M3, error))
                    return false;
        }
        if (!rtx_gpu_matmul(&engine->execution, engine->embedding, engine->execution.norm, engine->execution.logits, 5376, 262144, rows, CUDA_R_16BF, error))
            return false;
    }
    if (!rtx_gpu_ok(cuStreamSynchronize(engine->execution.stream), error, "warm verifier head"))
        return false;
    mtp->assistant = rtx_assistant_open(engine, directory, kernel_directory, mtp->helpers, error);
    if (mtp->assistant == NULL || !rtx_gpu_ok(cuStreamSynchronize(engine->execution.stream), error, "prepare MTP graphs"))
        return false;
    atomic_store(&engine->ready, true);
    return true;
}

static bool bind_layer(RtxEngine *engine, const RtxModel *model, int index, RtxError *error)
{
    Layer *layer = &engine->layers[index];
    bool global = index % 6 == 5;
    layer->heads = global ? 4 : 16;
    layer->dim = global ? 512 : 256;
    layer->capacity = global ? 262144 : 1024;
    layer->window = global ? 0 : 1024;
    const char *qkv_names[] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"};
    int qkv_outputs[] = {32 * (int)layer->dim, (int)(layer->heads * layer->dim), (int)(layer->heads * layer->dim)};
    Matrix *qkv_matrices[] = {&layer->q, &layer->k, &layer->v};
    const char *gate_up_names[] = {"mlp.gate_proj", "mlp.up_proj"};
    int gate_up_outputs[] = {21504, 21504};
    Matrix *gate_up_matrices[] = {&layer->gate, &layer->up};
    if (!load_matrix_group(engine, model, index, qkv_names, 5376, qkv_outputs, qkv_matrices, global ? 2 : 3, &layer->qkv, error) ||
        !load_matrix(engine, model, index, "self_attn.o_proj", 32 * (int)layer->dim, 5376, &layer->o, error) ||
        !load_matrix_group(engine, model, index, gate_up_names, 5376, gate_up_outputs, gate_up_matrices, 2, &layer->gate_up, error) ||
        !load_matrix(engine, model, index, "mlp.down_proj", 21504, 5376, &layer->down, error))
        return false;
    const char *names[] = {"input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight", "layer_scalar"};
    CUdeviceptr *destinations[] = {&layer->input_norm, &layer->post_attention_norm, &layer->pre_ffn_norm,
        &layer->post_ffn_norm, &layer->q_norm, &layer->k_norm, &layer->scalar};
    size_t sizes[] = {5376, 5376, 5376, 5376, layer->dim, layer->dim, 1};
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++)
    {
        char name[256];
        snprintf(name, sizeof(name), "model.language_model.layers.%d.%s", index, names[i]);
        if (!rtx_gpu_load_vector(engine, model, name, sizes[i], destinations[i], error))
            return false;
    }
    return true;
}

static bool allocate_execution(RtxEngine *engine, RtxExecution *execution, uint32_t rows, uint32_t logit_rows, RtxError *error)
{
    uint32_t partial_rows = rows < 32 ? 32 : rows > 128 ? 32 : rows;
    execution->workspace_size = 268435456;
    struct {CUdeviceptr *pointer; size_t bytes;} buffers[] = {
        {&execution->h, (size_t)rows * 5376 * 2}, {&execution->norm, (size_t)rows * 5376 * 2},
        {&execution->q, (size_t)rows * 16384 * 2}, {&execution->k, (size_t)rows * 4096 * 2}, {&execution->v, (size_t)rows * 4096 * 2},
        {&execution->attention, (size_t)rows * 16384 * 2}, {&execution->output, 5376 * 2},
        {&execution->gate, (size_t)rows * 21504 * 2},
        {&execution->xq, (size_t)rows * 21504}, {&execution->xs, (size_t)rows * sizeof(float)}, {&execution->raw, (size_t)rows * 43008 * sizeof(float)},
        {&execution->kq, (size_t)rows * 4096}, {&execution->vq, (size_t)rows * 4096}, {&execution->ks, (size_t)rows * 16 * sizeof(float)}, {&execution->vs, (size_t)rows * 16 * sizeof(float)},
        {&execution->partials, (size_t)partial_rows * 32 * 64 * 512 * sizeof(float)}, {&execution->stats, (size_t)partial_rows * 32 * 64 * 2 * sizeof(float)},
        {&execution->ids, 262144 * sizeof(uint32_t)}, {&execution->positions, 512 * sizeof(uint32_t)},
        {&execution->decode_id, sizeof(uint32_t)}, {&execution->decode_position, sizeof(uint32_t)},
        {&execution->greedy_partials, 128 * 256 * 12}, {&execution->greedy_result, sizeof(GreedyResult)},
        {&execution->logits, (size_t)logit_rows * 262144 * sizeof(float)}, {&execution->workspace, execution->workspace_size},

    };
    for (size_t i = 0; i < sizeof(buffers) / sizeof(buffers[0]); i++)
        if (!rtx_gpu_allocate(engine, buffers[i].pointer, buffers[i].bytes, error))
            return false;
    if (engine->vision != NULL &&
        !rtx_gpu_ok(cuMemAlloc(&execution->vision_mask, (size_t)rows * sizeof(uint32_t)), error, "allocate image attention mask"))
        return false;
    if (!rtx_gpu_ok(cuMemHostAlloc((void **)&execution->host_logits, 262144 * sizeof(float), CU_MEMHOSTALLOC_PORTABLE), error, "allocate pinned logits") ||
        !rtx_gpu_ok(cuMemHostAlloc((void **)&execution->host_ids, 262144 * sizeof(uint32_t), CU_MEMHOSTALLOC_PORTABLE), error, "allocate pinned IDs") ||
        !rtx_gpu_ok(cuMemHostAlloc((void **)&execution->host_positions, 512 * sizeof(uint32_t), CU_MEMHOSTALLOC_PORTABLE), error, "allocate pinned positions") ||
        !rtx_gpu_ok(cuMemHostAlloc((void **)&execution->host_greedy, sizeof(GreedyResult), CU_MEMHOSTALLOC_PORTABLE), error, "allocate pinned greedy result"))
        return false;
    return true;
}

static void close_execution(RtxExecution *execution)
{
    if (execution->stream != NULL) cuStreamSynchronize(execution->stream);
    if (execution->vision_mask != 0) cuMemFree(execution->vision_mask);
    prefill_execution_release(execution);
    for (size_t i = 0; i < execution->plan_count; i++)
        close_gemm_plan(&execution->plans[i]);
    for (size_t i = 0; i < 16; i++)
        for (size_t j = 0; j < 6; j++)
            close_gemm_plan(&execution->prefill_groups[i].plans[j]);
    if (execution->blas != NULL) cublasLtDestroy(execution->blas);
    if (execution->host_logits != NULL) cuMemFreeHost(execution->host_logits);
    if (execution->host_ids != NULL) cuMemFreeHost(execution->host_ids);
    if (execution->host_positions != NULL) cuMemFreeHost(execution->host_positions);
    if (execution->host_greedy != NULL) cuMemFreeHost(execution->host_greedy);
    if (execution->stream != NULL) cuStreamDestroy(execution->stream);
    memset(execution, 0, sizeof(*execution));
}

static double read_pci_link_value(const char *address, const char *attribute)
{
    char path[128];
    snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/%s", address, attribute);
    FILE *file = fopen(path, "r");
    if (file == NULL)
        return 0;
    double value;
    bool valid = fscanf(file, "%lf", &value) == 1 && value > 0;
    fclose(file);
    return valid ? value : 0;
}

static double device_pci_bandwidth(CUdevice device)
{
    char bus_id[32], address[32];
    unsigned domain, bus, slot, function;
    if (cuDeviceGetPCIBusId(bus_id, sizeof(bus_id), device) != CUDA_SUCCESS ||
        sscanf(bus_id, "%x:%x:%x.%x", &domain, &bus, &slot, &function) != 4)
        return 0;
    snprintf(address, sizeof(address), "%04x:%02x:%02x.%x", domain, bus, slot, function);
    double width = read_pci_link_value(address, "current_link_width");
    double speed = read_pci_link_value(address, "max_link_speed");
    if (width == 0)
        width = read_pci_link_value(address, "max_link_width");
    if (speed == 0)
        speed = read_pci_link_value(address, "current_link_speed");
    /* A GPU at idle can drop to Gen1 speed. The negotiated width still reveals the active lanes. */
    return width * speed;
}

static int best_device_ordinal(int count, int excluded, RtxError *error)
{
    int best = -1;
    double bandwidth = -1;
    for (int ordinal = 0; ordinal < count; ordinal++)
    {
        if (ordinal == excluded)
            continue;
        CUdevice device;
        if (!rtx_gpu_ok(cuDeviceGet(&device, ordinal), error, "get CUDA device"))
            return -1;
        double available = device_pci_bandwidth(device);
        if (available > bandwidth)
        {
            best = ordinal;
            bandwidth = available;
        }
    }
    return best;
}

static bool resolve_device_ordinals(int *decode_gpu, int *prefill_gpu, RtxError *error)
{
    int count;
    if (!rtx_gpu_ok(cuDeviceGetCount(&count), error, "count visible CUDA devices"))
        return false;
    if (count == 0)
    {
        rtx_error(error, "No visible CUDA devices");
        return false;
    }
    if (*decode_gpu < -1 || *decode_gpu >= count || *prefill_gpu < -1 || *prefill_gpu >= count)
    {
        rtx_error(error, "--decode-gpu and --prefill-gpu require visible CUDA device ordinals from 0 to %d", count - 1);
        return false;
    }
    if (count == 1)
    {
        *decode_gpu = *prefill_gpu = 0;
        return true;
    }
    if (*decode_gpu >= 0 && *decode_gpu == *prefill_gpu)
    {
        rtx_error(error, "--decode-gpu and --prefill-gpu require different devices when multiple CUDA devices are visible");
        return false;
    }
    if (*decode_gpu == -1 && (*decode_gpu = best_device_ordinal(count, *prefill_gpu, error)) == -1)
        return false;
    if (*prefill_gpu == -1 && (*prefill_gpu = best_device_ordinal(count, *decode_gpu, error)) == -1)
        return false;
    return true;
}

static size_t dual_kv_bytes(uint32_t position);

static RtxEngine *open_device(const RtxModel *model, RtxTokenizer *tokenizer, const char *kernel_directory,
    uint32_t parallel_slots, CUdevice device, bool initialize_vision, RtxError *error)
{
    RtxEngine *engine = calloc(1, sizeof(*engine));
    if (engine == NULL)
    {
        rtx_tokenizer_close(tokenizer);
        rtx_error(error, "Cannot allocate engine");
        return NULL;
    }
    atomic_init(&engine->ready, false);
    engine->tokenizer = tokenizer;
    engine->parallel_slots = parallel_slots;
    engine->device = device;
    if (snprintf(engine->kernel_directory, sizeof(engine->kernel_directory), "%s", kernel_directory) >= (int)sizeof(engine->kernel_directory))
    {
        rtx_error(error, "Kernel directory path is too long");
        goto fail;
    }
    if (!rtx_gpu_ok(cuDevicePrimaryCtxRetain(&engine->context, device), error, "retain CUDA context"))
        goto fail;
    engine->primary_retained = true;
    if (!rtx_gpu_ok(cuCtxSetCurrent(engine->context), error, "set CUDA context") ||
        !rtx_gpu_ok(cuStreamCreate(&engine->execution.stream, CU_STREAM_NON_BLOCKING), error, "create stream") ||
        !blas_ok(cublasLtCreate(&engine->execution.blas), error, "create cuBLASLt"))
        goto fail;
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/ops.cubin", kernel_directory) >= (int)sizeof(path) ||
        !rtx_gpu_ok(cuModuleLoad(&engine->ops_module, path), error, "load ops.cubin"))
        goto fail;
    if (snprintf(path, sizeof(path), "%s/attention.cubin", kernel_directory) >= (int)sizeof(path) ||
        !rtx_gpu_ok(cuModuleLoad(&engine->attention_module, path), error, "load attention.cubin"))
        goto fail;
    if (snprintf(path, sizeof(path), "%s/prefill.cubin", kernel_directory) >= (int)sizeof(path) ||
        !rtx_gpu_ok(cuModuleLoad(&engine->prefill_module, path), error, "load prefill.cubin"))
        goto fail;
    if (snprintf(path, sizeof(path), "%s/prefill_short.cubin", kernel_directory) >= (int)sizeof(path) ||
        !rtx_gpu_ok(cuModuleLoad(&engine->prefill_short_module, path), error, "load prefill_short.cubin"))
        goto fail;
    if (initialize_vision && rtx_model_tensor(model, "model.embed_vision.embedding_projection.weight") != NULL)
    {
        if (pthread_mutex_init(&engine->vision_mutex, NULL) != 0)
        {
            rtx_error(error, "Cannot initialize vision encoder mutex");
            goto fail;
        }
        engine->vision_mutex_initialized = true;
        engine->image_gpu = rtx_image_gpu_open(kernel_directory, dual_kv_bytes(262144), error);
        if (engine->image_gpu == NULL || !rtx_gpu_ok(cuMemAlloc(&engine->image_projection,
            (size_t)RTX_IMAGE_MAX_TOKENS * VISION_TEXT_WIDTH * sizeof(uint16_t)), error, "allocate shared image projection"))
            goto fail;
        engine->vision = rtx_vision_open(model, kernel_directory, error);
        if (engine->vision == NULL ||
            snprintf(path, sizeof(path), "%s/prefill_vision.cubin", kernel_directory) >= (int)sizeof(path) ||
            !rtx_gpu_ok(cuModuleLoad(&engine->vision_prefill_module, path), error, "load prefill_vision.cubin") ||
            !rtx_gpu_ok(cuModuleGetFunction(&engine->vision_prefill_op, engine->vision_prefill_module, "attention_prefill"), error, "image prefill attention") ||
            !rtx_gpu_ok(cuFuncSetAttribute(engine->vision_prefill_op, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 49152), error, "image prefill shared memory"))
            goto fail;
    }
    const char *names[] = {"embedding", "rms_norm", "kv_commit", "batch_kv_commit", "softcap",
        "quantize_padded", "argmax_partial", "argmax_finish", "rms_norm_quantize", "qkv_norm_rope_quantize", "fp8_linear",
        "residual_norm_quantize_5376", "residual_raw_norm_quantize_5376", "qkv_scale_split", "gate_up_scale", "fp8_qkv_scalar_split", "fp8_gate_up",
        "head_pack12", "head_gemv12"};
    CUfunction *functions[] = {&engine->embedding_op, &engine->norm_op, &engine->commit_op, &engine->batch_commit_op, &engine->softcap_op,
        &engine->padded_quant_op, &engine->argmax_partial_op, &engine->argmax_finish_op, &engine->norm_quant_op,
        &engine->qkv_norm_rope_quant_op, &engine->scalar_linear_op, &engine->residual_norm_quant_op, &engine->residual_raw_norm_quant_op,
        &engine->qkv_scale_split_op, &engine->gate_up_scale_op, &engine->qkv_scalar_op, &engine->gate_up_linear_op,
        &engine->head_pack_op, &engine->head_gemv_op};
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++)
        if (!rtx_gpu_ok(cuModuleGetFunction(functions[i], engine->ops_module, names[i]), error, names[i]))
            goto fail;
    if (!rtx_gpu_ok(cuModuleGetFunction(&engine->attention_op, engine->attention_module, "attention_partial"), error, "attention_partial") ||
        !rtx_gpu_ok(cuModuleGetFunction(&engine->grouped_attention_op, engine->attention_module, "attention_grouped_partial"), error, "attention_grouped_partial") ||
        !rtx_gpu_ok(cuModuleGetFunction(&engine->parallel_attention_op, engine->attention_module, "attention_parallel_partial"), error, "attention_parallel_partial") ||
        !rtx_gpu_ok(cuModuleGetFunction(&engine->tc_attention_op, engine->attention_module, "attention_tc_gqa_partial"), error, "attention_tc_gqa_partial") ||
        !rtx_gpu_ok(cuModuleGetFunction(&engine->merge_op, engine->attention_module, "attention_merge"), error, "attention_merge") ||
        !rtx_gpu_ok(cuModuleGetFunction(&engine->prefill_op, engine->prefill_module, "attention_prefill"), error, "attention_prefill") ||
        !rtx_gpu_ok(cuModuleGetFunction(&engine->prefill_short_op, engine->prefill_short_module, "attention_prefill"), error, "short prefill attention") ||
        !rtx_gpu_ok(cuFuncSetAttribute(engine->prefill_op, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 98304), error, "prefill shared memory") ||
        !rtx_gpu_ok(cuFuncSetAttribute(engine->prefill_short_op, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 98304), error, "short prefill shared memory") ||
        !rtx_gpu_ok(cuFuncSetAttribute(engine->tc_attention_op, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 81920), error, "decode tensor core shared memory"))
        goto fail;
    const RtxTensor *embedding = rtx_gpu_tensor(model, "model.language_model.embed_tokens.weight", RTX_DTYPE_BF16, 262144, 5376, error);
    if (embedding == NULL || !rtx_gpu_upload(engine, &engine->embedding, embedding->data, embedding->size, error) ||
        !rtx_gpu_load_vector(engine, model, "model.language_model.norm.weight", 5376, &engine->final_norm, error))
        goto fail;
    for (int i = 0; i < 60; i++)
    {
        if (!bind_layer(engine, model, i, error))
            goto fail;
        fprintf(stderr, "Loaded layer %d/60\n", i + 1);
    }
    if (!allocate_execution(engine, &engine->execution, PREFILL_ROWS, 16, error))
        goto fail;
    struct {CUdeviceptr *pointer; size_t bytes;} head_buffers[] = {
        {&engine->head_packed, (size_t)262144 * 5376 * 3 / 2}, {&engine->head_escapes, (size_t)262144 * 64 * 2},
        {&engine->head_meta, (size_t)262144 * sizeof(uint32_t)}
    };
    for (size_t i = 0; i < sizeof(head_buffers) / sizeof(head_buffers[0]); i++)
        if (!rtx_gpu_allocate(engine, head_buffers[i].pointer, head_buffers[i].bytes, error))
            goto fail;
    engine->candidates = malloc(262144 * sizeof(*engine->candidates));
    engine->candidate_scratch = malloc(262144 * sizeof(*engine->candidate_scratch));
    if (engine->candidates == NULL || engine->candidate_scratch == NULL)
    {
        rtx_error(error, "Cannot allocate sampling candidates");
        goto fail;
    }
    uint32_t head_width = 5376;
    uint32_t head_rows = 262144;
    void *head_pack[] = {&engine->head_packed, &engine->head_escapes, &engine->head_meta, &engine->embedding, &head_width, &head_rows};
    if (!rtx_gpu_ok(cuStreamSynchronize(NULL), error, "finish weight uploads") ||
        !rtx_gpu_launch(&engine->execution, engine->head_pack_op, head_rows, 1, 1, 256, head_pack, error) ||
        !rtx_gpu_ok(cuStreamSynchronize(engine->execution.stream), error, "pack head weights") || !prepare_plans(engine, &engine->execution, PREFILL_ROWS, error))
        goto fail;
    if (engine->image_gpu != NULL)
    {
        size_t fixed_bytes, bytes;
        if (!rtx_vision_device_bytes(engine->vision, &fixed_bytes, error) ||
            !rtx_gpu_ok(cuMemGetAddressRange(NULL, &bytes, engine->image_projection), error, "measure persistent image projection"))
            goto fail;
        fixed_bytes += bytes;
        if (!rtx_gpu_ok(cuMemGetAddressRange(NULL, &bytes, engine->execution.vision_mask), error, "measure persistent image attention mask"))
            goto fail;
        fixed_bytes += bytes;
        for (size_t i = 0; i < engine->allocation_count; ++i)
        {
            if (!rtx_gpu_ok(cuMemGetAddressRange(NULL, &bytes, engine->allocations[i]), error, "measure persistent model allocation"))
                goto fail;
            fixed_bytes += bytes;
        }
        rtx_image_gpu_set_fixed_bytes(engine->image_gpu, fixed_bytes);
    }
    atomic_store(&engine->ready, true);
    return engine;
fail:
    rtx_engine_close(engine);
    return NULL;
}

RtxEngine *rtx_engine_open_devices_with_model_hook(const char *model_directory, const char *tokenizer_directory, const char *kernel_directory,
    uint32_t parallel_slots, int decode_gpu, int prefill_gpu,
    bool (*model_hook)(const RtxModel *, RtxError *), RtxError *error)
{
    if (parallel_slots == 0 || parallel_slots > 8)
    {
        rtx_error(error, "Configured parallel slot count must be between one and eight");
        return NULL;
    }
    if (!rtx_gpu_ok(cuInit(0), error, "cuInit") || !resolve_device_ordinals(&decode_gpu, &prefill_gpu, error))
        return NULL;
    RtxTokenizer *tokenizer = rtx_tokenizer_open(tokenizer_directory, error);
    if (tokenizer == NULL)
        return NULL;
    RtxModel *model = rtx_model_open(model_directory, error);
    CUdevice decode_device, prefill_device;
    if (model == NULL ||
        !rtx_gpu_ok(cuDeviceGet(&decode_device, decode_gpu), error, "get decode CUDA device") ||
        (decode_gpu != prefill_gpu && !rtx_gpu_ok(cuDeviceGet(&prefill_device, prefill_gpu), error, "get prefill CUDA device")))
    {
        rtx_model_close(model);
        rtx_tokenizer_close(tokenizer);
        return NULL;
    }
    fprintf(stderr, "Decode GPU %d, prefill GPU %d\n", decode_gpu, prefill_gpu);
    RtxEngine *engine = open_device(model, tokenizer, kernel_directory, parallel_slots, decode_device, decode_gpu == prefill_gpu, error);
    if (engine != NULL && decode_gpu != prefill_gpu)
    {
        engine->prefill_engine = open_device(model, NULL, kernel_directory, parallel_slots, prefill_device, true, error);
        if (engine->prefill_engine == NULL || !rtx_gpu_ok(cuCtxSetCurrent(engine->context), error, "restore decode CUDA context"))
        {
            rtx_engine_close(engine);
            engine = NULL;
        }
    }
    if (engine != NULL && model_hook != NULL && !model_hook(model, error))
    {
        rtx_engine_close(engine);
        engine = NULL;
    }
    rtx_model_close(model);
    return engine;
}

void rtx_engine_close(RtxEngine *engine)
{
    if (engine == NULL)
        return;
    atomic_store(&engine->ready, false);
    if (engine->context != NULL)
        cuCtxSetCurrent(engine->context);
    close_batch(engine);
    if (engine->execution.stream != NULL)
        cuStreamSynchronize(engine->execution.stream);
    rtx_vision_close(engine->vision);
    rtx_image_gpu_close(engine->image_gpu);
    if (engine->image_projection != 0)
        cuMemFree(engine->image_projection);
    if (engine->vision_mutex_initialized)
        pthread_mutex_destroy(&engine->vision_mutex);
    close_mtp(engine->mtp);
    close_execution(&engine->execution);
    for (size_t i = engine->allocation_count; i > 0; i--)
        cuMemFree(engine->allocations[i - 1]);
    if (engine->host_batch_descriptors != NULL) cuMemFreeHost(engine->host_batch_descriptors);
    if (engine->ops_module != NULL) cuModuleUnload(engine->ops_module);
    if (engine->attention_module != NULL) cuModuleUnload(engine->attention_module);
    if (engine->batch_attention_module != NULL) cuModuleUnload(engine->batch_attention_module);
    if (engine->batch_verify_module != NULL) cuModuleUnload(engine->batch_verify_module);
    if (engine->prefill_module != NULL) cuModuleUnload(engine->prefill_module);
    if (engine->prefill_short_module != NULL) cuModuleUnload(engine->prefill_short_module);
    if (engine->vision_prefill_module != NULL) cuModuleUnload(engine->vision_prefill_module);
    if (engine->primary_retained) cuDevicePrimaryCtxRelease(engine->device);
    free(engine->allocations);
    free(engine->candidates);
    free(engine->candidate_scratch);
    rtx_tokenizer_close(engine->tokenizer);
    rtx_engine_close(engine->prefill_engine);
    free(engine);
}

const RtxTokenizer *rtx_engine_tokenizer(const RtxEngine *engine)
{
    return engine->tokenizer;
}

bool rtx_engine_ready(const RtxEngine *engine)
{
    return atomic_load(&engine->ready);
}

bool rtx_engine_status_pci(const RtxEngine *engine, char inference_pci[32], char kv_pci[32])
{
    inference_pci[0] = kv_pci[0] = '\0';
    if (engine == NULL)
        return false;
    const RtxEngine *prefill = engine->prefill_engine != NULL ? engine->prefill_engine : engine;
    bool inference_found = cuDeviceGetPCIBusId(inference_pci, 32, engine->device) == CUDA_SUCCESS;
    bool kv_found = cuDeviceGetPCIBusId(kv_pci, 32, prefill->device) == CUDA_SUCCESS;
    if (!inference_found)
        inference_pci[0] = '\0';
    if (!kv_found)
        kv_pci[0] = '\0';
    return inference_found && kv_found;
}

bool rtx_engine_assistant_pins(const RtxEngine *engine)
{
    return engine->assistant_window != 0 && engine->mtp != NULL;
}

bool rtx_engine_configure_drafting(RtxEngine *engine, uint32_t strategy, uint32_t window, RtxError *error)
{
    if (strategy != 0)
    {
        rtx_error(error, "Production supports only linear MTP drafting");
        return false;
    }
    if (engine == NULL || engine->batch != NULL || (window != 0 && window != 8192) ||
        (window != 0 && (engine->mtp == NULL || engine->parallel_slots == 0)))
    {
        rtx_error(error, "Draft strategy requires configured parallel MTP; 2211 requires four drafts and window is zero or 8192");
        return false;
    }
    engine->assistant_window = window;
    return true;
}

typedef struct
{
    uint32_t count;
    bool open;
} RtxThinkingState;

static void thinking_accept(RtxThinkingState *state, uint32_t token, uint32_t budget)
{
    if (token == 100)
    {
        state->count = 0;
        state->open = true;
    }
    else if (token == 101)
        state->open = false;
    else if (state->open && state->count < budget)
        state->count++;
}

static uint32_t thinking_forced(const RtxThinkingState *state, bool budget_set, uint32_t budget)
{
    return budget_set && state->open && state->count >= budget ? 101 : UINT32_MAX;
}

static void thinking_initialize(RtxThinkingState *state, const uint32_t *prompt, size_t count, uint32_t budget)
{
    *state = (RtxThinkingState){0};
    for (size_t i = 0; i < count; i++)
        thinking_accept(state, prompt[i], budget);
}

static uint32_t pcg32(uint64_t *state)
{
    uint64_t previous = *state;
    *state = previous * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
    uint32_t mixed = (uint32_t)(((previous >> 18) ^ previous) >> 27);
    uint32_t rotation = (uint32_t)(previous >> 59);
    return (mixed >> rotation) | (mixed << ((0u - rotation) & 31u));
}

static int candidate_order(const void *a, const void *b)
{
    const Candidate *x = a;
    const Candidate *y = b;
    if (x->value != y->value) return x->value > y->value ? -1 : 1;
    return x->id < y->id ? -1 : x->id != y->id;
}

static uint32_t candidate_key(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffff) == 0)
        bits = 0;
    return (bits & 0x80000000) != 0 ? bits : ~bits ^ 0x80000000;
}

/* Input IDs are ascending. Stable finite-float passes retain the ID tie order,
 * including opposite signed zeros; the fourth pass finishes in candidates. */
static void sort_full_candidates(Candidate *candidates, Candidate *scratch)
{
    Candidate *source = candidates, *target = scratch;
    for (uint32_t shift = 0; shift < 32; shift += 8)
    {
        size_t offsets[256] = {0};
        for (size_t i = 0; i < 262144; i++)
            offsets[(candidate_key(source[i].value) >> shift) & 255]++;
        size_t first = 0;
        for (size_t i = 0; i < 256; i++)
        {
            size_t count = offsets[i];
            offsets[i] = first;
            first += count;
        }
        for (size_t i = 0; i < 262144; i++)
        {
            uint32_t bucket = (candidate_key(source[i].value) >> shift) & 255;
            target[offsets[bucket]++] = source[i];
        }
        Candidate *temporary = source;
        source = target;
        target = temporary;
    }
}

static void sift_down(Candidate *heap, size_t count, size_t index)
{
    for (;;)
    {
        size_t child = index * 2 + 1;
        if (child >= count) return;
        if (child + 1 < count && heap[child + 1].value < heap[child].value) child++;
        if (heap[index].value <= heap[child].value) return;
        Candidate temporary = heap[index]; heap[index] = heap[child]; heap[child] = temporary;
        index = child;
    }
}

static bool sample(RtxEngine *engine, const float *logits, const RtxGenerationOptions *options, uint64_t *state, uint32_t *token, RtxError *error)
{
    uint32_t best = 0;
    for (uint32_t i = 0; i < 262144; i++)
    {
        if (!isfinite(logits[i]))
        {
            rtx_error(error, "Non-finite model logits at token %u", i);
            return false;
        }
        if (logits[i] > logits[best]) best = i;
    }
    if (options->temperature == 0)
    {
        *token = best;
        return true;
    }
    size_t count = options->top_k < 0 ? 262144 : (size_t)options->top_k;
    if (count > 262144) count = 262144;
    Candidate *candidates = engine->candidates;
    for (size_t i = 0; i < count; i++) candidates[i] = (Candidate){logits[i], (uint32_t)i};
    if (count < 262144)
    {
        for (size_t i = count / 2; i > 0; i--) sift_down(candidates, count, i - 1);
        for (uint32_t i = (uint32_t)count; i < 262144; i++)
            if (logits[i] > candidates[0].value)
            {
                candidates[0] = (Candidate){logits[i], i};
                sift_down(candidates, count, 0);
            }
    }
    if (count == 262144)
        sort_full_candidates(candidates, engine->candidate_scratch);
    else
        qsort(candidates, count, sizeof(*candidates), candidate_order);
    double maximum = candidates[0].value;
    double sum = 0;
    for (size_t i = 0; i < count; i++) sum += exp(((double)candidates[i].value - maximum) / options->temperature);
    size_t retained = count;
    double retained_sum = sum;
    if (options->top_p < 1)
    {
        retained = 0;
        retained_sum = 0;
        do
        {
            retained_sum += exp(((double)candidates[retained].value - maximum) / options->temperature);
            retained++;
        } while (retained < count && retained_sum < options->top_p * sum);
    }
    uint32_t high = pcg32(state);
    uint32_t low = pcg32(state);
    uint64_t random = ((uint64_t)high << 32) | low;
    double threshold = (double)(random >> 11) * 0x1.0p-53 * retained_sum;
    double cumulative = 0;
    *token = candidates[retained - 1].id;
    for (size_t i = 0; i < retained; i++)
    {
        cumulative += exp(((double)candidates[i].value - maximum) / options->temperature);
        if (threshold < cumulative)
        {
            *token = candidates[i].id;
            break;
        }
    }
    return true;
}

static bool select_target(RtxEngine *engine, const float *logits, const GreedyResult *greedy,
    const RtxGenerationOptions *options, uint64_t *state, RtxThinkingState *thinking, uint32_t *token, RtxError *error)
{
    uint32_t forced = thinking_forced(thinking, options->thinking_token_budget_set, options->thinking_token_budget);
    if (greedy != NULL)
    {
        if (greedy->invalid_index != UINT32_MAX || greedy->token >= 262144)
        {
            rtx_error(error, "Non-finite model logits at token %u", greedy->invalid_index);
            return false;
        }
        *token = forced != UINT32_MAX ? forced : greedy->token;
    }
    else if (forced != UINT32_MAX)
    {
        for (uint32_t i = 0; i < 262144; i++)
            if (!isfinite(logits[i]))
            {
                rtx_error(error, "Non-finite model logits at token %u", i);
                return false;
            }
        *token = forced;
    }
    else if (!sample(engine, logits, options, state, token, error))
        return false;
    if (options->thinking_token_budget_set)
        thinking_accept(thinking, *token, options->thinking_token_budget);
    return true;
}

static bool mtp_continue(uint32_t token, uint32_t draft, size_t row, size_t remaining, uint32_t drafts)
{
    return row < drafts && row + 1 < remaining && token == draft && token != 1 && token != 106 && token != 50;
}

static bool prepare_batch_attention(RtxEngine *engine, RtxError *error)
{
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/attention_batch.cubin", engine->kernel_directory) >= (int)sizeof(path) ||
        !rtx_gpu_ok(cuModuleLoad(&engine->batch_attention_module, path), error, "load attention_batch.cubin") ||
        !rtx_gpu_ok(cuModuleGetFunction(&engine->batch_grouped_attention_op, engine->batch_attention_module,
            "batch_attention_grouped_partial"), error, "batch_attention_grouped_partial") ||
        !rtx_gpu_ok(cuModuleGetFunction(&engine->batch_tc_attention_op, engine->batch_attention_module,
            "batch_attention_tc_gqa_partial"), error, "batch_attention_tc_gqa_partial") ||
        !rtx_gpu_ok(cuFuncSetAttribute(engine->batch_tc_attention_op,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 81920), error, "batch attention shared memory") ||
        !rtx_gpu_allocate(engine, &engine->batch_descriptors, 60 * 8 * sizeof(BatchAttentionDescriptor), error) ||
        !rtx_gpu_ok(cuMemHostAlloc((void **)&engine->host_batch_descriptors, 60 * 8 * sizeof(BatchAttentionDescriptor),
            CU_MEMHOSTALLOC_PORTABLE), error, "allocate pinned batch descriptors"))
        return false;
    memset(engine->host_batch_descriptors, 0, 60 * 8 * sizeof(BatchAttentionDescriptor));
    if (engine->mtp != NULL)
    {
        if (snprintf(path, sizeof(path), "%s/verify_attention_batch.cubin", engine->kernel_directory) >= (int)sizeof(path) ||
            !rtx_gpu_ok(cuModuleLoad(&engine->batch_verify_module, path), error, "load verify_attention_batch.cubin") ||
            !rtx_gpu_ok(cuModuleGetFunction(&engine->batch_verify_attention_op, engine->batch_verify_module,
                "batch_verify_attention_partial"), error, "batch_verify_attention_partial") ||
            !rtx_gpu_ok(cuModuleGetFunction(&engine->batch_wide_attention_op, engine->batch_verify_module,
                "batch_verify_attention_wide_partial"), error, "batch_verify_attention_wide_partial") ||
            !rtx_gpu_ok(cuFuncSetAttribute(engine->batch_verify_attention_op,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 81920), error, "joint verifier shared memory") ||
            !rtx_gpu_ok(cuFuncSetAttribute(engine->batch_wide_attention_op,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 98304), error, "joint wide verifier shared memory"))
            return false;
    }
    return true;
}

static bool prepare_batch_descriptors(RtxEngine *engine, Layer *const *layers, uint32_t count, uint32_t span, RtxError *error)
{
    if (engine->batch_attention_module == NULL)
        return true;
    for (uint32_t i = 0; i < 60; i++)
        for (uint32_t j = 0; j < count; j++)
        {
            Layer *layer = &layers[j][i];
            BatchAttentionDescriptor *descriptor = &engine->host_batch_descriptors[i * 8 + j];
            CUdeviceptr offset = (CUdeviceptr)j * span;
            *descriptor = (BatchAttentionDescriptor){
                layer->cache_k, layer->cache_v, layer->cache_ks, layer->cache_vs,
                engine->mtp != NULL ? layer->staged_k : engine->execution.kq + offset * layer->heads * layer->dim,
                engine->mtp != NULL ? layer->staged_v : engine->execution.vq + offset * layer->heads * layer->dim,
                engine->mtp != NULL ? layer->staged_ks : engine->execution.ks + offset * layer->heads * sizeof(float),
                engine->mtp != NULL ? layer->staged_vs : engine->execution.vs + offset * layer->heads * sizeof(float), layer->capacity, 0};
        }
    return rtx_gpu_ok(cuMemcpyHtoDAsync(engine->batch_descriptors, engine->host_batch_descriptors,
        60 * 8 * sizeof(BatchAttentionDescriptor), engine->execution.stream), error, "upload batch attention descriptors");
}

static bool batch_joint_attention(RtxEngine *engine, Layer *layer, uint32_t index, uint32_t slots,
    uint32_t span, uint32_t splits, bool wide, RtxError *error)
{
    uint32_t q_heads = 32, rows = slots * span;
    CUdeviceptr descriptors = engine->batch_descriptors + index * 8 * sizeof(BatchAttentionDescriptor);
    void *arguments[] = {&engine->execution.partials, &engine->execution.stats, &engine->execution.q,
        &descriptors, &layer->cache_v, &layer->cache_ks, &layer->cache_vs,
        &engine->execution.kq, &engine->execution.vq, &engine->execution.ks, &engine->execution.vs,
        &span, &q_heads, &layer->heads, &layer->dim, &engine->execution.positions, &layer->capacity, &layer->window, &splits};
    void *merge[] = {&engine->execution.attention, &engine->execution.partials, &engine->execution.stats, &rows, &q_heads, &layer->dim, &splits};
    bool global = layer->window == 0;
    CUfunction function = !global ? engine->batch_grouped_attention_op : span == 1 ? engine->batch_tc_attention_op :
        wide ? engine->batch_wide_attention_op : engine->batch_verify_attention_op;
    uint32_t groups = !global || span == 1 || wide ? 1 : (span + 1) / 2;
    return rtx_gpu_ok(cuLaunchKernel(function, splits, layer->heads, slots * groups,
            global ? 512 : 64 * span, 1, 1, !global ? 16512 : span > 1 && wide ? 98304 : 81920,
            engine->execution.stream, arguments, NULL), error, "joint request attention") &&
        rtx_gpu_launch(&engine->execution, engine->merge_op, q_heads, rows, 1, 32, merge, error);
}

static bool batch_verify_attention(RtxEngine *engine, Layer *layer, uint32_t rows, CUdeviceptr position,
    uint32_t end, uint32_t offset, RtxError *error)
{
    CUdeviceptr query = engine->execution.q + (CUdeviceptr)offset * 32 * layer->dim * 2;
    CUdeviceptr output = engine->execution.attention + (CUdeviceptr)offset * 32 * layer->dim * 2;
    uint32_t splits = attention_splits(end, layer->window == 0, rows), q_heads = 32;
    bool global = layer->window == 0, wide = global && rows >= 3 && rows <= 5 && end >= 65536;
    bool tensor_core = global && end >= 1024, grouped = !global && end >= 1024;
    CUfunction function = wide ? engine->mtp->wide_attention : tensor_core ? engine->mtp->verify_attention :
        grouped ? engine->grouped_attention_op : engine->attention_op;
    unsigned heads = tensor_core || grouped ? layer->heads : q_heads;
    unsigned groups = wide ? 1 : tensor_core ? (rows + 1) / 2 : rows;
    unsigned threads = tensor_core ? 512 : grouped ? 32 * (q_heads / layer->heads) : 32;
    unsigned shared = wide ? 98304 : tensor_core ? 81920 : grouped ? 64 * layer->dim + 128 : 0;
    void *arguments[] = {&engine->execution.partials, &engine->execution.stats, &query,
        &layer->cache_k, &layer->cache_v, &layer->cache_ks, &layer->cache_vs,
        &layer->staged_k, &layer->staged_v, &layer->staged_ks, &layer->staged_vs,
        &rows, &q_heads, &layer->heads, &layer->dim, &position, &layer->capacity, &layer->window, &splits};
    void *merge[] = {&output, &engine->execution.partials, &engine->execution.stats, &rows, &q_heads, &layer->dim, &splits};
    return rtx_gpu_ok(cuLaunchKernel(function, splits, heads, groups, threads, 1, 1, shared,
            engine->execution.stream, arguments, NULL), error, "batch verifier attention") &&
        rtx_gpu_launch(&engine->execution, engine->merge_op, q_heads, rows, 1, 32, merge, error);
}

static void batch_attention_key(RtxEngine *engine, const uint32_t *processed, uint32_t slots, uint32_t span, uint32_t key[8])
{
    bool joint = engine->batch_attention_module != NULL && slots > 1;
    uint32_t minimum_end = UINT32_MAX, maximum_end = 0;
    memset(key, 0, 8 * sizeof(uint32_t));
    for (uint32_t i = 0; i < slots; i++)
    {
        uint32_t end = processed[i] + span;
        joint = joint && processed[i] >= 1024;
        if (end < minimum_end) minimum_end = end;
        if (end > maximum_end) maximum_end = end;
        uint32_t mode = span > 1 ? (span >= 3 && span <= 5 && end >= 65536 ? 4 : end >= 1024 ? 3 : 0) : decode_attention_kind(end);
        key[i] = attention_splits(end, true, span) | (attention_splits(end, false, span) << 8) | (mode << 16);
    }
    if (joint)
    {
        uint32_t local_splits = slots * span >= 8 ? 8 : attention_splits(maximum_end, false, span);
        uint32_t wide = span >= 3 && span <= 5 && minimum_end >= 16384;
        memset(key, 0, 8 * sizeof(uint32_t));
        key[0] = attention_splits(maximum_end, true, span) | (local_splits << 8) | (wide << 16) | (1u << 24);
    }
}

/* Each slot contributes one pending token and, optionally, a speculative chain.
 * Projections use all rows; attention sees only that slot's cache and chain. */
static bool forward_batch_rows(RtxEngine *engine, Layer *const *slot_layers, const uint32_t *processed,
    uint32_t slots, uint32_t span, CUdeviceptr results, RtxError *error)
{
    uint32_t rows = slots * span;
    bool provisional = engine->mtp != NULL;
    uint32_t attention_key[8];
    batch_attention_key(engine, processed, slots, span, attention_key);
    bool joint = (attention_key[0] & (1u << 24)) != 0;
    uint32_t global_splits = attention_key[0] & 255;
    uint32_t local_splits = (attention_key[0] >> 8) & 255;
    bool wide = (attention_key[0] & (1u << 16)) != 0;
    uint32_t hidden = 5376, gemm_rows = padded_rows(rows);
    void *embedding[] = {&engine->execution.h, &engine->execution.ids, &engine->embedding, &rows, &hidden};
    if (!rtx_gpu_launch(&engine->execution, engine->embedding_op, rows, 1, 1, 256, embedding, error) ||
        !norm_quantize_input(engine, &engine->execution, engine->execution.h, engine->layers[0].input_norm, rows, gemm_rows, hidden, error))
        return false;
    for (int i = 0; i < 60; i++)
    {
        Layer *layer = &engine->layers[i];
        uint32_t q_width = (uint32_t)layer->q.output;
        uint32_t k_width = (uint32_t)layer->k.output;
        uint32_t v_width = (uint32_t)layer->v.output;
        if (!rtx_gpu_matmul(&engine->execution, layer->qkv.weight, engine->execution.xq, engine->execution.raw, layer->qkv.input,
                layer->qkv.output, (int)gemm_rows, CUDA_R_8F_E4M3, error))
            return false;
        void *qkv[] = {&engine->execution.q, &engine->execution.k, &engine->execution.v, &engine->execution.raw, &engine->execution.xs, &layer->qkv.scales,
            &rows, &q_width, &k_width, &v_width};
        if (!rtx_gpu_launch(&engine->execution, engine->qkv_scale_split_op, (rows * (uint32_t)layer->qkv.output + 1023) / 1024,
                1, 1, 256, qkv, error))
            return false;
        for (uint32_t j = 0; j < slots; j++)
        {
            Layer *cache = &slot_layers[j][i];
            uint32_t q_heads = 32, global = cache->window == 0, commit = !provisional;
            uint32_t offset = j * span;
            CUdeviceptr position = engine->execution.positions + j * sizeof(uint32_t);
            CUdeviceptr q = engine->execution.q + (CUdeviceptr)offset * q_width * 2;
            CUdeviceptr k = engine->execution.k + (CUdeviceptr)offset * k_width * 2;
            CUdeviceptr v = engine->execution.v + (CUdeviceptr)offset * v_width * 2;
            CUdeviceptr kq = provisional ? cache->staged_k : engine->execution.kq + (CUdeviceptr)offset * k_width;
            CUdeviceptr vq = provisional ? cache->staged_v : engine->execution.vq + (CUdeviceptr)offset * k_width;
            CUdeviceptr ks = provisional ? cache->staged_ks : engine->execution.ks + (CUdeviceptr)offset * cache->heads * sizeof(float);
            CUdeviceptr vs = provisional ? cache->staged_vs : engine->execution.vs + (CUdeviceptr)offset * cache->heads * sizeof(float);
            CUdeviceptr value = global ? k : v;
            void *rope[] = {&q, &kq, &vq, &ks, &vs, &q, &k, &value, &cache->q_norm, &cache->k_norm,
                &cache->cache_k, &cache->cache_v, &cache->cache_ks, &cache->cache_vs,
                &span, &q_heads, &cache->heads, &cache->dim, &position, &global, &cache->capacity, &cache->window, &commit};
            if (!rtx_gpu_launch(&engine->execution, engine->qkv_norm_rope_quant_op, q_heads + cache->heads, span, 1, 256, rope, error))
                return false;
            if (joint)
                continue;
            bool attended = span > 1 ? batch_verify_attention(engine, cache, span, position, processed[j] + span, offset, error) :
                attention(engine, &engine->execution, cache, 1, position, processed[j] + 1, provisional, offset, error);
            if (!attended)
                return false;
        }
        if (joint && !batch_joint_attention(engine, layer, (uint32_t)i, slots, span,
                layer->window == 0 ? global_splits : local_splits, wide, error))
            return false;
        if (!residual_projection(engine, &engine->execution, &layer->o, engine->execution.attention, layer->post_attention_norm,
                layer->pre_ffn_norm, 0, rows, gemm_rows, error) ||
            !rtx_gpu_matmul(&engine->execution, layer->gate_up.weight, engine->execution.xq, engine->execution.raw, layer->gate_up.input,
                layer->gate_up.output, (int)gemm_rows, CUDA_R_8F_E4M3, error))
            return false;
        uint32_t width = (uint32_t)layer->gate.output;
        void *gate_up[] = {&engine->execution.gate, &engine->execution.raw, &engine->execution.xs, &layer->gate_up.scales, &rows, &width};
        if (!rtx_gpu_launch(&engine->execution, engine->gate_up_scale_op, (rows * width + 1023) / 1024, 1, 1, 256, gate_up, error))
            return false;
        CUdeviceptr next_weight = i + 1 < 60 ? engine->layers[i + 1].input_norm : 0;
        if (!residual_projection(engine, &engine->execution, &layer->down, engine->execution.gate, layer->post_ffn_norm,
                next_weight, layer->scalar, rows, gemm_rows, error))
            return false;
    }
    if (!rtx_gpu_ok(cuMemsetD8Async(engine->execution.norm, 0, (size_t)gemm_rows * hidden * 2, engine->execution.stream), error, "clear batch head padding") ||
        !rtx_gpu_norm(engine, &engine->execution, engine->execution.norm, engine->execution.h, engine->final_norm, rows, hidden, error) ||
        !rtx_gpu_matmul(&engine->execution, engine->embedding, engine->execution.norm, engine->execution.logits, 5376, 262144,
            (int)gemm_rows, CUDA_R_16BF, error))
        return false;
    uint32_t count = rows * 262144;
    void *cap[] = {&engine->execution.logits, &count};
    if (!rtx_gpu_launch(&engine->execution, engine->softcap_op, (count + 255) / 256, 1, 1, 256, cap, error))
        return false;
    return greedy_rows(engine, rows, results, error);
}

static bool forward_batch(RtxEngine *engine, Layer *const *slot_layers, const uint32_t *processed,
    uint32_t rows, CUdeviceptr results, RtxError *error)
{
    return forward_batch_rows(engine, slot_layers, processed, rows, 1, results, error);
}

#include "batch.c"

bool rtx_engine_generate(RtxEngine *engine, const uint32_t *prompt, size_t prompt_length, const RtxGenerationOptions *options,
    RtxEmitTokens emit, void *user, RtxGenerationResult *result, RtxError *error)
{
    if (options->capture != NULL)
        *options->capture = NULL;
    if (options->capture_prompt != NULL)
        *options->capture_prompt = NULL;
    memset(result, 0, sizeof(*result));
    result->prompt_tokens = prompt_length;
    result->finish_reason = "error";
    if (prompt_length == 0 || prompt_length > 262144 || options->max_tokens == 0 || options->max_tokens > 262144 - prompt_length ||
        !isfinite(options->temperature) || options->temperature < 0 || !isfinite(options->top_p) || options->top_p <= 0 || options->top_p > 1 ||
        (options->top_k != -1 && options->top_k <= 0))
    {
        rtx_error(error, "Invalid generation options or context exceeds 262144 tokens");
        return false;
    }
    if (engine->batch == NULL)
    {
        rtx_error(error, "Configured parallel engine must enable its worker before generation");
        return false;
    }
    uint32_t restored = 0;
    RtxGenerationOptions cold;
    if (options->start_prefix_tokens > prompt_length || (options->start_prefix_ready != NULL && options->start_prefix_tokens == 0))
    {
        rtx_error(error, "Invalid system prefix checkpoint options");
        return false;
    }
    if (options->resume != NULL || options->capture != NULL || options->capture_prompt != NULL || options->capture_base != NULL ||
        options->start_prefix_ready != NULL)
    {
        const uint32_t *prefix, *base;
        restored = rtx_checkpoint_tokens(options->resume, &prefix);
        bool matching_resume = restored <= prompt_length && (restored == 0 ||
            (!options->resume->global_only && memcmp(prompt, prefix, (size_t)restored * sizeof(uint32_t)) == 0));
        if (options->start_prefix_resume && (!matching_resume || restored == 0 || options->resume->shared_position != 0 ||
                (options->start_prefix_tokens != 0 && options->start_prefix_tokens != restored) ||
                (options->capture_prompt_tokens != 0 && options->capture_prompt_tokens < restored) ||
                (options->image_count != 0 && options->images != NULL && restored >= options->images[0].start)))
        {
            cold = *options;
            cold.resume = NULL;
            options = &cold;
            matching_resume = true;
            restored = 0;
        }
        uint32_t shared = rtx_checkpoint_tokens(options->capture_base, &base);
        if (!matching_resume ||
            (shared != 0 && (options->capture == NULL || shared > restored || memcmp(prompt, base, (size_t)shared * sizeof(uint32_t)) != 0)) ||
            (options->capture_prompt_tokens != 0 && (options->capture_prompt == NULL ||
                options->capture_prompt_tokens < restored || options->capture_prompt_tokens > prompt_length)) ||
            (options->capture != NULL && options->capture == options->capture_prompt))
        {
            rtx_error(error, "Continuation checkpoint boundaries differ from the prompt");
            return false;
        }
        if (options->start_prefix_ready != NULL && options->start_prefix_tokens < restored)
        {
            rtx_error(error, "System prefix checkpoint boundaries differ from the prompt");
            return false;
        }
    }
    if ((options->assistant_pin_count != 0 && options->assistant_pins == NULL) || options->assistant_pin_count > prompt_length)
    {
        rtx_error(error, "Assistant pins must refer to unique sorted prompt token positions");
        return false;
    }
    for (size_t i = 0; i < options->assistant_pin_count; i++)
        if (options->assistant_pins[i] >= prompt_length || (i != 0 && options->assistant_pins[i - 1] >= options->assistant_pins[i]))
        {
            rtx_error(error, "Assistant pins must refer to unique sorted prompt token positions");
            return false;
        }
    for (size_t i = 0; i < prompt_length; i++)
        if (prompt[i] >= 262144)
        {
            rtx_error(error, "Invalid prompt token ID");
            return false;
        }
    bool multimodal = options->image_count != 0;
    if (multimodal || options->resume != NULL)
    {
        const RtxEngine *prefill = engine->prefill_engine != NULL ? engine->prefill_engine : engine;
        if (multimodal && prefill->vision == NULL)
        {
            rtx_error(error, "The model does not provide image inference");
            return false;
        }
        if (!rtx_vision_prompt_validate(prompt, prompt_length, options, PREFILL_ROWS, error))
            return false;
        uint32_t system_prefix = options->start_prefix_resume ? restored : options->start_prefix_tokens;
        if (multimodal && system_prefix >= options->images[0].start)
        {
            rtx_error(error, "System prefix checkpoint must end before the first image");
            return false;
        }
        for (size_t i = 0; i < options->image_count; i++)
        {
            const RtxGenerationImage *image = options->images + i;
            if (options->capture_prompt_tokens >= image->start && options->capture_prompt_tokens <= image->start + image->count)
            {
                rtx_error(error, "Continuation checkpoint boundary falls inside an image");
                return false;
            }
        }
    }
    return batch_generate(engine, prompt, prompt_length, options, emit, user, result, error);
}
