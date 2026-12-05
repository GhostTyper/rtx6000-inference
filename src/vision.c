#include "vision.h"
#include "vision_shape.h"

#include <cublasLt.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert((int)VISION_PATCH_WIDTH == (int)RTX_IMAGE_PATCH_VALUES && (int)VISION_POOL == (int)RTX_IMAGE_POOL_SIZE &&
    (int)VISION_SOFT_TOKENS == (int)RTX_IMAGE_MAX_TOKENS, "Vision expects Gemma 4 image patches");
_Static_assert(VISION_WIDTH == VISION_HEADS * VISION_HEAD_DIM && VISION_QUERY_ROWS % VISION_ROW_ALIGNMENT == 0,
    "Vision expects whole aligned query groups within head-major storage");

typedef struct
{
    const char *names[3];
    size_t shape[3];
} VisionWeight;

enum
{
    PATCH_PROJECTION, PATCH_POSITION, STANDARDIZE_BIAS, STANDARDIZE_SCALE, TEXT_PROJECTION, GLOBAL_WEIGHTS
};

static const VisionWeight global_weights[GLOBAL_WEIGHTS] = {
    [PATCH_PROJECTION] = {{"model.vision_tower.patch_embedder.input_proj.weight"}, {VISION_WIDTH, VISION_PATCH_WIDTH}},
    [PATCH_POSITION] = {{"model.vision_tower.patch_embedder.position_embedding_table"}, {2, VISION_POSITION_COUNT, VISION_WIDTH}},
    [STANDARDIZE_BIAS] = {{"model.vision_tower.std_bias"}, {VISION_WIDTH}},
    [STANDARDIZE_SCALE] = {{"model.vision_tower.std_scale"}, {VISION_WIDTH}},
    [TEXT_PROJECTION] = {{"model.embed_vision.embedding_projection.weight"}, {VISION_TEXT_WIDTH, VISION_WIDTH}}
};

enum
{
    QKV, ATTN_OUTPUT, GATE_UP, FFN_DOWN, Q_NORM, K_NORM, INPUT_NORM, ATTN_NORM, PRE_FFN_NORM, POST_FFN_NORM, LAYER_WEIGHTS
};

static const VisionWeight layer_weights[LAYER_WEIGHTS] = {
    [QKV] = {{"self_attn.q_proj.linear.weight", "self_attn.k_proj.linear.weight", "self_attn.v_proj.linear.weight"}, {VISION_WIDTH, VISION_WIDTH}},
    [ATTN_OUTPUT] = {{"self_attn.o_proj.linear.weight"}, {VISION_WIDTH, VISION_WIDTH}},
    [GATE_UP] = {{"mlp.gate_proj.linear.weight", "mlp.up_proj.linear.weight"}, {VISION_FFN, VISION_WIDTH}},
    [FFN_DOWN] = {{"mlp.down_proj.linear.weight"}, {VISION_WIDTH, VISION_FFN}},
    [Q_NORM] = {{"self_attn.q_norm.weight"}, {VISION_HEAD_DIM}},
    [K_NORM] = {{"self_attn.k_norm.weight"}, {VISION_HEAD_DIM}},
    [INPUT_NORM] = {{"input_layernorm.weight"}, {VISION_WIDTH}},
    [ATTN_NORM] = {{"post_attention_layernorm.weight"}, {VISION_WIDTH}},
    [PRE_FFN_NORM] = {{"pre_feedforward_layernorm.weight"}, {VISION_WIDTH}},
    [POST_FFN_NORM] = {{"post_feedforward_layernorm.weight"}, {VISION_WIDTH}}
};

enum
{
    POSITION, NORM, HEADS, SOFTMAX, MERGE_HEADS, GATE, POOL, KERNELS
};

static const char *const kernel_names[KERNELS] = {
    "vision_position", "vision_norm", "vision_heads", "vision_softmax", "vision_merge_heads", "vision_gate", "vision_pool"
};

enum
{
    GEMM_PATCH, GEMM_QKV, GEMM_SCORE, GEMM_VALUE, GEMM_SCORE_TAIL, GEMM_VALUE_TAIL, GEMM_ATTN_OUTPUT, GEMM_GATE_UP, GEMM_DOWN, GEMM_TEXT, GEMM_PLANS
};

typedef struct
{
    cublasLtMatmulDesc_t operation;
    cublasLtMatrixLayout_t a, b, output;
    cublasLtMatmulAlgo_t algorithm;
} VisionGemm;

typedef struct
{
    CUdeviceptr hidden, norm, raw, q, k, v, gate_up, feedforward, scores;
} VisionScratch;

struct RtxVision
{
    CUmodule module;
    CUfunction kernels[KERNELS];
    CUdeviceptr global[GLOBAL_WEIGHTS];
    CUdeviceptr layer[VISION_LAYERS][LAYER_WEIGHTS];
    CUdeviceptr rope;
    cublasLtHandle_t blas;
    cublasLtMatmulPreference_t preference;
    CUdeviceptr workspace;
    VisionGemm gemm[GEMM_PLANS];
    int gemm_rows, gemm_tokens;
    CUdeviceptr scratch;
};

enum
{
    VISION_MAX_ROWS = (VISION_MAX_PATCHES + VISION_ROW_ALIGNMENT - 1) / VISION_ROW_ALIGNMENT * VISION_ROW_ALIGNMENT
};

static const size_t workspace_bytes = 32 * 1024 * 1024;

static bool cuda_ok(CUresult status, RtxError *error, const char *operation)
{
    if (status == CUDA_SUCCESS)
        return true;
    const char *description = NULL;
    cuGetErrorString(status, &description);
    rtx_error(error, "Vision CUDA %s failed (%d): %s", operation, (int)status, description == NULL ? "unknown error" : description);
    return false;
}

static bool blas_ok(cublasStatus_t status, RtxError *error, const char *operation)
{
    if (status == CUBLAS_STATUS_SUCCESS)
        return true;
    rtx_error(error, "Vision cuBLASLt %s failed (%d)", operation, (int)status);
    return false;
}

/* Load projections with the same input in one allocation for a single GEMM. */
static bool load_weights(const RtxModel *model, const char *prefix, const VisionWeight *specs, CUdeviceptr *output,
    size_t groups, RtxError *error)
{
    for (size_t group = 0; group < groups; ++group)
    {
        const VisionWeight *spec = &specs[group];
        const RtxTensor *tensors[3];
        size_t count = 0;
        size_t rank = spec->shape[2] != 0 ? 3 : spec->shape[1] != 0 ? 2 : 1;
        for (; count < 3 && spec->names[count] != NULL; ++count)
        {
            char name[160];
            snprintf(name, sizeof(name), "%s%s", prefix, spec->names[count]);
            const RtxTensor *tensor = rtx_model_tensor(model, name);
            if (tensor == NULL || tensor->dtype != RTX_DTYPE_BF16 || tensor->rank != rank
                || memcmp(tensor->shape, spec->shape, rank * sizeof(size_t)) != 0)
            {
                rtx_error(error, "Missing or incompatible BF16 vision tensor: %s", name);
                return false;
            }
            tensors[count] = tensor;
        }
        size_t bytes = tensors[0]->size;
        if (!cuda_ok(cuMemAlloc(&output[group], bytes * count), error, "allocate weights"))
            return false;
        for (size_t member = 0; member < count; ++member)
            if (!cuda_ok(cuMemcpyHtoD(output[group] + member * bytes, tensors[member]->data, bytes), error, "upload weights"))
                return false;
    }
    return true;
}

static uint16_t bfloat16(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (uint16_t)((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

static bool load_rope(RtxVision *vision, RtxError *error)
{
    float frequencies[VISION_QUARTER_HEAD];
    for (int i = 0; i < VISION_QUARTER_HEAD; ++i)
        frequencies[i] = 1.0f / powf(100.0f, (float)i / VISION_QUARTER_HEAD);

    uint16_t rope[VISION_MAX_SIDE][VISION_QUARTER_HEAD][2];
    for (int position = 0; position < VISION_MAX_SIDE; ++position)
        for (int i = 0; i < VISION_QUARTER_HEAD; ++i)
        {
            float angle = (float)position * frequencies[i];
            rope[position][i][0] = bfloat16(cosf(angle));
            rope[position][i][1] = bfloat16(sinf(angle));
        }
    return cuda_ok(cuMemAlloc(&vision->rope, sizeof(rope)), error, "allocate rotary embeddings") &&
        cuda_ok(cuMemcpyHtoD(vision->rope, rope, sizeof(rope)), error, "upload rotary embeddings");
}

static void destroy_gemm(VisionGemm *plan)
{
    if (plan->operation != NULL)
        cublasLtMatmulDescDestroy(plan->operation);
    if (plan->a != NULL)
        cublasLtMatrixLayoutDestroy(plan->a);
    if (plan->b != NULL)
        cublasLtMatrixLayoutDestroy(plan->b);
    if (plan->output != NULL)
        cublasLtMatrixLayoutDestroy(plan->output);
    *plan = (VisionGemm){0};
}

static bool layout(cublasLtMatrixLayout_t *layout, int rows, int cols, int batch, int64_t stride, RtxError *error)
{
    if (!blas_ok(cublasLtMatrixLayoutCreate(layout, CUDA_R_16BF, rows, cols, rows), error, "matrix layout"))
        return false;
    if (batch == 1)
        return true;
    return blas_ok(cublasLtMatrixLayoutSetAttribute(*layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)), error, "matrix batch count") &&
        blas_ok(cublasLtMatrixLayoutSetAttribute(*layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)), error, "matrix batch offset");
}

/* Row-major rows of activations are columns in the corresponding cuBLASLt layouts. */
static bool prepare_gemm(RtxVision *v, VisionGemm *plan, int m, int n, int k, int batch, int64_t b_stride, int64_t output_stride,
    cublasOperation_t transpose, const cublasLtMatmulAlgo_t *algorithm, RtxError *error)
{
    if (!blas_ok(cublasLtMatmulDescCreate(&plan->operation, CUBLAS_COMPUTE_32F, CUDA_R_32F), error, "matmul descriptor") ||
        !blas_ok(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)), error, "matmul transpose") ||
        !layout(&plan->a, transpose == CUBLAS_OP_T ? k : m, transpose == CUBLAS_OP_T ? m : k, batch, (int64_t)m * k, error) ||
        !layout(&plan->b, k, n, batch, b_stride, error) ||
        !layout(&plan->output, m, n, batch, output_stride, error))
        return false;
    cublasLtMatmulHeuristicResult_t candidate;
    if (algorithm != NULL)
    {
        if (!blas_ok(cublasLtMatmulAlgoCheck(v->blas, plan->operation, plan->a, plan->b, plan->output, plan->output, algorithm, &candidate),
            error, "check tiled attention algorithm") || !blas_ok(candidate.state, error, "validate tiled attention algorithm"))
            return false;
        if (candidate.workspaceSize > workspace_bytes)
        {
            rtx_error(error, "Vision tiled attention algorithm requires %zu workspace bytes", candidate.workspaceSize);
            return false;
        }
        plan->algorithm = *algorithm;
        return true;
    }
    int count = 0;
    if (!blas_ok(cublasLtMatmulAlgoGetHeuristic(v->blas, plan->operation, plan->a, plan->b, plan->output, plan->output, v->preference,
        1, &candidate, &count), error, "matmul heuristic"))
        return false;
    if (count == 0)
    {
        rtx_error(error, "No vision BF16 matmul algorithm for %dx%dx%d, batch %d", m, n, k, batch);
        return false;
    }
    plan->algorithm = candidate.algo;
    return true;
}

static bool prepare_projection(RtxVision *v, int index, int output_width, int rows, int input_width, RtxError *error)
{
    return prepare_gemm(v, &v->gemm[index], output_width, rows, input_width, 1, 0, 0, CUBLAS_OP_T, NULL, error);
}

static bool prepare_attention(RtxVision *v, VisionGemm plans[2], int rows, int query_rows, const VisionGemm reference[2], RtxError *error)
{
    int64_t head_stride = (int64_t)rows * VISION_HEAD_DIM;
    int64_t score_stride = (int64_t)rows * query_rows;
    return prepare_gemm(v, &plans[0], rows, query_rows, VISION_HEAD_DIM, VISION_HEADS, head_stride, score_stride,
        CUBLAS_OP_T, reference == NULL ? NULL : &reference[0].algorithm, error) &&
        prepare_gemm(v, &plans[1], VISION_HEAD_DIM, query_rows, rows, VISION_HEADS, score_stride, head_stride,
        CUBLAS_OP_N, reference == NULL ? NULL : &reference[1].algorithm, error);
}

static bool prepare_attention_gemms(RtxVision *v, int rows, RtxError *error)
{
    if (rows <= VISION_QUERY_ROWS)
        return prepare_attention(v, &v->gemm[GEMM_SCORE], rows, rows, NULL, error);

    /* Keep the dense GEMMs' FP32 accumulation order when assigning algorithms to the query tiles. */
    VisionGemm reference[2] = {0};
    int tail_rows = rows % VISION_QUERY_ROWS;
    bool ok = prepare_attention(v, reference, rows, rows, NULL, error) &&
        prepare_attention(v, &v->gemm[GEMM_SCORE], rows, VISION_QUERY_ROWS, reference, error) &&
        (tail_rows == 0 || prepare_attention(v, &v->gemm[GEMM_SCORE_TAIL], rows, tail_rows, reference, error));
    destroy_gemm(&reference[0]);
    destroy_gemm(&reference[1]);
    return ok;
}

static bool prepare_gemms(RtxVision *v, int rows, int tokens, RtxError *error)
{
    VisionGemm *plans = v->gemm;
    if (v->gemm_rows != rows)
    {
        v->gemm_rows = 0;
        for (int i = 0; i < GEMM_TEXT; ++i)
            destroy_gemm(&plans[i]);
        if (!prepare_projection(v, GEMM_PATCH, VISION_WIDTH, rows, VISION_PATCH_WIDTH, error) ||
            !prepare_projection(v, GEMM_QKV, 3 * VISION_WIDTH, rows, VISION_WIDTH, error) ||
            !prepare_attention_gemms(v, rows, error) ||
            !prepare_projection(v, GEMM_ATTN_OUTPUT, VISION_WIDTH, rows, VISION_WIDTH, error) ||
            !prepare_projection(v, GEMM_GATE_UP, 2 * VISION_FFN, rows, VISION_WIDTH, error) ||
            !prepare_projection(v, GEMM_DOWN, VISION_WIDTH, rows, VISION_FFN, error))
            return false;
        v->gemm_rows = rows;
    }
    if (v->gemm_tokens != tokens)
    {
        v->gemm_tokens = 0;
        destroy_gemm(&plans[GEMM_TEXT]);
        if (!prepare_projection(v, GEMM_TEXT, VISION_TEXT_WIDTH, tokens, VISION_WIDTH, error))
            return false;
        v->gemm_tokens = tokens;
    }
    return true;
}

static bool gemm(RtxVision *v, CUstream stream, int index, CUdeviceptr a, CUdeviceptr b, CUdeviceptr output, RtxError *error)
{
    const float alpha = 1.0f, beta = 0.0f;
    const VisionGemm *plan = &v->gemm[index];
    void *destination = (void *)(uintptr_t)output;
    return blas_ok(cublasLtMatmul(v->blas, plan->operation, &alpha, (const void *)(uintptr_t)a, plan->a, (const void *)(uintptr_t)b,
        plan->b, &beta, destination, plan->output, destination, plan->output, &plan->algorithm, (void *)(uintptr_t)v->workspace,
        workspace_bytes, stream), error, "matmul");
}

static VisionScratch scratch_layout(CUdeviceptr base, int rows)
{
    size_t hidden = (size_t)rows * VISION_WIDTH * sizeof(uint16_t);
    size_t intermediate = (size_t)rows * VISION_FFN * sizeof(uint16_t);
    VisionScratch scratch;
    scratch.hidden = base;
    scratch.norm = scratch.hidden + hidden;
    scratch.raw = scratch.norm + hidden;
    scratch.q = scratch.raw + 3 * hidden;
    scratch.k = scratch.q + hidden;
    scratch.v = scratch.k + hidden;
    /* Attention and feed-forward run sequentially on the same stream. */
    scratch.gate_up = scratch.q;
    scratch.feedforward = scratch.gate_up + 2 * intermediate;
    scratch.scores = scratch.v + hidden;
    return scratch;
}

RtxVision *rtx_vision_open(const RtxModel *model, const char *kernel_directory, RtxError *error)
{
    RtxVision *vision = calloc(1, sizeof(*vision));
    if (vision == NULL)
    {
        rtx_error(error, "Cannot allocate vision encoder");
        return NULL;
    }
    char path[4096];
    int length = snprintf(path, sizeof(path), "%s/vision.cubin", kernel_directory);
    if (length < 0 || (size_t)length >= sizeof(path))
    {
        rtx_error(error, "Vision kernel path is too long");
        goto failed;
    }
    if (!cuda_ok(cuModuleLoad(&vision->module, path), error, "load vision.cubin") ||
        !blas_ok(cublasLtCreate(&vision->blas), error, "create handle") ||
        !blas_ok(cublasLtMatmulPreferenceCreate(&vision->preference), error, "create preference") ||
        !blas_ok(cublasLtMatmulPreferenceSetAttribute(vision->preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &workspace_bytes, sizeof(workspace_bytes)), error, "workspace preference"))
        goto failed;
    /* Round the complete GEMM to BF16 once. In-place split-K rounds partial sums. */
    uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    if (!blas_ok(cublasLtMatmulPreferenceSetAttribute(vision->preference, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
        &reduction, sizeof(reduction)), error, "matmul reduction preference"))
        goto failed;
    for (int i = 0; i < KERNELS; ++i)
        if (!cuda_ok(cuModuleGetFunction(&vision->kernels[i], vision->module, kernel_names[i]), error, kernel_names[i]))
            goto failed;
    if (!load_weights(model, "", global_weights, vision->global, GLOBAL_WEIGHTS, error) || !load_rope(vision, error))
        goto failed;
    for (int layer = 0; layer < VISION_LAYERS; ++layer)
    {
        char prefix[64];
        snprintf(prefix, sizeof(prefix), "model.vision_tower.encoder.layers.%d.", layer);
        if (!load_weights(model, prefix, layer_weights, vision->layer[layer], LAYER_WEIGHTS, error))
            goto failed;
    }
    /* Reserve a full image's buffers before the engine admits KV allocations. */
    VisionScratch scratch = scratch_layout(0, VISION_MAX_ROWS);
    size_t attention_bytes = scratch.scores + (size_t)VISION_HEADS * VISION_MAX_ROWS * VISION_QUERY_ROWS * sizeof(uint16_t);
    size_t feedforward_bytes = scratch.feedforward + (size_t)VISION_MAX_ROWS * VISION_FFN * sizeof(uint16_t);
    size_t scratch_bytes = attention_bytes > feedforward_bytes ? attention_bytes : feedforward_bytes;
    if (!cuda_ok(cuMemAlloc(&vision->scratch, scratch_bytes), error, "allocate encoder scratch") ||
        !cuda_ok(cuMemAlloc(&vision->workspace, workspace_bytes), error, "allocate matmul workspace"))
        goto failed;
    return vision;

failed:
    rtx_vision_close(vision);
    return NULL;
}

bool rtx_vision_device_bytes(const RtxVision *vision, size_t *bytes, RtxError *error)
{
    CUdeviceptr allocations[GLOBAL_WEIGHTS + VISION_LAYERS * LAYER_WEIGHTS + 3];
    memcpy(allocations, vision->global, sizeof(vision->global));
    memcpy(allocations + GLOBAL_WEIGHTS, vision->layer, sizeof(vision->layer));
    allocations[GLOBAL_WEIGHTS + VISION_LAYERS * LAYER_WEIGHTS] = vision->rope;
    allocations[GLOBAL_WEIGHTS + VISION_LAYERS * LAYER_WEIGHTS + 1] = vision->workspace;
    allocations[GLOBAL_WEIGHTS + VISION_LAYERS * LAYER_WEIGHTS + 2] = vision->scratch;
    size_t total = 0;
    for (size_t i = 0; i < sizeof(allocations) / sizeof(allocations[0]); ++i)
    {
        size_t allocation_size;
        if (!cuda_ok(cuMemGetAddressRange(NULL, &allocation_size, allocations[i]), error, "measure persistent vision allocation"))
            return false;
        total += allocation_size;
    }
    *bytes = total;
    return true;
}

void rtx_vision_close(RtxVision *vision)
{
    if (vision == NULL)
        return;
    for (int i = 0; i < GEMM_PLANS; ++i)
        destroy_gemm(&vision->gemm[i]);
    if (vision->preference != NULL)
        cublasLtMatmulPreferenceDestroy(vision->preference);
    if (vision->blas != NULL)
        cublasLtDestroy(vision->blas);
    if (vision->module != NULL)
        cuModuleUnload(vision->module);
    for (int i = 0; i < GLOBAL_WEIGHTS; ++i)
        if (vision->global[i] != 0)
            cuMemFree(vision->global[i]);
    for (int layer = 0; layer < VISION_LAYERS; ++layer)
        for (int i = 0; i < LAYER_WEIGHTS; ++i)
            if (vision->layer[layer][i] != 0)
                cuMemFree(vision->layer[layer][i]);
    if (vision->rope != 0)
        cuMemFree(vision->rope);
    if (vision->workspace != 0)
        cuMemFree(vision->workspace);
    if (vision->scratch != 0)
        cuMemFree(vision->scratch);
    free(vision);
}

static bool launch(RtxVision *v, CUstream stream, int kernel, unsigned int x, unsigned int y, unsigned int z,
    unsigned int threads, void **args, RtxError *error)
{
    return cuda_ok(cuLaunchKernel(v->kernels[kernel], x, y, z, threads, 1, 1, 0, stream, args, NULL), error, kernel_names[kernel]);
}

static bool normalize(RtxVision *v, CUstream stream, CUdeviceptr output, CUdeviceptr input, CUdeviceptr weight,
    CUdeviceptr residual, int rows, RtxError *error)
{
    void *args[] = {&output, &input, &weight, &residual};
    return launch(v, stream, NORM, rows, 1, 1, 128, args, error);
}

static bool run_layer(RtxVision *v, CUstream stream, VisionScratch *s, CUdeviceptr *weights, int rows, int valid_rows,
    int columns, RtxError *error)
{
    void *heads[] = {&s->q, &s->raw, &weights[Q_NORM], &weights[K_NORM], &v->rope, &rows, &columns, &valid_rows};
    void *merge[] = {&s->norm, &s->q, &rows};
    void *gate[] = {&s->feedforward, &s->gate_up};

    if (!normalize(v, stream, s->norm, s->hidden, weights[INPUT_NORM], 0, rows, error) ||
        !gemm(v, stream, GEMM_QKV, weights[QKV], s->norm, s->raw, error) ||
        !launch(v, stream, HEADS, rows, VISION_HEADS / 4, 3, 128, heads, error))
        return false;

    int query_rows = rows < VISION_QUERY_ROWS ? rows : VISION_QUERY_ROWS;
    for (int first = 0; first < rows; first += query_rows)
    {
        bool tail = rows - first < query_rows;
        int count = tail ? rows - first : query_rows;
        /* The value GEMM replaces only the queries already consumed by this tile. */
        CUdeviceptr query = s->q + (size_t)first * VISION_HEAD_DIM * sizeof(uint16_t);
        void *softmax[] = {&s->scores, &rows, &valid_rows, &count, &first};
        if (!gemm(v, stream, tail ? GEMM_SCORE_TAIL : GEMM_SCORE, s->k, query, s->scores, error) ||
            !launch(v, stream, SOFTMAX, count, VISION_HEADS, 1, 128, softmax, error) ||
            !gemm(v, stream, tail ? GEMM_VALUE_TAIL : GEMM_VALUE, s->v, s->scores, query, error))
            return false;
    }

    return launch(v, stream, MERGE_HEADS, rows, VISION_HEADS, 1, 96, merge, error) &&
        gemm(v, stream, GEMM_ATTN_OUTPUT, weights[ATTN_OUTPUT], s->norm, s->raw, error) &&
        normalize(v, stream, s->hidden, s->raw, weights[ATTN_NORM], s->hidden, rows, error) &&
        normalize(v, stream, s->norm, s->hidden, weights[PRE_FFN_NORM], 0, rows, error) &&
        gemm(v, stream, GEMM_GATE_UP, weights[GATE_UP], s->norm, s->gate_up, error) &&
        launch(v, stream, GATE, rows, 1, 1, 256, gate, error) &&
        gemm(v, stream, GEMM_DOWN, weights[FFN_DOWN], s->feedforward, s->raw, error) &&
        normalize(v, stream, s->hidden, s->raw, weights[POST_FFN_NORM], s->hidden, rows, error);
}

bool rtx_vision_encode_device(RtxVision *vision, CUstream stream, const RtxImage *image, CUdeviceptr patches, CUdeviceptr output, RtxError *error)
{
    if (patches == 0)
    {
        rtx_error(error, "Invalid vision device patches");
        return false;
    }
    if (vision == NULL || image == NULL || output == 0 ||
        image->patch_columns < VISION_POOL || image->patch_columns > VISION_MAX_SIDE || image->patch_columns % VISION_POOL != 0 ||
        image->patch_rows < VISION_POOL || image->patch_rows > VISION_MAX_SIDE || image->patch_rows % VISION_POOL != 0 ||
        image->token_count != image->patch_columns * image->patch_rows / (VISION_POOL * VISION_POOL) || image->token_count > VISION_SOFT_TOKENS)
    {
        rtx_error(error, "Invalid vision encoder input");
        return false;
    }
    int columns = image->patch_columns;
    int valid_rows = columns * image->patch_rows;
    int rows = (valid_rows + VISION_ROW_ALIGNMENT - 1) / VISION_ROW_ALIGNMENT * VISION_ROW_ALIGNMENT;
    if (!prepare_gemms(vision, rows, image->token_count, error))
        return false;
    VisionScratch s = scratch_layout(vision->scratch, rows);

    void *position[] = {&s.hidden, &vision->global[PATCH_POSITION], &columns};
    bool ok = gemm(vision, stream, GEMM_PATCH, vision->global[PATCH_PROJECTION], patches, s.hidden, error) &&
        launch(vision, stream, POSITION, valid_rows, 1, 1, 128, position, error);
    for (int layer = 0; ok && layer < VISION_LAYERS; ++layer)
        ok = run_layer(vision, stream, &s, vision->layer[layer], rows, valid_rows, columns, error);

    void *pool[] = {&s.norm, &s.hidden, &vision->global[STANDARDIZE_BIAS], &vision->global[STANDARDIZE_SCALE], &columns};
    ok = ok && launch(vision, stream, POOL, image->token_count, 1, 1, 128, pool, error) &&
        normalize(vision, stream, s.hidden, s.norm, 0, 0, image->token_count, error) &&
        gemm(vision, stream, GEMM_TEXT, vision->global[TEXT_PROJECTION], s.hidden, output, error);
    /* Release the stream's use of scratch on all paths. */
    CUresult status = cuStreamSynchronize(stream);
    return ok && cuda_ok(status, error, "encoder stream synchronization");
}
