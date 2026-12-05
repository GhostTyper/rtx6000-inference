#ifndef RTX_ENGINE_INTERNAL_H
#define RTX_ENGINE_INTERNAL_H

#include "engine.h"
#include "model.h"
#include "gpu_ops.h"
#include <cublasLt.h>
#include <pthread.h>
#include <stdatomic.h>

typedef struct
{
    CUdeviceptr weight;
    CUdeviceptr scales;
    int input;
    int output;
} Matrix;

typedef struct RtxLayer
{
    Matrix q, k, v, o, gate, up, down, qkv, gate_up;
    CUdeviceptr input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm;
    CUdeviceptr q_norm, k_norm, scalar;
    CUdeviceptr cache_k, cache_v, cache_ks, cache_vs;
    CUdeviceptr staged_k, staged_v, staged_ks, staged_vs;
    uint32_t heads, dim, capacity, window;
} Layer;

typedef struct
{
    int input, output, rows;
    cudaDataType type;
    cublasLtMatmulDesc_t operation;
    cublasLtMatrixLayout_t a, b, d;
    cublasLtMatmulAlgo_t algorithm;
    size_t workspace;
} GemmPlan;

typedef struct
{
    uint32_t rows;
    GemmPlan plans[6];
} PrefillGemmPlans;

typedef struct
{
    float value;
    uint32_t id;
} Candidate;

typedef struct
{
    uint32_t token;
    uint32_t invalid_index;
} GreedyResult;

typedef struct
{
    CUdeviceptr cache_k, cache_v, cache_ks, cache_vs;
    CUdeviceptr new_k, new_v, new_ks, new_vs;
    uint32_t capacity, padding;
} BatchAttentionDescriptor;

_Static_assert(sizeof(BatchAttentionDescriptor) == 72, "Batch attention descriptor ABI");
_Static_assert(offsetof(BatchAttentionDescriptor, capacity) == 64, "Batch attention capacity ABI");

typedef struct
{
    CUstream stream;
    cublasLtHandle_t blas;
    CUdeviceptr h, norm, q, k, v, attention, output, gate;
    CUdeviceptr xq, xs, raw, kq, vq, ks, vs, partials, stats, ids, logits, workspace;
    CUdeviceptr positions, decode_id, decode_position, greedy_partials, greedy_result;
    uint32_t *host_ids, *host_positions;
    GreedyResult *host_greedy;
    float *host_logits;
    size_t workspace_size;
    GemmPlan plans[512];
    size_t plan_count;
    PrefillGemmPlans prefill_groups[16];
    PrefillGemmPlans *prefill_plans;
    uint32_t prefill_next;
    bool prefill_active;
    CUdeviceptr vision_mask;
    const RtxGenerationImage *vision_images;
    size_t vision_image_count;
} RtxExecution;

struct RtxEngine
{
    struct RtxBatch *batch;
    RtxEngine *prefill_engine;
    RtxExecution execution;
    uint32_t parallel_slots, assistant_window;
    struct RtxMtp *mtp;
    RtxTokenizer *tokenizer;
    atomic_bool ready;
    char kernel_directory[4096];
    CUdevice device;
    CUcontext context;
    bool primary_retained;
    CUmodule ops_module, attention_module, prefill_module, prefill_short_module;
    struct RtxVision *vision;
    struct RtxImageGpu *image_gpu;
    CUdeviceptr image_projection;
    pthread_mutex_t vision_mutex;
    bool vision_mutex_initialized;
    CUmodule vision_prefill_module;
    CUfunction vision_prefill_op;
    CUmodule batch_attention_module;
    CUmodule batch_verify_module;
    CUfunction batch_grouped_attention_op, batch_tc_attention_op;
    CUfunction batch_verify_attention_op, batch_wide_attention_op;
    CUdeviceptr batch_descriptors;
    BatchAttentionDescriptor *host_batch_descriptors;
    CUfunction embedding_op, norm_op, commit_op, batch_commit_op, softcap_op;
    CUfunction attention_op, grouped_attention_op, parallel_attention_op, tc_attention_op, merge_op, prefill_op, prefill_short_op;
    CUfunction padded_quant_op, norm_quant_op, argmax_partial_op, argmax_finish_op;
    CUfunction qkv_norm_rope_quant_op, scalar_linear_op;
    CUfunction residual_norm_quant_op, residual_raw_norm_quant_op, qkv_scale_split_op, gate_up_scale_op;
    CUfunction qkv_scalar_op, gate_up_linear_op;
    CUfunction head_pack_op, head_gemv_op;
    CUdeviceptr *allocations;
    size_t allocation_count, allocation_capacity;
    Layer layers[60];
    CUdeviceptr embedding, final_norm;
    CUdeviceptr head_packed, head_escapes, head_meta;
    Candidate *candidates, *candidate_scratch;
};

bool rtx_gpu_ok(CUresult status, RtxError *error, const char *operation);
bool rtx_gpu_allocate(RtxEngine *engine, CUdeviceptr *pointer, size_t bytes, RtxError *error);
bool rtx_gpu_upload(RtxEngine *engine, CUdeviceptr *pointer, const void *data, size_t bytes, RtxError *error);
const RtxTensor *rtx_gpu_tensor(const RtxModel *model, const char *name, RtxDtype dtype, size_t rows, size_t columns, RtxError *error);
bool rtx_gpu_load_vector(RtxEngine *engine, const RtxModel *model, const char *name, size_t width, CUdeviceptr *pointer, RtxError *error);
bool rtx_gpu_launch(RtxExecution *execution, CUfunction function, unsigned x, unsigned y, unsigned z, unsigned threads, void **arguments, RtxError *error);
bool rtx_gpu_norm(RtxEngine *engine, RtxExecution *execution, CUdeviceptr output, CUdeviceptr input, CUdeviceptr weight, uint32_t rows, uint32_t width, RtxError *error);
GemmPlan *rtx_gpu_gemm_plan(RtxExecution *execution, int input, int output, int rows, cudaDataType type, RtxError *error);
bool rtx_gpu_matmul(RtxExecution *execution, CUdeviceptr weight, CUdeviceptr input, CUdeviceptr output, int width, int outputs, int rows, cudaDataType type, RtxError *error);

#endif
