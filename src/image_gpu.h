#ifndef RTX_IMAGE_GPU_H
#define RTX_IMAGE_GPU_H

#include <cuda.h>

#include "image.h"

typedef struct RtxImageGpu RtxImageGpu;

/* Open, prepare and close with the model's CUDA context current. The module runs up to two concurrent preparations.
   Close after the callers have returned. It also drains any GPU work that outlasts a prepare deadline. */
RtxImageGpu *rtx_image_gpu_open(const char *kernel_directory, size_t reserve_bytes, RtxError *error);
/* Set once after the model's persistent allocations are loaded and before preparing images. */
void rtx_image_gpu_set_fixed_bytes(RtxImageGpu *gpu, size_t bytes);
void rtx_image_gpu_close(RtxImageGpu *gpu);

/* The output is ready on return. The caller owns the CUDA allocation, including zero padding to a multiple of 16 patches. */
bool rtx_image_gpu_prepare(RtxImageGpu *gpu, const char *url, size_t length, uint64_t deadline_ms,
    RtxImage *image, CUdeviceptr *patches, RtxError *error);
bool rtx_image_gpu_prepare_base64(RtxImageGpu *gpu, const char *mime, const char *data, size_t length,
    uint64_t deadline_ms, RtxImage *image, CUdeviceptr *patches, RtxError *error);

#endif
