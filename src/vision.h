#ifndef RTX_VISION_H
#define RTX_VISION_H

#include <cuda.h>

#include "image.h"
#include "model.h"

typedef struct RtxVision RtxVision;

/* Call with the model's CUDA context current. Each encoder handles one image at a time. */
RtxVision *rtx_vision_open(const RtxModel *model, const char *kernel_directory, RtxError *error);
bool rtx_vision_device_bytes(const RtxVision *vision, size_t *bytes, RtxError *error);
void rtx_vision_close(RtxVision *vision);

/* Device patches contain BF16 values scaled to [-1, 1], with zero rows padding the patch count to a multiple of 16.
 * The encoder waits for stream completion and writes image->token_count rows of 5376 BF16 values. */
bool rtx_vision_encode_device(RtxVision *vision, CUstream stream, const RtxImage *image, CUdeviceptr patches, CUdeviceptr output, RtxError *error);

#endif
