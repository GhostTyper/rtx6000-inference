#ifndef RTX_GPU_OPS_H
#define RTX_GPU_OPS_H

#include <cuda.h>
#include <stdint.h>

/* All device parameters are 64-bit addresses; scalar dimensions are 32-bit.
 * Each function is a PTX .entry. Caller launches on one explicit stream.
 * BF16 is stored as uint16_t; FP8 is NVIDIA E4M3FN, with x ~= q * scale.
 * Norm parameters multiply directly (not 1 + weight).
 * RMS factors use FP32 rsqrt.approx after the FP32 mean and epsilon.
 * device_step points to a uint32_t absolute position of the first live input row.
 */

/* ops.ptx entries and parameter order:
 * embedding(out_bf16, ids_u32, embedding_bf16, rows, hidden)
 * rms_norm(out_bf16, in_bf16, weight_bf16_or_0, rows, width)
 * quantize_padded(out_fp8, scales_f32, in_bf16, live_rows, gemm_rows, width)
 *   grid=gemm_rows; 1024 threads for live_rows<=32 and width>=8192, otherwise 256.
 * rms_norm_quantize(out_fp8, scales_f32, in_bf16, weight_bf16_or_0, live_rows, gemm_rows, width)
 *   Fuses RMSNorm -> BF16 rounding -> quantize_padded; padding never reads input.
 * qkv_norm_rope_quantize(out_q_bf16, out_k_fp8, out_v_fp8, out_ks_f32, out_vs_f32,
 *       in_q_bf16, in_k_bf16, in_v_bf16, q_norm_weight, k_norm_weight,
 *       cache_k, cache_v, cache_ks, cache_vs, rows, q_heads, kv_heads, dim, device_step,
 *       global, cache_capacity, cache_window, commit_cache)
 *   Grid=(q_heads+kv_heads,rows,1), 256 threads. Global in_v aliases raw in_k.
 *   commit_cache is enabled only for one live row; other rows commit after attention.
 *   Local capacity>=window; overwriting position-capacity cannot remove a visible key.
 * fp8_linear(out_bf16, weight_fp8, weight_scales_f32, input_fp8, input_scales_f32,
 *       input_width, output_width, rows): rows=1, grid=output_width, 256 threads.
 *   Eight warps partition each output dot product; FP32 partials merge in the CTA.
 * fp8_qkv_scalar_split(q_out_bf16, k_out_bf16, v_out_bf16, weight_fp8, weight_scales_f32,
 *       input_fp8, input_scales_f32, input_width, q_width, k_width, v_width, rows)
 *   Packed Q/K/V weights/scales, separate output planes; rows=1, 128 threads, grid=ceil(total_width/4).
 * fp8_gate_up(out_gate_bf16, gate_weight_fp8, gate_scales_f32, up_weight_fp8, up_scales_f32,
 *       input_fp8, input_scales_f32, input_width, output_width, rows)
 *   Preserves BF16 gate/up projection rounds then GELU/up; rows=1, 128 threads, grid=ceil(output_width/4).
 * head_pack12(packed, escapes_bf16, metadata_u32, original_bf16, width, outputs)
 *   Lossless BF16 packing; width is a positive multiple of 8, 256 threads, grid=outputs.
 *   Each row uses width*3/2 packed bytes, 64 BF16 escapes and one metadata word.
 *   Metadata low 8 bits hold Emax; bit 31 selects the original BF16 row.
 * head_gemv12(logits_f32, input_bf16, original_bf16, packed, escapes_bf16, metadata_u32, width, outputs)
 *   One input row, 128 threads, grid=ceil(outputs/4); decoded weights preserve all BF16 bits.
 * residual_norm_quantize_5376(out_fp8, scales_f32, residual_bf16_inout, branch_bf16,
 *       branch_norm_weight, next_norm_weight_or_0, layer_scalar_or_0, live_rows, gemm_rows)
 *   Branch RMSNorm -> BF16 -> residual add -> BF16 -> optional scalar -> BF16;
 *   optional next RMSNorm -> BF16 -> FP8. Width 5376; grid=gemm_rows, 256 threads.
 * residual_raw_norm_quantize_5376(out_fp8, input_output_scales_f32, residual_bf16_inout,
 *       branch_raw_f32, projection_weight_scales_f32, branch_norm_weight, next_norm_weight_or_0,
 *       layer_scalar_or_0, live_rows, gemm_rows)
 *   Materializes (raw*input_scale)*weight_scale -> BF16 in shared memory, then the same residual path.
 *   Reads input scales before replacing them with next-normalization FP8 scales; used for prefill.
 * linear_scale(out_bf16, in_f32, activation_scales_f32, weight_scales_f32, rows, width)
 * qkv_scale_split(q_out_bf16, k_out_bf16, v_out_bf16, raw_f32, xs_f32, ws_f32,
 *       rows, q_width, k_width, v_width): packed raw/scales, separate BF16 output planes.
 * gate_up_scale(out_gate_bf16, raw_f32, xs_f32, ws_f32, rows, width)
 *   raw/scales contain gate then up channels; preserves both BF16 projection rounds.
 *   Packed epilogs use 256 threads, grid=ceil(rows*logical_output_width/1024).
 * add(out_bf16, a_bf16, b_bf16, count)
 * gate(out_bf16, gate_bf16, up_bf16, count)
 * layer_scale(inout_bf16, scalar_bf16, count)
 * rope(inout_bf16, rows, heads, dim, device_step, global_flag)
 * kv_commit(cache_k_fp8, cache_v_fp8, cache_ks_f32, cache_vs_f32,
 *           new_k_fp8, new_v_fp8, new_ks_f32, new_vs_f32,
 *           rows, heads, dim, device_step, cache_capacity, window)
 * softcap(inout_f32, count)
 * argmax_partial(partials, logits_f32, count): grid=(ceil(count/1024),rows,1), 256 threads.
 *   Each partial is {float value; uint32_t id; uint32_t invalid_index;} (12 bytes).
 *   Logits and partials are row-major; count and token IDs are per row.
 * argmax_finish(result, next_id, device_step, partials, partial_count, advance): grid=(1,rows,1), 256 threads.
 *   result={uint32_t token; uint32_t invalid_index;} (8 bytes); UINT32_MAX means no invalid value.
 *   Results are row-major. advance==UINT32_MAX writes results only; otherwise rows must be one.
 *   Finite ties choose the lowest token ID. Invalid input leaves next_id/device_step unchanged.
 * attention.ptx entries:
 * attention_partial(partial_f32, stats_f32, q_bf16,
 *       cache_k_fp8, cache_v_fp8, cache_ks_f32, cache_vs_f32,
 *       new_k_fp8, new_v_fp8, new_ks_f32, new_vs_f32,
 *       rows, q_heads, kv_heads, dim, device_step, cache_capacity, window, splits)
 * attention_merge(out_bf16, partial_f32, stats_f32, rows, q_heads, dim, splits)
 * attention_grouped_partial: same arguments/output as attention_partial, rows=1..5.
 *   grid=(splits,kv_heads,rows), threads=32*(q_heads/kv_heads), shared=64*dim+128.
 *   Loads/dequantizes 16 KV tokens once per group before FP32 query-warp attention.
 *   Cache/new arrays stay read-only; row r at device_step+r sees provisional new rows0..r.
 * attention_tc_gqa_partial: same arguments/output, rows=1, q_heads=32, kv_heads=4, dim=512, window=0.
 *   grid=(splits,4,1), 512 threads, 81920 dynamic shared bytes; used at end>=1024.
 *   QK uses BF16 Tensor Cores; FP32 softmax and two BF16 probability parts preserve the output bound.
 * attention_parallel_partial: same arguments/output, rows=1, grid=(splits,q_heads,1).
 *   256 threads, shared=32*dim+64; 8 warps compute strided key subsets then merge in CTA.
 * prefill.ptx entry:
 * attention_prefill(out_bf16, q_bf16,
 *       cache_k_fp8, cache_v_fp8, cache_ks_f32, cache_vs_f32,
 *       new_k_fp8, new_v_fp8, new_ks_f32, new_vs_f32,
 *       rows, q_heads, kv_heads, dim, device_step, cache_capacity, window)
 *   grid=(ceil(rows/64),q_heads,1), 512 threads, 192*dim dynamic shared bytes.
 *   prefill_short.cubin contains the same entry specialized for rows=32 and device_step=0;
 *   it uses 256 threads and the same shared bytes, layout, precision and arguments.
 *   prefill_vision.cubin adds a final image_ends_u32 device pointer for local prefill.
 *   Each query row contains its absolute exclusive image end or zero for text.
 * partial layout [rows,q_heads,splits,dim]; stats [rows,q_heads,splits,2] stores (max,exp_sum).
 * Q layout [rows,q_heads,dim], K/V layout [tokens,kv_heads,dim].
 * cache_capacity is physical token slots. window==0 means full causal cache;
 * window>0 means circular cache, addressed by absolute_position % cache_capacity.
 * New rows are not committed until attention completes, to preserve the old local tail.
 * attention_partial uses 32 threads. grid=(splits,q_heads,rows).
 * Empty segments produce max=-infinity, exp_sum=0, partial=0.
 * Merge grid=(q_heads,rows,1), 32 threads. Unless specified above, entries use 256 threads;
 * row reductions use grid=(rows,1,1), pointwise use ceil(count/256).
 * embedding uses grid=(rows,1,1); rope uses grid=(heads,rows,1), 256 threads.
 * kv_commit uses flattened rows*heads*dim pointwise grid (scales copied by dim==0 lane).
 */

#endif
