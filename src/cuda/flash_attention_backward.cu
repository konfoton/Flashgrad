#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

#include "cuda/memory.h"
#include "cuda/ops.h"
#include "flashgrad/core/error.h"
#include "flashgrad/cuda/check.h"

// FlashAttention-2 backward with an optional causal mask: one block per tile of K and V, P
// recomputed from logsumexp. dQ is summed over the blocks with atomics, so its rounding may
// differ from run to run.
namespace flashgrad::cuda::detail {

namespace {

// shared memory layout for flash attention 2 backward pass
template<int BLOCK_SIZE_R, int BLOCK_SIZE_C, int HEAD_DIM>
struct shm_t{
    float q_buff[BLOCK_SIZE_R*HEAD_DIM]; // q tile, then reused for d_o tile
    float k_buff[BLOCK_SIZE_C*HEAD_DIM];
    float v_buff[BLOCK_SIZE_C*HEAD_DIM]; // V transposed for dP @ V^T

    float d_k_buff[BLOCK_SIZE_C*HEAD_DIM]; // gradient accumulator for K
    float d_v_buff[BLOCK_SIZE_C*HEAD_DIM]; // gradient accumulator for V

    float logsumexp[BLOCK_SIZE_R]; // logsumexp_i, then reused for D_i

    float p_buff[BLOCK_SIZE_R*BLOCK_SIZE_C]; // P_ij (recomputed), then dS_ij
};

template<int BLOCK_SIZE_R, int BLOCK_SIZE_C, int HEAD_DIM>
__global__ void flash_attention2_backward_kernel(
    const float* __restrict__ query,
    const float* __restrict__ key,
    const float* __restrict__ value,
    const float* __restrict__ output,
    const float* __restrict__ d_output,
    const float* __restrict__ logsumexp,
    const float* __restrict__ d,
    float* __restrict__ d_query,
    float* __restrict__ d_key,
    float* __restrict__ d_value,
    int batch_size,
    int num_heads,
    int seq_len,
    bool causal
) {
    extern __shared__ unsigned char shm[];
    float *q_buff = (float*)shm;
    float *k_buff = (float*)(shm + sizeof(float)*BLOCK_SIZE_R*HEAD_DIM);
    float *v_buff = (float*)(shm + sizeof(float)*BLOCK_SIZE_R*HEAD_DIM + sizeof(float)*BLOCK_SIZE_C*HEAD_DIM);
    float *d_k_buff = (float*)(shm + sizeof(float)*BLOCK_SIZE_R*HEAD_DIM + sizeof(float)*BLOCK_SIZE_C*HEAD_DIM*2);
    float *d_v_buff = (float*)(shm + sizeof(float)*BLOCK_SIZE_R*HEAD_DIM + sizeof(float)*BLOCK_SIZE_C*HEAD_DIM*3);
    float *logsumexp_d_shm = (float*)(shm + sizeof(float)*BLOCK_SIZE_R*HEAD_DIM + sizeof(float)*BLOCK_SIZE_C*HEAD_DIM*4);
    float *p_buff = (float*)(shm + sizeof(float)*BLOCK_SIZE_R*HEAD_DIM + sizeof(float)*BLOCK_SIZE_C*HEAD_DIM*4 + sizeof(float)*BLOCK_SIZE_R);
    float *d_o_buff = q_buff;

    unsigned int tid = threadIdx.x;
    unsigned int T_r = (seq_len + BLOCK_SIZE_R - 1) / BLOCK_SIZE_R;
    unsigned int T_c = (seq_len + BLOCK_SIZE_C - 1) / BLOCK_SIZE_C;

    std::int64_t BATCH_IDX = blockIdx.x / (num_heads * T_c);
    unsigned int HEAD_IDX = (blockIdx.x / T_c) % num_heads;
    unsigned int KV_TILE_IDX = blockIdx.x % T_c;

    int WARP_ID = tid / 32;
    int LANE_ID = tid % 32;
    int warps_per_block = blockDim.x / 32;
    int rows_per_warp = (BLOCK_SIZE_R + warps_per_block - 1) / warps_per_block;
    int warp_start_row = WARP_ID * rows_per_warp;
    int warp_end_row = min(warp_start_row + rows_per_warp, BLOCK_SIZE_R);

    const float sqrt_head_dim = sqrtf((float)HEAD_DIM);

    const std::int64_t base_hbm_offset = BATCH_IDX * (num_heads * seq_len * HEAD_DIM) + 
                                HEAD_IDX * (seq_len * HEAD_DIM) + 
                                KV_TILE_IDX * BLOCK_SIZE_C * HEAD_DIM;
    float4 *k_buff_f4 = reinterpret_cast<float4 *>(k_buff);
    float4 *d_k_buff_f4 = reinterpret_cast<float4 *>(d_k_buff);
    float4 *d_v_buff_f4 = reinterpret_cast<float4 *>(d_v_buff);
    // load K,V tile into shm (V is transposed for later dP @ V^T computation)
    #pragma unroll
    for (int x=tid; x < BLOCK_SIZE_C * HEAD_DIM / 4; x += blockDim.x)
    {
        int local_row = (x*4) / HEAD_DIM;  // which row within the block [0, BLOCK_SIZE_C)
        int local_col = (x*4) % HEAD_DIM;  // which head dimension [0, head_dim)
        
        int global_seq_idx = KV_TILE_IDX * BLOCK_SIZE_C + local_row;
        
        // check bounds
        if (global_seq_idx < seq_len && local_col + 3 < HEAD_DIM) {
            std::int64_t idx = base_hbm_offset + local_row * HEAD_DIM + local_col;
            k_buff_f4[x] = __ldg(reinterpret_cast<const float4 *>(&key[idx]));
            float4 v_val_f4 = __ldg(reinterpret_cast<const float4 *>(&value[idx]));
            v_buff[(local_col + 0) * BLOCK_SIZE_C + local_row] = v_val_f4.x;
            v_buff[(local_col + 1) * BLOCK_SIZE_C + local_row] = v_val_f4.y;
            v_buff[(local_col + 2) * BLOCK_SIZE_C + local_row] = v_val_f4.z;
            v_buff[(local_col + 3) * BLOCK_SIZE_C + local_row] = v_val_f4.w;
        } else {
            k_buff_f4[x] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            v_buff[(local_col + 0) * BLOCK_SIZE_C + local_row] = 0.0f;
            v_buff[(local_col + 1) * BLOCK_SIZE_C + local_row] = 0.0f;
            v_buff[(local_col + 2) * BLOCK_SIZE_C + local_row] = 0.0f;
            v_buff[(local_col + 3) * BLOCK_SIZE_C + local_row] = 0.0f;
        }

        // also initialize the derivative buffers to zero
        d_k_buff_f4[x] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        d_v_buff_f4[x] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    __syncthreads();

    const std::int64_t q_hbm_base = BATCH_IDX * (num_heads * seq_len * HEAD_DIM) + 
                            HEAD_IDX * (seq_len * HEAD_DIM);
    float4 *q_buff_f4 = reinterpret_cast<float4 *>(q_buff);
    // iterate over q tiles; causal: only those with a query that sees this k,v tile
    for (int i = causal ? KV_TILE_IDX * BLOCK_SIZE_C / BLOCK_SIZE_R : 0; i < T_r; ++i)
    {
        // Load q, logsumexp into shm
        #pragma unroll
        for(int x=tid; x < BLOCK_SIZE_R * HEAD_DIM / 4; x += blockDim.x)
        {
            int local_row = (x*4) / HEAD_DIM;  // Which row within the block [0, BLOCK_SIZE_R)
            int local_col = (x*4) % HEAD_DIM;  // Which head dimension [0, head_dim)
            
            int global_seq_idx = i * BLOCK_SIZE_R + local_row;
            
            if (global_seq_idx < seq_len) {
                std::int64_t q_idx = q_hbm_base +
                            global_seq_idx * HEAD_DIM + local_col;
                q_buff_f4[x] = __ldg(reinterpret_cast<const float4 *>(&query[q_idx]));


            } else {
                q_buff_f4[x] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            if (local_col == 0) {
                if (global_seq_idx < seq_len) {
                    logsumexp_d_shm[local_row] = logsumexp[BATCH_IDX * num_heads * seq_len +
                                                            HEAD_IDX * seq_len +
                                                            global_seq_idx];
                } else {
                    logsumexp_d_shm[local_row] = 0.0f;  // Safe default for padding
                }
            }
        }
        __syncthreads();

        // recompute S_ij = Q @ K^T / sqrt(d), then P_ij = softmax(S_ij)
        for (int row = warp_start_row; row < warp_end_row; ++row)
        {
            int global_q_idx = i * BLOCK_SIZE_R + row;
            if (global_q_idx >= seq_len) continue;

            #pragma unroll
            for(int col = LANE_ID; col < BLOCK_SIZE_C; col += 32)
            {
                int global_kv_idx = KV_TILE_IDX * BLOCK_SIZE_C + col;
                if (global_kv_idx >= seq_len) {
                    continue;
                }
                if (causal && global_kv_idx > global_q_idx) {
                    p_buff[row * BLOCK_SIZE_C + col] = 0.0f;
                    continue;
                }

                float dot_product = 0.0f;
                #pragma unroll
                for (int d = 0; d < HEAD_DIM; d+=4)
                {
                    float4 q_val_f4 = *reinterpret_cast<float4*>(&q_buff[row * HEAD_DIM + d]);
                    float4 k_val_f4 = *reinterpret_cast<float4*>(&k_buff[col * HEAD_DIM + d]);

                    dot_product = __fmaf_rn(q_val_f4.x, k_val_f4.x, dot_product);
                    dot_product = __fmaf_rn(q_val_f4.y, k_val_f4.y, dot_product);
                    dot_product = __fmaf_rn(q_val_f4.z, k_val_f4.z, dot_product);
                    dot_product = __fmaf_rn(q_val_f4.w, k_val_f4.w, dot_product);

                }
                dot_product /= sqrt_head_dim;
                // P_ij = exp(S_ij - logsumexp) = softmax(S_ij)
                dot_product = __expf(dot_product - logsumexp_d_shm[row]);
                p_buff[row * BLOCK_SIZE_C + col] = dot_product;
            }
        }
        __syncthreads();

        // load dO tile into shm (reuse q_buff) and D_i into shm (reuse logsumexp_d_shm)
        #pragma unroll
        for(int x=tid; x < BLOCK_SIZE_R * HEAD_DIM / 4; x += blockDim.x)
        {
            int local_row = (x*4) / HEAD_DIM;  // Which row within the block [0, BLOCK_SIZE_R)
            int local_col = (x*4) % HEAD_DIM;  // Which head dimension [0, head_dim)
            
            int global_seq_idx = i * BLOCK_SIZE_R + local_row;
            
            if (global_seq_idx < seq_len && local_col + 3 < HEAD_DIM) {
                std::int64_t o_idx = q_hbm_base +  
                            global_seq_idx * HEAD_DIM + local_col;
                q_buff_f4[x] = __ldg(reinterpret_cast<const float4 *>(&d_output[o_idx]));
            } 
            else 
            {
                q_buff_f4[x] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }

            // load D_i = rowsum(dO * O) for dS computation
            if (local_col == 0) {
                if (global_seq_idx < seq_len) {
                    logsumexp_d_shm[local_row] = d[BATCH_IDX * num_heads * seq_len +
                                                            HEAD_IDX * seq_len +
                                                            global_seq_idx];
                } else {
                    logsumexp_d_shm[local_row] = 0.0f;
                }
            }
        }
        __syncthreads();

        // dV_j = sum_i(P_ij^T @ dO_i)
        #pragma unroll
        for(int x=tid; x < BLOCK_SIZE_C * HEAD_DIM; x += blockDim.x)
        {
            int local_c = x / HEAD_DIM;  // Which row within the block [0, BLOCK_SIZE_C)
            int local_h = x % HEAD_DIM;  // Which head dimension [0, head_dim)

            float d_v_sum = 0.0f;
            #pragma unroll
            for (int r=0; r < BLOCK_SIZE_R; ++r)
            {
                int global_q_idx = i * BLOCK_SIZE_R + r;
                int global_kv_idx = KV_TILE_IDX * BLOCK_SIZE_C + local_c;

                if (global_q_idx < seq_len && global_kv_idx < seq_len) {
                    float p_ij = p_buff[r * BLOCK_SIZE_C + local_c];
                    d_v_sum += p_ij * d_o_buff[r * HEAD_DIM + local_h];
                }
            }

            d_v_buff[local_c * HEAD_DIM + local_h] += d_v_sum;
        }
        __syncthreads();

        // dS_ij = P_ij * (dP_ij - D_i) / sqrt(d), where dP_ij = dO @ V^T
        for (int row = warp_start_row; row < warp_end_row; ++row)
        {
            int global_q_idx = i * BLOCK_SIZE_R + row;
            if (global_q_idx >= seq_len) continue;

            #pragma unroll
            for(int col = LANE_ID; col < BLOCK_SIZE_C; col += 32)
            {
                int global_kv_idx = KV_TILE_IDX * BLOCK_SIZE_C + col;
                if (global_kv_idx >= seq_len) {
                    continue;
                }

                // dP_ij = dO @ V^T
                float d_p_ij = 0.0f;
                #pragma unroll
                for (int d = 0; d < HEAD_DIM; ++d)
                {
                    d_p_ij += d_o_buff[row * HEAD_DIM + d] * v_buff[d * BLOCK_SIZE_C + col];
                }
                // dS_ij = P_ij * (dP_ij - D_i) / sqrt(d)
                p_buff[row * BLOCK_SIZE_C + col] = (d_p_ij - logsumexp_d_shm[row]) * p_buff[row * BLOCK_SIZE_C + col] / sqrt_head_dim;
            }
        }
        __syncthreads();

        // dQ_i = sum_j(dS_ij @ K_j) - accumulated via atomics across K,V tiles
        #pragma unroll
        for(int x=tid; x < BLOCK_SIZE_R * HEAD_DIM; x += blockDim.x)
        {
            int local_r = x / HEAD_DIM;
            int local_h = x % HEAD_DIM;

            int global_q_idx = i * BLOCK_SIZE_R + local_r;

            if (global_q_idx < seq_len) {
                std::int64_t q_idx = q_hbm_base +  
                            global_q_idx * HEAD_DIM + local_h;
                q_buff[x] = query[q_idx];
            }
            else {
                q_buff[x] = 0.0f;
            }

            float d_s_k_sum = 0.0f;
            #pragma unroll
            for (int c=0; c < BLOCK_SIZE_C; ++c)
            {
                int global_kv_idx = KV_TILE_IDX * BLOCK_SIZE_C + c;
                if (global_q_idx < seq_len && global_kv_idx < seq_len) {
                    d_s_k_sum += p_buff[local_r * BLOCK_SIZE_C + c] * k_buff[c * HEAD_DIM + local_h];
                }
            }

            if (global_q_idx < seq_len) {
                atomicAdd(&d_query[q_hbm_base + global_q_idx * HEAD_DIM + local_h], d_s_k_sum);
            }
        }
        __syncthreads();

        // dK_j = sum_i(dS_ij^T @ Q_i) - accumulated in shared mem across Q tiles
        #pragma unroll
        for(int x=tid; x < BLOCK_SIZE_C * HEAD_DIM; x += blockDim.x)
        {
            int local_c = x / HEAD_DIM;
            int local_h = x % HEAD_DIM;

            int global_kv_idx = KV_TILE_IDX * BLOCK_SIZE_C + local_c;
            float d_s_q_sum = 0.0f;
            #pragma unroll
            for (int r=0; r < BLOCK_SIZE_R; ++r)
            {
                int global_q_idx = i * BLOCK_SIZE_R + r;
                if (global_q_idx < seq_len && global_kv_idx < seq_len) {
                    d_s_q_sum += p_buff[r * BLOCK_SIZE_C + local_c] * q_buff[r * HEAD_DIM + local_h];
                }
            }

            d_k_buff[local_c * HEAD_DIM + local_h] += d_s_q_sum;
        }
        __syncthreads();
    }

    // write accumulated dK, dV gradients to global memory
    #pragma unroll
    for(int x = tid; x < BLOCK_SIZE_C * HEAD_DIM; x += blockDim.x)
    {
        int local_c = x / HEAD_DIM;
        int local_h = x % HEAD_DIM;
        int global_kv_idx = KV_TILE_IDX * BLOCK_SIZE_C + local_c;
        if (global_kv_idx < seq_len) {
            std::int64_t idx = base_hbm_offset + local_c * HEAD_DIM + local_h;
            d_key[idx] = d_k_buff[local_c * HEAD_DIM + local_h];
            d_value[idx] = d_v_buff[local_c * HEAD_DIM + local_h];
        }
    }
}

// D_i = rowsum(dO_i * O_i) - needed for softmax backward
template<int HEAD_DIM>
__global__ void D_computation_reduction_kernel(
    const float *d_output,
    const float *output,
    int batch_size,
    int num_heads,
    int seq_len,
    float *D)
{
    extern __shared__ float shmm[];
    unsigned int tid = threadIdx.x;
    std::int64_t BATCH_IDX = blockIdx.x / (num_heads * seq_len);
    unsigned int HEAD_IDX = (blockIdx.x / seq_len) % num_heads;
    unsigned int SEQ_IDX = blockIdx.x % seq_len;
    
    const std::int64_t base_hbm_offset = BATCH_IDX * (num_heads * seq_len * HEAD_DIM) + 
                                HEAD_IDX * (seq_len * HEAD_DIM) + 
                                SEQ_IDX * HEAD_DIM;
    
    float thread_sum = 0.0f;
    for (int i = tid; i < HEAD_DIM; i += blockDim.x) {
        thread_sum += d_output[base_hbm_offset + i] * output[base_hbm_offset + i];
    }
    
    shmm[tid] = thread_sum;
    __syncthreads();
    
    // reduction
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shmm[tid] += shmm[tid + stride];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        D[BATCH_IDX * num_heads * seq_len + HEAD_IDX * seq_len + SEQ_IDX] = shmm[0];
    }
}

template<int HEAD_DIM>
void launch_backward(const Tensor& grad_q, const Tensor& grad_k, const Tensor& grad_v,
                     const Tensor& grad, const Tensor& q, const Tensor& k, const Tensor& v,
                     const Tensor& out, const Tensor& logsumexp, bool causal,
                     StreamHandle stream) {
  constexpr int BLOCK_SIZE_C = 32;
  constexpr int BLOCK_SIZE_R = 32;
  constexpr int kThreads = 256;
  constexpr std::size_t kSharedBytes = sizeof(shm_t<BLOCK_SIZE_R, BLOCK_SIZE_C, HEAD_DIM>);
  const int batch_size = static_cast<int>(q.size(0));
  const int num_heads = static_cast<int>(q.size(1));
  const int seq_len = static_cast<int>(q.size(2));

  const std::int64_t rows = q.size(0) * q.size(1) * q.size(2);
  FG_CHECK(rows <= kMaxBlocks, "scaled_dot_product_attention backward: too many rows, got ",
           describe(q));
  const Tensor D = empty({rows}, q.options());
  D_computation_reduction_kernel<HEAD_DIM>
      <<<static_cast<std::uint32_t>(rows), HEAD_DIM, sizeof(float) * HEAD_DIM, stream>>>(
          grad.data_ptr(), out.data_ptr(), batch_size, num_heads, seq_len, D.data_ptr());
  FG_CUDA_KERNEL_CHECK();

  grad_q.fill_(0.0);  // accumulated with atomics
  const std::int64_t blocks =
      q.size(0) * q.size(1) * ((q.size(2) + BLOCK_SIZE_C - 1) / BLOCK_SIZE_C);
  flash_attention2_backward_kernel<BLOCK_SIZE_R, BLOCK_SIZE_C, HEAD_DIM>
      <<<static_cast<std::uint32_t>(blocks), kThreads, kSharedBytes, stream>>>(
          q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), grad.data_ptr(),
          logsumexp.data_ptr(), D.data_ptr(), grad_q.data_ptr(), grad_k.data_ptr(),
          grad_v.data_ptr(), batch_size, num_heads, seq_len, causal);
  FG_CUDA_KERNEL_CHECK();
}

}  // namespace

void flash_attention_backward(const Tensor& grad_q, const Tensor& grad_k, const Tensor& grad_v,
                              const Tensor& grad, const Tensor& q, const Tensor& k,
                              const Tensor& v, const Tensor& out, const Tensor& logsumexp,
                              bool causal, StreamHandle stream) {
  if (q.numel() == 0) return;
  DeviceGuard guard(q.device().index());
  if (q.size(3) == 32) {
    launch_backward<32>(grad_q, grad_k, grad_v, grad, q, k, v, out, logsumexp, causal, stream);
  } else {
    launch_backward<64>(grad_q, grad_k, grad_v, grad, q, k, v, out, logsumexp, causal, stream);
  }
}

}  // namespace flashgrad::cuda::detail
