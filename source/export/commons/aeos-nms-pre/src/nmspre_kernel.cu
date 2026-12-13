#include "nmspre_kernel.cuh"
#include <__clang_cuda_builtin_vars.h>
#include <rpp_drv_api.h>
#include <rpp_math.h>
#include <algorithm>

__global__ void nms_arrange_trans_dw(const uint32_t* input, uint32_t* out, int width, int height, int start)
{
    int i   = blockIdx.x * blockDim.x + threadIdx.x;
    int j   = blockIdx.y * blockDim.y + threadIdx.y;
    int idx0 = i * width + j + start;
    int idx1 = j + i * height;
    out[idx1] = input[idx0];
}

__global__ void nms_arrange_trans_dw_t(const uint32_t* input, uint32_t* out, int width, int height, int start)
{
    int i   = blockIdx.x * blockDim.x + threadIdx.x;
    int j   = blockIdx.y * blockDim.y + threadIdx.y;
    int idx0 = i + (j + start) * width;
    int idx1 = j + i * height;
    out[idx1] = input[idx0];
}

__device__ inline uint32_t load_bf16_as_float_bits(const uint16_t* input, int index)
{
    const uint32_t packed = reinterpret_cast<const uint32_t*>(input)[index >> 1];
    const uint32_t bf16 = (index & 1) == 0 ? (packed & 0xffffU) : (packed >> 16);
    return bf16 << 16;
}

__global__ void nms_arrange_trans_bf16(const uint16_t* input, uint32_t* out, int width, int height, int start)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int idx0 = i * width + j + start;
    int idx1 = j + i * height;
    out[idx1] = load_bf16_as_float_bits(input, idx0);
}

__global__ void nms_arrange_trans_bf16_t(const uint16_t* input, uint32_t* out, int width, int height, int start)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int idx0 = i + (j + start) * width;
    int idx1 = j + i * height;
    out[idx1] = load_bf16_as_float_bits(input, idx0);
}

__global__ void nms_arrange_trans_bf16_pairs(const uint32_t* input, uint32_t* out,
                                           int width, int height, int start)
{
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int channel = blockIdx.y;
    // Each packed read supplies two adjacent boxes of the same channel.
    // This avoids loading the same word twice and selecting a half per lane.
    const uint32_t packed = input[pair + (channel + start) * (width / 2)];
    const int output = pair * 2 * height + channel;
    out[output] = packed << 16;
    out[output + height] = packed & 0xffff0000U;
}

void RearrangeMatrix(rtStream_t stream, const void* input, int width, int height, bool transpose, int tpye_size, float obj_threshold, float nms_threshold, int max_class, void *out_0, void *out_1)
{
    const int max_thread_number = 8191;
    int thread_x = width;//85
    int thread_y = height;//25200
    if(transpose)
    {
        thread_x = height;
        thread_y = width;
    }
    int front_size = 4;
    int back_size = thread_x - 4;


    if(transpose)
    {
        dim3 threadsPerBlock_t(thread_y/24,  1, 1);
        dim3 blocksPerGrid_t(24, front_size, 1);
        nms_arrange_trans_dw_t<<<blocksPerGrid_t, threadsPerBlock_t, 0, stream>>>((const uint32_t*)input, (uint32_t*)out_0, width, front_size, 0);
        dim3 threadsPerBlock1_t(thread_y/24,  1, 1);
        dim3 blocksPerGrid1_t(24, back_size, 1);
        nms_arrange_trans_dw_t<<<blocksPerGrid1_t, threadsPerBlock1_t, 0, stream>>>((const uint32_t*)input, (uint32_t*)out_1, width, back_size, front_size);
    }
    else{
        dim3 threadsPerBlock(thread_y/4,  1, 1);
        dim3 blocksPerGrid(4, front_size, 1);
        nms_arrange_trans_dw<<<blocksPerGrid, threadsPerBlock, 0, stream>>>((const uint32_t*)input, (uint32_t*)out_0, width, front_size, 0);
        dim3 threadsPerBlock1(thread_y/4,  1, 1);
        dim3 blocksPerGrid1(4, back_size, 1);
        nms_arrange_trans_dw<<<blocksPerGrid1, threadsPerBlock1, 0, stream>>>((const uint32_t*)input, (uint32_t*)out_1, width, back_size, front_size);
    }
}

void RearrangeMatrixBF16(rtStream_t stream, const void* input, int width, int height, bool transpose,
                         void *out_0, void *out_1)
{
    int thread_x = width;
    int thread_y = height;
    if (transpose)
    {
        thread_x = height;
        thread_y = width;
    }
    const int front_size = 4;
    const int back_size = thread_x - front_size;
    if (transpose)
    {
        // Pair processing uses the original 24 tiles without a partial pair.
        // Keep at least one 64-element group per tile; small shapes retain
        // the existing element-wise launch.
        if (thread_y >= 48 * 64 && thread_y % 48 == 0 && thread_y / 48 <= 8191)
        {
            dim3 threads(thread_y / 48, 1, 1);
            nms_arrange_trans_bf16_pairs<<<dim3(24, front_size, 1), threads, 0, stream>>>(
                static_cast<const uint32_t*>(input), static_cast<uint32_t*>(out_0), width, front_size, 0);
            nms_arrange_trans_bf16_pairs<<<dim3(24, back_size, 1), threads, 0, stream>>>(
                static_cast<const uint32_t*>(input), static_cast<uint32_t*>(out_1), width, back_size, front_size);
            return;
        }
        dim3 threads(thread_y / 24, 1, 1);
        nms_arrange_trans_bf16_t<<<dim3(24, front_size, 1), threads, 0, stream>>>(
            static_cast<const uint16_t*>(input), static_cast<uint32_t*>(out_0), width, front_size, 0);
        nms_arrange_trans_bf16_t<<<dim3(24, back_size, 1), threads, 0, stream>>>(
            static_cast<const uint16_t*>(input), static_cast<uint32_t*>(out_1), width, back_size, front_size);
    }
    else
    {
        dim3 threads(thread_y / 4, 1, 1);
        nms_arrange_trans_bf16<<<dim3(4, front_size, 1), threads, 0, stream>>>(
            static_cast<const uint16_t*>(input), static_cast<uint32_t*>(out_0), width, front_size, 0);
        nms_arrange_trans_bf16<<<dim3(4, back_size, 1), threads, 0, stream>>>(
            static_cast<const uint16_t*>(input), static_cast<uint32_t*>(out_1), width, back_size, front_size);
    }
}
