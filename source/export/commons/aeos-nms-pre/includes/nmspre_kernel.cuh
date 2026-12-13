#pragma once
#include <rpp_runtime.h>

// void RearrangeMatrix(rtStream_t stream, const void* input, int width, int height, bool transpose,
//                 float obj_threshold, float nms_threshold, int max_class, const void *out_0, const void *out_1,const void *out_2);
void RearrangeMatrix(rtStream_t stream, const void* input, int width, int height, bool transpose, int tpye_size,
                float obj_threshold, float nms_threshold, int max_class, void *out_0, void *out_1);
void RearrangeMatrixBF16(rtStream_t stream, const void* input, int width, int height, bool transpose,
                void *out_0, void *out_1);