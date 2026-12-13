#pragma once
#include <rpp_runtime.h>

// I420 input and UINT8 planar RGB output; widths must match.
// Separate heights preserve the decoder's 1088-row input / 1080-row output.
// Defaults to the bit-exact S16 opt kernel when its index limits permit.
// Set YUV2RGB_MODE=legacy (or int) before engine construction/first capture
// to use the original kernel; captured graphs retain the selected kernel.
void RPPYUVI420ToRGB(rtStream_t stream, const void *yuv, int yuv_width, int yuv_height, const void *rgb, int rgb_width, int rgb_height);
