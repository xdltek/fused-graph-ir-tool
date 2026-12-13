#include <rpp_runtime.h>
#include <__clang_cuda_builtin_vars.h>
#include <rpp_drv_api.h>
// The RPP compiler requires an exact launch here: a per-thread bounds branch
// does not preserve the validated strided stores. Select a divisor of N so
// every launched lane is valid, including non-multiples of 24.
__global__ void seg_arrange_boxes(const uint32_t* prediction,uint32_t* boxes,int anchors) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int c=blockIdx.y;
    boxes[i*4+c]=prediction[c*anchors+i];
}
__global__ void seg_arrange_scores(const float* prediction,float* scores,int anchors,int classes,float threshold) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int c=blockIdx.y;
    const float value=prediction[(4+c)*anchors+i];
    scores[i*classes+c]=value>=threshold?value:0.f;
}
void launch_seg_nms_prepare(rtStream_t stream,const void* prediction,void* boxes,void* scores,int anchors,int classes,float threshold) {
    int threads=anchors<350?anchors:350;
    while(anchors%threads) --threads;
    const int blocks=anchors/threads;
    seg_arrange_boxes<<<dim3(blocks,4),dim3(threads),0,stream>>>(static_cast<const uint32_t*>(prediction),static_cast<uint32_t*>(boxes),anchors);
    seg_arrange_scores<<<dim3(blocks,classes),dim3(threads),0,stream>>>(static_cast<const float*>(prediction),static_cast<float*>(scores),anchors,classes,threshold);
}
