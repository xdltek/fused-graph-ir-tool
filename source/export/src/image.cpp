#include "tool.h"
#include <png.h>
#include <cstdio>
#include <jpeglib.h>
#include <setjmp.h>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <memory>

namespace fgt {
namespace {
constexpr size_t maxImageBytes=256u*1024u*1024u;
size_t imageBytes(size_t w,size_t h) {
    require(w&&h&&w<=maxImageBytes/3&&h<=maxImageBytes/(3*w),"image","Image exceeds 256 MiB decoded RGB limit");
    return w*h*3;
}
Image planar(int w,int h,const unsigned char* pixels) {
    Image result;result.width=w;result.height=h;result.rgb.resize(imageBytes(w,h));
    size_t count=size_t(w)*h;
    for(size_t i=0;i<count;++i)for(size_t c=0;c<3;++c)result.rgb[c*count+i]=pixels[3*i+c];
    return result;
}
struct JpegError { jpeg_error_mgr api; jmp_buf jump; char message[JMSG_LENGTH_MAX]; };
void jpegFailure(j_common_ptr info) {
    auto* error=reinterpret_cast<JpegError*>(info->err);
    (*info->err->format_message)(info,error->message);
    longjmp(error->jump,1);
}
struct JpegState { jpeg_decompress_struct decoder; JpegError error; FILE* file; unsigned char* pixels; };
void releaseJpeg(JpegState* state) {
    if(state->decoder.mem)jpeg_destroy_decompress(&state->decoder);
    if(state->file)fclose(state->file);
    free(state->pixels);free(state);
}
}
bool isImagePath(const fs::path& file) {
    auto extension=file.extension().string();
    for(auto& c:extension)c=static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return extension==".jpg"||extension==".jpeg"||extension==".png";
}
Image readImage(const fs::path& file) {
    // Detect the file signature, so a corrupt/renamed file fails at the decoder.
    auto bytes=readBytes(file);
    if(bytes.size()>=8&&png_sig_cmp(bytes.data(),0,8)==0) {
        png_image image{};image.version=PNG_IMAGE_VERSION;
        std::unique_ptr<png_image,void(*)(png_image*)> guard(&image,png_image_free);
        require(png_image_begin_read_from_memory(&image,bytes.data(),bytes.size())!=0,"image","Cannot read PNG: "+file.string()+": "+image.message);
        auto count=imageBytes(image.width,image.height);
        image.format=PNG_FORMAT_RGB;std::vector<unsigned char> pixels(count);
        require(png_image_finish_read(&image,nullptr,pixels.data(),0,nullptr)!=0,"image","Cannot decode PNG: "+file.string()+": "+image.message);
        return planar(static_cast<int>(image.width),static_cast<int>(image.height),pixels.data());
    }
    require(bytes.size()>=2&&bytes[0]==0xff&&bytes[1]==0xd8,"image","Expected a JPEG or PNG image: "+file.string());
    // Heap state survives libjpeg's C longjmp without skipping C++ destructors.
    std::unique_ptr<JpegState,void(*)(JpegState*)> state(static_cast<JpegState*>(calloc(1,sizeof(JpegState))),releaseJpeg);
    require(bool(state),"image","Cannot allocate JPEG decoder");
    auto* s=state.get();s->decoder.err=jpeg_std_error(&s->error.api);s->error.api.error_exit=jpegFailure;
    if(setjmp(s->error.jump))throw Error("image","Cannot decode JPEG: "+file.string()+": "+s->error.message);
    jpeg_create_decompress(&s->decoder);
    s->file=fopen(file.c_str(),"rb");require(s->file!=nullptr,"image","Cannot open JPEG: "+file.string());
    jpeg_stdio_src(&s->decoder,s->file);jpeg_read_header(&s->decoder,TRUE);
    imageBytes(s->decoder.image_width,s->decoder.image_height);
    s->decoder.out_color_space=JCS_RGB;jpeg_start_decompress(&s->decoder);
    auto count=imageBytes(s->decoder.output_width,s->decoder.output_height);
    require(s->decoder.output_components==3,"image","JPEG must decode to RGB");
    s->pixels=static_cast<unsigned char*>(malloc(count));require(s->pixels!=nullptr,"image","Cannot allocate JPEG pixels");
    const size_t stride=size_t(s->decoder.output_width)*3;
    while(s->decoder.output_scanline<s->decoder.output_height) {
        JSAMPROW row=s->pixels+size_t(s->decoder.output_scanline)*stride;
        jpeg_read_scanlines(&s->decoder,&row,1);
    }
    const int w=static_cast<int>(s->decoder.output_width),h=static_cast<int>(s->decoder.output_height);
    jpeg_finish_decompress(&s->decoder);
    return planar(w,h,s->pixels);
}
}
