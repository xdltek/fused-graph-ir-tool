#include "tool.h"
#include <png.h>
#include <cstdio>
#include <jpeglib.h>
#include <unistd.h>
#include <iostream>
using namespace fgt;
int main() {
    auto dir=fs::temp_directory_path()/("fgt-image-test-"+std::to_string(getpid()));fs::create_directories(dir);
    try {
        png_image png{};png.version=PNG_IMAGE_VERSION;png.width=2;png.height=2;png.format=PNG_FORMAT_RGB;
        const unsigned char rgb[]={255,0,0, 0,255,0, 0,0,255, 12,34,56};
        auto file=dir/"colors.png";
        require(png_image_write_to_file(&png,file.c_str(),0,rgb,0,nullptr)!=0,"test","PNG fixture write");
        auto image=readImage(file);
        require(image.width==2&&image.height==2&&image.rgb==std::vector<unsigned char>({255,0,0,12, 0,255,0,34, 0,0,255,56}),"test","PNG planar RGB channel order");
        auto jpeg=dir/"color.jpeg";FILE* output=fopen(jpeg.c_str(),"wb");
        jpeg_compress_struct encoder{};jpeg_error_mgr error{};encoder.err=jpeg_std_error(&error);
        jpeg_create_compress(&encoder);jpeg_stdio_dest(&encoder,output);encoder.image_width=2;encoder.image_height=2;encoder.input_components=3;encoder.in_color_space=JCS_RGB;
        jpeg_set_defaults(&encoder);jpeg_set_quality(&encoder,100,TRUE);jpeg_start_compress(&encoder,TRUE);
        unsigned char row[]={80,120,160,80,120,160};
        while(encoder.next_scanline<encoder.image_height) {JSAMPROW rows=row;jpeg_write_scanlines(&encoder,&rows,1);}
        jpeg_finish_compress(&encoder);jpeg_destroy_compress(&encoder);fclose(output);
        image=readImage(jpeg);require(image.width==2&&image.height==2,"test","JPEG dimensions");
        for(size_t c=0;c<3;++c)for(size_t i=0;i<4;++i)require(std::abs(int(image.rgb[c*4+i])-int(row[c]))<=3,"test","JPEG RGB decoding");
        for(auto data:{std::vector<unsigned char>{0,1,2},std::vector<unsigned char>{0xff,0xd8,0,0}}) {
            writeBytes(dir/"bad.jpg",data);bool rejected=false;try{readImage(dir/"bad.jpg");}catch(const Error&){rejected=true;}
            require(rejected,"test","Invalid/truncated image accepted");
        }
        require(isImagePath("x.PNG")&&isImagePath("x.JPEG")&&!isImagePath("x.bin"),"test","Image suffix detection");
        fs::remove_all(dir);std::cout<<"PNG/JPEG decode, RGB planar layout and invalid image tests passed\n";return 0;
    } catch(const std::exception& error) {fs::remove_all(dir);std::cerr<<error.what()<<'\n';return 1;}
}
