#include "engine.h"
#include <algorithm>
#include <cctype>
#include <fstream>
#include <limits>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#include <stb_image.h>

namespace ir {
Bytes readRange(const fs::path& file, uint64_t offset, uint64_t bytes, bool exact) {
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    require(in && in.tellg() >= 0, "Cannot read " + file.string());
    const uint64_t size = in.tellg();
    require(offset <= size && bytes <= size - offset && (!exact || size == bytes) &&
            bytes <= std::numeric_limits<size_t>::max(), "Unexpected size for " + file.string() +
            ", expected " + std::to_string(bytes) + " bytes at offset " + std::to_string(offset));
    Bytes data(bytes);
    in.seekg(offset);
    require(bool(in.read(reinterpret_cast<char*>(data.data()), bytes)), "Short read: " + file.string());
    return data;
}

static std::string extension(const fs::path& file) {
    auto ext = file.extension().string();
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext;
}

bool isInput(const fs::path& path) {
    const auto ext = extension(path);
    return ext == ".bin" || ext == ".raw" || ext == ".rgb" || ext == ".bgr" ||
           ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp";
}

Bytes readInput(const Desc& desc, const fs::path& graph, const fs::path& file) {
    if (file.empty()) {
        if (*desc.persistPath) {
            require(desc.persistBytes == desc.bytes, "Invalid saved input length");
            return readRange(graph.parent_path() / desc.persistPath, desc.persistOffset, desc.bytes);
        }
        const auto sample = graph.parent_path() / ("input_" + std::string(desc.name) + ".bin");
        require(fs::is_regular_file(sample), "Missing saved input. Specify --input for " + std::string(desc.name));
        return readRange(sample, 0, desc.bytes, true);
    }
    const auto ext = extension(file);
    if (ext == ".bin" || ext == ".raw") return readRange(file, 0, desc.bytes, true);
    require(isInput(file), "Unsupported input format: " + file.string());

    // The driver exposes RGB8 as opaque. Accept only unambiguous image geometries.
    const auto* dims = desc.dims;
    const bool chw = desc.dimCount == 3 && dims[0] == 3;
    const bool hwc = desc.dimCount == 3 && dims[2] == 3;
    const bool packed = desc.dimCount == 3 && dims[0] == 1 && dims[2] % 3 == 0 &&
                        std::string(desc.name) == "frame_rgb_hwc_u8";
    const auto h = hwc && !chw && !packed ? dims[0] : dims[1];
    const auto w = chw ? dims[2] : packed ? dims[2] / 3 : dims[1];
    require((chw || hwc || packed) && w && h && w <= 65536 && h <= 65536 &&
            w * h * 3 == desc.bytes && desc.bytes <= 256u * 1024 * 1024,
            "Expected an RGB8 image tensor. Supply the exact tensor as .bin instead");
    Bytes pixels;
    if (ext == ".rgb" || ext == ".bgr") {
        pixels = readRange(file, 0, desc.bytes, true);
        if (ext == ".bgr")
            for (size_t i = 0; i < pixels.size(); i += 3) std::swap(pixels[i], pixels[i + 2]);
    } else {
        int width = 0, height = 0, channels = 0;
        require(stbi_info(file.c_str(), &width, &height, &channels) && width == int(w) && height == int(h),
                "Expected a readable " + std::to_string(w) + "x" + std::to_string(h) + " image: " + file.string());
        std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> decoded(
            stbi_load(file.c_str(), &width, &height, &channels, 3), stbi_image_free);
        require(decoded && width == int(w) && height == int(h), "Image decode failed: " + file.string());
        pixels.assign(decoded.get(), decoded.get() + desc.bytes);
    }
    if (!chw) return pixels;
    Bytes planar(desc.bytes);
    for (size_t i = 0; i < w * h; ++i)
        for (size_t c = 0; c < 3; ++c) planar[c * w * h + i] = pixels[i * 3 + c];
    return planar;
}
} // namespace ir
