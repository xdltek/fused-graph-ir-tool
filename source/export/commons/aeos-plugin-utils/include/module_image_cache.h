#pragma once

#include <rpp_drv_api.h>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace aeosplugin {

// Matches the file-load limit of the supported driver.
constexpr std::size_t kMaxModuleImageBytes = 512 * 1024;

class ModuleImageError : public std::runtime_error {
public:
    ModuleImageError(RPPresult result, const std::string& message)
        : std::runtime_error(message), result(result) {}
    RPPresult result;
};

void readModuleMemory(const void* source, void* destination, std::size_t bytes);
std::vector<unsigned char> snapshotModuleImage(const void* image, std::size_t declaredBytes);
std::string cacheModuleImage(const std::vector<unsigned char>& image);

} // namespace aeosplugin
