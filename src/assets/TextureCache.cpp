#include "assets/TextureCache.h"

#include "assets/Image.h"

#include <array>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>

namespace skele {

namespace fs = std::filesystem;

namespace {

// Change the version when compress() changes, so that old files are ignored.
constexpr std::array<uint32_t, 2> kSignature{0x37434253, 1}; // "SBC7", version
constexpr uint32_t kMaxSize = 16384;

struct Header {
    std::array<uint32_t, 2> signature;
    uint32_t width;
    uint32_t height;
};

// The same contents always give the same name (FNV-1a hash).
std::string fileName(std::span<const unsigned char> contents) {
    uint64_t hash = 14695981039346656037ull;
    for (const unsigned char byte : contents) hash = (hash ^ byte) * 1099511628211ull;
    std::ostringstream name;
    name << std::hex << std::setfill('0') << std::setw(16) << hash << '-' << contents.size() << ".bc7";
    return name.str();
}

// Returns an empty image if the file is missing, damaged or outdated.
CompressedImage read(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    Header header{};
    if (!file.read(reinterpret_cast<char*>(&header), sizeof(header)) || header.signature != kSignature) return {};
    if (header.width == 0 || header.height == 0 || header.width > kMaxSize || header.height > kMaxSize) return {};

    CompressedImage image;
    image.width = header.width;
    image.height = header.height;
    std::error_code error;
    if (fs::file_size(path, error) != sizeof(header) + image.totalBytes() || error) return {};
    image.blocks.resize(image.totalBytes());
    if (!file.read(reinterpret_cast<char*>(image.blocks.data()), static_cast<std::streamsize>(image.blocks.size()))) {
        return {};
    }
    return image;
}

// Failing to write only means that the texture is compressed again next time.
void write(const fs::path& path, const CompressedImage& image) {
    std::error_code error;
    fs::create_directories(path.parent_path(), error);

    // Renaming a complete file means that nobody ever reads half of one.
    fs::path temporary = path;
    temporary += "." + std::to_string(std::hash<std::thread::id>()(std::this_thread::get_id())) + ".tmp";
    bool written = false;
    {
        std::ofstream file(temporary, std::ios::binary);
        const Header header{kSignature, image.width, image.height};
        file.write(reinterpret_cast<const char*>(&header), sizeof(header));
        file.write(reinterpret_cast<const char*>(image.blocks.data()), static_cast<std::streamsize>(image.blocks.size()));
        file.close();
        written = !file.fail();
    }
    if (written) fs::rename(temporary, path, error);
    if (!written || error) fs::remove(temporary, error);
}

} // namespace

TextureCache::TextureCache(fs::path directory) : m_directory(std::move(directory)) {}

CompressedImage TextureCache::load(std::span<const unsigned char> encoded) {
    const fs::path path = m_directory / fileName(encoded);
    if (CompressedImage cached = read(path)) return cached;

    const Image image = Image::fromEncodedMemory(encoded.data(), encoded.size());
    if (!image) return {};
    CompressedImage compressed = compress(image);
    ++m_compressedCount;
    write(path, compressed);
    return compressed;
}

} // namespace skele
