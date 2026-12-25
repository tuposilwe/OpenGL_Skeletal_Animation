// Tests for texture compression and its cache, which need no GPU.

#include "assets/CompressedImage.h"
#include "assets/Image.h"
#include "assets/TextureCache.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

using namespace skele;

namespace {

int failures = 0;

#define CHECK(condition)                                                              \
    do {                                                                              \
        if (!(condition)) {                                                           \
            std::cerr << __FILE__ << ':' << __LINE__ << ": " << #condition << '\n';   \
            ++failures;                                                               \
        }                                                                             \
    } while (false)

using Pixel = std::array<int, 4>;

// Decodes mode 6, following the BC7 specification, separately from the encoder.
std::array<Pixel, 16> decodeBlock(const unsigned char* bytes) {
    int position = 0;
    const auto read = [&](int count) {
        int value = 0;
        for (int i = 0; i < count; ++i, ++position) value |= ((bytes[position / 8] >> (position % 8)) & 1) << i;
        return value;
    };
    CHECK(read(7) == 64);
    std::array<Pixel, 2> ends{};
    for (int channel = 0; channel < 4; ++channel) {
        for (Pixel& end : ends) end[channel] = read(7);
    }
    for (Pixel& end : ends) {
        const int lowBit = read(1);
        for (int& value : end) value = value * 2 + lowBit;
    }
    constexpr int weights[] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};
    std::array<Pixel, 16> pixels{};
    for (int i = 0; i < 16; ++i) {
        const int weight = weights[read(i == 0 ? 3 : 4)];
        for (int c = 0; c < 4; ++c) pixels[i][c] = ((64 - weight) * ends[0][c] + weight * ends[1][c] + 32) >> 6;
    }
    CHECK(position == 128);
    return pixels;
}

Image makeImage(int width, int height, const std::function<Pixel(int, int)>& color) {
    std::vector<unsigned char> rgba;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            for (const int value : color(x, y)) rgba.push_back(static_cast<unsigned char>(value));
        }
    }
    return Image::fromPixels(width, height, rgba.data());
}

// The largest difference of any channel in the full-size level.
int largestError(const Image& image, const CompressedImage& compressed) {
    int largest = 0;
    const int columns = (image.width() + 3) / 4;
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            const auto block = decodeBlock(&compressed.blocks[(y / 4 * columns + x / 4) * 16]);
            for (int c = 0; c < 4; ++c) {
                const int original = image.pixels()[(y * image.width() + x) * 4 + c];
                largest = std::max(largest, std::abs(block[y % 4 * 4 + x % 4][c] - original));
            }
        }
    }
    return largest;
}

void testSizes() {
    CompressedImage image;
    image.width = 256;
    image.height = 128;
    CHECK(image.mipLevels() == 9);
    CHECK(image.levelBytes(0) == 256 * 128); // one byte per pixel
    CHECK(image.levelWidth(8) == 1 && image.levelHeight(8) == 1);
    CHECK(image.levelBytes(8) == 16); // never less than a block
}

void testColors() {
    const Image solid = makeImage(8, 8, [](int, int) { return Pixel{179, 128, 77, 255}; });
    CHECK(largestError(solid, compress(solid)) <= 1);

    const Image blackAndWhite = makeImage(8, 8, [](int x, int y) {
        const int value = (x + y) % 2 ? 255 : 0;
        return Pixel{value, value, value, 255};
    });
    CHECK(largestError(blackAndWhite, compress(blackAndWhite)) <= 1);

    const Image gradient = makeImage(32, 32, [](int x, int y) { return Pixel{x * 8, x * 4, 255 - x * 8, 255 - y}; });
    CHECK(largestError(gradient, compress(gradient)) <= 6);

    const Image cutout = makeImage(8, 8, [](int x, int) { return Pixel{200, 100, 50, x % 4 < 2 ? 0 : 255}; });
    CHECK(largestError(cutout, compress(cutout)) <= 1);
}

void testOddSize() {
    const Image image = makeImage(7, 5, [](int x, int) { return Pixel{x * 20, x * 20, x * 20, 255}; });
    const CompressedImage compressed = compress(image);
    CHECK(compressed.mipLevels() == 3);
    CHECK(compressed.blocks.size() == (4 + 1 + 1) * 16);
    CHECK(largestError(image, compressed) <= 4);
}

void testMipmaps() {
    // Black and white average to gray.
    const Image image = makeImage(8, 8, [](int x, int) {
        const int value = x % 2 ? 255 : 0;
        return Pixel{value, value, value, 255};
    });
    const CompressedImage compressed = compress(image);
    for (const Pixel& pixel : decodeBlock(&compressed.blocks[compressed.levelBytes(0)])) {
        CHECK(std::abs(pixel[0] - 128) <= 1);
    }
}

void testCache() {
    namespace fs = std::filesystem;
    const fs::path directory = fs::current_path() / "texture_cache_test";
    fs::remove_all(directory);

    // A PPM file with 2x2 pixels, a format that stb_image reads.
    const std::string text = std::string("P6 2 2 255\n") + "abcdefghijkl";
    const std::vector<unsigned char> file(text.begin(), text.end());

    TextureCache first(directory);
    const CompressedImage original = first.load(file);
    CHECK(original.width == 2 && original.height == 2);
    CHECK(first.compressedCount() == 1);

    TextureCache second(directory);
    CHECK(second.load(file).blocks == original.blocks);
    CHECK(second.compressedCount() == 0);

    // A damaged file is replaced.
    for (const auto& entry : fs::directory_iterator(directory)) fs::resize_file(entry.path(), 20);
    TextureCache third(directory);
    CHECK(third.load(file).blocks == original.blocks);
    CHECK(third.compressedCount() == 1);
    CHECK(std::distance(fs::directory_iterator(directory), fs::directory_iterator()) == 1);

    const std::vector<unsigned char> garbage{1, 2, 3};
    CHECK(!third.load(garbage));

    fs::remove_all(directory);
}

} // namespace

int main() {
    testSizes();
    testColors();
    testOddSize();
    testMipmaps();
    testCache();
    if (failures == 0) std::cout << "All texture tests passed\n";
    return failures == 0 ? 0 : 1;
}
