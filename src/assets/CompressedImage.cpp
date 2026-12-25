#include "assets/CompressedImage.h"

#include "assets/Image.h"

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>

namespace skele {

namespace {

// BC7 has 8 block modes. Only mode 6 is used here: it stores two RGBA colors
// per block, and for every pixel one of 16 steps between them.
constexpr int kPixels = 16;
constexpr int kSteps = 16;
constexpr std::array<int, kSteps> kWeights{0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};

using BlockPixels = std::array<glm::vec4, kPixels>; // values from 0 to 255

struct Mode6Block {
    std::array<glm::ivec4, 2> colors{}; // 7 bits per channel
    std::array<int, 2> lowBits{};       // the 8th bit, shared by the color's channels
    std::array<int, kPixels> steps{};
    float error = std::numeric_limits<float>::max();

    glm::ivec4 color(int end) const { return colors[end] * 2 + lowBits[end]; }
};

// Rounds a color to what a block can store, with the better of the two low bits.
void quantize(const glm::vec4& color, glm::ivec4& stored, int& lowBit) {
    float bestError = std::numeric_limits<float>::max();
    for (int bit = 0; bit < 2; ++bit) {
        const glm::ivec4 candidate(
            glm::clamp(glm::floor((color - static_cast<float>(bit)) * 0.5f + 0.5f), 0.0f, 127.0f));
        const glm::vec4 difference = glm::vec4(candidate * 2 + bit) - color;
        const float error = glm::dot(difference, difference);
        if (error < bestError) {
            bestError = error;
            stored = candidate;
            lowBit = bit;
        }
    }
}

// Stores the two colors and gives every pixel the closest step between them.
Mode6Block fitSteps(const BlockPixels& pixels, const glm::vec4& first, const glm::vec4& second) {
    Mode6Block block;
    quantize(first, block.colors[0], block.lowBits[0]);
    quantize(second, block.colors[1], block.lowBits[1]);

    std::array<glm::vec4, kSteps> palette;
    for (int i = 0; i < kSteps; ++i) {
        palette[i] = glm::vec4((block.color(0) * (64 - kWeights[i]) + block.color(1) * kWeights[i] + 32) / 64);
    }

    block.error = 0.0f;
    for (int i = 0; i < kPixels; ++i) {
        float best = std::numeric_limits<float>::max();
        for (int step = 0; step < kSteps; ++step) {
            const glm::vec4 difference = palette[step] - pixels[i];
            const float error = glm::dot(difference, difference);
            if (error < best) {
                best = error;
                block.steps[i] = step;
            }
        }
        block.error += best;
    }
    return block;
}

// The direction in which the colors vary most, found by power iteration.
glm::vec4 mainDirection(const BlockPixels& pixels, const glm::vec4& mean) {
    glm::mat4 covariance(0.0f);
    for (const glm::vec4& pixel : pixels) covariance += glm::outerProduct(pixel - mean, pixel - mean);

    // Start from the channel that varies most, which cannot be perpendicular.
    int widest = 0;
    for (int i = 1; i < 4; ++i) {
        if (covariance[i][i] > covariance[widest][widest]) widest = i;
    }
    glm::vec4 direction = covariance[widest];
    for (int i = 0; i < 8; ++i) {
        const float length = glm::length(direction);
        if (length < 1e-6f) return glm::vec4(0.0f); // all pixels are equal
        direction = covariance * (direction / length);
    }
    const float length = glm::length(direction);
    return length < 1e-6f ? glm::vec4(0.0f) : direction / length;
}

// Finds the two colors that suit the chosen steps best (least squares).
bool refineColors(const BlockPixels& pixels, const Mode6Block& block, glm::vec4& first, glm::vec4& second) {
    float aa = 0.0f, ab = 0.0f, bb = 0.0f;
    glm::vec4 a(0.0f), b(0.0f);
    for (int i = 0; i < kPixels; ++i) {
        const float weight = static_cast<float>(kWeights[block.steps[i]]) / 64.0f;
        aa += (1.0f - weight) * (1.0f - weight);
        ab += (1.0f - weight) * weight;
        bb += weight * weight;
        a += pixels[i] * (1.0f - weight);
        b += pixels[i] * weight;
    }
    const float determinant = aa * bb - ab * ab;
    if (std::abs(determinant) < 1e-4f) return false;
    first = glm::clamp((a * bb - b * ab) / determinant, 0.0f, 255.0f);
    second = glm::clamp((b * aa - a * ab) / determinant, 0.0f, 255.0f);
    return true;
}

// Appends values to a block, lowest bit first.
class BitWriter {
public:
    explicit BitWriter(unsigned char* bytes) : m_bytes(bytes) {}

    void write(int value, int bitCount) {
        for (int i = 0; i < bitCount; ++i, ++m_position) {
            m_bytes[m_position / 8] |= static_cast<unsigned char>(((value >> i) & 1) << (m_position % 8));
        }
    }

private:
    unsigned char* m_bytes;
    int m_position = 0;
};

// `output` must be zeroed.
void writeBlock(Mode6Block block, unsigned char* output) {
    // The first pixel's step has only 3 bits, so it must be in the lower half.
    if (block.steps[0] >= kSteps / 2) {
        std::swap(block.colors[0], block.colors[1]);
        std::swap(block.lowBits[0], block.lowBits[1]);
        for (int& step : block.steps) step = kSteps - 1 - step;
    }

    BitWriter bits(output);
    bits.write(1 << 6, 7); // mode 6
    for (int channel = 0; channel < 4; ++channel) {
        for (const glm::ivec4& color : block.colors) bits.write(color[channel], 7);
    }
    for (const int bit : block.lowBits) bits.write(bit, 1);
    for (int i = 0; i < kPixels; ++i) bits.write(block.steps[i], i == 0 ? 3 : 4);
}

void compressBlock(const BlockPixels& pixels, unsigned char* output) {
    glm::vec4 mean(0.0f);
    for (const glm::vec4& pixel : pixels) mean += pixel / static_cast<float>(kPixels);

    const glm::vec4 direction = mainDirection(pixels, mean);
    float lowest = 0.0f, highest = 0.0f;
    for (const glm::vec4& pixel : pixels) {
        const float position = glm::dot(pixel - mean, direction);
        lowest = std::min(lowest, position);
        highest = std::max(highest, position);
    }
    glm::vec4 first = glm::clamp(mean + direction * lowest, 0.0f, 255.0f);
    glm::vec4 second = glm::clamp(mean + direction * highest, 0.0f, 255.0f);

    Mode6Block best = fitSteps(pixels, first, second);
    for (int i = 0; i < 2 && refineColors(pixels, best, first, second); ++i) {
        const Mode6Block refined = fitSteps(pixels, first, second);
        if (refined.error >= best.error) break;
        best = refined;
    }
    writeBlock(best, output);
}

// Averages 2x2 pixels into one.
std::vector<unsigned char> halve(const std::vector<unsigned char>& pixels, uint32_t width, uint32_t height) {
    const uint32_t halfWidth = std::max(width / 2, 1u);
    const uint32_t halfHeight = std::max(height / 2, 1u);
    std::vector<unsigned char> result(std::size_t(halfWidth) * halfHeight * Image::kBytesPerPixel);
    for (uint32_t y = 0; y < halfHeight; ++y) {
        const std::size_t row0 = std::size_t(y * 2) * width;
        const std::size_t row1 = std::size_t(std::min(y * 2 + 1, height - 1)) * width;
        for (uint32_t x = 0; x < halfWidth; ++x) {
            const std::size_t x0 = x * 2;
            const std::size_t x1 = std::min(x * 2 + 1, width - 1);
            for (int channel = 0; channel < Image::kBytesPerPixel; ++channel) {
                const auto at = [&](std::size_t pixel) {
                    return static_cast<int>(pixels[pixel * Image::kBytesPerPixel + channel]);
                };
                result[(std::size_t(y) * halfWidth + x) * Image::kBytesPerPixel + channel] =
                    static_cast<unsigned char>((at(row0 + x0) + at(row0 + x1) + at(row1 + x0) + at(row1 + x1) + 2) / 4);
            }
        }
    }
    return result;
}

void compressLevel(const std::vector<unsigned char>& pixels, uint32_t width, uint32_t height,
                   unsigned char* output) {
    constexpr uint32_t kSize = CompressedImage::kBlockSize;
    for (uint32_t y = 0; y < height; y += kSize) {
        for (uint32_t x = 0; x < width; x += kSize) {
            BlockPixels block;
            for (uint32_t i = 0; i < kPixels; ++i) {
                // Blocks that stick out repeat the pixels at the edge.
                const std::size_t column = std::min(x + i % kSize, width - 1);
                const std::size_t row = std::min(y + i / kSize, height - 1);
                const unsigned char* pixel = &pixels[(row * width + column) * Image::kBytesPerPixel];
                block[i] = glm::vec4(pixel[0], pixel[1], pixel[2], pixel[3]);
            }
            compressBlock(block, output);
            output += CompressedImage::kBytesPerBlock;
        }
    }
}

} // namespace

uint32_t CompressedImage::mipLevels() const {
    return static_cast<uint32_t>(std::bit_width(std::max(width, height)));
}

uint32_t CompressedImage::levelWidth(uint32_t level) const {
    return std::max(width >> level, 1u);
}

uint32_t CompressedImage::levelHeight(uint32_t level) const {
    return std::max(height >> level, 1u);
}

std::size_t CompressedImage::levelBytes(uint32_t level) const {
    const std::size_t columns = (levelWidth(level) + kBlockSize - 1) / kBlockSize;
    const std::size_t rows = (levelHeight(level) + kBlockSize - 1) / kBlockSize;
    return columns * rows * kBytesPerBlock;
}

std::size_t CompressedImage::totalBytes() const {
    std::size_t total = 0;
    for (uint32_t level = 0; level < mipLevels(); ++level) total += levelBytes(level);
    return total;
}

CompressedImage compress(const Image& image) {
    CompressedImage result;
    result.width = static_cast<uint32_t>(image.width());
    result.height = static_cast<uint32_t>(image.height());
    result.blocks.resize(result.totalBytes());

    std::vector<unsigned char> pixels(image.pixels(), image.pixels() + image.sizeInBytes());
    unsigned char* output = result.blocks.data();
    for (uint32_t level = 0; level < result.mipLevels(); ++level) {
        if (level > 0) pixels = halve(pixels, result.levelWidth(level - 1), result.levelHeight(level - 1));
        compressLevel(pixels, result.levelWidth(level), result.levelHeight(level), output);
        output += result.levelBytes(level);
    }
    return result;
}

} // namespace skele
