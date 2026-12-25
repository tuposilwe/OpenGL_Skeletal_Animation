#define STB_TRUETYPE_IMPLEMENTATION
#include "renderer/Font.h"

#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace skele {

namespace {

constexpr int kAtlasSize = 256;
constexpr int kLetterGap = 1; // keeps filtering from reaching the next letter

} // namespace

Font::Font(const std::filesystem::path& path, float pixelHeight) {
    std::ifstream file(path, std::ios::binary);
    const std::vector<unsigned char> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (data.empty() || stbtt_GetFontOffsetForIndex(data.data(), 0) < 0) {
        throw std::runtime_error("Cannot load font " + path.string());
    }

    std::vector<unsigned char> coverage(kAtlasSize * kAtlasSize);
    stbtt_pack_context packing;
    if (!stbtt_PackBegin(&packing, coverage.data(), kAtlasSize, kAtlasSize, 0, kLetterGap, nullptr)) {
        throw std::runtime_error("Cannot prepare font " + path.string());
    }
    const int packed =
        stbtt_PackFontRange(&packing, data.data(), 0, pixelHeight, kFirstLetter, kLetterCount, m_letters.data());
    stbtt_PackEnd(&packing);
    if (!packed) throw std::runtime_error("Font size is too large for the atlas: " + path.string());

    std::vector<unsigned char> rgba;
    rgba.reserve(coverage.size() * Image::kBytesPerPixel);
    for (const unsigned char alpha : coverage) rgba.insert(rgba.end(), {255, 255, 255, alpha});
    m_atlas = Image::fromPixels(kAtlasSize, kAtlasSize, rgba.data());

    float descent = 0.0f; // negative
    float lineGap = 0.0f;
    stbtt_GetScaledFontVMetrics(data.data(), 0, pixelHeight, &m_ascent, &descent, &lineGap);
    m_ascent = std::round(m_ascent);
    m_lineHeight = std::round(m_ascent - descent + lineGap);
}

std::vector<GlyphVertex> Font::layout(std::string_view text, glm::vec2 topLeft) const {
    std::vector<GlyphVertex> vertices;
    vertices.reserve(text.size() * 6);

    glm::vec2 pen(topLeft.x, topLeft.y + m_ascent);
    for (const char character : text) {
        if (character == '\n') {
            pen = glm::vec2(topLeft.x, pen.y + m_lineHeight);
            continue;
        }
        const bool known = character >= kFirstLetter && character < kFirstLetter + kLetterCount;

        // Aligned to whole pixels, so letters stay sharp.
        stbtt_aligned_quad quad;
        stbtt_GetPackedQuad(m_letters.data(), kAtlasSize, kAtlasSize, (known ? character : '?') - kFirstLetter,
                            &pen.x, &pen.y, &quad, 1);

        const GlyphVertex a{{quad.x0, quad.y0}, {quad.s0, quad.t0}};
        const GlyphVertex b{{quad.x1, quad.y0}, {quad.s1, quad.t0}};
        const GlyphVertex c{{quad.x1, quad.y1}, {quad.s1, quad.t1}};
        const GlyphVertex d{{quad.x0, quad.y1}, {quad.s0, quad.t1}};
        vertices.insert(vertices.end(), {a, b, c, a, c, d});
    }
    return vertices;
}

} // namespace skele
