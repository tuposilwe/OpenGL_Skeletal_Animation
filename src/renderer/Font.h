#pragma once

#include "assets/Image.h"

#include <stb_truetype.h>

#include <glm/glm.hpp>

#include <array>
#include <filesystem>
#include <string_view>
#include <vector>

namespace skele {

// One corner of a letter's rectangle.
struct GlyphVertex {
    glm::vec2 position; // in pixels from the top left, Y down
    glm::vec2 texCoords;
};

// The printable ASCII letters of a TrueType font, drawn into one image.
class Font {
public:
    // Throws std::runtime_error if the file is not a usable font.
    Font(const std::filesystem::path& path, float pixelHeight);

    // White letters on a transparent background.
    const Image& atlas() const { return m_atlas; }

    // Two triangles per letter. `topLeft` is the corner of the first line; "\n"
    // starts a new one, and letters the font does not have become "?".
    std::vector<GlyphVertex> layout(std::string_view text, glm::vec2 topLeft) const;

private:
    static constexpr int kFirstLetter = ' ';
    static constexpr int kLetterCount = '~' - ' ' + 1;

    Image m_atlas;
    std::array<stbtt_packedchar, kLetterCount> m_letters{};
    float m_ascent = 0.0f; // from the top of a line to its baseline
    float m_lineHeight = 0.0f;
};

} // namespace skele
