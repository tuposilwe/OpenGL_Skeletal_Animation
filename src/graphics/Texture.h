#pragma once

#include "graphics/Image.h"

#include <glad/glad.h>

namespace skele {

// A mipmapped, repeating 2D texture.
class Texture {
public:
    // The image must not be empty.
    explicit Texture(const Image& image);

    // `format` describes 8-bit-per-channel source pixels, e.g. GL_RGB or GL_BGRA.
    Texture(int width, int height, GLenum format, const void* pixels);
    ~Texture();

    Texture(const Texture&) = delete;
    Texture& operator=(const Texture&) = delete;

    void bind(GLuint unit) const;

private:
    GLuint m_id = 0;
};

} // namespace skele
