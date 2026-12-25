#version 330 core

layout (location = 0) in vec3 aPosition;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aTexCoords;
layout (location = 3) in ivec4 aBones;   // -1 marks an unused slot
layout (location = 4) in vec4 aWeights;
layout (location = 5) in vec3 aTangent;
layout (location = 6) in vec3 aBitangent;

const int MAX_BONES = 100; // must match kMaxBones in src/animation/Skeleton.h

uniform mat4 uProjection;
uniform mat4 uView;
uniform mat4 uModel;
uniform mat4 uBones[MAX_BONES];

out vec3 vWorldPos;
out vec2 vTexCoords;
out mat3 vTangentToWorld;

mat4 skinMatrix()
{
    if (aBones[0] < 0) return mat4(1.0); // not attached to any bone

    mat4 skin = mat4(0.0);
    for (int i = 0; i < 4; ++i) {
        if (aBones[i] >= 0) skin += uBones[aBones[i]] * aWeights[i];
    }
    return skin;
}

void main()
{
    mat4 world = uModel * skinMatrix();
    vec4 worldPos = world * vec4(aPosition, 1.0);

    // Directions follow the pose too, so lighting moves with the body.
    mat3 rotation = mat3(world);
    vTangentToWorld = mat3(normalize(rotation * aTangent),
                           normalize(rotation * aBitangent),
                           normalize(rotation * aNormal));
    vWorldPos = worldPos.xyz;
    vTexCoords = aTexCoords;
    gl_Position = uProjection * uView * worldPos;
}
