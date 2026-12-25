#version 460

layout (location = 0) in vec3 aPosition;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aTexCoords;
layout (location = 3) in ivec4 aBones;   // -1 marks an unused slot
layout (location = 4) in vec4 aWeights;
layout (location = 5) in vec3 aTangent;
layout (location = 6) in vec3 aBitangent;

const int MAX_BONES = 100; // must match kMaxBones in src/animation/Skeleton.h

layout (set = 0, binding = 0) uniform Frame {
    mat4 viewProjection;
    vec4 viewPosition;
    mat4 bones[MAX_BONES];
} uFrame;

layout (push_constant) uniform Object {
    mat4 transform;
} uObject;

layout (location = 0) out vec3 vWorldPos;
layout (location = 1) out vec2 vTexCoords;
layout (location = 2) out mat3 vTangentToWorld; // uses locations 2 to 4

mat4 skinMatrix()
{
    if (aBones[0] < 0) return mat4(1.0); // not attached to any bone

    mat4 skin = mat4(0.0);
    for (int i = 0; i < 4; ++i) {
        if (aBones[i] >= 0) skin += uFrame.bones[aBones[i]] * aWeights[i];
    }
    return skin;
}

void main()
{
    mat4 world = uObject.transform * skinMatrix();
    vec4 worldPos = world * vec4(aPosition, 1.0);

    // Directions follow the pose too, so lighting moves with the body.
    mat3 rotation = mat3(world);
    vTangentToWorld = mat3(normalize(rotation * aTangent),
                           normalize(rotation * aBitangent),
                           normalize(rotation * aNormal));
    vWorldPos = worldPos.xyz;
    vTexCoords = aTexCoords;
    gl_Position = uFrame.viewProjection * worldPos;
}
