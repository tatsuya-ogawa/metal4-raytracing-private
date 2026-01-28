#include <metal_stdlib>
using namespace metal;

#import "ShaderTypes.h"

// Kernel to perform linear blend skinning on the GPU
kernel void skinningKernel(uint vertexID [[thread_position_in_grid]],
                           constant float3 *restPositions [[buffer(BufferIndexRestPositions)]],
                           constant float3 *restNormals [[buffer(BufferIndexRestNormals)]],
                           constant ushort4 *jointIndices [[buffer(BufferIndexJointIndices)]],
                           constant float4 *jointWeights [[buffer(BufferIndexJointWeights)]],
                           constant float4x4 *jointMatrices [[buffer(BufferIndexJointMatrices)]],
                           device float3 *skinnedPositions [[buffer(BufferIndexSkinnedPositions)]],
                           device float3 *skinnedNormals [[buffer(BufferIndexSkinnedNormals)]],
                           constant uint &vertexCount [[buffer(BufferIndexUniforms)]])
{
    if (vertexID >= vertexCount) {
        return;
    }

    float3 position = restPositions[vertexID];
    float3 normal = restNormals[vertexID];
    ushort4 indices = jointIndices[vertexID];
    float4 weights = jointWeights[vertexID];
    float weightSum = weights.x + weights.y + weights.z + weights.w;
    // Normalize only if weights exceed 1.0 to avoid changing authoring that relies on < 1.0 sums.
    weights /= weightSum;

    float4 skinnedPos = float4(0.0);
    float3 skinnedNrm = float3(0.0);

    // Unroll manually for 4 weights
    for (int i = 0; i < 4; i++) {
        float weight = weights[i];
        if (weight > 0.0) {
            ushort index = indices[i];
            float4x4 mat = jointMatrices[index];
            
            skinnedPos += weight * (mat * float4(position, 1.0));
            skinnedNrm += weight * (mat * float4(normal, 0.0)).xyz;
        }
    }
    
    // Normalize normal if needed (LBS can scale normals)
    // skinnedNrm = normalize(skinnedNrm); 

    skinnedPositions[vertexID] = skinnedPos.xyz;
    skinnedNormals[vertexID] = skinnedNrm; // normalize(skinnedNrm);
}
