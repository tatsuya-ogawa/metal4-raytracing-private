//
//  SubMesh.swift
//  MetalRaytracing
//
//  Created by Jaap Wijnen on 21/11/2021.
//

import MetalKit

class Submesh {
    let mtkSubmesh: MTKSubmesh
    var material: Material
    
    let normalBuffer: MTLBuffer
    let indexBuffer: MTLBuffer
    let materialBuffer: MTLBuffer
    let mask: Int32
    
    var resources: [MTLResource] {
        [normalBuffer, indexBuffer, materialBuffer]
    }
    
    init(modelName: String, mdlSubmesh: MDLSubmesh, mtkSubmesh: MTKSubmesh, normalBuffer: MTLBuffer, mask: Int32, on device: MTLDevice) {
        self.mtkSubmesh = mtkSubmesh
        self.material = Material(material: mdlSubmesh.material)
        self.normalBuffer = normalBuffer
        self.normalBuffer.label = "\(modelName) Normals"
        
        // Fix: Convert 16-bit indices to 32-bit to match Shader's `int* indices`
        let originalIndexBuffer = mtkSubmesh.indexBuffer.buffer
        let indexCount = mtkSubmesh.indexCount
        
        if mtkSubmesh.indexType == .uint16 {
            let indexLength = indexCount * MemoryLayout<UInt32>.stride
            guard let newIndexBuffer = device.makeBuffer(length: indexLength, options: .storageModeShared) else {
                fatalError("Failed to allocate 32-bit index buffer")
            }
            newIndexBuffer.label = "\(modelName) Indices (Converted 32-bit)"
            
            let sourcePtr = originalIndexBuffer.contents().advanced(by: mtkSubmesh.indexBuffer.offset).bindMemory(to: UInt16.self, capacity: indexCount)
            let destPtr = newIndexBuffer.contents().bindMemory(to: UInt32.self, capacity: indexCount)
            
            for i in 0..<indexCount {
                destPtr[i] = UInt32(sourcePtr[i])
            }
            
            self.indexBuffer = newIndexBuffer
        } else {
            self.indexBuffer = originalIndexBuffer
            self.indexBuffer.label = "\(modelName) Indices"
        }
        
        self.materialBuffer = device.makeBuffer(bytes: &self.material, length: MemoryLayout<Material>.stride, options: CommonStorageMode.options)!
        self.materialBuffer.label = "\(modelName) Material"
        self.mask = mask
    }
}

private extension Material {
    init(material: MDLMaterial?) {
        self.init()
        if let baseColor = material?.property(with: .baseColor), baseColor.type == .float3 {
            self.baseColor = baseColor.float3Value
        }else if let baseColor = material?.property(with: .baseColor), baseColor.type == .texture {
            // fallback
            self.baseColor = SIMD3<Float>(repeating:1.0)
        }
        if let emission = material?.property(with: .emission), emission.type == .float3 {
            self.emission = emission.float3Value
        }
        if let specular = material?.property(with: .specular), specular.type == .float3 {
            self.specular = specular.float3Value
        }
        if let specularExponent = material?.property(with: .specularExponent), specularExponent.type == .float3 {
            self.specularExponent = specularExponent.floatValue
        }
        if let refractionIndex = material?.property(with: .materialIndexOfRefraction), refractionIndex.type == .float {
            self.refractionIndex = refractionIndex.floatValue
        }
    }
}
