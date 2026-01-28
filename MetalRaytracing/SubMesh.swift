//
//  SubMesh.swift
//  MetalRaytracing
//
//  Created by Jaap Wijnen on 21/11/2021.
//

import Foundation
import MetalKit
import ModelIO

struct MaterialTextures {
    let baseColor: MTLTexture
    let normal: MTLTexture
    let metallic: MTLTexture
    let roughness: MTLTexture
    let ambientOcclusion: MTLTexture
    let emissive: MTLTexture
    let opacity: MTLTexture
}

class Submesh {
    let mtkSubmesh: MTKSubmesh
    var material: Material
    
    let normalBuffer: MTLBuffer
    let indexBuffer: MTLBuffer
    let materialBuffer: MTLBuffer
    let texcoordBuffer: MTLBuffer
    let materialTextures: MaterialTextures
    let mask: Int32
    
    var resources: [MTLResource] {
        [
            normalBuffer,
            indexBuffer,
            materialBuffer,
            texcoordBuffer,
            materialTextures.baseColor,
            materialTextures.normal,
            materialTextures.metallic,
            materialTextures.roughness,
            materialTextures.ambientOcclusion,
            materialTextures.emissive,
            materialTextures.opacity
        ]
    }
    
    init(modelName: String,
         mdlSubmesh: MDLSubmesh,
         mtkSubmesh: MTKSubmesh,
         normalBuffer: MTLBuffer,
         texcoordBuffer: MTLBuffer?,
         mask: Int32,
         on device: MTLDevice) {
        self.mtkSubmesh = mtkSubmesh
        self.material = Material(material: mdlSubmesh.material)
        self.normalBuffer = normalBuffer
        self.normalBuffer.label = "\(modelName) Normals"
        self.indexBuffer = mtkSubmesh.indexBuffer.buffer
        self.indexBuffer.label = "\(modelName) Indices"
        self.materialBuffer = device.makeBuffer(bytes: &self.material, length: MemoryLayout<Material>.stride, options: CommonStorageMode.options)!
        self.materialBuffer.label = "\(modelName) Material"
        if let texcoordBuffer {
            self.texcoordBuffer = texcoordBuffer
            self.texcoordBuffer.label = "\(modelName) Texcoords"
        } else {
            self.texcoordBuffer = Submesh.defaultTexcoordBuffer(for: device)
        }
        self.materialTextures = Submesh.loadMaterialTextures(from: mdlSubmesh.material, device: device)
        self.mask = mask
    }
}

private extension Submesh {
    static var defaultTexturesByDevice: [ObjectIdentifier: MaterialTextures] = [:]
    static var textureLoaderByDevice: [ObjectIdentifier: MTKTextureLoader] = [:]
    static var defaultTexcoordBufferByDevice: [ObjectIdentifier: MTLBuffer] = [:]
    
    static func textureLoader(for device: MTLDevice) -> MTKTextureLoader {
        let key = ObjectIdentifier(device)
        if let loader = textureLoaderByDevice[key] {
            return loader
        }
        let loader = MTKTextureLoader(device: device)
        textureLoaderByDevice[key] = loader
        return loader
    }
    
    static func defaultMaterialTextures(for device: MTLDevice) -> MaterialTextures {
        let key = ObjectIdentifier(device)
        if let cached = defaultTexturesByDevice[key] {
            return cached
        }
        
        guard
            let defaultBaseColor = createSolidTexture(device: device,
                                                      color: SIMD4<UInt8>(255, 255, 255, 255),
                                                      sRGB: true),
            let defaultNormal = createSolidTexture(device: device,
                                                   color: SIMD4<UInt8>(128, 128, 255, 255),
                                                   sRGB: false),
            let defaultMetallic = createSolidTexture(device: device,
                                                     color: SIMD4<UInt8>(0, 0, 0, 255),
                                                     sRGB: false),
            let defaultRoughness = createSolidTexture(device: device,
                                                      color: SIMD4<UInt8>(255, 255, 255, 255),
                                                      sRGB: false),
            let defaultAO = createSolidTexture(device: device,
                                               color: SIMD4<UInt8>(255, 255, 255, 255),
                                               sRGB: false),
            let defaultEmissive = createSolidTexture(device: device,
                                                     color: SIMD4<UInt8>(0, 0, 0, 255),
                                                     sRGB: true),
            let defaultOpacity = createSolidTexture(device: device,
                                                    color: SIMD4<UInt8>(255, 255, 255, 255),
                                                    sRGB: false)
        else {
            fatalError("Failed to create default material textures.")
        }
        
        let textures = MaterialTextures(baseColor: defaultBaseColor,
                                        normal: defaultNormal,
                                        metallic: defaultMetallic,
                                        roughness: defaultRoughness,
                                        ambientOcclusion: defaultAO,
                                        emissive: defaultEmissive,
                                        opacity: defaultOpacity)
        defaultTexturesByDevice[key] = textures
        return textures
    }
    
    static func defaultTexcoordBuffer(for device: MTLDevice) -> MTLBuffer {
        let key = ObjectIdentifier(device)
        if let cached = defaultTexcoordBufferByDevice[key] {
            return cached
        }
        var zero = SIMD2<Float>(repeating: 0)
        let buffer = device.makeBuffer(bytes: &zero,
                                       length: MemoryLayout<SIMD2<Float>>.stride,
                                       options: .storageModeShared)!
        buffer.label = "Default Texcoords"
        defaultTexcoordBufferByDevice[key] = buffer
        return buffer
    }
    
    static func loadMaterialTextures(from material: MDLMaterial?, device: MTLDevice) -> MaterialTextures {
        let defaults = defaultMaterialTextures(for: device)
        guard let material else { return defaults }
        let loader = textureLoader(for: device)
        
        let baseColor = loadTexture(from: material, semantic: .baseColor, sRGB: true, loader: loader)
        let normal = loadTexture(from: material, semantic: .tangentSpaceNormal, sRGB: false, loader: loader)
            ?? loadTexture(from: material, semantic: .objectSpaceNormal, sRGB: false, loader: loader)
        let metallic = loadTexture(from: material, semantic: .metallic, sRGB: false, loader: loader)
        let roughness = loadTexture(from: material, semantic: .roughness, sRGB: false, loader: loader)
        let ao = loadTexture(from: material, semantic: .ambientOcclusion, sRGB: false, loader: loader)
        let emissive = loadTexture(from: material, semantic: .emission, sRGB: true, loader: loader)
        var opacity = loadTexture(from: material, semantic: .opacity, sRGB: false, loader: loader)
        
        if opacity == nil,
           let opacityProp = material.property(with: .opacity),
           opacityProp.type == .float,
           opacityProp.floatValue < 1.0 {
            let alpha = UInt8(max(0, min(1, opacityProp.floatValue)) * 255.0)
            opacity = createSolidTexture(device: device,
                                         color: SIMD4<UInt8>(alpha, alpha, alpha, 255),
                                         sRGB: false)
        }
        
        return MaterialTextures(baseColor: baseColor ?? defaults.baseColor,
                                normal: normal ?? defaults.normal,
                                metallic: metallic ?? defaults.metallic,
                                roughness: roughness ?? defaults.roughness,
                                ambientOcclusion: ao ?? defaults.ambientOcclusion,
                                emissive: emissive ?? defaults.emissive,
                                opacity: opacity ?? defaults.opacity)
    }
    
    static func createSolidTexture(device: MTLDevice, color: SIMD4<UInt8>, sRGB: Bool) -> MTLTexture? {
        let pixelFormat: MTLPixelFormat = sRGB ? .rgba8Unorm_srgb : .rgba8Unorm
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: pixelFormat,
                                                                  width: 1,
                                                                  height: 1,
                                                                  mipmapped: false)
        descriptor.usage = .shaderRead
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        var pixel = color
        texture.replace(region: MTLRegionMake2D(0, 0, 1, 1),
                        mipmapLevel: 0,
                        withBytes: &pixel,
                        bytesPerRow: 4)
        return texture
    }
    
    static func loadTexture(from material: MDLMaterial,
                            semantic: MDLMaterialSemantic,
                            sRGB: Bool,
                            loader: MTKTextureLoader) -> MTLTexture? {
        guard let property = material.property(with: semantic) else { return nil }
        let options: [MTKTextureLoader.Option: Any] = [
            .textureUsage: NSNumber(value: MTLTextureUsage.shaderRead.rawValue),
            .textureStorageMode: NSNumber(value: MTLStorageMode.private.rawValue),
            .generateMipmaps: NSNumber(value: true),
            .SRGB: NSNumber(value: sRGB)
        ]
        
        if property.type == .texture, let mdlTexture = property.textureSamplerValue?.texture {
            return try? loader.newTexture(texture: mdlTexture, options: options)
        }
        if property.type == .string, let urlString = property.stringValue,
           let url = URL(string: urlString) {
            return try? loader.newTexture(URL: url, options: options)
        }
        return nil
    }
}

private extension Material {
    init(material: MDLMaterial?) {
        self.init()
        if let baseColor = material?.property(with: .baseColor), baseColor.type == .float3 {
            self.baseColor = baseColor.float3Value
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
