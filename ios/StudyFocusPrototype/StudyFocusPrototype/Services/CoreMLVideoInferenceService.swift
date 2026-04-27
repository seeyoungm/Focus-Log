import AVFoundation
import CoreML
import Foundation
import UIKit

enum VideoInferenceError: LocalizedError {
    case missingModel
    case unsupportedInputShape([Int])
    case invalidVideo
    case noFramesExtracted
    case noFramesProvided
    case unsupportedOutput

    var errorDescription: String? {
        switch self {
        case .missingModel:
            return "앱 번들에서 컴파일된 CoreML 모델을 찾지 못했습니다."
        case let .unsupportedInputShape(shape):
            return "지원하지 않는 모델 입력 형태입니다: \(shape)"
        case .invalidVideo:
            return "선택한 영상을 읽을 수 없습니다."
        case .noFramesExtracted:
            return "선택한 영상에서 프레임을 추출하지 못했습니다."
        case .noFramesProvided:
            return "실시간 분석에 사용할 프레임이 없습니다."
        case .unsupportedOutput:
            return "이 프로토타입에서 지원하지 않는 모델 출력 형식입니다."
        }
    }
}

struct LoadedFocusModelDescriptor {
    let model: MLModel
    let modelName: String
    let inputName: String
    let inputShape: [Int]
    let frameCount: Int
    let imageSize: Int
    let classNames: [String]
}

final class CoreMLVideoInferenceService: @unchecked Sendable {
    private let configuration = MLModelConfiguration()
    private let fallbackClassNames = ["focused", "blank"]
    private(set) var loadedModel: LoadedFocusModelDescriptor?

    func reloadModel() throws -> LoadedFocusModelDescriptor {
        let modelURL = try locateCompiledModelURL()
        let model = try MLModel(contentsOf: modelURL, configuration: configuration)
        let inputName = try resolveInputName(model: model)
        let inputShape = try resolveInputShape(model: model, inputName: inputName)
        let descriptor = LoadedFocusModelDescriptor(
            model: model,
            modelName: modelURL.deletingPathExtension().lastPathComponent,
            inputName: inputName,
            inputShape: inputShape,
            frameCount: inferFrameCount(from: inputShape),
            imageSize: inferImageSize(from: inputShape),
            classNames: fallbackClassNames
        )
        loadedModel = descriptor
        return descriptor
    }

    func currentDescriptor() throws -> LoadedFocusModelDescriptor {
        try loadedModel ?? reloadModel()
    }

    func predict(videoURL: URL) throws -> VideoInferenceReport {
        let descriptor = try currentDescriptor()
        let frames = try sampleFrames(from: videoURL, frameCount: descriptor.frameCount, imageSize: descriptor.imageSize)
        return try predict(frames: frames, descriptor: descriptor)
    }

    func predict(frames: [CGImage]) throws -> VideoInferenceReport {
        let descriptor = try currentDescriptor()
        return try predict(frames: frames, descriptor: descriptor)
    }

    private func predict(frames: [CGImage], descriptor: LoadedFocusModelDescriptor) throws -> VideoInferenceReport {
        guard !frames.isEmpty else {
            throw VideoInferenceError.noFramesProvided
        }
        let inputArray = try makeInputArray(frames: frames, descriptor: descriptor)
        let provider = try MLDictionaryFeatureProvider(dictionary: [descriptor.inputName: inputArray])
        let prediction = try descriptor.model.prediction(from: provider)
        let probabilities = try resolveProbabilities(from: prediction, classNames: descriptor.classNames)
        let blankProbability = clampedProbability(probabilities["blank"] ?? 0.0)
        let focusedProbability = clampedProbability(probabilities["focused"] ?? max(0.0, 1.0 - blankProbability))
        let predictedLabel = blankProbability >= focusedProbability ? "blank" : "focused"

        return VideoInferenceReport(
            blankProbability: blankProbability,
            focusedProbability: focusedProbability,
            predictedLabel: predictedLabel,
            sampledFrameCount: frames.count
        )
    }

    private func locateCompiledModelURL() throws -> URL {
        let modelNames = [
            "FocusLogBlankClassifier",
            "FocusLogClassifier",
            "StudyFocusBlankClassifier",
            "StudyFocusClassifier",
            "FocusBlankClassifier",
            "FocusClassifier",
        ]

        for modelName in modelNames {
            if let url = Bundle.main.url(forResource: modelName, withExtension: "mlmodelc") {
                return url
            }
            if let url = Bundle.main.url(forResource: modelName, withExtension: "mlmodelc", subdirectory: "Models") {
                return url
            }
            if let url = Bundle.main.url(forResource: modelName, withExtension: "mlpackage") {
                return try MLModel.compileModel(at: url)
            }
            if let url = Bundle.main.url(forResource: modelName, withExtension: "mlpackage", subdirectory: "Models") {
                return try MLModel.compileModel(at: url)
            }
            if let url = Bundle.main.url(forResource: modelName, withExtension: "mlmodel") {
                return try MLModel.compileModel(at: url)
            }
            if let url = Bundle.main.url(forResource: modelName, withExtension: "mlmodel", subdirectory: "Models") {
                return try MLModel.compileModel(at: url)
            }
        }

        throw VideoInferenceError.missingModel
    }

    private func resolveInputName(model: MLModel) throws -> String {
        guard let inputName = model.modelDescription.inputDescriptionsByName.keys.first else {
            throw VideoInferenceError.missingModel
        }
        return inputName
    }

    private func resolveInputShape(model: MLModel, inputName: String) throws -> [Int] {
        guard
            let constraint = model.modelDescription.inputDescriptionsByName[inputName]?.multiArrayConstraint,
            let shape = constraint.shape as? [NSNumber]
        else {
            throw VideoInferenceError.missingModel
        }
        return shape.map(\.intValue)
    }

    private func inferFrameCount(from shape: [Int]) -> Int {
        if shape.count == 5 {
            return shape[2]
        }
        if shape.count == 4 {
            return shape[1]
        }
        return 16
    }

    private func inferImageSize(from shape: [Int]) -> Int {
        if shape.count == 5 {
            return shape[3]
        }
        if shape.count == 4 {
            return shape[2]
        }
        return 112
    }

    private func sampleFrames(from videoURL: URL, frameCount: Int, imageSize: Int) throws -> [CGImage] {
        let asset = AVURLAsset(url: videoURL)
        let duration = CMTimeGetSeconds(asset.duration)
        guard duration.isFinite, duration > 0 else {
            throw VideoInferenceError.invalidVideo
        }

        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: imageSize, height: imageSize)

        var sampledFrames: [CGImage] = []
        sampledFrames.reserveCapacity(frameCount)

        for index in 0..<frameCount {
            let progress = (Double(index) + 1.0) / Double(frameCount + 1)
            let time = CMTime(seconds: duration * progress, preferredTimescale: 600)
            if let image = try? generator.copyCGImage(at: time, actualTime: nil) {
                sampledFrames.append(image)
            }
        }

        guard !sampledFrames.isEmpty else {
            throw VideoInferenceError.noFramesExtracted
        }

        while sampledFrames.count < frameCount {
            sampledFrames.append(sampledFrames.last!)
        }

        return sampledFrames
    }

    private func makeInputArray(frames: [CGImage], descriptor: LoadedFocusModelDescriptor) throws -> MLMultiArray {
        let shape = descriptor.inputShape
        let array = try MLMultiArray(shape: shape.map(NSNumber.init(value:)), dataType: .float32)
        let imageSize = descriptor.imageSize
        let frameCount = descriptor.frameCount
        let resizedFrames = frames.prefix(frameCount).map { resize(image: $0, size: imageSize) }

        switch shape.count {
        case 5 where shape == [1, 3, frameCount, imageSize, imageSize]:
            fillArrayNCTHW(array, frames: resizedFrames, imageSize: imageSize, includeBatch: true)
        case 4 where shape == [3, frameCount, imageSize, imageSize]:
            fillArrayNCTHW(array, frames: resizedFrames, imageSize: imageSize, includeBatch: false)
        default:
            throw VideoInferenceError.unsupportedInputShape(shape)
        }

        return array
    }

    private func fillArrayNCTHW(
        _ array: MLMultiArray,
        frames: [CGImage],
        imageSize: Int,
        includeBatch: Bool
    ) {
        let mean: [Float] = [0.43216, 0.394666, 0.37645]
        let std: [Float] = [0.22803, 0.22145, 0.216989]
        let frameStride = imageSize * imageSize
        let basePointer = UnsafeMutablePointer<Float32>(OpaquePointer(array.dataPointer))

        for (frameIndex, image) in frames.enumerated() {
            guard let pixels = image.dataProvider?.data, let raw = CFDataGetBytePtr(pixels) else { continue }
            for y in 0..<imageSize {
                for x in 0..<imageSize {
                    let pixelIndex = (y * image.bytesPerRow) + (x * 4)
                    let r = Float(raw[pixelIndex]) / 255.0
                    let g = Float(raw[pixelIndex + 1]) / 255.0
                    let b = Float(raw[pixelIndex + 2]) / 255.0
                    let values = [
                        (r - mean[0]) / std[0],
                        (g - mean[1]) / std[1],
                        (b - mean[2]) / std[2],
                    ]
                    let hwIndex = y * imageSize + x
                    for channel in 0..<3 {
                        let offset: Int
                        if includeBatch {
                            offset = channel * frames.count * frameStride + frameIndex * frameStride + hwIndex
                        } else {
                            offset = channel * frames.count * frameStride + frameIndex * frameStride + hwIndex
                        }
                        basePointer[offset] = values[channel]
                    }
                }
            }
        }
    }

    private func resize(image: CGImage, size: Int) -> CGImage {
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bytesPerPixel = 4
        let bytesPerRow = bytesPerPixel * size
        let bitsPerComponent = 8

        guard
            let context = CGContext(
                data: nil,
                width: size,
                height: size,
                bitsPerComponent: bitsPerComponent,
                bytesPerRow: bytesPerRow,
                space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
            )
        else {
            return image
        }

        context.interpolationQuality = .high
        context.draw(image, in: CGRect(x: 0, y: 0, width: size, height: size))
        return context.makeImage() ?? image
    }

    private func resolveProbabilities(
        from provider: MLFeatureProvider,
        classNames: [String]
    ) throws -> [String: Double] {
        for outputName in provider.featureNames {
            if let dictionary = provider.featureValue(for: outputName)?.dictionaryValue {
                var mapped: [String: Double] = [:]
                for (key, value) in dictionary {
                    if let className = className(for: key, classNames: classNames) {
                        mapped[className] = value.doubleValue
                    }
                }
                if classNames.allSatisfy({ mapped[$0] != nil }) {
                    return mapped
                }
            }
        }

        for outputName in provider.featureNames {
            if let array = provider.featureValue(for: outputName)?.multiArrayValue {
                let values = stride(from: 0, to: array.count, by: 1).map { array[$0].doubleValue }
                let probabilities = softmax(values)
                guard probabilities.count >= classNames.count else { continue }
                return Dictionary(uniqueKeysWithValues: zip(classNames, probabilities))
            }
        }

        throw VideoInferenceError.unsupportedOutput
    }

    private func softmax(_ values: [Double]) -> [Double] {
        let maxValue = values.max() ?? 0
        let exps = values.map { Foundation.exp($0 - maxValue) }
        let total = exps.reduce(0, +)
        guard total > 0 else {
            return Array(repeating: 0, count: values.count)
        }
        return exps.map { $0 / total }
    }

    private func className(for key: AnyHashable, classNames: [String]) -> String? {
        let keyString = String(describing: key)
        if classNames.contains(keyString) {
            return keyString
        }

        if let index = Int(keyString), classNames.indices.contains(index) {
            return classNames[index]
        }

        if let number = key as? NSNumber {
            let index = number.intValue
            if classNames.indices.contains(index) {
                return classNames[index]
            }
        }

        return nil
    }

    private func clampedProbability(_ value: Double) -> Double {
        min(max(value, 0.0), 1.0)
    }
}
