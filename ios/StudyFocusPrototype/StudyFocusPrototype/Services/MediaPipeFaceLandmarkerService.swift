import CoreGraphics
import Foundation
import UIKit

struct MediaPipeFaceDetection {
    let points: [CGPoint]
    let boundingBox: CGRect?
    let ear: Double?
    let headDirection: String
    let gazeDirection: String
    let expression: String
    let smileScore: Double?
    let jawOpenScore: Double?
    let irisCenter: CGPoint?
}

enum MediaPipeFaceLandmarkerServiceError: LocalizedError {
    case missingModel
    case initializationFailed

    var errorDescription: String? {
        switch self {
        case .missingModel:
            return "MediaPipe 얼굴 랜드마커 모델을 찾지 못했습니다."
        case .initializationFailed:
            return "MediaPipe 얼굴 랜드마커를 초기화하지 못했습니다."
        }
    }
}

final class MediaPipeFaceLandmarkerService {
    private static let jawOpenExpressionThreshold = 0.78
    private static let smileBlendshapeThreshold = 0.025
    private static let strongSmileBlendshapeThreshold = 0.05
    private static let smileWidthThreshold = 0.20
    private static let strongSmileWidthThreshold = 0.18
    private static let smileOpenThreshold = 0.0
    private static let strongSmileOpenThreshold = 0.0
    private static let mouthOpenExpressionThreshold = 0.14

    private let bridge: MediaPipeFaceLandmarkerBridge

    init() throws {
        guard let modelPath = Bundle.main.path(forResource: "face_landmarker", ofType: "task") else {
            throw MediaPipeFaceLandmarkerServiceError.missingModel
        }

        do {
            self.bridge = try MediaPipeFaceLandmarkerBridge(modelPath: modelPath)
        } catch {
            throw MediaPipeFaceLandmarkerServiceError.initializationFailed
        }
    }

    func detect(in image: CGImage, timestampMs: Int) throws -> MediaPipeFaceDetection? {
        var error: NSError?
        let result = bridge.detect(in: image, timestampMs: timestampMs, error: &error)
        if let error {
            throw error
        }
        guard !result.points.isEmpty else {
            return nil
        }

        let points = result.points.compactMap { value -> CGPoint? in
            let point = value.cgPointValue
            guard point.x.isFinite, point.y.isFinite else {
                return nil
            }
            return CGPoint(
                x: min(max(point.x, 0.0), 1.0),
                y: min(max(point.y, 0.0), 1.0)
            )
        }

        let boundingBox = Self.makeBoundingBox(from: points)
        let irisCenter = Self.makeIrisCenter(from: points)
        let smileScore = result.smileScore?.doubleValue
        let jawOpenScore = result.jawOpenScore?.doubleValue
        return MediaPipeFaceDetection(
            points: points,
            boundingBox: boundingBox,
            ear: result.ear?.doubleValue,
            headDirection: Self.makeHeadDirection(from: points, boundingBox: boundingBox),
            gazeDirection: Self.makeGazeDirection(from: points),
            expression: Self.makeExpression(
                from: points,
                boundingBox: boundingBox,
                smileScore: smileScore,
                jawOpenScore: jawOpenScore
            ),
            smileScore: smileScore,
            jawOpenScore: jawOpenScore,
            irisCenter: irisCenter
        )
    }

    private static func makeBoundingBox(from points: [CGPoint]) -> CGRect? {
        guard !points.isEmpty else {
            return nil
        }

        let xs = points.map(\.x)
        let ys = points.map(\.y)
        guard
            let minX = xs.min(),
            let maxX = xs.max(),
            let minY = ys.min(),
            let maxY = ys.max()
        else {
            return nil
        }

        let paddingX = 0.04
        let paddingY = 0.06
        let originX = max(0.0, minX - paddingX)
        let originY = max(0.0, minY - paddingY)
        let width = min(1.0, maxX + paddingX) - originX
        let height = min(1.0, maxY + paddingY) - originY

        guard width > 0.01, height > 0.01 else {
            return nil
        }

        return CGRect(x: originX, y: originY, width: width, height: height)
    }

    private static func makeHeadDirection(from points: [CGPoint], boundingBox: CGRect?) -> String {
        guard
            let boundingBox,
            let nose = point(at: 1, in: points) ?? point(at: 4, in: points),
            let leftEye = point(at: 33, in: points),
            let rightEye = point(at: 263, in: points),
            let upperLip = point(at: 13, in: points),
            let lowerLip = point(at: 14, in: points)
        else {
            return "미검출"
        }

        let eyeCenter = midpoint(leftEye, rightEye)
        let mouthCenter = midpoint(upperLip, lowerLip)
        let yawScore = (nose.x - boundingBox.midX) / max(boundingBox.width, 0.01)
        let pitchScore = (nose.y - eyeCenter.y) / max(mouthCenter.y - eyeCenter.y, 0.01)

        if yawScore < -0.10 {
            return "왼쪽"
        }
        if yawScore > 0.10 {
            return "오른쪽"
        }
        if pitchScore > 0.72 {
            return "아래"
        }
        if pitchScore < 0.42 {
            return "위"
        }
        return "정면"
    }

    private static func makeGazeDirection(from points: [CGPoint]) -> String {
        guard
            let leftIris = averagePoint(indices: 468...472, in: points),
            let rightIris = averagePoint(indices: 473...477, in: points),
            let leftEyeOuter = point(at: 33, in: points),
            let leftEyeInner = point(at: 133, in: points),
            let rightEyeInner = point(at: 362, in: points),
            let rightEyeOuter = point(at: 263, in: points)
        else {
            return "미검출"
        }

        let leftHorizontal = normalizedPosition(leftIris.x, between: leftEyeOuter.x, and: leftEyeInner.x)
        let rightHorizontal = normalizedPosition(rightIris.x, between: rightEyeInner.x, and: rightEyeOuter.x)
        let horizontal = (leftHorizontal + rightHorizontal) / 2.0

        let leftVertical = eyeVerticalRatio(
            iris: leftIris,
            upper: averagePoint(indices: [159, 158], in: points),
            lower: averagePoint(indices: [145, 153], in: points)
        )
        let rightVertical = eyeVerticalRatio(
            iris: rightIris,
            upper: averagePoint(indices: [386, 387], in: points),
            lower: averagePoint(indices: [374, 373], in: points)
        )

        if horizontal < 0.08 {
            return "왼쪽"
        }
        if horizontal > 0.92 {
            return "오른쪽"
        }

        if let leftVertical, let rightVertical {
            let vertical = (leftVertical + rightVertical) / 2.0
            if vertical < 0.04 {
                return "위"
            }
            if vertical > 0.96 {
                return "아래"
            }
        }
        return "정면"
    }

    private static func makeExpression(
        from points: [CGPoint],
        boundingBox: CGRect?,
        smileScore: Double?,
        jawOpenScore: Double?
    ) -> String {
        guard
            let boundingBox,
            let mouthLeft = point(at: 61, in: points),
            let mouthRight = point(at: 291, in: points),
            let upperLip = point(at: 13, in: points),
            let lowerLip = point(at: 14, in: points)
        else {
            return "미검출"
        }

        let mouthWidthRatio = distance(mouthLeft, mouthRight) / max(boundingBox.width, 0.01)
        let mouthOpenRatio = distance(upperLip, lowerLip) / max(boundingBox.height, 0.01)

        if let smileScore,
           smileScore > strongSmileBlendshapeThreshold,
           mouthWidthRatio > strongSmileWidthThreshold,
           mouthOpenRatio >= strongSmileOpenThreshold {
            return "웃음"
        }

        if let smileScore,
           smileScore > smileBlendshapeThreshold,
           mouthWidthRatio > smileWidthThreshold,
           mouthOpenRatio >= smileOpenThreshold {
            return "웃음"
        }

        if let smileScore, smileScore > strongSmileBlendshapeThreshold {
            return "웃음"
        }

        if let jawOpenScore, jawOpenScore > jawOpenExpressionThreshold {
            return "입 벌림"
        }

        if mouthOpenRatio > mouthOpenExpressionThreshold {
            return "입 벌림"
        }
        return "보통"
    }

    private static func makeIrisCenter(from points: [CGPoint]) -> CGPoint? {
        let irisPoints = [
            averagePoint(indices: 468...472, in: points),
            averagePoint(indices: 473...477, in: points),
        ].compactMap { $0 }

        guard !irisPoints.isEmpty else {
            return nil
        }

        let x = irisPoints.map(\.x).reduce(0, +) / CGFloat(irisPoints.count)
        let y = irisPoints.map(\.y).reduce(0, +) / CGFloat(irisPoints.count)
        return CGPoint(x: x, y: y)
    }

    private static func point(at index: Int, in points: [CGPoint]) -> CGPoint? {
        guard points.indices.contains(index) else {
            return nil
        }
        return points[index]
    }

    private static func averagePoint(indices: ClosedRange<Int>, in points: [CGPoint]) -> CGPoint? {
        averagePoint(indices: Array(indices), in: points)
    }

    private static func averagePoint(indices: [Int], in points: [CGPoint]) -> CGPoint? {
        let selectedPoints = indices.compactMap { point(at: $0, in: points) }
        guard !selectedPoints.isEmpty else {
            return nil
        }

        let x = selectedPoints.map(\.x).reduce(0, +) / CGFloat(selectedPoints.count)
        let y = selectedPoints.map(\.y).reduce(0, +) / CGFloat(selectedPoints.count)
        return CGPoint(x: x, y: y)
    }

    private static func midpoint(_ first: CGPoint, _ second: CGPoint) -> CGPoint {
        CGPoint(x: (first.x + second.x) / 2.0, y: (first.y + second.y) / 2.0)
    }

    private static func distance(_ first: CGPoint, _ second: CGPoint) -> CGFloat {
        hypot(first.x - second.x, first.y - second.y)
    }

    private static func normalizedPosition(_ value: CGFloat, between first: CGFloat, and second: CGFloat) -> CGFloat {
        let minValue = min(first, second)
        let maxValue = max(first, second)
        return (value - minValue) / max(maxValue - minValue, 0.0001)
    }

    private static func eyeVerticalRatio(iris: CGPoint, upper: CGPoint?, lower: CGPoint?) -> CGFloat? {
        guard let upper, let lower else {
            return nil
        }
        return normalizedPosition(iris.y, between: upper.y, and: lower.y)
    }
}
