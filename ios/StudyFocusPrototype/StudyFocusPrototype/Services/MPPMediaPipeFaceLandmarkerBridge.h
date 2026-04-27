#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

NS_SWIFT_NAME(MediaPipeBridgeDetectionResult)
@interface MPPBridgeDetectionResult : NSObject

@property(nonatomic, copy, readonly) NSArray<NSValue *> *points;
@property(nonatomic, strong, readonly, nullable) NSNumber *ear;
@property(nonatomic, strong, readonly, nullable) NSNumber *smileScore;
@property(nonatomic, strong, readonly, nullable) NSNumber *jawOpenScore;

- (instancetype)initWithPoints:(NSArray<NSValue *> *)points
                           ear:(nullable NSNumber *)ear
                    smileScore:(nullable NSNumber *)smileScore
                   jawOpenScore:(nullable NSNumber *)jawOpenScore NS_DESIGNATED_INITIALIZER;

- (instancetype)init NS_UNAVAILABLE;

@end

NS_SWIFT_NAME(MediaPipeFaceLandmarkerBridge)
@interface MPPMediaPipeFaceLandmarkerBridge : NSObject

- (nullable instancetype)initWithModelPath:(NSString *)modelPath
                                     error:(NSError **)error NS_SWIFT_NAME(init(modelPath:))
    NS_DESIGNATED_INITIALIZER;

- (MPPBridgeDetectionResult *)detectInCGImage:(CGImageRef)image
                                  timestampMs:(NSInteger)timestampMs
                                        error:(NSError **)error;

- (instancetype)init NS_UNAVAILABLE;

@end

NS_ASSUME_NONNULL_END
