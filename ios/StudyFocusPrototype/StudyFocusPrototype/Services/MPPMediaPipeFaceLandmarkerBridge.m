#import "MPPMediaPipeFaceLandmarkerBridge.h"

#import <UIKit/UIKit.h>

#import "MPPBaseOptions.h"
#import "MPPClassificationResult.h"
#import "MPPFaceLandmarker.h"
#import "MPPFaceLandmarkerOptions.h"
#import "MPPFaceLandmarkerResult.h"
#import "MPPImage.h"
#import "MPPLandmark.h"

static const NSInteger kLeftEyeIndices[] = {33, 160, 158, 133, 153, 144};
static const NSInteger kRightEyeIndices[] = {362, 385, 387, 263, 373, 380};
static const NSUInteger kEyePointCount = 6;

@interface MPPMediaPipeFaceLandmarkerBridge ()

@property(nonatomic, strong) MPPFaceLandmarker *faceLandmarker;

@end

@implementation MPPBridgeDetectionResult

- (instancetype)initWithPoints:(NSArray<NSValue *> *)points
                           ear:(NSNumber *)ear
                    smileScore:(NSNumber *)smileScore
                   jawOpenScore:(NSNumber *)jawOpenScore {
  self = [super init];
  if (self) {
    _points = [points copy];
    _ear = ear;
    _smileScore = smileScore;
    _jawOpenScore = jawOpenScore;
  }
  return self;
}

@end

@implementation MPPMediaPipeFaceLandmarkerBridge

- (instancetype)initWithModelPath:(NSString *)modelPath error:(NSError **)error {
  self = [super init];
  if (!self) {
    return nil;
  }

  MPPFaceLandmarkerOptions *options = [[MPPFaceLandmarkerOptions alloc] init];
  options.baseOptions = [[MPPBaseOptions alloc] init];
  options.baseOptions.modelAssetPath = modelPath;
  options.runningMode = MPPRunningModeVideo;
  options.numFaces = 1;
  options.minFaceDetectionConfidence = 0.5f;
  options.minFacePresenceConfidence = 0.5f;
  options.minTrackingConfidence = 0.5f;
  options.outputFaceBlendshapes = YES;

  _faceLandmarker = [[MPPFaceLandmarker alloc] initWithOptions:options error:error];
  if (!_faceLandmarker) {
    return nil;
  }

  return self;
}

- (MPPBridgeDetectionResult *)detectInCGImage:(CGImageRef)image
                                  timestampMs:(NSInteger)timestampMs
                                        error:(NSError **)error {
  UIImage *uiImage = [[UIImage alloc] initWithCGImage:image];
  MPPImage *mpImage = [[MPPImage alloc] initWithUIImage:uiImage error:error];
  if (!mpImage) {
    return [[MPPBridgeDetectionResult alloc] initWithPoints:@[] ear:nil smileScore:nil jawOpenScore:nil];
  }

  MPPFaceLandmarkerResult *result = [self.faceLandmarker detectVideoFrame:mpImage
                                                  timestampInMilliseconds:timestampMs
                                                                    error:error];
  if (!result) {
    if (error != NULL && *error != nil) {
      return [[MPPBridgeDetectionResult alloc] initWithPoints:@[] ear:nil smileScore:nil jawOpenScore:nil];
    }
    return [[MPPBridgeDetectionResult alloc] initWithPoints:@[] ear:nil smileScore:nil jawOpenScore:nil];
  }

  NSArray<MPPNormalizedLandmark *> *landmarks = result.faceLandmarks.firstObject;
  if (landmarks.count == 0) {
    return [[MPPBridgeDetectionResult alloc] initWithPoints:@[] ear:nil smileScore:nil jawOpenScore:nil];
  }

  NSMutableArray<NSValue *> *points = [NSMutableArray arrayWithCapacity:landmarks.count];
  for (MPPNormalizedLandmark *landmark in landmarks) {
    CGPoint point = CGPointMake((CGFloat)landmark.x, (CGFloat)landmark.y);
    [points addObject:[NSValue valueWithCGPoint:point]];
  }

  CGFloat leftEAR = [self eyeAspectRatioForLandmarks:landmarks indices:kLeftEyeIndices];
  CGFloat rightEAR = [self eyeAspectRatioForLandmarks:landmarks indices:kRightEyeIndices];
  NSNumber *ear = nil;
  if (leftEAR > 0.0 && rightEAR > 0.0) {
    ear = @((leftEAR + rightEAR) / 2.0);
  }

  NSSet<NSString *> *smileNames = [NSSet setWithObjects:@"mouthSmileLeft", @"mouthSmileRight", nil];
  NSNumber *smileScore = [self maxBlendshapeScoreForResult:result.faceBlendshapes
                                             categoryNames:smileNames];
  NSSet<NSString *> *jawOpenNames = [NSSet setWithObject:@"jawOpen"];
  NSNumber *jawOpenScore = [self maxBlendshapeScoreForResult:result.faceBlendshapes
                                               categoryNames:jawOpenNames];

  return [[MPPBridgeDetectionResult alloc] initWithPoints:points
                                                      ear:ear
                                               smileScore:smileScore
                                              jawOpenScore:jawOpenScore];
}

- (NSNumber *)averageBlendshapeScoreForResult:(NSArray<MPPClassifications *> *)blendshapes
                                categoryNames:(NSSet<NSString *> *)categoryNames {
  CGFloat totalScore = 0.0;
  NSUInteger matchedCount = 0;
  for (MPPClassifications *classifications in blendshapes) {
    for (MPPCategory *category in classifications.categories) {
      if (category.categoryName != nil && [categoryNames containsObject:category.categoryName]) {
        totalScore += category.score;
        matchedCount += 1;
      }
    }
  }

  if (matchedCount == 0) {
    return nil;
  }
  return @(totalScore / (CGFloat)matchedCount);
}

- (NSNumber *)maxBlendshapeScoreForResult:(NSArray<MPPClassifications *> *)blendshapes
                            categoryNames:(NSSet<NSString *> *)categoryNames {
  CGFloat maxScore = -1.0;
  for (MPPClassifications *classifications in blendshapes) {
    for (MPPCategory *category in classifications.categories) {
      if (category.categoryName != nil && [categoryNames containsObject:category.categoryName]) {
        maxScore = MAX(maxScore, category.score);
      }
    }
  }

  if (maxScore < 0.0) {
    return nil;
  }
  return @(maxScore);
}

- (CGFloat)eyeAspectRatioForLandmarks:(NSArray<MPPNormalizedLandmark *> *)landmarks
                              indices:(const NSInteger[])indices {
  if (landmarks.count <= indices[5]) {
    return 0.0;
  }

  CGPoint points[kEyePointCount];
  for (NSUInteger index = 0; index < kEyePointCount; index++) {
    MPPNormalizedLandmark *landmark = landmarks[indices[index]];
    points[index] = CGPointMake((CGFloat)landmark.x, (CGFloat)landmark.y);
  }

  CGFloat vertical1 = hypot(points[1].x - points[5].x, points[1].y - points[5].y);
  CGFloat vertical2 = hypot(points[2].x - points[4].x, points[2].y - points[4].y);
  CGFloat horizontal = hypot(points[0].x - points[3].x, points[0].y - points[3].y);
  if (horizontal <= 0.0001) {
    return 0.0;
  }

  return (vertical1 + vertical2) / (2.0 * horizontal);
}

@end
