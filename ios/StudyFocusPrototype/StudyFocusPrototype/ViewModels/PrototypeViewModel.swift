import AVFoundation
import Foundation
import Security
import SwiftUI

@MainActor
final class PrototypeViewModel: ObservableObject {
    private static let nonFocusedAlertSoundKey = "FocusLog.nonFocusedAlertSoundEnabled"
    private static let legacyNonFocusedAlertSoundKey = "StudyFocusPrototype.nonFocusedAlertSoundEnabled"

    @Published var focusState: FocusState = .waiting
    @Published var attentionState: AttentionState = .waiting
    @Published var drowsinessState: DrowsinessState = .placeholder
    @Published var modelAvailability: ModelAvailability = .searching
    @Published var cameraState: CameraState = .checking
    @Published var blankThreshold: Double = 0.30
    @Published var blankProbability: Double?
    @Published var focusedProbability: Double?
    @Published var faceLandmarkPoints: [CGPoint] = []
    @Published var faceBoundingBox: CGRect?
    @Published var showsFaceMeshOverlay = false
    @Published var usesHeadDirectionForAttention = false
    @Published var isNonFocusedAlertSoundEnabled = {
        let defaults = UserDefaults.standard
        if defaults.object(forKey: PrototypeViewModel.nonFocusedAlertSoundKey) != nil {
            return defaults.bool(forKey: PrototypeViewModel.nonFocusedAlertSoundKey)
        }
        return defaults.object(forKey: PrototypeViewModel.legacyNonFocusedAlertSoundKey) as? Bool ?? false
    }() {
        didSet {
            UserDefaults.standard.set(isNonFocusedAlertSoundEnabled, forKey: PrototypeViewModel.nonFocusedAlertSoundKey)
            UserDefaults.standard.removeObject(forKey: PrototypeViewModel.legacyNonFocusedAlertSoundKey)
            if !isNonFocusedAlertSoundEnabled {
                nonFocusedAlertTask?.cancel()
                nonFocusedAlertPlayer.stop()
            }
        }
    }
    @Published var headDirectionText = "미검출"
    @Published var gazeDirectionText = "미검출"
    @Published var expressionText = "미검출"
    @Published var eyeMotionText = "미검출"
    @Published var sessionSamples: [StudySessionSample] = []
    @Published var dailyBehaviorLogs: [StudyDailyBehaviorLog] = []
    @Published var analysisSummary: StudyHabitAnalysisSummary = .empty
    @Published var generationResult: StudyHabitGenerationResult = .empty
    @Published var historyAnalysisSummary: StudyHistoryAnalysisSummary = .empty
    @Published var structureGenerationResult: StudyStructureGenerationResult = .empty
    @Published var historyStorageDescription = ""
    @Published var inferenceSummary = "실시간 카메라 분석을 준비하는 중입니다."
    @Published var cameraStatusMessage = "카메라 권한을 확인하는 중입니다."
    @Published var bufferedFrameSummary = "첫 프레임을 기다리는 중입니다."
    @Published var receivedFrameCount = 0
    @Published var acceptedFrameCount = 0
    @Published var actionHint = "카메라를 켜면 결과가 자동으로 갱신됩니다."
    @Published var isRunningInference = false
    @Published var isCameraRunning = false
    @Published var showDemoControls = true
    @Published var isWebcamExpanded = false
    @Published var isFocusTimerOverlayEnabled = false
    @Published var isStudyCoachPresented = false
    @Published var studyCoachMessages: [StudyCoachChatMessage] = []
    @Published var studyCoachDraft = ""
    @Published var studyCoachStatusText = "학습 구조 추천을 생성할 준비가 되었습니다."
    @Published var isStudyCoachResponding = false
    @Published var hasStoredOpenAIAPIKey = false
    @Published private(set) var displayedFocusedDuration: TimeInterval = 0
    @Published private(set) var displayedNonFocusedDuration: TimeInterval = 0
    @Published private(set) var displayedDrowsyDuration: TimeInterval = 0

    var captureSession: AVCaptureSession {
        cameraController.session
    }

    private let inferenceService = CoreMLVideoInferenceService()
    private let faceLandmarkerService = try? MediaPipeFaceLandmarkerService()
    private let habitAnalysisAI = StudyHabitAnalysisAI()
    private let habitGenerativeAI = StudyHabitGenerativeAI()
    private let historyAnalysisAI = StudyHistoryAnalysisAI()
    private let structureGenerativeAI = StudyStructureGenerativeAI()
    private let studyCoachFallbackAI = StudyCoachLocalFallbackAI()
    private let behaviorHistoryStore = StudyBehaviorHistoryStore()
    private let studyCoachKeychainStore = StudyCoachKeychainStore()
    private let openAIStudyCoachService = OpenAIStudyCoachService()
    private let cameraController = CameraCaptureController()
    private let drowsinessDetector = LiveDrowsinessDetector(earThreshold: 0.08, alertDuration: 2.6)
    private let downwardDrowsinessEarThreshold = 0.07
    private let downwardDrowsinessAlertDuration: TimeInterval = 2.0
    private let downwardDrowsinessStillDuration: TimeInterval = 1.2
    private let downwardDrowsinessEyeStillDuration: TimeInterval = 1.5
    private let nonFocusedAlertPlayer = NonFocusedAlertPlayer()
    private let inferenceQueue = DispatchQueue(label: "studyfocus.inference.queue", qos: .userInitiated)
    private let landmarkQueue = DispatchQueue(label: "studyfocus.landmark.queue", qos: .userInitiated)
    private let sessionAnalysisQueue = DispatchQueue(label: "studyfocus.session.analysis.queue", qos: .utility)
    private let historyPersistenceQueue = DispatchQueue(label: "studyfocus.history.persistence.queue", qos: .utility)
    private var frameBuffer: [CGImage] = []
    private var requiredFrameCount = 16
    private let minimumStartupFrameCount = 16
    private let maxBufferFrameCount = 24
    private let autoInferenceInterval: TimeInterval = 0.50
    private let landmarkUpdateInterval: TimeInterval = 0.50
    private let acceptedFrameInterval: TimeInterval = 0.12
    private let frameProcessingStartDelay: TimeInterval = 0.45
    private let bufferedFocusFrameSize = 112
    private let probabilitySmoothingFactor = 0.35
    private let probabilityDisplayTemperature = 1.8
    private let maxStoredSessionSamples = 300
    private let chartPageSampleCount = 60
    private let liveStatusPublishInterval: TimeInterval = 0.50
    private var nextSessionSampleIndex = 1
    private var lastAutoInferenceAt: Date = .distantPast
    private var lastLandmarkUpdateAt: Date = .distantPast
    private var lastAcceptedFrameAt: Date = .distantPast
    private var lastLiveStatusPublishedAt: Date = .distantPast
    private var isMonitorScreenActive = true
    private var hasAttemptedAutoStart = false
    private var isProcessingLandmarks = false
    private var isFrameProcessingEnabled = false
    private var rawReceivedFrameCount = 0
    private var rawAcceptedFrameCount = 0
    private var latestBufferedFrameSummary = "첫 프레임을 기다리는 중입니다."
    private var pendingFrameProcessingTask: DispatchWorkItem?
    private let requiredStableBlankPredictions = 3
    private let requiredStableFocusedPredictions = 2
    private var pendingFocusState: FocusState?
    private var pendingFocusStateCount = 0
    private let requiredStableAttentionDisruptionPredictions = 4
    private let requiredStableAttentionRecoveryPredictions = 2
    private let attentionStateHoldDuration: TimeInterval = 4.0
    private var pendingAttentionState: AttentionState?
    private var pendingAttentionStateCount = 0
    private var pendingAttentionStateStartedAt: Date?
    private let requiredStableDrowsyPredictions = 2
    private let requiredStableAlertPredictions = 2
    private var pendingDrowsinessState: DrowsinessState?
    private var pendingDrowsinessCount = 0
    private let requiredStableSmilePredictions = 1
    private let requiredStableExpressionPredictions = 2
    private let requiredExpressionReleasePredictions = 3
    private var pendingExpressionText: String?
    private var pendingExpressionCount = 0
    private var lastFaceBoxForMotion: CGRect?
    private var faceStillStartedAt: TimeInterval?
    private var faceStillDuration: TimeInterval = 0
    private let faceStillMotionTolerance = 0.035
    private let downwardFaceStillMotionTolerance = 0.085
    private var lastIrisCenter: CGPoint?
    private var eyeStillStartedAt: TimeInterval?
    private var eyeStillDuration: TimeInterval = 0
    private let eyeStillMotionTolerance = 0.0035
    private let eyeFixedDurationThreshold: TimeInterval = 3.0
    private let sustainedOffBookDurationThreshold: TimeInterval = 5.0
    private let studyCoachTypingIntervalNanos: UInt64 = 100_000
    private let studyCoachTypingChunkSize = 5
    private let maxStudyCoachConversationMessages = 12
    private let historyPersistenceDebounce: TimeInterval = 5.0
    private let periodicPersistenceIntervalNanos: UInt64 = 30_000_000_000
    private var studyCoachRequestTask: Task<Void, Never>?
    private var studyCoachTypingTask: Task<Void, Never>?
    private var periodicPersistenceTask: Task<Void, Never>?
    private var lastSessionSampleAt: Date?
    private var trackedFocusedDuration: TimeInterval = 0
    private var trackedNonFocusedDuration: TimeInterval = 0
    private var trackedDrowsyDuration: TimeInterval = 0
    private var lastTrackedDurationAt: Date?
    private var activeStudyDayKey: String?
    private let hiddenEyeSignalText = "표시 안함"
    private let durationDisplayRefreshIntervalNanos: UInt64 = 100_000_000
    private var durationDisplayTask: Task<Void, Never>?
    private var latestSessionAnalysisToken = 0
    private var latestHistoryRefreshToken = 0
    private var pendingHistoryPersistenceTask: DispatchWorkItem?
    private var nonFocusedAlertTask: Task<Void, Never>?

    init() {
        configureCameraCallbacks()
        historyStorageDescription = behaviorHistoryStore.storageDescription
        bootstrapStudyCoachAPIKeyIfNeeded()
        hasStoredOpenAIAPIKey = studyCoachKeychainStore.loadAPIKey() != nil
        loadBehaviorHistory()
        ensureStudySessionLoaded(for: Date(), forceReload: true)
        startDurationDisplayTask()
        startPeriodicPersistenceTask()
    }

    func prepareForDisplay() {
        ensureStudySessionLoaded(for: Date())
        if case .searching = modelAvailability {
            refreshModel()
        }
        cameraState = .ready
        cameraStatusMessage = "카메라 시작을 누르면 실시간 분석을 시작합니다."
        focusState = .waiting
        attentionState = .waiting
        resetAttentionTransitionState()
        refreshHistoryInsights()
        inferenceSummary = "앱이 준비되었습니다. 카메라를 시작하면 실시간 결과가 갱신됩니다."
        actionHint = "먼저 카메라 시작을 눌러주세요."
    }

    func refreshModel() {
        do {
            let descriptor = try inferenceService.reloadModel()
            requiredFrameCount = descriptor.frameCount
            modelAvailability = .ready(name: descriptor.modelName)
            focusState = isCameraRunning ? .warmingUp : .waiting
            attentionState = isCameraRunning ? .warmingUp : .waiting
            inferenceSummary = isCameraRunning
                ? "모델을 불러왔습니다. 실시간 분석이 자동으로 시작됩니다."
                : "모델을 불러왔습니다. 카메라를 켜면 실시간 분석이 자동으로 시작됩니다."
            actionHint = isCameraRunning
                ? "얼굴을 화면 안에 유지하면 결과가 자동으로 갱신됩니다."
                : "카메라가 켜지면 자동으로 분석을 시작합니다."
        } catch {
            modelAvailability = .missing
            focusState = .unavailable
            attentionState = .unavailable
            inferenceSummary = "앱 번들 안에 컴파일된 CoreML 모델이 없습니다. 모델을 넣고 다시 실행해주세요."
            actionHint = "먼저 모델을 번들에 넣은 뒤 앱을 다시 열어주세요."
        }
    }

    func startCamera() {
        if case .searching = modelAvailability {
            refreshModel()
        }
        ensureStudySessionLoaded(for: Date())
        resetLiveFrameStatus()
        isWebcamExpanded = true
        isFrameProcessingEnabled = false
        pendingFrameProcessingTask?.cancel()
        updateFrameDeliveryState()
        frameBuffer.removeAll()
        faceLandmarkPoints.removeAll()
        faceBoundingBox = nil
        resetFaceSignals()
        blankProbability = nil
        focusedProbability = nil
        focusState = .waiting
        attentionState = .waiting
        resetAttentionTransitionState()
        publishLiveFrameStatus("첫 프레임을 기다리는 중입니다.", force: true)
        inferenceSummary = "카메라를 여는 중입니다. 미리보기가 뜨면 얼굴을 화면 안에 맞춰주세요."
        actionHint = "권한 요청이 뜨면 허용하고, 화면이 보이면 자동 분석이 시작됩니다."
        lastAutoInferenceAt = .distantPast
        lastLandmarkUpdateAt = .distantPast
        lastAcceptedFrameAt = .distantPast
        isProcessingLandmarks = false
        pendingFocusState = nil
        pendingFocusStateCount = 0
        resetAttentionTransitionState()
        pendingDrowsinessState = nil
        pendingDrowsinessCount = 0
        drowsinessState = .placeholder
        drowsinessDetector.reset()
        hasAttemptedAutoStart = true
        lastTrackedDurationAt = Date()
        cameraController.requestPermissionAndStart()
    }

    func stopCamera() {
        persistAppState()
        cameraController.stopSession()
        pendingFrameProcessingTask?.cancel()
        isFrameProcessingEnabled = false
        updateFrameDeliveryState()
        isCameraRunning = false
        isRunningInference = false
        isProcessingLandmarks = false
        pendingFocusState = nil
        pendingFocusStateCount = 0
        resetAttentionTransitionState()
        pendingDrowsinessState = nil
        pendingDrowsinessCount = 0
        drowsinessState = .placeholder
        drowsinessDetector.reset()
        cameraState = .stopped
        frameBuffer.removeAll()
        faceLandmarkPoints.removeAll()
        faceBoundingBox = nil
        resetFaceSignals()
        publishLiveFrameStatus("카메라가 멈췄고 프레임이 비워졌습니다.", force: true)
        cameraStatusMessage = "카메라 세션을 중지했습니다."
        if focusState == .warmingUp {
            focusState = .waiting
        }
        attentionState = .waiting
        lastTrackedDurationAt = nil
        actionHint = "카메라 시작을 누르면 자동 분석이 다시 시작됩니다."
    }

    func persistAppState() {
        let now = Date()
        syncTrackedDurations(at: now)
        refreshTodayLogSummaryFromTrackedDurations(at: now)
        flushPendingHistoryPersistence()
    }

    var canRunInference: Bool {
        if isRunningInference {
            return false
        }
        if !isCameraRunning {
            return false
        }
        if !canStartInference(with: frameBuffer.count) {
            return false
        }
        if case .ready = modelAvailability {
            return true
        }
        return false
    }

    func runInferenceNow() {
        guard !isRunningInference else { return }
        guard isCameraRunning else {
            inferenceSummary = "먼저 카메라를 시작해주세요."
            actionHint = "카메라 시작 버튼을 먼저 눌러주세요."
            return
        }
        guard case .ready = modelAvailability else {
            focusState = .unavailable
            attentionState = .unavailable
            inferenceSummary = "모델을 사용할 수 없습니다."
            actionHint = "번들된 모델이 정상적으로 로드됐는지 확인해주세요."
            return
        }
        guard canStartInference(with: frameBuffer.count) else {
            focusState = .warmingUp
            attentionState = .warmingUp
            inferenceSummary = "아직 프레임이 충분하지 않습니다. 잠깐만 더 기다려주세요."
            actionHint = "프레임을 조금 더 모은 뒤 자동으로 분석을 시작합니다."
            return
        }

        startInference(isAutomatic: false)
    }

    func setDemoFocus(_ state: FocusState) {
        focusState = state
        setAttentionStateTracked(state == .blank ? .blank : .focused)
        switch state {
        case .focused:
            blankProbability = 0.14
            focusedProbability = 0.86
        case .blank:
            blankProbability = 0.73
            focusedProbability = 0.27
        default:
            blankProbability = nil
            focusedProbability = nil
        }
        inferenceSummary = "\(state.rawValue) 데모 상태로 바꿨습니다. 곧 실시간 카메라 결과로 다시 갱신됩니다."
        actionHint = "카메라가 켜져 있으면 결과가 자동으로 실시간 갱신됩니다."
    }

    func setDemoDrowsiness(_ state: DrowsinessState) {
        setDrowsinessStateTracked(state)
    }

    func resetDemo() {
        blankProbability = nil
        focusedProbability = nil
        setDrowsinessStateTracked(.placeholder)
        focusState = isCameraRunning ? .warmingUp : .waiting
        setAttentionStateTracked(isCameraRunning ? .warmingUp : .waiting)
        inferenceSummary = "데모 상태를 초기화했습니다."
        actionHint = isCameraRunning
            ? "얼굴을 유지하면 결과가 자동으로 갱신됩니다."
            : "카메라를 시작하면 결과가 자동으로 갱신됩니다."
    }

    func setWebcamExpanded(_ expanded: Bool) {
        isWebcamExpanded = expanded
        pendingFrameProcessingTask?.cancel()
        if !expanded {
            isFrameProcessingEnabled = false
            faceLandmarkPoints = []
            faceBoundingBox = nil
            resetFaceSignals()
            setDrowsinessStateTracked(.placeholder)
            pendingDrowsinessState = nil
            pendingDrowsinessCount = 0
            drowsinessDetector.reset()
            frameBuffer.removeAll()
        } else {
            isFrameProcessingEnabled = false
            publishLiveFrameStatus("웹캠을 여는 중입니다.", force: true)
            inferenceSummary = "실시간 화면을 준비하는 중입니다."
            scheduleFrameProcessingStartIfNeeded()
        }
        updateFrameDeliveryState()
    }

    func formatted(_ value: Double) -> String {
        String(format: "%.3f", value)
    }

    func setHeadDirectionForAttentionEnabled(_ isEnabled: Bool) {
        guard usesHeadDirectionForAttention != isEnabled else { return }
        usesHeadDirectionForAttention = isEnabled
        updateAttentionState(modelFocusState: focusState)
    }

    func setMonitorScreenActive(_ isActive: Bool) {
        guard isMonitorScreenActive != isActive else { return }
        isMonitorScreenActive = isActive

        guard isActive else { return }

        let now = Date()
        refreshDisplayedDurations(at: now)
        lastLiveStatusPublishedAt = now
        receivedFrameCount = rawReceivedFrameCount
        acceptedFrameCount = rawAcceptedFrameCount
        bufferedFrameSummary = latestBufferedFrameSummary
    }

    func presentStudyCoach() {
        isStudyCoachPresented = true
        if studyCoachMessages.isEmpty {
            requestInitialStudyCoachMessage(forceRefresh: true)
        } else if hasStoredOpenAIAPIKey {
            studyCoachStatusText = "GPT 기반 대화를 이어갈 수 있습니다."
        } else {
            studyCoachStatusText = "현재는 로컬 추천 기준으로 대화합니다."
        }
    }

    func dismissStudyCoach() {
        isStudyCoachPresented = false
    }

    func refreshStudyCoachRecommendation() {
        guard !isStudyCoachResponding else { return }
        refreshStudyHabitInsights()
        loadBehaviorHistory()
        studyCoachStatusText = "저장된 로그를 다시 읽어 추천을 새로 만드는 중입니다."
        requestInitialStudyCoachMessage(forceRefresh: true)
    }

    func saveStudyCoachAPIKey(_ rawKey: String) {
        let apiKey = rawKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !apiKey.isEmpty else {
            studyCoachStatusText = "먼저 OpenAI API 키를 입력해주세요."
            return
        }

        do {
            try studyCoachKeychainStore.saveAPIKey(apiKey)
            hasStoredOpenAIAPIKey = true
            studyCoachStatusText = "OpenAI API 키를 저장했습니다. 이제 GPT 기반 추천을 사용할 수 있습니다."
            if studyCoachMessages.isEmpty {
                requestInitialStudyCoachMessage(forceRefresh: true)
            }
        } catch {
            studyCoachStatusText = "API 키 저장에 실패했습니다. 다시 시도해주세요."
        }
    }

    func clearStudyCoachAPIKey() {
        do {
            try studyCoachKeychainStore.deleteAPIKey()
            hasStoredOpenAIAPIKey = false
            studyCoachStatusText = "저장된 OpenAI API 키를 삭제했습니다. 이제 로컬 추천만 사용합니다."
        } catch {
            studyCoachStatusText = "API 키 삭제에 실패했습니다."
        }
    }

    func sendStudyCoachDraft() {
        let question = studyCoachDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !question.isEmpty else { return }

        studyCoachDraft = ""
        studyCoachMessages.append(
            StudyCoachChatMessage(
                id: UUID(),
                role: .user,
                text: question,
                displayedText: question,
                createdAt: Date(),
                isStreaming: false
            )
        )
        requestStudyCoachReply(for: question)
    }

    var recentSessionSamples: [StudySessionSample] {
        Array(sessionSamples.suffix(24))
    }

    var recentDailyBehaviorLogs: [StudyDailyBehaviorLog] {
        dailyBehaviorLogs
    }

    func totalFocusedDuration(at date: Date = Date()) -> TimeInterval {
        trackedFocusedDuration + liveDurationContribution(at: date, when: attentionState == .focused)
    }

    func totalNonFocusedDuration(at date: Date = Date()) -> TimeInterval {
        trackedNonFocusedDuration + liveDurationContribution(
            at: date,
            when: isTrackableAttentionState(attentionState) && attentionState != .focused
        )
    }

    func totalDrowsyDuration(at date: Date = Date()) -> TimeInterval {
        trackedDrowsyDuration + liveDurationContribution(
            at: date,
            when: drowsinessState == .drowsy || attentionState == .drowsy
        )
    }

    private func startDurationDisplayTask() {
        durationDisplayTask?.cancel()
        durationDisplayTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                if self.isMonitorScreenActive || self.isFocusTimerOverlayEnabled {
                    self.refreshDisplayedDurations(at: Date())
                }
                try? await Task.sleep(nanoseconds: durationDisplayRefreshIntervalNanos)
            }
        }
    }

    private func startPeriodicPersistenceTask() {
        periodicPersistenceTask?.cancel()
        periodicPersistenceTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: periodicPersistenceIntervalNanos)
                guard let self else { return }
                if self.isCameraRunning || !self.dailyBehaviorLogs.isEmpty {
                    self.persistAppState()
                }
            }
        }
    }

    private func refreshDisplayedDurations(at date: Date) {
        displayedFocusedDuration = totalFocusedDuration(at: date)
        displayedNonFocusedDuration = totalNonFocusedDuration(at: date)
        displayedDrowsyDuration = totalDrowsyDuration(at: date)
    }

    var chartPages: [StudySessionChartPage] {
        guard !sessionSamples.isEmpty else { return [] }

        let totalPages = Int(ceil(Double(sessionSamples.count) / Double(chartPageSampleCount)))
        var pages: [StudySessionChartPage] = []

        for pageIndex in 0..<totalPages {
            let end = sessionSamples.count - (pageIndex * chartPageSampleCount)
            let start = max(0, end - chartPageSampleCount)
            guard start < end else { continue }

            pages.append(
                StudySessionChartPage(
                    id: pageIndex,
                    pageNumber: pageIndex + 1,
                    totalPages: totalPages,
                    samples: Array(sessionSamples[start..<end])
                )
            )
        }

        return pages
    }

    private func configureCameraCallbacks() {
        cameraController.onAuthorizationChange = { [weak self] status in
            guard let self else { return }
            switch status {
            case .authorized:
                self.cameraState = self.isCameraRunning ? .running : .ready
                self.cameraStatusMessage = "전면 카메라 권한이 허용되었습니다."
                self.actionHint = self.isCameraRunning
                    ? "얼굴을 화면 안에 유지하면 결과가 자동으로 갱신됩니다."
                    : "잠시 후 카메라가 자동으로 시작됩니다."
            case .notDetermined:
                self.cameraState = .checking
                self.cameraStatusMessage = "카메라 권한을 요청하는 중입니다."
                self.actionHint = "계속하려면 카메라 권한을 허용해주세요."
            case .denied, .restricted:
                self.cameraState = .denied
                self.cameraStatusMessage = "카메라 권한이 거부되었습니다. 설정에서 권한을 허용해주세요."
                self.focusState = .unavailable
                self.attentionState = .unavailable
                self.actionHint = "아이폰 설정에서 카메라 권한을 허용해주세요."
            @unknown default:
                self.cameraState = .unavailable
                self.cameraStatusMessage = "알 수 없는 카메라 권한 상태입니다."
                self.actionHint = "앱을 다시 실행한 뒤 다시 시도해주세요."
            }
        }

        cameraController.onRunningChange = { [weak self] running in
            guard let self else { return }
            self.isCameraRunning = running
            if running {
                if case .searching = self.modelAvailability {
                    self.refreshModel()
                }
                self.cameraState = .running
                self.cameraStatusMessage = "전면 카메라가 실행 중입니다."
                self.focusState = .warmingUp
                self.attentionState = .warmingUp
                self.publishLiveFrameStatus("프레임 수집을 시작했습니다.", force: true)
                self.actionHint = "얼굴을 화면 안에 유지하면 결과가 자동으로 갱신됩니다."
                self.scheduleFrameProcessingStartIfNeeded()
            } else if self.cameraState != .denied {
                self.cameraState = .stopped
                self.focusState = .waiting
                self.attentionState = .waiting
                self.actionHint = "카메라를 다시 시작하면 자동 분석이 이어집니다."
                self.isFrameProcessingEnabled = false
                self.updateFrameDeliveryState()
            }
        }

        cameraController.onErrorMessage = { [weak self] message in
            guard let self else { return }
            self.cameraState = .unavailable
            self.cameraStatusMessage = message
            self.focusState = .unavailable
            self.attentionState = .unavailable
            self.actionHint = "카메라 설정에 실패했습니다. 앱을 다시 실행하거나 기기 연결을 확인해주세요."
        }

        updateFrameDeliveryState()
    }

    private func updateFrameDeliveryState() {
        let shouldDeliverFrames = isCameraRunning && isWebcamExpanded && isFrameProcessingEnabled
        if shouldDeliverFrames {
            cameraController.onFrame = { [weak self] image in
                guard let self else { return }
                self.handleCameraFrame(image)
            }
        } else {
            cameraController.onFrame = nil
        }
    }

    private func scheduleFrameProcessingStartIfNeeded() {
        guard isWebcamExpanded, isCameraRunning else { return }
        pendingFrameProcessingTask?.cancel()
        let task = DispatchWorkItem { [weak self] in
            guard let self, self.isWebcamExpanded, self.isCameraRunning else { return }
            if case .searching = self.modelAvailability {
                self.refreshModel()
            }
            self.isFrameProcessingEnabled = true
            self.updateFrameDeliveryState()
        }
        pendingFrameProcessingTask = task
        DispatchQueue.main.asyncAfter(deadline: .now() + frameProcessingStartDelay, execute: task)
    }

    private func handleCameraFrame(_ image: CGImage) {
        rawReceivedFrameCount += 1

        guard isWebcamExpanded else {
            if !frameBuffer.isEmpty {
                frameBuffer.removeAll()
            }
            faceLandmarkPoints = []
            resetFaceSignals()
            publishLiveFrameStatus("웹캠을 펼치면 실시간 분석을 시작합니다.", force: true)
            if blankProbability == nil && focusedProbability == nil {
                inferenceSummary = "카메라는 켜졌습니다. 웹캠을 펼치면 실시간 분석을 시작합니다."
            }
            return
        }

        let now = Date()
        guard now.timeIntervalSince(lastAcceptedFrameAt) >= acceptedFrameInterval else {
            publishLiveFrameStatus(
                frameBufferSummaryText(frameCount: frameBuffer.count, mode: "수집 중"),
                now: now
            )
            return
        }
        lastAcceptedFrameAt = now
        rawAcceptedFrameCount += 1

        frameBuffer.append(focusModelFrame(from: image))
        if frameBuffer.count > maxBufferFrameCount {
            frameBuffer.removeFirst(frameBuffer.count - maxBufferFrameCount)
        }

        detectLandmarksIfNeeded(in: image)

        let startupFrameTarget = min(minimumStartupFrameCount, requiredFrameCount)
        guard canStartInference(with: frameBuffer.count) else {
            focusState = .warmingUp
            attentionState = .warmingUp
            publishLiveFrameStatus(
                frameBufferSummaryText(frameCount: frameBuffer.count, mode: "수집 중"),
                now: now
            )
            if blankProbability == nil && focusedProbability == nil {
                inferenceSummary = "카메라 준비 중입니다. 첫 분석은 \(startupFrameTarget)개 프레임부터 시작합니다."
            }
            return
        }

        if blankProbability == nil && focusedProbability == nil && frameBuffer.count < requiredFrameCount {
            focusState = .warmingUp
            attentionState = .warmingUp
            publishLiveFrameStatus(
                frameBufferSummaryText(frameCount: frameBuffer.count, mode: "첫 분석 준비"),
                force: true,
                now: now
            )
            inferenceSummary = "첫 결과를 바로 계산하는 중입니다."
            startInference(isAutomatic: true)
            return
        }

        publishLiveFrameStatus(
            "프레임 수신 \(rawReceivedFrameCount) · 처리 \(rawAcceptedFrameCount) · 실시간 프레임 \(frameBuffer.count)개 준비",
            now: now
        )
        triggerAutomaticInferenceIfNeeded()
    }

    private func applyInferenceReport(_ report: VideoInferenceReport, blankThreshold: Double) {
        isRunningInference = false
        let decisionBlankProbability = adjustedBlankProbability(from: report.blankProbability)
        blankProbability = decisionBlankProbability
        focusedProbability = max(0.0, min(1.0, 1.0 - decisionBlankProbability))
        let nextFocusState: FocusState = decisionBlankProbability >= blankThreshold ? .blank : .focused
        updateStableFocusState(nextFocusState)
        updateAttentionState(modelFocusState: focusState)
        let predictedText = attentionState.rawValue
        let correctionText = decisionBlankProbability > report.blankProbability + 0.001
            ? "얼굴/시선 신호를 함께 반영했습니다."
            : "카메라 프레임 기준으로 판정했습니다."
        inferenceSummary = """
        카메라 예측 결과: \(predictedText) (\(report.sampledFrameCount)개 프레임 사용)
        \(correctionText)
        """
        actionHint = "얼굴을 유지하면 결과가 자동으로 계속 갱신됩니다."
        recordStudySample(
            blankProbability: decisionBlankProbability,
            focusedProbability: max(0.0, min(1.0, 1.0 - decisionBlankProbability))
        )
    }

    private func updateStableFocusState(_ nextState: FocusState) {
        if pendingFocusState == nextState {
            pendingFocusStateCount += 1
        } else {
            pendingFocusState = nextState
            pendingFocusStateCount = 1
        }

        let requiredCount = nextState == .blank
            ? requiredStableBlankPredictions
            : requiredStableFocusedPredictions

        guard pendingFocusStateCount >= requiredCount else { return }
        if focusState != nextState {
            focusState = nextState
        }
    }

    private func updateStableDrowsinessState(_ nextState: DrowsinessState) {
        if pendingDrowsinessState == nextState {
            pendingDrowsinessCount += 1
        } else {
            pendingDrowsinessState = nextState
            pendingDrowsinessCount = 1
        }

        let requiredCount = nextState == .drowsy
            ? requiredStableDrowsyPredictions
            : requiredStableAlertPredictions

        guard pendingDrowsinessCount >= requiredCount else { return }
        if drowsinessState != nextState {
            setDrowsinessStateTracked(nextState)
            updateAttentionState(modelFocusState: focusState)
        }
    }

    private func detectLandmarksIfNeeded(in image: CGImage) {
        guard isWebcamExpanded else {
            faceLandmarkPoints = []
            faceBoundingBox = nil
            return
        }
        guard let faceLandmarkerService else {
            faceLandmarkPoints = []
            faceBoundingBox = nil
            resetFaceSignals()
            setDrowsinessStateTracked(.placeholder)
            cameraStatusMessage = "MediaPipe 얼굴 랜드마커 모델을 불러오지 못했습니다."
            return
        }
        guard !isProcessingLandmarks else { return }
        guard Date().timeIntervalSince(lastLandmarkUpdateAt) >= landmarkUpdateInterval else { return }

        isProcessingLandmarks = true
        lastLandmarkUpdateAt = Date()
        let timestampMs = Int(Date().timeIntervalSince1970 * 1000)

        landmarkQueue.async { [weak self] in
            guard let self else { return }

            do {
                let detection = try faceLandmarkerService.detect(in: image, timestampMs: timestampMs)

                DispatchQueue.main.async {
                    self.isProcessingLandmarks = false
                    if let detection {
                        self.faceLandmarkPoints = self.showsFaceMeshOverlay ? detection.points : []
                        self.faceBoundingBox = detection.boundingBox
                        self.headDirectionText = detection.headDirection
                        self.gazeDirectionText = self.resolvedGazeDirection(
                            from: detection.gazeDirection,
                            headDirection: detection.headDirection
                        )
                        self.updateStableExpressionText(detection.expression)
                        self.updateFaceMotionTracking(
                            with: detection.boundingBox,
                            headDirection: detection.headDirection
                        )
                        self.updateEyeMotionTracking(
                            with: detection.irisCenter,
                            gazeDirection: detection.gazeDirection,
                            headDirection: detection.headDirection
                        )
                        let isDownwardReadingPose = self.isDownwardDrowsinessPose(
                            headDirection: detection.headDirection,
                            gazeDirection: detection.gazeDirection
                        )
                        let shouldAllowDownwardDrowsiness = self.isEligibleDownwardDrowsinessCandidate(
                            headDirection: detection.headDirection,
                            gazeDirection: detection.gazeDirection
                        )

                        if isDownwardReadingPose && !shouldAllowDownwardDrowsiness {
                            self.pendingDrowsinessState = nil
                            self.pendingDrowsinessCount = 0
                            self.drowsinessDetector.reset()
                            self.setDrowsinessStateTracked(.placeholder)
                        } else {
                            let drowsinessState = self.drowsinessDetector.update(
                                ear: detection.ear,
                                now: Date().timeIntervalSince1970,
                                thresholdOverride: isDownwardReadingPose ? self.downwardDrowsinessEarThreshold : nil,
                                alertDurationOverride: isDownwardReadingPose ? self.downwardDrowsinessAlertDuration : nil
                            )
                            self.updateStableDrowsinessState(drowsinessState)
                        }
                        self.updateAttentionState(modelFocusState: self.focusState)
                    } else {
                        self.faceLandmarkPoints = []
                        self.faceBoundingBox = nil
                        self.resetFaceSignals(showNoFace: self.shouldShowNoFaceState)
                        self.pendingDrowsinessState = nil
                        self.pendingDrowsinessCount = 0
                        self.drowsinessDetector.reset()
                        self.setDrowsinessStateTracked(.placeholder)
                    }
                }
            } catch {
                DispatchQueue.main.async {
                    self.isProcessingLandmarks = false
                    self.faceLandmarkPoints = []
                    self.faceBoundingBox = nil
                    self.resetFaceSignals(showNoFace: self.shouldShowNoFaceState)
                    self.pendingDrowsinessState = nil
                    self.pendingDrowsinessCount = 0
                    self.drowsinessDetector.reset()
                    self.setDrowsinessStateTracked(.placeholder)
                }
            }
        }
    }

    private func triggerAutomaticInferenceIfNeeded() {
        guard isCameraRunning else { return }
        guard !isRunningInference else { return }
        guard case .ready = modelAvailability else { return }
        guard canStartInference(with: frameBuffer.count) else { return }
        guard Date().timeIntervalSince(lastAutoInferenceAt) >= autoInferenceInterval else { return }
        startInference(isAutomatic: true)
    }

    private func startInference(isAutomatic: Bool) {
        guard !isRunningInference else { return }
        guard isCameraRunning else { return }
        guard case .ready = modelAvailability else { return }
        guard canStartInference(with: frameBuffer.count) else { return }

        isRunningInference = true
        lastAutoInferenceAt = Date()
        if blankProbability == nil && focusedProbability == nil {
            focusState = .warmingUp
            attentionState = .warmingUp
        }
        if isAutomatic {
            inferenceSummary = "실시간 분석을 갱신하는 중입니다..."
        } else {
            inferenceSummary = "현재 카메라 화면을 분석하는 중입니다..."
        }

        let sampledFrames = evenlySampledFrames(from: frameBuffer, targetCount: requiredFrameCount)
        let inferenceService = self.inferenceService
        let blankThreshold = self.blankThreshold

        inferenceQueue.async { [weak self] in
            guard let self else { return }
            do {
                let report = try inferenceService.predict(frames: sampledFrames)
                DispatchQueue.main.async {
                    self.applyInferenceReport(report, blankThreshold: blankThreshold)
                }
            } catch {
                DispatchQueue.main.async {
                    self.isRunningInference = false
                    self.focusState = .unavailable
                    self.attentionState = .unavailable
                    self.inferenceSummary = "분석에 실패했습니다: \(error.localizedDescription)"
                    self.actionHint = "모델 상태를 확인한 뒤 카메라를 다시 시작해주세요."
                }
            }
        }
    }

    private func evenlySampledFrames(from frames: [CGImage], targetCount: Int) -> [CGImage] {
        guard !frames.isEmpty else {
            return []
        }
        guard frames.count > targetCount else {
            if frames.count == targetCount {
                return frames
            }
            var paddedFrames = frames
            let lastFrame = frames[frames.count - 1]
            while paddedFrames.count < targetCount {
                paddedFrames.append(lastFrame)
            }
            return paddedFrames
        }
        let recentFrames = Array(frames.suffix(min(frames.count, targetCount * 2)))
        let stride = Double(recentFrames.count - 1) / Double(max(targetCount - 1, 1))
        return (0..<targetCount).map { index in
            recentFrames[Int(round(Double(index) * stride))]
        }
    }

    private func canStartInference(with frameCount: Int) -> Bool {
        if blankProbability != nil || focusedProbability != nil {
            return frameCount >= requiredFrameCount
        }
        return frameCount >= min(minimumStartupFrameCount, requiredFrameCount)
    }

    private func focusModelFrame(from image: CGImage) -> CGImage {
        let croppedImage: CGImage
        if
            let faceBoundingBox,
            let cropRect = expandedFocusCropRect(for: faceBoundingBox, image: image),
            let cropped = image.cropping(to: cropRect)
        {
            croppedImage = cropped
        } else {
            croppedImage = image
        }

        return resizeForFocusBuffer(image: croppedImage, size: bufferedFocusFrameSize)
    }

    private func resizeForFocusBuffer(image: CGImage, size: Int) -> CGImage {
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

        context.interpolationQuality = .medium
        context.draw(image, in: CGRect(x: 0, y: 0, width: size, height: size))
        return context.makeImage() ?? image
    }

    private func expandedFocusCropRect(for faceBox: CGRect, image: CGImage) -> CGRect? {
        guard faceBox.width > 0.01, faceBox.height > 0.01 else {
            return nil
        }

        let cropWidth = min(1.0, max(faceBox.width * 2.6, 0.48))
        let cropHeight = min(1.0, max(faceBox.height * 3.2, 0.58))
        let centerX = faceBox.midX
        let centerY = min(1.0, max(0.0, faceBox.midY + faceBox.height * 0.35))
        let originX = min(max(centerX - cropWidth / 2.0, 0.0), 1.0 - cropWidth)
        let originY = min(max(centerY - cropHeight / 2.0, 0.0), 1.0 - cropHeight)

        let pixelRect = CGRect(
            x: originX * Double(image.width),
            y: originY * Double(image.height),
            width: cropWidth * Double(image.width),
            height: cropHeight * Double(image.height)
        ).integral

        guard pixelRect.width >= 16, pixelRect.height >= 16 else {
            return nil
        }

        return pixelRect
    }

    private func adjustedBlankProbability(from rawProbability: Double) -> Double {
        guard faceBoundingBox != nil, drowsinessState != .drowsy else {
            return rawProbability
        }

        var adjustedProbability = rawProbability
        if faceStillDuration >= 4.0, rawProbability >= 0.24 {
            adjustedProbability += 0.07
        } else if faceStillDuration >= 2.0, rawProbability >= 0.30 {
            adjustedProbability += 0.02
        }
        if eyeStillDuration >= 3.0, rawProbability >= 0.26 {
            adjustedProbability += 0.04
        }
        if isGazeAway, rawProbability >= 0.24 {
            adjustedProbability += 0.06
        }
        if usesHeadDirectionForAttention, isHeadAway, rawProbability >= 0.28 {
            adjustedProbability += 0.04
        }

        return min(max(adjustedProbability, 0.0), 1.0)
    }

    private func smoothedDisplayProbability(for probability: Double, previous: Double?) -> Double {
        let compressed = compressedDisplayProbability(probability)
        guard let previous else {
            return compressed
        }
        let smoothed = previous + (compressed - previous) * probabilitySmoothingFactor
        return min(max(smoothed, 0.001), 0.999)
    }

    private func compressedDisplayProbability(_ probability: Double) -> Double {
        let clipped = min(max(probability, 0.001), 0.999)
        let logit = Foundation.log(clipped / (1.0 - clipped))
        let softenedLogit = logit / probabilityDisplayTemperature
        let compressed = 1.0 / (1.0 + Foundation.exp(-softenedLogit))
        return min(max(compressed, 0.001), 0.999)
    }

    private func updateAttentionState(modelFocusState: FocusState) {
        let nextState = resolvedAttentionState(modelFocusState: modelFocusState)
        updateStableAttentionState(nextState)
    }

    private func resolvedAttentionState(modelFocusState: FocusState) -> AttentionState {
        if drowsinessState == .drowsy {
            return .drowsy
        }
        if isExpressive {
            return .expressive
        }
        if isSustainedOffBookBlank {
            return .blank
        }
        if isFixedNonDownGazeBlank {
            return .blank
        }
        if usesHeadDirectionForAttention, isHeadAway {
            return .headAway
        }
        if isGazeAway {
            return .gazeAway
        }

        switch modelFocusState {
        case .focused:
            return .focused
        case .blank:
            return .blank
        case .warmingUp:
            return .warmingUp
        case .waiting:
            return .waiting
        case .unavailable:
            return .unavailable
        }
    }

    // Hold state changes at the focus/non-focus boundary so one noisy sample
    // does not create a fake "focused -> non-focused -> focused" or the reverse.
    private func updateStableAttentionState(_ nextState: AttentionState) {
        let now = Date()
        if attentionState == nextState {
            resetAttentionTransitionState()
            return
        }

        if pendingAttentionState == nextState {
            pendingAttentionStateCount += 1
        } else {
            pendingAttentionState = nextState
            pendingAttentionStateCount = 1
            pendingAttentionStateStartedAt = now
        }

        let requiredCount = requiredStableAttentionPredictions(
            for: nextState,
            currentState: attentionState
        )
        guard pendingAttentionStateCount >= requiredCount else { return }

        let requiredDuration = requiredStableAttentionDuration(
            for: nextState,
            currentState: attentionState
        )
        let pendingDuration = now.timeIntervalSince(pendingAttentionStateStartedAt ?? now)
        guard pendingDuration >= requiredDuration else { return }

        setAttentionStateTracked(nextState, at: now)
        resetAttentionTransitionState()
    }

    private func requiredStableAttentionPredictions(
        for nextState: AttentionState,
        currentState: AttentionState
    ) -> Int {
        switch nextState {
        case .focused:
            if [.blank, .gazeAway, .headAway, .expressive, .noFace].contains(currentState) {
                return requiredStableAttentionRecoveryPredictions
            }
            return 1
        case .noFace:
            if isTrackableAttentionState(currentState) {
                return 2
            }
            return 1
        case .blank, .gazeAway, .headAway, .expressive:
            if [.focused, .blank, .gazeAway, .headAway, .expressive, .noFace].contains(currentState) {
                return currentState == .focused
                    ? requiredStableAttentionDisruptionPredictions
                    : requiredStableAttentionRecoveryPredictions
            }
            return 1
        case .drowsy, .warmingUp, .waiting, .unavailable:
            return 1
        }
    }

    private func requiredStableAttentionDuration(
        for nextState: AttentionState,
        currentState: AttentionState
    ) -> TimeInterval {
        switch nextState {
        case .focused:
            if [.blank, .gazeAway, .headAway, .expressive, .noFace, .drowsy].contains(currentState) {
                return attentionStateHoldDuration
            }
            return 0
        case .noFace:
            if isTrackableAttentionState(currentState) {
                return 0.8
            }
            return 0
        case .blank, .gazeAway, .headAway, .expressive:
            if [.focused, .blank, .gazeAway, .headAway, .expressive, .noFace].contains(currentState) {
                return attentionStateHoldDuration
            }
            return 0
        default:
            return 0
        }
    }

    private var isHeadAway: Bool {
        usesHeadDirectionForAttention && !["정면", "아래", "미검출"].contains(headDirectionText)
    }

    private var isGazeAway: Bool {
        if shouldSuppressEyeSignals || ["정면", "아래", "미검출", hiddenEyeSignalText].contains(gazeDirectionText) {
            return false
        }

        // Reading posture often looks downward and scans left/right across a page.
        if headDirectionText == "아래", ["왼쪽", "오른쪽"].contains(gazeDirectionText) {
            return false
        }

        return true
    }

    private var isExpressive: Bool {
        ["웃음", "입 벌림"].contains(expressionText)
    }

    private var isFixedNonDownGazeBlank: Bool {
        guard eyeStillDuration >= 3.0 else { return false }
        return !["아래", "미검출", hiddenEyeSignalText].contains(gazeDirectionText)
    }

    private var isSustainedOffBookBlank: Bool {
        guard faceStillDuration >= sustainedOffBookDurationThreshold else { return false }
        guard eyeStillDuration >= sustainedOffBookDurationThreshold else { return false }

        let offBookGaze = ["왼쪽", "오른쪽", "위"].contains(gazeDirectionText)
        let offBookHead = ["왼쪽", "오른쪽", "위"].contains(headDirectionText)
        return offBookGaze && offBookHead
    }

    private var shouldShowNoFaceState: Bool {
        isCameraRunning && (
            frameBuffer.count >= requiredFrameCount ||
            blankProbability != nil ||
            focusedProbability != nil
        )
    }

    private func updateFaceMotionTracking(with faceBox: CGRect?, headDirection: String) {
        guard let faceBox else {
            resetFaceMotionTracking()
            return
        }

        let now = Date().timeIntervalSince1970
        defer {
            lastFaceBoxForMotion = faceBox
        }

        guard let previousFaceBox = lastFaceBoxForMotion else {
            faceStillStartedAt = now
            faceStillDuration = 0
            return
        }

        let effectiveTolerance = headDirection == "아래"
            ? downwardFaceStillMotionTolerance
            : faceStillMotionTolerance

        if faceMotionScore(from: previousFaceBox, to: faceBox) <= effectiveTolerance {
            if faceStillStartedAt == nil {
                faceStillStartedAt = now
            }
            faceStillDuration = now - (faceStillStartedAt ?? now)
        } else {
            faceStillStartedAt = now
            faceStillDuration = 0
        }
    }

    private func resetFaceMotionTracking() {
        lastFaceBoxForMotion = nil
        faceStillStartedAt = nil
        faceStillDuration = 0
    }

    private var shouldSuppressEyeSignals: Bool {
        shouldSuppressEyeSignals(for: headDirectionText)
    }

    private func shouldSuppressEyeSignals(for headDirection: String) -> Bool {
        headDirection == "아래"
    }

    private func shouldSuppressEyeMotionSignals(
        for headDirection: String,
        gazeDirection: String
    ) -> Bool {
        headDirection == "아래" || gazeDirection == "아래"
    }

    private func resolvedGazeDirection(from gazeDirection: String, headDirection: String) -> String {
        guard shouldSuppressEyeSignals(for: headDirection) else {
            return gazeDirection
        }
        return hiddenEyeSignalText
    }

    private func updateEyeMotionTracking(
        with irisCenter: CGPoint?,
        gazeDirection: String,
        headDirection: String
    ) {
        // When the user is reading straight ahead or downward, hide noisy eye micro-movement labels.
        if shouldSuppressEyeMotionSignals(for: headDirection, gazeDirection: gazeDirection) {
            resetEyeMotionTracking()
            eyeMotionText = hiddenEyeSignalText
            return
        }

        guard let irisCenter else {
            resetEyeMotionTracking()
            eyeMotionText = "미검출"
            return
        }

        let now = Date().timeIntervalSince1970
        defer {
            lastIrisCenter = irisCenter
        }

        guard let previousIrisCenter = lastIrisCenter else {
            eyeStillStartedAt = now
            eyeStillDuration = 0
            eyeMotionText = "수집 중"
            return
        }

        let motion = hypot(
            Double(previousIrisCenter.x - irisCenter.x),
            Double(previousIrisCenter.y - irisCenter.y)
        )
        if motion <= eyeStillMotionTolerance {
            if eyeStillStartedAt == nil {
                eyeStillStartedAt = now
            }
            eyeStillDuration = now - (eyeStillStartedAt ?? now)
            eyeMotionText = eyeStillDuration >= eyeFixedDurationThreshold ? "고정" : "안정"
        } else {
            eyeStillStartedAt = now
            eyeStillDuration = 0
            eyeMotionText = "움직임"
        }
    }

    private func recordStudySample(blankProbability: Double, focusedProbability: Double) {
        let now = Date()
        let durationSeconds: Double
        if let lastSessionSampleAt {
            let diff = now.timeIntervalSince(lastSessionSampleAt)
            durationSeconds = min(max(diff, 0.15), 1.2)
        } else {
            durationSeconds = autoInferenceInterval
        }

        let sample = StudySessionSample(
            id: UUID(),
            index: nextSessionSampleIndex,
            timestamp: now,
            durationSeconds: durationSeconds,
            blankProbability: blankProbability,
            focusedProbability: focusedProbability,
            attentionState: attentionState,
            drowsinessState: drowsinessState,
            headDirection: headDirectionText,
            gazeDirection: gazeDirectionText,
            expression: expressionText,
            eyeMotion: eyeMotionText
        )

        nextSessionSampleIndex += 1
        lastSessionSampleAt = now
        sessionSamples.append(sample)
        if sessionSamples.count > maxStoredSessionSamples {
            sessionSamples.removeFirst(sessionSamples.count - maxStoredSessionSamples)
        }
        refreshStudyHabitInsights()
        appendBehaviorHistory(sample)
    }

    private func refreshStudyHabitInsights() {
        let samples = sessionSamples
        latestSessionAnalysisToken += 1
        let token = latestSessionAnalysisToken
        let habitAnalysisAI = self.habitAnalysisAI
        let habitGenerativeAI = self.habitGenerativeAI

        sessionAnalysisQueue.async { [weak self] in
            let summary = habitAnalysisAI.analyze(samples: samples)
            let generation = habitGenerativeAI.generate(from: summary)

            DispatchQueue.main.async {
                guard let self else { return }
                guard token == self.latestSessionAnalysisToken else { return }
                self.analysisSummary = summary
                self.generationResult = generation
            }
        }
    }

    private func liveDurationContribution(at date: Date, when shouldCount: Bool) -> TimeInterval {
        guard shouldCount, isCameraRunning, let lastTrackedDurationAt else {
            return 0
        }

        let elapsed = date.timeIntervalSince(lastTrackedDurationAt)
        guard elapsed > 0 else {
            return 0
        }

        return elapsed
    }

    private func isTrackableAttentionState(_ state: AttentionState) -> Bool {
        ![.waiting, .warmingUp, .unavailable, .noFace].contains(state)
    }

    private func loadBehaviorHistory() {
        do {
            dailyBehaviorLogs = try behaviorHistoryStore.loadLogs()
        } catch {
            dailyBehaviorLogs = []
        }
        refreshHistoryInsights()
    }

    private func appendBehaviorHistory(_ sample: StudySessionSample) {
        var logs = dailyBehaviorLogs
        let dayKey = StudyBehaviorHistoryStore.dayKey(from: sample.timestamp)
        if let existingIndex = logs.firstIndex(where: { $0.dayKey == dayKey }) {
            logs[existingIndex].samples.append(sample)
            logs[existingIndex].summary = habitAnalysisAI.analyze(samples: logs[existingIndex].samples)
            logs[existingIndex].savedAt = Date()
        } else {
            let samples = [sample]
            logs.append(
                StudyDailyBehaviorLog(
                    dayKey: dayKey,
                    savedAt: Date(),
                    samples: samples,
                    summary: habitAnalysisAI.analyze(samples: samples)
                )
            )
        }

        logs.sort { $0.dayKey > $1.dayKey }
        dailyBehaviorLogs = logs
        scheduleHistoryPersistence(for: logs)
    }

    private func scheduleHistoryPersistence(for logs: [StudyDailyBehaviorLog]) {
        latestHistoryRefreshToken += 1
        let token = latestHistoryRefreshToken
        let behaviorHistoryStore = self.behaviorHistoryStore
        let historyAnalysisAI = self.historyAnalysisAI
        let structureGenerativeAI = self.structureGenerativeAI
        let historyPersistenceQueue = self.historyPersistenceQueue

        pendingHistoryPersistenceTask?.cancel()
        let task = DispatchWorkItem { [weak self] in
            historyPersistenceQueue.async {
                do {
                    try behaviorHistoryStore.saveLogs(logs)
                } catch {
                    // Keep in-memory logs even if persistence fails.
                }

                let historySummary = historyAnalysisAI.analyze(logs: logs)
                let structureResult = structureGenerativeAI.generate(from: historySummary)

                DispatchQueue.main.async {
                    guard let self else { return }
                    guard token == self.latestHistoryRefreshToken else { return }
                    self.historyAnalysisSummary = historySummary
                    self.structureGenerationResult = structureResult
                }
            }
        }
        pendingHistoryPersistenceTask = task
        DispatchQueue.main.asyncAfter(deadline: .now() + historyPersistenceDebounce, execute: task)
    }

    private func flushPendingHistoryPersistence() {
        pendingHistoryPersistenceTask?.cancel()
        self.pendingHistoryPersistenceTask = nil

        let logs = dailyBehaviorLogs
        let behaviorHistoryStore = self.behaviorHistoryStore
        historyPersistenceQueue.sync {
            try? behaviorHistoryStore.saveLogs(logs)
        }
    }

    private func refreshHistoryInsights() {
        historyAnalysisSummary = historyAnalysisAI.analyze(logs: dailyBehaviorLogs)
        structureGenerationResult = structureGenerativeAI.generate(from: historyAnalysisSummary)
    }

    private func bootstrapStudyCoachAPIKeyIfNeeded() {
        guard studyCoachKeychainStore.loadAPIKey() == nil else { return }
        let environmentKey = ProcessInfo.processInfo.environment["OPENAI_API_KEY"]?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        guard !environmentKey.isEmpty else { return }

        try? studyCoachKeychainStore.saveAPIKey(environmentKey)
    }

    private func requestInitialStudyCoachMessage(forceRefresh: Bool = false) {
        guard !isStudyCoachResponding else { return }
        if forceRefresh {
            studyCoachMessages.removeAll()
        } else if !studyCoachMessages.isEmpty {
            return
        }

        let payload = currentStudyCoachPromptPayload()
        let messageID = appendAssistantPlaceholder()
        let apiKey = studyCoachKeychainStore.loadAPIKey()
        isStudyCoachResponding = true
        studyCoachStatusText = apiKey == nil
            ? "현재는 로컬 추천으로 먼저 답변합니다."
            : "AI가 공부 구조를 정리하는 중입니다."
        studyCoachRequestTask?.cancel()
        studyCoachTypingTask?.cancel()

        studyCoachRequestTask = Task { [weak self] in
            guard let self else { return }

            let responseText: String
            if let apiKey {
                let messages = self.makeInitialStudyCoachAPIMessages(payload: payload)
                do {
                    responseText = try await self.openAIStudyCoachService.requestReply(
                        apiKey: apiKey,
                        messages: messages
                    )
                } catch {
                    responseText = self.studyCoachFallbackAI.initialMessage(from: payload)
                    await MainActor.run {
                        self.studyCoachStatusText = "GPT 연결에 실패해 로컬 추천으로 대신 답변했습니다."
                    }
                }
            } else {
                responseText = self.studyCoachFallbackAI.initialMessage(from: payload)
            }

            await self.streamAssistantMessage(text: responseText, messageID: messageID)
        }
    }

    private func requestStudyCoachReply(for question: String) {
        guard !isStudyCoachResponding else { return }

        let payload = currentStudyCoachPromptPayload()
        let messageID = appendAssistantPlaceholder()
        let apiKey = studyCoachKeychainStore.loadAPIKey()
        isStudyCoachResponding = true
        studyCoachStatusText = apiKey == nil
            ? "현재는 로컬 추천 기준으로 답변하는 중입니다."
            : "AI가 답변을 작성하는 중입니다."
        studyCoachRequestTask?.cancel()
        studyCoachTypingTask?.cancel()

        studyCoachRequestTask = Task { [weak self] in
            guard let self else { return }

            let responseText: String
            if let apiKey {
                let messages = self.makeConversationStudyCoachAPIMessages(payload: payload)
                do {
                    responseText = try await self.openAIStudyCoachService.requestReply(
                        apiKey: apiKey,
                        messages: messages
                    )
                } catch {
                    responseText = self.studyCoachFallbackAI.reply(to: question, payload: payload)
                    await MainActor.run {
                        self.studyCoachStatusText = "GPT 연결에 실패해 로컬 추천 기준으로 답변했습니다."
                    }
                }
            } else {
                responseText = self.studyCoachFallbackAI.reply(to: question, payload: payload)
            }

            await self.streamAssistantMessage(text: responseText, messageID: messageID)
        }
    }

    private func currentStudyCoachPromptPayload() -> StudyCoachPromptPayload {
        let recentSamples = Array(sessionSamples.suffix(24))
        return StudyCoachPromptPayload(
            generatedAt: Date(),
            currentSession: .init(
                sampleCount: analysisSummary.sampleCount,
                totalFocusedSeconds: analysisSummary.totalFocusedSeconds,
                totalNonFocusedSeconds: analysisSummary.totalNonFocusedSeconds,
                totalDrowsySeconds: analysisSummary.totalDrowsySeconds,
                focusRatio: analysisSummary.focusRatio,
                blankRatio: analysisSummary.blankRatio,
                focusMinutesPerHour: analysisSummary.focusMinutesPerHour,
                averageFocusedProbability: analysisSummary.averageFocusedProbability,
                averageBlankProbability: analysisSummary.averageBlankProbability,
                drowsyRatio: analysisSummary.drowsyRatio,
                awayRatio: analysisSummary.awayRatio,
                expressiveRatio: analysisSummary.expressiveRatio,
                longestBlankStreak: analysisSummary.longestBlankStreak
            ),
            history: .init(
                dayCount: historyAnalysisSummary.dayCount,
                totalSampleCount: historyAnalysisSummary.totalSampleCount,
                averageFocusMinutesPerHour: historyAnalysisSummary.averageFocusMinutesPerHour,
                averageBlankProbability: historyAnalysisSummary.averageBlankProbability,
                strongestPeriod: historyAnalysisSummary.strongestPeriod.rawValue,
                strongestPeriodFocusRatio: historyAnalysisSummary.strongestPeriodFocusRatio,
                weakestPeriod: historyAnalysisSummary.weakestPeriod.rawValue,
                weakestPeriodFocusRatio: historyAnalysisSummary.weakestPeriodFocusRatio,
                highDrowsyDayCount: historyAnalysisSummary.highDrowsyDayCount,
                highAwayDayCount: historyAnalysisSummary.highAwayDayCount,
                recentFocusTrendPerHour: historyAnalysisSummary.recentFocusTrendPerHour,
                bestDayKey: historyAnalysisSummary.bestDayKey,
                bestDayFocusMinutesPerHour: historyAnalysisSummary.bestDayFocusMinutesPerHour,
                weakestDayKey: historyAnalysisSummary.weakestDayKey,
                weakestDayFocusMinutesPerHour: historyAnalysisSummary.weakestDayFocusMinutesPerHour
            ),
            recentDays: recentDailyBehaviorLogs.map {
                .init(
                    dayKey: $0.dayKey,
                    sampleCount: $0.samples.count,
                    totalFocusedSeconds: $0.summary.totalFocusedSeconds,
                    totalNonFocusedSeconds: $0.summary.totalNonFocusedSeconds,
                    totalDrowsySeconds: $0.summary.totalDrowsySeconds,
                    focusMinutesPerHour: $0.summary.focusMinutesPerHour,
                    averageBlankProbability: $0.summary.averageBlankProbability,
                    drowsyRatio: $0.summary.drowsyRatio,
                    awayRatio: $0.summary.awayRatio,
                    expressiveRatio: $0.summary.expressiveRatio
                )
            },
            allDays: dailyBehaviorLogs.map {
                .init(
                    dayKey: $0.dayKey,
                    sampleCount: $0.samples.count,
                    totalFocusedSeconds: $0.summary.totalFocusedSeconds,
                    totalNonFocusedSeconds: $0.summary.totalNonFocusedSeconds,
                    totalDrowsySeconds: $0.summary.totalDrowsySeconds,
                    focusMinutesPerHour: $0.summary.focusMinutesPerHour,
                    averageBlankProbability: $0.summary.averageBlankProbability,
                    drowsyRatio: $0.summary.drowsyRatio,
                    awayRatio: $0.summary.awayRatio,
                    expressiveRatio: $0.summary.expressiveRatio
                )
            },
            latestState: recentSamples.last.map(studyCoachStateSnapshot(from:)),
            recentSignalBreakdown: .init(
                attentionStates: studyCoachCategoryCounts(from: recentSamples.map(\.attentionState.rawValue)),
                drowsinessStates: studyCoachCategoryCounts(from: recentSamples.map(\.drowsinessState.rawValue)),
                headDirections: studyCoachCategoryCounts(from: recentSamples.map(\.headDirection)),
                gazeDirections: studyCoachCategoryCounts(from: recentSamples.map(\.gazeDirection)),
                expressions: studyCoachCategoryCounts(from: recentSamples.map(\.expression)),
                eyeMotions: studyCoachCategoryCounts(from: recentSamples.map(\.eyeMotion))
            ),
            recentSessionSamples: recentSamples.map(studyCoachStateSnapshot(from:)),
            liveRecommendations: generationResult.recommendations.map {
                .init(title: $0.title, message: $0.message)
            },
            structureRecommendations: structureGenerationResult.recommendations.map {
                .init(title: $0.title, message: $0.message)
            }
        )
    }

    private func makeInitialStudyCoachAPIMessages(
        payload: StudyCoachPromptPayload
    ) -> [OpenAIStudyCoachService.ChatMessage] {
        let openingStyleInstruction = studyCoachOpeningStyleInstruction(for: payload)
        let recentOpeningsInstruction = studyCoachRecentOpeningsInstruction()
        let initialPrompt = """
        아래 JSON은 앱이 저장한 공부 로그 요약과 최근 세션 상태 데이터입니다.

        \(payload.prettyPrintedJSONString())

        이 데이터를 바탕으로 한국어로 공부 구조를 추천해주세요.
        규칙:
        - 흔한 조언, 동기부여 문구, 누구에게나 통하는 말은 피하세요.
        - 반드시 JSON 안의 수치, 누적 시간, 최근 상태 변화, 신호 분포를 근거로 삼으세요.
        - currentSession, history, recentDays, allDays, latestState, recentSignalBreakdown, recentSessionSamples를 모두 참고하세요.
        - strongestPeriod, weakestPeriod, focusMinutesPerHour, averageBlankProbability, drowsyRatio, awayRatio, expressiveRatio, totalFocusedSeconds, totalNonFocusedSeconds, totalDrowsySeconds, recentFocusTrendPerHour 중 최소 3개 이상을 자연스럽게 반영하세요.
        - 집중/멍때림만 보지 말고 졸음, 시선 이탈, 표정 변화, 눈동자 움직임, 최근 상태 흐름도 함께 읽고 구조를 제안하세요.
        - "가장 강한 시간대", "가장 약한 시간대", "시간당 집중량은" 같은 분석 리포트 말투는 쓰지 마세요.
        - 답변 첫머리를 "지금 로그를 보면", "현재 수치로는", "비중은", "몇 %입니다"처럼 시작하지 마세요.
        - 퍼센트나 수치를 그대로 읊기보다, 그 수치가 말하는 공부 배치 변화만 바로 말하세요.
        - 대신 "오후에는 새 개념을 먼저 두고", "저녁에는 오답 정리로 낮추고"처럼 바로 배치가 떠오르는 문장으로 말하세요.
        - "쉬세요", "물 마시세요", "집중하세요"처럼 뻔한 말만 하지 말고 어떤 시간대에 어떤 작업을 옮길지까지 구체적으로 적으세요.
        - liveRecommendations와 structureRecommendations를 그대로 반복하지 말고 더 날카롭게 재구성하세요.
        - 이번 답변의 첫 문장 스타일: \(openingStyleInstruction)
        \(recentOpeningsInstruction)

        출력 형식:
        한 줄 요약
        1. 오늘 구조
        2. 시간대 재배치
        3. 흐트러질 때 대응
        60분 예시: 한 줄
        """

        return [
            .init(role: "system", content: studyCoachSystemPrompt),
            .init(role: "user", content: initialPrompt),
        ]
    }

    private func makeConversationStudyCoachAPIMessages(
        payload: StudyCoachPromptPayload
    ) -> [OpenAIStudyCoachService.ChatMessage] {
        let openingStyleInstruction = studyCoachOpeningStyleInstruction(for: payload)
        let recentOpeningsInstruction = studyCoachRecentOpeningsInstruction()
        var messages: [OpenAIStudyCoachService.ChatMessage] = [
            .init(role: "system", content: studyCoachSystemPrompt),
            .init(
                role: "system",
                content: "현재 공부 로그 요약 JSON:\n\(payload.prettyPrintedJSONString())"
            ),
            .init(
                role: "system",
                content: """
                이번 답변의 첫 문장 스타일: \(openingStyleInstruction)
                \(recentOpeningsInstruction)
                """
            ),
        ]

        let recentMessages = studyCoachMessages
            .filter { !$0.isStreaming && !$0.displayedText.isEmpty }
            .suffix(maxStudyCoachConversationMessages)

        messages.append(
            contentsOf: recentMessages.map {
                .init(role: $0.role.apiRole, content: $0.text)
            }
        )
        return messages
    }

    private func studyCoachOpeningStyleInstruction(for payload: StudyCoachPromptPayload) -> String {
        let styles = [
            "첫 문장은 오늘 바로 실행할 순서 하나를 제안하는 말로 시작하세요. 예: '첫 30분은 개념 정리보다 문제 풀이부터 여는 편이 맞습니다.'",
            "첫 문장은 시간대 재배치 제안으로 시작하세요. 예: '저녁 첫 블록은 무거운 과목보다 오답 정리로 낮추는 편이 낫습니다.'",
            "첫 문장은 블록 길이 조정 제안으로 시작하세요. 예: '첫 블록을 짧게 열고 두 번째 블록에서 길이를 올리세요.'",
            "첫 문장은 과목 순서 교체 제안으로 시작하세요. 예: '암기 과목을 뒤로 미루고 계산 과목을 먼저 두세요.'",
            "첫 문장은 흐트러질 때 대체 작업을 먼저 제안하는 말로 시작하세요. 예: '집중이 끊기면 바로 새 문제로 가지 말고 표시 정리부터 붙이세요.'",
        ]
        let seed = payload.history.totalSampleCount
            + payload.currentSession.sampleCount
            + studyCoachMessages.count
            + Calendar.current.component(.minute, from: payload.generatedAt)
            + Calendar.current.component(.second, from: payload.generatedAt)
        return styles[abs(seed) % styles.count]
    }

    private func studyCoachRecentOpeningsInstruction() -> String {
        let openings = studyCoachMessages
            .filter { $0.role == .assistant && !$0.isStreaming && !$0.text.isEmpty }
            .compactMap { studyCoachOpeningSnippet(from: $0.text) }
            .reduce(into: [String]()) { partialResult, opening in
                if !partialResult.contains(opening) {
                    partialResult.append(opening)
                }
            }
            .suffix(3)

        guard !openings.isEmpty else {
            return "- 최근에 쓰던 첫 문장을 굳이 반복하지 말고, 새로운 시작 표현으로 바로 제안에 들어가세요."
        }

        let joined = openings.joined(separator: " / ")
        return "- 최근에 이미 쓴 시작 표현: \(joined). 이 표현이나 비슷한 문장으로 다시 시작하지 마세요."
    }

    private func studyCoachOpeningSnippet(from text: String) -> String? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let separators = CharacterSet(charactersIn: ".!?\n")
        let snippet = trimmed
            .components(separatedBy: separators)
            .first?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? trimmed
        guard !snippet.isEmpty else { return nil }
        return String(snippet.prefix(36))
    }

    private func appendAssistantPlaceholder() -> UUID {
        let message = StudyCoachChatMessage(
            id: UUID(),
            role: .assistant,
            text: "",
            displayedText: "",
            createdAt: Date(),
            isStreaming: true
        )
        studyCoachMessages.append(message)
        return message.id
    }

    private func streamAssistantMessage(text: String, messageID: UUID) async {
        studyCoachTypingTask?.cancel()
        studyCoachTypingTask = Task { [weak self] in
            guard let self else { return }

            await MainActor.run {
                self.replaceStudyCoachMessage(
                    id: messageID,
                    text: text,
                    displayedText: "",
                    isStreaming: true
                )
            }

            let characters = Array(text)
            var built = ""
            var index = 0

            while index < characters.count {
                guard !Task.isCancelled else { return }
                try? await Task.sleep(nanoseconds: studyCoachTypingIntervalNanos)
                let nextIndex = min(index + studyCoachTypingChunkSize, characters.count)
                built.append(contentsOf: characters[index..<nextIndex])
                index = nextIndex
                await MainActor.run {
                    self.replaceStudyCoachMessage(
                        id: messageID,
                        text: text,
                        displayedText: built,
                        isStreaming: true
                    )
                }
            }

            await MainActor.run {
                self.replaceStudyCoachMessage(
                    id: messageID,
                    text: text,
                    displayedText: text,
                    isStreaming: false
                )
                self.isStudyCoachResponding = false
                self.studyCoachStatusText = self.hasStoredOpenAIAPIKey
                    ? "입력창 위 다시 추천을 누르면 저장된 로그를 다시 읽어 새 구조를 추천합니다."
                    : "현재는 로컬 추천 기준입니다. 다시 추천을 누르면 최신 로그 기준으로 다시 정리합니다."
            }
        }
        await studyCoachTypingTask?.value
    }

    private func replaceStudyCoachMessage(
        id: UUID,
        text: String,
        displayedText: String,
        isStreaming: Bool
    ) {
        guard let index = studyCoachMessages.firstIndex(where: { $0.id == id }) else { return }
        studyCoachMessages[index].text = text
        studyCoachMessages[index].displayedText = displayedText
        studyCoachMessages[index].isStreaming = isStreaming
    }

    private var studyCoachSystemPrompt: String {
        """
        당신은 학생용 학습 코치 AI입니다.
        - 반드시 한국어로 답변합니다.
        - 입력으로 들어오는 JSON은 카메라 기반 집중/비집중 로그 요약입니다.
        - 입력 JSON의 currentSession, history, recentDays, allDays, latestState, recentSignalBreakdown, recentSessionSamples를 모두 참고합니다.
        - 의료 판단처럼 과장하지 말고, 공부 구조와 시간 배치 중심으로 답합니다.
        - 추천은 입력 데이터의 수치, 누적 시간, 시간대 패턴, 시선/표정/졸음 신호를 근거로만 제안합니다.
        - 뻔한 생활 습관 조언, 추상적인 동기부여, 누구에게나 맞는 말은 피합니다.
        - strongestPeriod와 weakestPeriod가 있으면 과목 배치나 블록 순서를 바꾸는 방식으로 설명합니다.
        - "가장 강한 시간대", "가장 약한 시간대", "현재 수치는", "평균적으로" 같은 딱딱한 보고서 말투는 피합니다.
        - "지금 로그를 보면", "현재 로그 기준으로", "비중은", "약 00%입니다" 같은 문장으로 시작하지 않습니다.
        - 답변 첫 문장은 매번 비슷한 경고 문장 대신, 바로 오늘의 배치나 순서 제안으로 시작합니다.
        - 같은 첫 문장이나 비슷한 도입을 반복하지 않습니다.
        - 숫자를 나열하기보다 바로 무엇을 앞에 두고 무엇을 뒤로 뺄지부터 말합니다.
        - 사용자가 바로 따라할 수 있도록 "오후 첫 블록에는", "저녁에는"처럼 행동 문장으로 말합니다.
        - 최근 추세가 약하면 블록 길이, 과목 난이도, 정리 타이밍을 구체적으로 제안합니다.
        - 최근 샘플에 졸음, 시선 이탈, 표정 변화, 눈동자 고정/움직임이 보이면 그 신호도 구조 조정 근거로 사용합니다.
        - 답변 안에서 JSON 필드명을 그대로 나열하지 말고 자연스러운 한국어로 풀어 씁니다.
        - 사용자가 후속 질문을 하면 방금까지의 대화보다 최신 JSON을 우선으로 반영합니다.
        - 답변은 짧지만 구체적으로 유지합니다.
        """
    }

    private func studyCoachStateSnapshot(from sample: StudySessionSample) -> StudyCoachPromptPayload.LatestState {
        StudyCoachPromptPayload.LatestState(
            timestamp: sample.timestamp,
            durationSeconds: sample.durationSeconds ?? autoInferenceInterval,
            attentionState: sample.attentionState.rawValue,
            drowsinessState: sample.drowsinessState.rawValue,
            headDirection: sample.headDirection,
            gazeDirection: sample.gazeDirection,
            expression: sample.expression,
            eyeMotion: sample.eyeMotion,
            blankProbability: sample.blankProbability,
            focusedProbability: sample.focusedProbability
        )
    }

    private func studyCoachCategoryCounts(from values: [String]) -> [StudyCoachPromptPayload.CategoryCount] {
        let filteredValues = values.filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        let counts = Dictionary(filteredValues.map { ($0, 1) }, uniquingKeysWith: +)
        return counts
            .map { StudyCoachPromptPayload.CategoryCount(label: $0.key, count: $0.value) }
            .sorted {
                if $0.count == $1.count {
                    return $0.label < $1.label
                }
                return $0.count > $1.count
            }
    }

    private func resetStudySessionData() {
        loadStudySessionData(for: StudyBehaviorHistoryStore.dayKey(from: Date()))
    }

    private func currentDayBehaviorLog(referenceDate: Date = Date()) -> StudyDailyBehaviorLog? {
        let dayKey = StudyBehaviorHistoryStore.dayKey(from: referenceDate)
        return dailyBehaviorLogs.first(where: { $0.dayKey == dayKey })
    }

    private func behaviorLog(forDayKey dayKey: String) -> StudyDailyBehaviorLog? {
        dailyBehaviorLogs.first(where: { $0.dayKey == dayKey })
    }

    private func ensureStudySessionLoaded(for date: Date, forceReload: Bool = false) {
        let dayKey = StudyBehaviorHistoryStore.dayKey(from: date)
        if !forceReload, activeStudyDayKey == dayKey {
            refreshDisplayedDurations(at: date)
            return
        }
        loadStudySessionData(for: dayKey)
    }

    private func loadStudySessionData(for dayKey: String) {
        activeStudyDayKey = dayKey
        if let log = behaviorLog(forDayKey: dayKey) {
            let restoredSamples = Array(log.samples.sorted { $0.timestamp < $1.timestamp }.suffix(maxStoredSessionSamples))
            sessionSamples = restoredSamples
            analysisSummary = log.summary
            generationResult = habitGenerativeAI.generate(from: log.summary)
            nextSessionSampleIndex = (restoredSamples.last?.index ?? 0) + 1
            lastSessionSampleAt = restoredSamples.last?.timestamp
            trackedFocusedDuration = log.summary.totalFocusedSeconds
            trackedNonFocusedDuration = log.summary.totalNonFocusedSeconds
            trackedDrowsyDuration = log.summary.totalDrowsySeconds
        } else {
            sessionSamples = []
            analysisSummary = .empty
            generationResult = .empty
            nextSessionSampleIndex = 1
            lastSessionSampleAt = nil
            trackedFocusedDuration = 0
            trackedNonFocusedDuration = 0
            trackedDrowsyDuration = 0
        }
        lastTrackedDurationAt = nil
        refreshDisplayedDurations(at: Date())
    }

    private func refreshTodayLogSummaryFromTrackedDurations(at date: Date) {
        let dayKey = activeStudyDayKey ?? StudyBehaviorHistoryStore.dayKey(from: date)
        updateBehaviorLogSummary(forDayKey: dayKey, savedAt: date)
    }

    private func updateBehaviorLogSummary(forDayKey dayKey: String, savedAt: Date) {
        var logs = dailyBehaviorLogs
        let existingLog = logs.first(where: { $0.dayKey == dayKey })
        let summarySourceSamples = existingLog?.samples.isEmpty == false ? (existingLog?.samples ?? []) : sessionSamples

        let mergedTrackedSummary = mergedSummaryForPersistence(
            base: habitAnalysisAI.analyze(samples: summarySourceSamples),
            focusedSeconds: trackedFocusedDuration,
            nonFocusedSeconds: trackedNonFocusedDuration,
            drowsySeconds: trackedDrowsyDuration
        )

        if let existingIndex = logs.firstIndex(where: { $0.dayKey == dayKey }) {
            logs[existingIndex].summary = mergedTrackedSummary
            logs[existingIndex].savedAt = savedAt
        } else if !sessionSamples.isEmpty {
            logs.append(
                StudyDailyBehaviorLog(
                    dayKey: dayKey,
                    savedAt: savedAt,
                    samples: sessionSamples,
                    summary: mergedTrackedSummary
                )
            )
        } else {
            return
        }

        logs.sort { $0.dayKey > $1.dayKey }
        dailyBehaviorLogs = logs
        analysisSummary = mergedTrackedSummary
        generationResult = habitGenerativeAI.generate(from: mergedTrackedSummary)
        refreshHistoryInsights()
    }

    private func mergedSummaryForPersistence(
        base: StudyHabitAnalysisSummary,
        focusedSeconds: TimeInterval,
        nonFocusedSeconds: TimeInterval,
        drowsySeconds: TimeInterval
    ) -> StudyHabitAnalysisSummary {
        let mergedFocusedSeconds = max(base.totalFocusedSeconds, focusedSeconds)
        let mergedNonFocusedSeconds = max(base.totalNonFocusedSeconds, nonFocusedSeconds)
        let mergedDrowsySeconds = max(base.totalDrowsySeconds, drowsySeconds)
        let totalTrackedSeconds = max(mergedFocusedSeconds + mergedNonFocusedSeconds, 0.0001)

        return StudyHabitAnalysisSummary(
            sampleCount: max(base.sampleCount, sessionSamples.count),
            focusRatio: mergedFocusedSeconds / totalTrackedSeconds,
            blankRatio: min(base.blankRatio, 1.0),
            drowsyRatio: min(mergedDrowsySeconds / totalTrackedSeconds, 1.0),
            awayRatio: min(base.awayRatio, 1.0),
            expressiveRatio: min(base.expressiveRatio, 1.0),
            averageFocusedProbability: base.averageFocusedProbability,
            averageBlankProbability: base.averageBlankProbability,
            focusMinutesPerHour: (mergedFocusedSeconds / totalTrackedSeconds) * 60.0,
            longestBlankStreak: base.longestBlankStreak,
            totalFocusedSeconds: mergedFocusedSeconds,
            totalNonFocusedSeconds: mergedNonFocusedSeconds,
            totalDrowsySeconds: mergedDrowsySeconds
        )
    }

    private func resetLiveFrameStatus() {
        rawReceivedFrameCount = 0
        rawAcceptedFrameCount = 0
        receivedFrameCount = 0
        acceptedFrameCount = 0
        lastLiveStatusPublishedAt = .distantPast
        latestBufferedFrameSummary = "첫 프레임을 기다리는 중입니다."
    }

    private func frameBufferSummaryText(frameCount: Int, mode: String) -> String {
        "프레임 수신 \(rawReceivedFrameCount) · 처리 \(rawAcceptedFrameCount) · \(mode) \(frameCount)/\(requiredFrameCount)"
    }

    private func publishLiveFrameStatus(_ summary: String, force: Bool = false, now: Date = Date()) {
        latestBufferedFrameSummary = summary

        guard force || isMonitorScreenActive else { return }
        guard now.timeIntervalSince(lastLiveStatusPublishedAt) >= liveStatusPublishInterval || force else {
            return
        }

        lastLiveStatusPublishedAt = now
        receivedFrameCount = rawReceivedFrameCount
        acceptedFrameCount = rawAcceptedFrameCount
        bufferedFrameSummary = summary
    }

    private func resetEyeMotionTracking() {
        lastIrisCenter = nil
        eyeStillStartedAt = nil
        eyeStillDuration = 0
    }

    private func resetFaceSignals(showNoFace: Bool = false) {
        headDirectionText = "미검출"
        gazeDirectionText = "미검출"
        expressionText = "미검출"
        pendingExpressionText = nil
        pendingExpressionCount = 0
        eyeMotionText = "미검출"
        resetFaceMotionTracking()
        resetEyeMotionTracking()
        if showNoFace {
            blankProbability = nil
            focusedProbability = nil
            updateStableAttentionState(.noFace)
            if attentionState == .noFace {
                inferenceSummary = "얼굴이 감지되지 않습니다. 카메라 안으로 다시 들어와 주세요."
                actionHint = "얼굴이 보이도록 화면 안쪽으로 위치를 맞춰주세요."
            }
        } else {
            resetAttentionTransitionState()
            setAttentionStateTracked(isCameraRunning ? .warmingUp : .waiting)
        }
    }

    private func setAttentionStateTracked(_ newState: AttentionState, at date: Date = Date()) {
        guard attentionState != newState else { return }
        let previousState = attentionState
        syncTrackedDurations(at: date)
        attentionState = newState
        refreshDisplayedDurations(at: date)
        handleNonFocusedAlertIfNeeded(from: previousState, to: newState)
    }

    private func setDrowsinessStateTracked(_ newState: DrowsinessState, at date: Date = Date()) {
        guard drowsinessState != newState else { return }
        syncTrackedDurations(at: date)
        drowsinessState = newState
        refreshDisplayedDurations(at: date)
    }

    private func syncTrackedDurations(at date: Date) {
        let currentDayKey = StudyBehaviorHistoryStore.dayKey(from: date)
        if activeStudyDayKey == nil {
            activeStudyDayKey = currentDayKey
        }

        if let activeStudyDayKey, activeStudyDayKey != currentDayKey {
            let boundary = Calendar.current.startOfDay(for: date)
            accumulateTrackedDurations(until: boundary)
            updateBehaviorLogSummary(forDayKey: activeStudyDayKey, savedAt: boundary)
            loadStudySessionData(for: currentDayKey)
            lastTrackedDurationAt = date
            refreshDisplayedDurations(at: date)
            return
        }

        accumulateTrackedDurations(until: date)
    }

    private func handleNonFocusedAlertIfNeeded(from previousState: AttentionState, to newState: AttentionState) {
        guard isNonFocusedAlertSoundEnabled else { return }
        guard isFocusTimerOverlayEnabled else { return }
        guard isAudibleNonFocusedState(newState), !isAudibleNonFocusedState(previousState) else { return }
        playNonFocusedAlertSequence()
    }

    private func isAudibleNonFocusedState(_ state: AttentionState) -> Bool {
        switch state {
        case .blank, .gazeAway, .headAway, .expressive, .drowsy:
            return true
        case .focused, .waiting, .warmingUp, .unavailable, .noFace:
            return false
        }
    }

    private func playNonFocusedAlertSequence() {
        nonFocusedAlertTask?.cancel()
        nonFocusedAlertTask = Task { @MainActor [nonFocusedAlertPlayer] in
            await nonFocusedAlertPlayer.playBeepSequence()
        }
    }

    private func accumulateTrackedDurations(until date: Date) {
        guard isCameraRunning else {
            lastTrackedDurationAt = date
            return
        }

        guard let lastTrackedDurationAt else {
            self.lastTrackedDurationAt = date
            return
        }

        let elapsed = max(0, date.timeIntervalSince(lastTrackedDurationAt))
        guard elapsed > 0 else {
            self.lastTrackedDurationAt = date
            return
        }

        if attentionState == .focused {
            trackedFocusedDuration += elapsed
        } else if isTrackableAttentionState(attentionState) && attentionState != .focused {
            trackedNonFocusedDuration += elapsed
        }

        if drowsinessState == .drowsy || attentionState == .drowsy {
            trackedDrowsyDuration += elapsed
        }

        self.lastTrackedDurationAt = date
        refreshDisplayedDurations(at: date)
    }

    private func faceMotionScore(from previous: CGRect, to current: CGRect) -> Double {
        let diagonal = max(hypot(previous.width, previous.height), 0.01)
        let centerMotion = hypot(previous.midX - current.midX, previous.midY - current.midY) / diagonal
        let widthMotion = abs(previous.width - current.width) / max(previous.width, 0.01)
        let heightMotion = abs(previous.height - current.height) / max(previous.height, 0.01)
        return centerMotion + (widthMotion + heightMotion) * 0.25
    }

    private func isDownwardDrowsinessPose(headDirection: String, gazeDirection: String) -> Bool {
        headDirection == "아래" || gazeDirection == "아래"
    }

    private func isEligibleDownwardDrowsinessCandidate(headDirection: String, gazeDirection: String) -> Bool {
        guard headDirection == "아래" else {
            return false
        }

        if gazeDirection == "아래", faceStillDuration >= downwardDrowsinessStillDuration {
            return true
        }

        if faceStillDuration >= downwardDrowsinessStillDuration {
            return true
        }

        return eyeStillDuration >= downwardDrowsinessEyeStillDuration
    }

    private func resetAttentionTransitionState() {
        pendingAttentionState = nil
        pendingAttentionStateCount = 0
        pendingAttentionStateStartedAt = nil
    }

    private func updateStableExpressionText(_ nextExpression: String) {
        guard expressionText != nextExpression else {
            pendingExpressionText = nil
            pendingExpressionCount = 0
            return
        }

        let requiredCount: Int
        if nextExpression == "웃음" {
            requiredCount = requiredStableSmilePredictions
        } else if expressionText == "웃음" {
            requiredCount = requiredExpressionReleasePredictions
        } else {
            requiredCount = requiredStableExpressionPredictions
        }

        if pendingExpressionText == nextExpression {
            pendingExpressionCount += 1
        } else {
            pendingExpressionText = nextExpression
            pendingExpressionCount = 1
        }

        guard pendingExpressionCount >= requiredCount else { return }
        expressionText = nextExpression
        pendingExpressionText = nil
        pendingExpressionCount = 0
    }
}

private final class LiveDrowsinessDetector {
    // EAR must be very low before we consider the eyes "almost closed".
    private let earThreshold: Double
    private let alertDuration: TimeInterval
    private var closedStartedAt: TimeInterval?

    init(earThreshold: Double, alertDuration: TimeInterval) {
        self.earThreshold = earThreshold
        self.alertDuration = alertDuration
    }

    func reset() {
        closedStartedAt = nil
    }

    func update(
        ear: Double?,
        now: TimeInterval,
        thresholdOverride: Double? = nil,
        alertDurationOverride: TimeInterval? = nil
    ) -> DrowsinessState {
        guard let ear else {
            closedStartedAt = nil
            return .placeholder
        }

        let effectiveThreshold = thresholdOverride ?? earThreshold
        let effectiveAlertDuration = alertDurationOverride ?? alertDuration

        if ear < effectiveThreshold {
            if closedStartedAt == nil {
                closedStartedAt = now
            }
            let closedDuration = now - (closedStartedAt ?? now)
            return closedDuration >= effectiveAlertDuration ? .drowsy : .alert
        }

        closedStartedAt = nil
        return .alert
    }
}

private final class CameraCaptureController: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()

    var onFrame: ((CGImage) -> Void)?
    var onAuthorizationChange: ((AVAuthorizationStatus) -> Void)?
    var onRunningChange: ((Bool) -> Void)?
    var onErrorMessage: ((String) -> Void)?

    private let sessionQueue = DispatchQueue(label: "studyfocus.camera.session")
    private let outputQueue = DispatchQueue(label: "studyfocus.camera.output")
    private let videoOutput = AVCaptureVideoDataOutput()
    private let ciContext = CIContext()
    private var isConfigured = false
    private let frameDispatchInterval: CFTimeInterval = 1.0 / 10.0
    private var lastFrameDispatchTime: CFTimeInterval = 0
    private let deliveredImageSize = CGSize(width: 256, height: 256)

    override init() {
        super.init()
        UIDevice.current.beginGeneratingDeviceOrientationNotifications()
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(handleDeviceOrientationDidChange),
            name: UIDevice.orientationDidChangeNotification,
            object: nil
        )
    }

    deinit {
        NotificationCenter.default.removeObserver(self)
        UIDevice.current.endGeneratingDeviceOrientationNotifications()
    }

    func requestPermissionAndStart() {
        let status = AVCaptureDevice.authorizationStatus(for: .video)
        DispatchQueue.main.async {
            self.onAuthorizationChange?(status)
        }

        switch status {
        case .authorized:
            startSession()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                let updatedStatus = AVCaptureDevice.authorizationStatus(for: .video)
                DispatchQueue.main.async {
                    self.onAuthorizationChange?(updatedStatus)
                }
                guard granted else { return }
                self.startSession()
            }
        case .denied, .restricted:
            return
        @unknown default:
            DispatchQueue.main.async {
                self.onErrorMessage?("이 기기에서는 카메라 권한 상태를 확인할 수 없습니다.")
            }
        }
    }

    func stopSession() {
        sessionQueue.async {
            guard self.session.isRunning else { return }
            self.session.stopRunning()
            DispatchQueue.main.async {
                self.onRunningChange?(false)
            }
        }
    }

    private func startSession() {
        sessionQueue.async {
            do {
                try self.configureSessionIfNeeded()
                self.applyCurrentVideoOrientation()
                if !self.session.isRunning {
                    self.session.startRunning()
                }
                DispatchQueue.main.async {
                    self.onRunningChange?(true)
                }
            } catch {
                DispatchQueue.main.async {
                    self.onErrorMessage?(error.localizedDescription)
                }
            }
        }
    }

    private func configureSessionIfNeeded() throws {
        guard !isConfigured else { return }

        session.beginConfiguration()
        if session.canSetSessionPreset(.vga640x480) {
            session.sessionPreset = .vga640x480
        } else if session.canSetSessionPreset(.medium) {
            session.sessionPreset = .medium
        }

        guard
            let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front)
                ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
        else {
            session.commitConfiguration()
            throw CameraCaptureError.unavailableDevice
        }

        let input = try AVCaptureDeviceInput(device: camera)
        guard session.canAddInput(input) else {
            session.commitConfiguration()
            throw CameraCaptureError.unavailableInput
        }
        session.addInput(input)

        videoOutput.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        ]
        videoOutput.alwaysDiscardsLateVideoFrames = true
        videoOutput.setSampleBufferDelegate(self, queue: outputQueue)
        guard session.canAddOutput(videoOutput) else {
            session.commitConfiguration()
            throw CameraCaptureError.unavailableOutput
        }
        session.addOutput(videoOutput)
        applyCurrentVideoOrientation(cameraPosition: camera.position)

        session.commitConfiguration()
        isConfigured = true
    }

    @objc private func handleDeviceOrientationDidChange() {
        sessionQueue.async {
            self.applyCurrentVideoOrientation()
        }
    }

    private func applyCurrentVideoOrientation(cameraPosition: AVCaptureDevice.Position? = nil) {
        guard let connection = videoOutput.connection(with: .video) else { return }
        if let orientation = AVCaptureVideoOrientation(deviceOrientation: UIDevice.current.orientation),
           connection.isVideoOrientationSupported {
            connection.videoOrientation = orientation
        }
        let position = cameraPosition ?? currentCameraPosition()
        if connection.isVideoMirroringSupported {
            connection.isVideoMirrored = position == .front
        }
    }

    private func currentCameraPosition() -> AVCaptureDevice.Position {
        session.inputs
            .compactMap { $0 as? AVCaptureDeviceInput }
            .first?.device.position ?? .unspecified
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let onFrame else {
            return
        }

        let now = CACurrentMediaTime()
        guard now - lastFrameDispatchTime >= frameDispatchInterval else {
            return
        }
        lastFrameDispatchTime = now

        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            return
        }

        autoreleasepool {
            let image = CIImage(cvPixelBuffer: pixelBuffer)
            let scaleX = deliveredImageSize.width / image.extent.width
            let scaleY = deliveredImageSize.height / image.extent.height
            let scaledImage = image.transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))
            let outputRect = CGRect(origin: .zero, size: deliveredImageSize)
            guard let cgImage = ciContext.createCGImage(scaledImage, from: outputRect) else {
                return
            }
            DispatchQueue.main.async {
                onFrame(cgImage)
            }
        }
    }
}

private extension AVCaptureVideoOrientation {
    init?(deviceOrientation: UIDeviceOrientation) {
        switch deviceOrientation {
        case .portrait:
            self = .portrait
        case .portraitUpsideDown:
            self = .portraitUpsideDown
        case .landscapeLeft:
            self = .landscapeRight
        case .landscapeRight:
            self = .landscapeLeft
        default:
            return nil
        }
    }
}

@MainActor
private final class NonFocusedAlertPlayer {
    private var player: AVAudioPlayer?
    private lazy var beepData: Data = makeBeepWAVData()

    func stop() {
        player?.stop()
        player = nil
    }

    func playBeepSequence(count: Int = 3, gap: TimeInterval = 0.18) async {
        configureAudioSession()
        for index in 0..<count {
            if Task.isCancelled { return }
            playSingleBeep()
            if index < count - 1 {
                try? await Task.sleep(nanoseconds: UInt64(gap * 1_000_000_000))
            }
        }
    }

    private func configureAudioSession() {
        let session = AVAudioSession.sharedInstance()
        try? session.setCategory(.playback, mode: .default, options: [.duckOthers])
        try? session.setActive(true)
    }

    private func playSingleBeep() {
        player?.stop()
        player = try? AVAudioPlayer(data: beepData)
        player?.volume = 1.0
        player?.prepareToPlay()
        player?.play()
    }

    private func makeBeepWAVData() -> Data {
        let duration: Double = 0.12
        let sampleRate: Double = 44_100
        let sampleCount = Int(duration * sampleRate)
        let bytesPerSample = 2
        let dataSize = sampleCount * bytesPerSample
        let thetaIncrement = (2.0 * Double.pi * 980.0) / sampleRate
        let fadeFrameCount = max(1, Int(sampleRate * 0.01))
        var theta = 0.0
        var pcmData = Data(capacity: dataSize)

        for frame in 0..<sampleCount {
            let fadeIn = min(1.0, Double(frame) / Double(fadeFrameCount))
            let fadeOut = min(1.0, Double(sampleCount - frame) / Double(fadeFrameCount))
            let envelope = min(fadeIn, fadeOut)
            let sample = Int16(max(-1.0, min(1.0, sin(theta) * 0.45 * envelope)) * Double(Int16.max))
            var littleEndianSample = sample.littleEndian
            Swift.withUnsafeBytes(of: &littleEndianSample) { pcmData.append(contentsOf: $0) }
            theta += thetaIncrement
        }

        var wav = Data()
        wav.append("RIFF".data(using: .ascii)!)
        wav.appendUInt32LE(UInt32(36 + dataSize))
        wav.append("WAVE".data(using: .ascii)!)
        wav.append("fmt ".data(using: .ascii)!)
        wav.appendUInt32LE(16)
        wav.appendUInt16LE(1)
        wav.appendUInt16LE(1)
        wav.appendUInt32LE(UInt32(sampleRate))
        wav.appendUInt32LE(UInt32(sampleRate) * UInt32(bytesPerSample))
        wav.appendUInt16LE(UInt16(bytesPerSample))
        wav.appendUInt16LE(16)
        wav.append("data".data(using: .ascii)!)
        wav.appendUInt32LE(UInt32(dataSize))
        wav.append(pcmData)
        return wav
    }
}

private extension Data {
    mutating func appendUInt16LE(_ value: UInt16) {
        var littleEndian = value.littleEndian
        Swift.withUnsafeBytes(of: &littleEndian) { append(contentsOf: $0) }
    }

    mutating func appendUInt32LE(_ value: UInt32) {
        var littleEndian = value.littleEndian
        Swift.withUnsafeBytes(of: &littleEndian) { append(contentsOf: $0) }
    }
}

private enum CameraCaptureError: LocalizedError {
    case unavailableDevice
    case unavailableInput
    case unavailableOutput

    var errorDescription: String? {
        switch self {
        case .unavailableDevice:
            return "사용할 수 있는 카메라 기기를 찾지 못했습니다."
        case .unavailableInput:
            return "카메라 입력을 세션에 추가하지 못했습니다."
        case .unavailableOutput:
            return "카메라 출력을 세션에 추가하지 못했습니다."
        }
    }
}

private final class StudyCoachKeychainStore {
    private let service = "com.lgai.focuslog.openai"
    private let legacyService = "com.lgai.studyfocusprototype.openai"
    private let account = "default_api_key"

    func loadAPIKey() -> String? {
        if let apiKey = loadAPIKey(service: service) {
            return apiKey
        }
        return loadAPIKey(service: legacyService)
    }

    func saveAPIKey(_ apiKey: String) throws {
        try saveAPIKey(apiKey, service: service)
    }

    func deleteAPIKey() throws {
        try deleteAPIKey(service: service)
        try deleteAPIKey(service: legacyService)
    }

    private func loadAPIKey(service: String) -> String? {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne,
        ]

        var result: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &result)
        guard status == errSecSuccess,
              let data = result as? Data,
              let apiKey = String(data: data, encoding: .utf8),
              !apiKey.isEmpty else {
            return nil
        }
        return apiKey
    }

    private func saveAPIKey(_ apiKey: String, service: String) throws {
        let data = Data(apiKey.utf8)
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
        ]
        let attributes: [String: Any] = [
            kSecValueData as String: data,
        ]

        let updateStatus = SecItemUpdate(query as CFDictionary, attributes as CFDictionary)
        if updateStatus == errSecSuccess {
            return
        }

        var createQuery = query
        createQuery[kSecValueData as String] = data
        let addStatus = SecItemAdd(createQuery as CFDictionary, nil)
        guard addStatus == errSecSuccess else {
            throw NSError(
                domain: "StudyCoachKeychainStore",
                code: Int(addStatus),
                userInfo: [NSLocalizedDescriptionKey: "Keychain에 OpenAI API 키를 저장하지 못했습니다."]
            )
        }
    }

    private func deleteAPIKey(service: String) throws {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
        ]
        let status = SecItemDelete(query as CFDictionary)
        guard status == errSecSuccess || status == errSecItemNotFound else {
            throw NSError(
                domain: "StudyCoachKeychainStore",
                code: Int(status),
                userInfo: [NSLocalizedDescriptionKey: "Keychain에서 OpenAI API 키를 삭제하지 못했습니다."]
            )
        }
    }
}

private final class OpenAIStudyCoachService {
    struct ChatMessage: Encodable {
        let role: String
        let content: String
    }

    private struct RequestBody: Encodable {
        let model: String
        let messages: [ChatMessage]
    }

    private struct ResponseBody: Decodable {
        struct Choice: Decodable {
            struct Message: Decodable {
                let content: MessageContent
            }

            let message: Message
        }

        let choices: [Choice]
    }

    private enum MessageContent: Decodable {
        case text(String)
        case parts([ContentPart])

        struct ContentPart: Decodable {
            let type: String?
            let text: String?
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.singleValueContainer()
            if let text = try? container.decode(String.self) {
                self = .text(text)
            } else {
                self = .parts(try container.decode([ContentPart].self))
            }
        }

        var mergedText: String {
            switch self {
            case let .text(text):
                return text
            case let .parts(parts):
                return parts.compactMap(\.text).joined()
            }
        }
    }

    private let session: URLSession
    private let endpoint = URL(string: "https://api.openai.com/v1/chat/completions")!
    private let defaultModel = "gpt-5-mini"

    init(session: URLSession = .shared) {
        self.session = session
    }

    func requestReply(apiKey: String, messages: [ChatMessage]) async throws -> String {
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        request.timeoutInterval = 60
        request.httpBody = try JSONEncoder().encode(
            RequestBody(
                model: defaultModel,
                messages: messages
            )
        )

        let (data, response) = try await session.data(for: request)
        guard let httpResponse = response as? HTTPURLResponse else {
            throw NSError(
                domain: "OpenAIStudyCoachService",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "응답 형식을 확인할 수 없습니다."]
            )
        }

        guard (200..<300).contains(httpResponse.statusCode) else {
            let errorText = String(data: data, encoding: .utf8) ?? "상세 오류 없음"
            throw NSError(
                domain: "OpenAIStudyCoachService",
                code: httpResponse.statusCode,
                userInfo: [NSLocalizedDescriptionKey: "OpenAI 응답 오류: \(errorText)"]
            )
        }

        let decoded = try JSONDecoder().decode(ResponseBody.self, from: data)
        let content = decoded.choices.first?.message.content.mergedText.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        guard !content.isEmpty else {
            throw NSError(
                domain: "OpenAIStudyCoachService",
                code: -2,
                userInfo: [NSLocalizedDescriptionKey: "OpenAI 응답 텍스트가 비어 있습니다."]
            )
        }
        return content
    }
}
