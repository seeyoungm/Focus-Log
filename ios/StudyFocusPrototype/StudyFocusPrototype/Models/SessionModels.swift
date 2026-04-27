import Foundation
import SwiftUI

enum LayoutMode: String, Codable {
    case portrait = "세로 모드"
    case landscape = "가로 모드"
}

enum FocusState: String, Codable {
    case focused = "집중"
    case blank = "멍때림"
    case warmingUp = "준비 중"
    case waiting = "대기 중"
    case unavailable = "사용 불가"

    var color: Color {
        switch self {
        case .focused:
            return .green
        case .blank:
            return .orange
        case .warmingUp:
            return .yellow
        case .waiting, .unavailable:
            return .gray
        }
    }

    var description: String {
        switch self {
        case .focused:
            return "지금은 집중 상태로 판단하고 있습니다."
        case .blank:
            return "집중이 풀린 상태나 멍한 상태로 판단했습니다."
        case .warmingUp:
            return "다음 예측을 위해 실시간 카메라 프레임을 모으는 중입니다."
        case .waiting:
            return "카메라 시작과 충분한 프레임 수집을 기다리는 중입니다."
        case .unavailable:
            return "모델을 아직 사용할 수 없습니다."
        }
    }
}

enum AttentionState: String, Codable {
    case focused = "집중"
    case blank = "멍때림"
    case noFace = "감지 안됨"
    case gazeAway = "시선 이탈"
    case headAway = "고개 이탈"
    case expressive = "표정 변화"
    case drowsy = "졸음"
    case warmingUp = "준비 중"
    case waiting = "대기 중"
    case unavailable = "사용 불가"

    var color: Color {
        switch self {
        case .focused:
            return .green
        case .blank:
            return .orange
        case .noFace:
            return .gray
        case .gazeAway, .headAway, .expressive:
            return .yellow
        case .drowsy:
            return .red
        case .warmingUp:
            return .yellow
        case .waiting, .unavailable:
            return .gray
        }
    }

    var description: String {
        switch self {
        case .focused:
            return "모델과 얼굴 신호 모두 공부 집중에 가깝습니다."
        case .blank:
            return "멍때림 모델 신호가 임계값을 넘었습니다."
        case .noFace:
            return "얼굴이 화면에서 감지되지 않습니다."
        case .gazeAway:
            return "눈동자/시선이 화면 밖으로 향한 것으로 보입니다."
        case .headAway:
            return "고개 방향이 정면에서 벗어난 것으로 보입니다."
        case .expressive:
            return "웃음이나 큰 입 움직임처럼 공부 외 표정 변화가 감지됐습니다."
        case .drowsy:
            return "눈 감김 기반 졸음 신호가 감지됐습니다."
        case .warmingUp:
            return "실시간 프레임과 얼굴 신호를 모으는 중입니다."
        case .waiting:
            return "카메라 시작을 기다리는 중입니다."
        case .unavailable:
            return "모델이나 카메라를 사용할 수 없습니다."
        }
    }
}

enum CameraState: String, Codable {
    case checking = "확인 중"
    case ready = "준비 완료"
    case running = "실행 중"
    case stopped = "정지됨"
    case denied = "권한 거부"
    case unavailable = "사용 불가"

    var color: Color {
        switch self {
        case .checking:
            return .yellow
        case .ready, .running:
            return .green
        case .stopped:
            return .orange
        case .denied, .unavailable:
            return .red
        }
    }

    var description: String {
        switch self {
        case .checking:
            return "전면 카메라 권한을 확인하고 있습니다."
        case .ready:
            return "카메라 설정이 끝났고 바로 시작할 수 있습니다."
        case .running:
            return "전면 카메라에서 프레임을 받아오는 중입니다."
        case .stopped:
            return "카메라 세션이 멈춰 있습니다."
        case .denied:
            return "실시간 분석을 하려면 설정에서 카메라 권한을 허용해야 합니다."
        case .unavailable:
            return "이 기기에서 사용할 수 있는 카메라 영상을 가져오지 못했습니다."
        }
    }
}

enum DrowsinessState: String, Codable {
    case alert = "정상"
    case drowsy = "졸음"
    case placeholder = "미연결"

    var color: Color {
        switch self {
        case .alert:
            return .green
        case .drowsy:
            return .red
        case .placeholder:
            return .gray
        }
    }

    var description: String {
        switch self {
        case .alert:
            return "현재는 눈 상태가 정상으로 표시됩니다."
        case .drowsy:
            return "졸음 상태를 보여주는 데모용 표시입니다."
        case .placeholder:
            return "나중에 눈 감지 모델이나 규칙 기반 로직을 연결할 자리입니다."
        }
    }
}

enum ModelAvailability {
    case searching
    case ready(name: String)
    case missing
    case failed(message: String)

    var title: String {
        switch self {
        case .searching:
            return "검색 중"
        case let .ready(name):
            return "준비 완료: \(name)"
        case .missing:
            return "모델 없음"
        case let .failed(message):
            return "실패: \(message)"
        }
    }

    var color: Color {
        switch self {
        case .searching:
            return .yellow
        case .ready:
            return .green
        case .missing, .failed:
            return .orange
        }
    }
}

struct VideoInferenceReport {
    let blankProbability: Double
    let focusedProbability: Double
    let predictedLabel: String
    let sampledFrameCount: Int
}

struct StudySessionSample: Identifiable, Codable {
    let id: UUID
    let index: Int
    let timestamp: Date
    let durationSeconds: Double?
    let blankProbability: Double
    let focusedProbability: Double
    let attentionState: AttentionState
    let drowsinessState: DrowsinessState
    let headDirection: String
    let gazeDirection: String
    let expression: String
    let eyeMotion: String
}

struct StudySessionChartPage: Identifiable {
    let id: Int
    let pageNumber: Int
    let totalPages: Int
    let samples: [StudySessionSample]
}

struct StudyHabitAnalysisSummary: Codable {
    let sampleCount: Int
    let focusRatio: Double
    let blankRatio: Double
    let drowsyRatio: Double
    let awayRatio: Double
    let expressiveRatio: Double
    let averageFocusedProbability: Double
    let averageBlankProbability: Double
    let focusMinutesPerHour: Double
    let longestBlankStreak: Int
    let totalFocusedSeconds: Double
    let totalNonFocusedSeconds: Double
    let totalDrowsySeconds: Double

    init(
        sampleCount: Int,
        focusRatio: Double,
        blankRatio: Double,
        drowsyRatio: Double,
        awayRatio: Double,
        expressiveRatio: Double,
        averageFocusedProbability: Double,
        averageBlankProbability: Double,
        focusMinutesPerHour: Double,
        longestBlankStreak: Int,
        totalFocusedSeconds: Double,
        totalNonFocusedSeconds: Double,
        totalDrowsySeconds: Double
    ) {
        self.sampleCount = sampleCount
        self.focusRatio = focusRatio
        self.blankRatio = blankRatio
        self.drowsyRatio = drowsyRatio
        self.awayRatio = awayRatio
        self.expressiveRatio = expressiveRatio
        self.averageFocusedProbability = averageFocusedProbability
        self.averageBlankProbability = averageBlankProbability
        self.focusMinutesPerHour = focusMinutesPerHour
        self.longestBlankStreak = longestBlankStreak
        self.totalFocusedSeconds = totalFocusedSeconds
        self.totalNonFocusedSeconds = totalNonFocusedSeconds
        self.totalDrowsySeconds = totalDrowsySeconds
    }

    private enum CodingKeys: String, CodingKey {
        case sampleCount
        case focusRatio
        case blankRatio
        case drowsyRatio
        case awayRatio
        case expressiveRatio
        case averageFocusedProbability
        case averageBlankProbability
        case focusMinutesPerHour
        case longestBlankStreak
        case totalFocusedSeconds
        case totalNonFocusedSeconds
        case totalDrowsySeconds
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            sampleCount: try container.decodeIfPresent(Int.self, forKey: .sampleCount) ?? 0,
            focusRatio: try container.decodeIfPresent(Double.self, forKey: .focusRatio) ?? 0,
            blankRatio: try container.decodeIfPresent(Double.self, forKey: .blankRatio) ?? 0,
            drowsyRatio: try container.decodeIfPresent(Double.self, forKey: .drowsyRatio) ?? 0,
            awayRatio: try container.decodeIfPresent(Double.self, forKey: .awayRatio) ?? 0,
            expressiveRatio: try container.decodeIfPresent(Double.self, forKey: .expressiveRatio) ?? 0,
            averageFocusedProbability: try container.decodeIfPresent(Double.self, forKey: .averageFocusedProbability) ?? 0,
            averageBlankProbability: try container.decodeIfPresent(Double.self, forKey: .averageBlankProbability) ?? 0,
            focusMinutesPerHour: try container.decodeIfPresent(Double.self, forKey: .focusMinutesPerHour) ?? 0,
            longestBlankStreak: try container.decodeIfPresent(Int.self, forKey: .longestBlankStreak) ?? 0,
            totalFocusedSeconds: try container.decodeIfPresent(Double.self, forKey: .totalFocusedSeconds) ?? 0,
            totalNonFocusedSeconds: try container.decodeIfPresent(Double.self, forKey: .totalNonFocusedSeconds) ?? 0,
            totalDrowsySeconds: try container.decodeIfPresent(Double.self, forKey: .totalDrowsySeconds) ?? 0
        )
    }

    static let empty = StudyHabitAnalysisSummary(
        sampleCount: 0,
        focusRatio: 0,
        blankRatio: 0,
        drowsyRatio: 0,
        awayRatio: 0,
        expressiveRatio: 0,
        averageFocusedProbability: 0,
        averageBlankProbability: 0,
        focusMinutesPerHour: 0,
        longestBlankStreak: 0,
        totalFocusedSeconds: 0,
        totalNonFocusedSeconds: 0,
        totalDrowsySeconds: 0
    )
}

struct StudyHabitRecommendation: Identifiable {
    enum Tone: Codable {
        case positive
        case caution
        case recovery
    }

    let id = UUID()
    let title: String
    let message: String
    let tone: Tone
}

extension StudyHabitRecommendation: Codable {}

struct StudyHabitGenerationResult {
    let headline: String
    let recommendations: [StudyHabitRecommendation]

    static let empty = StudyHabitGenerationResult(
        headline: "데이터가 쌓이면 학습 습관 추천을 보여드립니다.",
        recommendations: []
    )
}

struct StudyDailyBehaviorLog: Identifiable, Codable {
    var id: String { dayKey }
    let dayKey: String
    var savedAt: Date
    var samples: [StudySessionSample]
    var summary: StudyHabitAnalysisSummary
}

enum StudyFocusPeriod: String, CaseIterable, Codable {
    case dawn = "새벽"
    case morning = "오전"
    case afternoon = "오후"
    case evening = "저녁"

    static func from(_ date: Date, calendar: Calendar) -> StudyFocusPeriod {
        let hour = calendar.component(.hour, from: date)
        switch hour {
        case 5..<10:
            return .morning
        case 10..<16:
            return .afternoon
        case 16..<23:
            return .evening
        default:
            return .dawn
        }
    }
}

struct StudyHistoryAnalysisSummary: Codable {
    let dayCount: Int
    let totalSampleCount: Int
    let averageFocusMinutesPerHour: Double
    let averageBlankProbability: Double
    let bestDayKey: String?
    let bestDayFocusMinutesPerHour: Double
    let weakestDayKey: String?
    let weakestDayFocusMinutesPerHour: Double
    let strongestPeriod: StudyFocusPeriod
    let strongestPeriodFocusRatio: Double
    let weakestPeriod: StudyFocusPeriod
    let weakestPeriodFocusRatio: Double
    let highDrowsyDayCount: Int
    let highAwayDayCount: Int
    let recentFocusTrendPerHour: Double

    static let empty = StudyHistoryAnalysisSummary(
        dayCount: 0,
        totalSampleCount: 0,
        averageFocusMinutesPerHour: 0,
        averageBlankProbability: 0,
        bestDayKey: nil,
        bestDayFocusMinutesPerHour: 0,
        weakestDayKey: nil,
        weakestDayFocusMinutesPerHour: 0,
        strongestPeriod: .morning,
        strongestPeriodFocusRatio: 0,
        weakestPeriod: .morning,
        weakestPeriodFocusRatio: 0,
        highDrowsyDayCount: 0,
        highAwayDayCount: 0,
        recentFocusTrendPerHour: 0
    )
}

struct StudyStructureGenerationResult: Codable {
    let headline: String
    let recommendations: [StudyHabitRecommendation]

    static let empty = StudyStructureGenerationResult(
        headline: "날짜별 로그가 쌓이면 공부 구조 추천을 보여드립니다.",
        recommendations: []
    )
}

enum StudyCoachMessageRole: String, Codable {
    case assistant
    case user

    var apiRole: String {
        switch self {
        case .assistant:
            return "assistant"
        case .user:
            return "user"
        }
    }
}

struct StudyCoachChatMessage: Identifiable, Equatable {
    let id: UUID
    let role: StudyCoachMessageRole
    var text: String
    var displayedText: String
    let createdAt: Date
    var isStreaming: Bool
}

struct StudyCoachPromptPayload: Encodable {
    struct RecommendationSnippet: Encodable {
        let title: String
        let message: String
    }

    struct CategoryCount: Encodable {
        let label: String
        let count: Int
    }

    struct CurrentSession: Encodable {
        let sampleCount: Int
        let totalFocusedSeconds: Double
        let totalNonFocusedSeconds: Double
        let totalDrowsySeconds: Double
        let focusRatio: Double
        let blankRatio: Double
        let focusMinutesPerHour: Double
        let averageFocusedProbability: Double
        let averageBlankProbability: Double
        let drowsyRatio: Double
        let awayRatio: Double
        let expressiveRatio: Double
        let longestBlankStreak: Int
    }

    struct History: Encodable {
        let dayCount: Int
        let totalSampleCount: Int
        let averageFocusMinutesPerHour: Double
        let averageBlankProbability: Double
        let strongestPeriod: String
        let strongestPeriodFocusRatio: Double
        let weakestPeriod: String
        let weakestPeriodFocusRatio: Double
        let highDrowsyDayCount: Int
        let highAwayDayCount: Int
        let recentFocusTrendPerHour: Double
        let bestDayKey: String?
        let bestDayFocusMinutesPerHour: Double
        let weakestDayKey: String?
        let weakestDayFocusMinutesPerHour: Double
    }

    struct DailySnapshot: Encodable {
        let dayKey: String
        let sampleCount: Int
        let totalFocusedSeconds: Double
        let totalNonFocusedSeconds: Double
        let totalDrowsySeconds: Double
        let focusMinutesPerHour: Double
        let averageBlankProbability: Double
        let drowsyRatio: Double
        let awayRatio: Double
        let expressiveRatio: Double
    }

    struct LatestState: Encodable {
        let timestamp: Date
        let durationSeconds: Double
        let attentionState: String
        let drowsinessState: String
        let headDirection: String
        let gazeDirection: String
        let expression: String
        let eyeMotion: String
        let blankProbability: Double
        let focusedProbability: Double
    }

    struct SignalBreakdown: Encodable {
        let attentionStates: [CategoryCount]
        let drowsinessStates: [CategoryCount]
        let headDirections: [CategoryCount]
        let gazeDirections: [CategoryCount]
        let expressions: [CategoryCount]
        let eyeMotions: [CategoryCount]
    }

    let generatedAt: Date
    let currentSession: CurrentSession
    let history: History
    let recentDays: [DailySnapshot]
    let allDays: [DailySnapshot]
    let latestState: LatestState?
    let recentSignalBreakdown: SignalBreakdown
    let recentSessionSamples: [LatestState]
    let liveRecommendations: [RecommendationSnippet]
    let structureRecommendations: [RecommendationSnippet]

    func prettyPrintedJSONString() -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        guard let data = try? encoder.encode(self),
              let string = String(data: data, encoding: .utf8) else {
            return "{}"
        }
        return string
    }
}

struct StudyCoachLocalFallbackAI {
    func initialMessage(from payload: StudyCoachPromptPayload) -> String {
        let focusMinutes = Int(payload.currentSession.focusMinutesPerHour.rounded())
        let blankPercent = Int((payload.currentSession.averageBlankProbability * 100).rounded())
        let drowsyPercent = Int((payload.currentSession.drowsyRatio * 100).rounded())
        let strongestPeriod = payload.history.strongestPeriod
        let weakestPeriod = payload.history.weakestPeriod
        let blockMinutes = suggestedFocusBlockMinutes(
            focusMinutes: focusMinutes,
            blankPercent: blankPercent
        )
        let resetMinutes = suggestedResetMinutes(
            drowsyRatio: payload.currentSession.drowsyRatio,
            awayRatio: payload.currentSession.awayRatio
        )
        let followupBlockMinutes = suggestedFollowupBlockMinutes(
            primaryBlockMinutes: blockMinutes,
            resetMinutes: resetMinutes
        )
        let wrapUpMinutes = max(60 - blockMinutes - resetMinutes - followupBlockMinutes, 5)
        let weakestPeriodTask = weakestPeriodFallbackTask(weakestPeriod)
        let strongestPeriodTask = strongestPeriodPrimaryTask(strongestPeriod)
        let trendLine = initialTrendLine(payload: payload)
        let timePlacementLine = naturalTimePlacementLine(
            strongerPeriod: strongestPeriod,
            strongerTask: strongestPeriodTask,
            weakerPeriod: weakestPeriod,
            weakerTask: weakestPeriodTask
        )
        let recoveryLine: String
        if payload.currentSession.longestBlankStreak >= 5 {
            recoveryLine = "한 번 흐트러지면 길게 이어지는 편이라, 끊기는 순간 바로 문제 풀이를 멈추고 3줄 요약이나 체크 표시 같은 짧은 정리 작업으로 갈아타는 쪽이 좋습니다."
        } else if payload.currentSession.awayRatio >= 0.20 {
            recoveryLine = "집중이 끊기는 원인이 피로보다 시선 이탈에 가까워 보여, 약한 시간대에는 읽기보다 손을 쓰는 과목으로 바꾸는 편이 더 안정적입니다."
        } else if payload.currentSession.drowsyRatio >= 0.10 {
            recoveryLine = "졸음 비율이 올라가는 구간은 버티기보다 블록 종료 시점을 당기는 편이 점수 손해가 적습니다."
        } else {
            recoveryLine = "지금 패턴은 완전히 무너진다기보다 중간에 한번씩 리듬이 끊기는 쪽이라, 정리 시간을 짧게 자주 넣는 편이 잘 맞습니다."
        }

        return """
        \(trendLine)

        추천 구조는 이렇습니다.
        1. \(timePlacementLine)
        2. 첫 블록은 \(blockMinutes)분 정도로 잡고 가장 무거운 작업을 먼저 두세요. 블록 끝 \(resetMinutes)분은 채점보다 오답 원인 표시처럼 짧게 끊는 편이 더 맞습니다.
        3. \(drowsyPercent >= 10 ? "버티는 쪽보다 \(followupBlockMinutes)분쯤에서 먼저 정리 단계로 꺾는 편이 더 낫습니다." : recoveryLine)

        60분 예시: \(blockMinutes)분 핵심 과목 -> \(resetMinutes)분 표시 정리 -> \(followupBlockMinutes)분 응용/복습 -> \(wrapUpMinutes)분 오답 체크
        """
    }

    func reply(to question: String, payload: StudyCoachPromptPayload) -> String {
        let trimmedQuestion = question.trimmingCharacters(in: .whitespacesAndNewlines)
        let focusMinutes = Int(payload.currentSession.focusMinutesPerHour.rounded())
        let blankPercent = Int((payload.currentSession.averageBlankProbability * 100).rounded())
        let drowsyPercent = Int((payload.currentSession.drowsyRatio * 100).rounded())
        let strongestPeriod = payload.history.strongestPeriod
        let weakestPeriod = payload.history.weakestPeriod
        let blockMinutes = suggestedFocusBlockMinutes(
            focusMinutes: focusMinutes,
            blankPercent: blankPercent
        )
        let resetMinutes = suggestedResetMinutes(
            drowsyRatio: payload.currentSession.drowsyRatio,
            awayRatio: payload.currentSession.awayRatio
        )
        let followupBlockMinutes = suggestedFollowupBlockMinutes(
            primaryBlockMinutes: blockMinutes,
            resetMinutes: resetMinutes
        )

        if trimmedQuestion.contains("휴식") || trimmedQuestion.contains("쉬") {
            return """
            한 번에 오래 버티기보다 \(blockMinutes)분 공부 후 \(resetMinutes)분 정리/휴식을 넣는 쪽이 더 잘 맞습니다.

            특히 \(periodLeadPhrase(weakestPeriod))에는 휴식 뒤 바로 새 과목을 여는 것보다, 직전 블록에서 막힌 문제만 다시 보는 식으로 낮은 강도의 연결 작업을 두는 편이 덜 흔들립니다.
            """
        }

        if trimmedQuestion.contains("졸음") {
            return """
            지금은 졸음을 참는 것보다 배치를 바꾸는 쪽이 낫습니다.

            \(periodLeadPhrase(strongestPeriod))에는 새 개념이나 긴 문제 풀이를 두고, \(periodLeadPhrase(weakestPeriod))에는 암기 확인이나 오답 정리처럼 답이 빨리 나오는 작업으로 내려 두세요.
            """
        }

        if trimmedQuestion.contains("과목") || trimmedQuestion.contains("순서") {
            return """
            과목 순서는 시간대에 맞춰 끊는 편이 좋습니다.

            1. \(periodLeadPhrase(strongestPeriod)): 새 개념, 계산량 많은 문제, 서술형처럼 머리를 많이 쓰는 과목
            2. 중간 블록: 방금 푼 내용의 응용 문제
            3. \(periodLeadPhrase(weakestPeriod)): 오답 분류, 암기 확인, 필기 정리처럼 회전이 빠른 작업

            지금 패턴에서는 약한 시간대에 무거운 과목을 억지로 붙드는 방식이 가장 비효율적입니다.
            """
        }

        if trimmedQuestion.contains("시간표") || trimmedQuestion.contains("루틴") || trimmedQuestion.contains("구조") {
            return """
            지금 패턴에는 한 번에 길게 미는 구조보다 두 블록으로 나누는 쪽이 더 맞습니다.

            1. 시작 \(blockMinutes)분: \(periodLeadPhrase(strongestPeriod))에 둘 핵심 과목 1개
            2. \(resetMinutes)분: 정답 확인보다 막힌 지점 표시
            3. 다음 \(followupBlockMinutes)분: 응용 문제나 복습
            4. 마지막 \(resetMinutes)분: 다음 블록에 넘길 문제만 적기

            정리 시간을 아예 빼버리면 오히려 다음 블록 시작 속도가 더 느려질 가능성이 큽니다.
            """
        }

        let endings = [
            "\(periodLeadPhrase(strongestPeriod))에는 무거운 작업을 몰고, \(periodLeadPhrase(weakestPeriod))에는 가벼운 복습으로 내리는 구조가 가장 손해가 적습니다. 원하시면 쉬는 길이, 과목 순서, 1시간 루틴 중 하나로 좁혀드릴 수 있습니다.",
            "\(periodLeadPhrase(strongestPeriod)) 블록은 핵심 과목으로 열고, \(periodLeadPhrase(weakestPeriod))에는 정리 과목으로 낮추는 쪽이 더 맞습니다. 원하시면 바로 60분 루틴으로 잘라드릴 수 있습니다.",
            "지금 패턴이면 무거운 과목을 하루 내내 끌고 가기보다 \(periodLeadPhrase(strongestPeriod))에 몰아두는 편이 낫습니다. 원하시면 과목 순서만 따로 다시 짜드릴 수 있습니다.",
        ]

        return endings[variationIndex(from: payload, extraSeed: trimmedQuestion.count) % endings.count]
    }

    private func initialTrendLine(payload: StudyCoachPromptPayload) -> String {
        let positiveVariants = [
            "오늘은 흐름을 크게 흔들지 말고 잘 붙는 순서를 그대로 밀어가는 편이 낫습니다.",
            "지금은 과목을 자주 바꾸기보다 잘 붙는 블록을 유지하는 쪽이 더 맞습니다.",
            "오늘은 시작만 안정적으로 붙이면 뒤쪽까지 이어갈 가능성이 높습니다.",
        ]
        let negativeVariants = [
            "처음부터 길게 밀기보다 짧게 리듬을 붙인 뒤 두 번째 블록에서 올리는 편이 더 맞습니다.",
            "첫 블록은 가볍게 열고 두 번째 블록에서 핵심 과목으로 넘어가는 쪽이 덜 무너집니다.",
            "시작부터 무거운 과목을 오래 끌기보다 짧게 붙인 뒤 다음 블록에서 길이를 올리는 편이 낫습니다.",
            "초반은 속도를 붙이는 구간으로 쓰고, 본게임은 두 번째 블록에서 여는 편이 더 안정적입니다.",
        ]

        let variants = payload.history.recentFocusTrendPerHour >= 0 ? positiveVariants : negativeVariants
        return variants[variationIndex(from: payload, extraSeed: 7) % variants.count]
    }

    private func variationIndex(from payload: StudyCoachPromptPayload, extraSeed: Int = 0) -> Int {
        let second = Calendar.current.component(.second, from: payload.generatedAt)
        return payload.currentSession.sampleCount
            + payload.history.dayCount
            + payload.history.totalSampleCount
            + second
            + extraSeed
    }

    private func suggestedFocusBlockMinutes(focusMinutes: Int, blankPercent: Int) -> Int {
        if focusMinutes >= 40 && blankPercent <= 28 {
            return 40
        }
        if focusMinutes >= 32 && blankPercent <= 40 {
            return 30
        }
        if focusMinutes >= 24 {
            return 25
        }
        return 20
    }

    private func suggestedResetMinutes(drowsyRatio: Double, awayRatio: Double) -> Int {
        if drowsyRatio >= 0.12 || awayRatio >= 0.20 {
            return 7
        }
        if drowsyRatio >= 0.08 || awayRatio >= 0.12 {
            return 6
        }
        return 5
    }

    private func suggestedFollowupBlockMinutes(primaryBlockMinutes: Int, resetMinutes: Int) -> Int {
        let capped = min(primaryBlockMinutes - 5, 30)
        let remainingCap = 60 - primaryBlockMinutes - resetMinutes - 5
        return max(min(capped, remainingCap), 12)
    }

    private func strongestPeriodPrimaryTask(_ strongestPeriod: String) -> String {
        switch strongestPeriod {
        case "아침", "오전":
            return "새 개념 정리나 계산량이 큰 문제"
        case "오후":
            return "응용 문제 풀이와 실전형 문항"
        case "저녁", "밤":
            return "서술형 정리나 긴 독해 문제"
        default:
            return "집중이 많이 필요한 핵심 과목"
        }
    }

    private func weakestPeriodFallbackTask(_ weakestPeriod: String) -> String {
        switch weakestPeriod {
        case "아침", "오전":
            return "몸이 덜 풀린 시간을 고려해 전날 오답 확인이나 간단한 암기 체크"
        case "오후":
            return "집중이 퍼지기 쉬우니 필기 재정리나 짧은 복습 문제"
        case "저녁", "밤":
            return "기억 확인, 오답 분류, 제출 전 정리 같은 짧은 작업"
        default:
            return "복습이나 오답 정리처럼 회전이 빠른 작업"
        }
    }

    private func periodLeadPhrase(_ period: String) -> String {
        switch period {
        case "아침", "오전":
            return "오전 초반"
        case "오후":
            return "오후"
        case "저녁":
            return "저녁"
        case "밤":
            return "밤"
        default:
            return "\(period) 무렵"
        }
    }

    private func naturalTimePlacementLine(
        strongerPeriod: String,
        strongerTask: String,
        weakerPeriod: String,
        weakerTask: String
    ) -> String {
        "\(periodLeadPhrase(strongerPeriod))에는 \(strongerTask)을 먼저 두고, \(periodLeadPhrase(weakerPeriod))에는 \(weakerTask)로 내려서 흐름이 끊기기 전에 과목 강도를 낮춰주세요."
    }
}

struct StudyHabitAnalysisAI {
    func analyze(samples: [StudySessionSample]) -> StudyHabitAnalysisSummary {
        guard !samples.isEmpty else {
            return .empty
        }

        let trackedSamples = samples.filter { ![.waiting, .warmingUp, .unavailable, .noFace].contains($0.attentionState) }
        guard !trackedSamples.isEmpty else {
            return .empty
        }

        var focusedSeconds = 0.0
        var blankSeconds = 0.0
        var drowsySeconds = 0.0
        var awaySeconds = 0.0
        var expressiveSeconds = 0.0

        for sample in trackedSamples {
            let durationSeconds = min(max(sample.durationSeconds ?? 0.45, 0.15), 1.2)

            if sample.attentionState == .focused {
                focusedSeconds += durationSeconds
            } else {
                if sample.attentionState == .blank {
                    blankSeconds += durationSeconds
                }
                if [.gazeAway, .headAway].contains(sample.attentionState) {
                    awaySeconds += durationSeconds
                }
                if sample.attentionState == .expressive {
                    expressiveSeconds += durationSeconds
                }
            }

            if sample.drowsinessState == .drowsy || sample.attentionState == .drowsy {
                drowsySeconds += durationSeconds
            }
        }

        let nonFocusedSeconds = max(trackedSamples.reduce(0.0) {
            $0 + min(max($1.durationSeconds ?? 0.45, 0.15), 1.2)
        } - focusedSeconds, 0)
        let averageFocusedProbability = samples.map(\.focusedProbability).reduce(0, +) / Double(samples.count)
        let averageBlankProbability = samples.map(\.blankProbability).reduce(0, +) / Double(samples.count)

        var longestBlankStreak = 0
        var currentBlankStreak = 0
        for sample in samples {
            if sample.attentionState == .blank {
                currentBlankStreak += 1
                longestBlankStreak = max(longestBlankStreak, currentBlankStreak)
            } else {
                currentBlankStreak = 0
            }
        }

        let totalTrackedSeconds = max(focusedSeconds + nonFocusedSeconds, 0.0001)
        return StudyHabitAnalysisSummary(
            sampleCount: samples.count,
            focusRatio: focusedSeconds / totalTrackedSeconds,
            blankRatio: blankSeconds / totalTrackedSeconds,
            drowsyRatio: drowsySeconds / totalTrackedSeconds,
            awayRatio: awaySeconds / totalTrackedSeconds,
            expressiveRatio: expressiveSeconds / totalTrackedSeconds,
            averageFocusedProbability: averageFocusedProbability,
            averageBlankProbability: averageBlankProbability,
            focusMinutesPerHour: (focusedSeconds / totalTrackedSeconds) * 60.0,
            longestBlankStreak: longestBlankStreak,
            totalFocusedSeconds: focusedSeconds,
            totalNonFocusedSeconds: nonFocusedSeconds,
            totalDrowsySeconds: drowsySeconds
        )
    }
}

struct StudyHistoryAnalysisAI {
    private let calendar = Calendar(identifier: .gregorian)

    func analyze(logs: [StudyDailyBehaviorLog]) -> StudyHistoryAnalysisSummary {
        guard !logs.isEmpty else {
            return .empty
        }

        let sortedLogs = logs.sorted { $0.dayKey < $1.dayKey }
        let totalSamples = sortedLogs.reduce(0) { $0 + $1.samples.count }
        let averageFocusMinutesPerHour = sortedLogs.map(\.summary.focusMinutesPerHour).reduce(0, +) / Double(sortedLogs.count)
        let averageBlankProbability = sortedLogs.map(\.summary.averageBlankProbability).reduce(0, +) / Double(sortedLogs.count)
        let bestDay = sortedLogs.max { $0.summary.focusMinutesPerHour < $1.summary.focusMinutesPerHour }
        let weakestDay = sortedLogs.min { $0.summary.focusMinutesPerHour < $1.summary.focusMinutesPerHour }
        let highDrowsyDayCount = sortedLogs.filter { $0.summary.drowsyRatio >= 0.12 }.count
        let highAwayDayCount = sortedLogs.filter { $0.summary.awayRatio >= 0.20 }.count

        let periodRatios = StudyFocusPeriod.allCases.map { period -> (StudyFocusPeriod, Double) in
            let periodSamples = sortedLogs.flatMap(\.samples).filter {
                StudyFocusPeriod.from($0.timestamp, calendar: calendar) == period
            }
            guard !periodSamples.isEmpty else {
                return (period, 0)
            }
            let focusedCount = periodSamples.filter { $0.attentionState == .focused }.count
            return (period, Double(focusedCount) / Double(periodSamples.count))
        }

        let strongestPeriod = periodRatios.max { $0.1 < $1.1 } ?? (.morning, 0)
        let weakestPeriod = periodRatios.min { $0.1 < $1.1 } ?? (.morning, 0)

        let recentDays = Array(sortedLogs.suffix(3))
        let previousDays = Array(sortedLogs.dropLast(min(3, sortedLogs.count)).suffix(3))
        let recentAverage = recentDays.isEmpty
            ? 0
            : recentDays.map(\.summary.focusMinutesPerHour).reduce(0, +) / Double(recentDays.count)
        let previousAverage = previousDays.isEmpty
            ? recentAverage
            : previousDays.map(\.summary.focusMinutesPerHour).reduce(0, +) / Double(previousDays.count)

        return StudyHistoryAnalysisSummary(
            dayCount: sortedLogs.count,
            totalSampleCount: totalSamples,
            averageFocusMinutesPerHour: averageFocusMinutesPerHour,
            averageBlankProbability: averageBlankProbability,
            bestDayKey: bestDay?.dayKey,
            bestDayFocusMinutesPerHour: bestDay?.summary.focusMinutesPerHour ?? 0,
            weakestDayKey: weakestDay?.dayKey,
            weakestDayFocusMinutesPerHour: weakestDay?.summary.focusMinutesPerHour ?? 0,
            strongestPeriod: strongestPeriod.0,
            strongestPeriodFocusRatio: strongestPeriod.1,
            weakestPeriod: weakestPeriod.0,
            weakestPeriodFocusRatio: weakestPeriod.1,
            highDrowsyDayCount: highDrowsyDayCount,
            highAwayDayCount: highAwayDayCount,
            recentFocusTrendPerHour: recentAverage - previousAverage
        )
    }
}

struct StudyHabitGenerativeAI {
    func generate(from summary: StudyHabitAnalysisSummary) -> StudyHabitGenerationResult {
        guard summary.sampleCount > 0 else {
            return .empty
        }

        var headline = "현재 세션은 전반적으로 안정적인 편입니다."
        if summary.focusRatio < 0.45 {
            headline = "집중 유지 시간이 짧아서 학습 리듬 조정이 필요합니다."
        } else if summary.drowsyRatio > 0.12 {
            headline = "집중력보다 피로 회복이 먼저 필요한 세션으로 보입니다."
        } else if summary.awayRatio > 0.20 {
            headline = "시선과 고개 이탈이 많아 학습 환경 조정이 필요합니다."
        }

        var recommendations: [StudyHabitRecommendation] = []

        if summary.focusRatio < 0.45 || summary.longestBlankStreak >= 4 {
            recommendations.append(
                StudyHabitRecommendation(
                    title: "집중 구간 짧음",
                    message: "25분 공부, 5분 휴식처럼 짧은 타이머 학습으로 리듬을 다시 잡아보세요.",
                    tone: .caution
                )
            )
        }

        if summary.drowsyRatio > 0.12 {
            recommendations.append(
                StudyHabitRecommendation(
                    title: "피로 회복 우선",
                    message: "자리에서 2~3분 정도 일어나 스트레칭하고 물을 마신 뒤 다시 시작하는 흐름을 추천합니다.",
                    tone: .recovery
                )
            )
        }

        if summary.awayRatio > 0.20 {
            recommendations.append(
                StudyHabitRecommendation(
                    title: "시선 이탈 많음",
                    message: "책이나 태블릿을 눈높이보다 약간 아래에 두고, 주변 알림이 보이지 않게 정리해 보세요.",
                    tone: .caution
                )
            )
        }

        if summary.expressiveRatio > 0.18 {
            recommendations.append(
                StudyHabitRecommendation(
                    title: "표정 변화 잦음",
                    message: "공부 시작 전에 오늘 할 분량을 한 줄로 적어두면 잡생각이나 반응성 행동을 줄이는 데 도움이 됩니다.",
                    tone: .positive
                )
            )
        }

        if recommendations.isEmpty {
            recommendations.append(
                StudyHabitRecommendation(
                    title: "현재 습관 유지",
                    message: "지금처럼 얼굴과 시선을 학습 대상에 유지하는 패턴이 좋습니다. 같은 자세로 20~30분 단위 학습을 이어가 보세요.",
                    tone: .positive
                )
            )
        }

        return StudyHabitGenerationResult(
            headline: headline,
            recommendations: Array(recommendations.prefix(3))
        )
    }
}

struct StudyStructureGenerativeAI {
    func generate(from summary: StudyHistoryAnalysisSummary) -> StudyStructureGenerationResult {
        guard summary.dayCount > 0 else {
            return .empty
        }

        let headline: String
        switch summary.strongestPeriod {
        case .morning:
            headline = "누적 기록상 오전 몰입형 공부 구조가 가장 잘 맞습니다."
        case .afternoon:
            headline = "누적 기록상 오후 집중형 공부 구조가 가장 안정적입니다."
        case .evening:
            headline = "누적 기록상 저녁 재집중형 구조가 가장 잘 맞습니다."
        case .dawn:
            headline = "누적 기록상 늦은 밤보다 짧고 선명한 블록 구성이 더 유리합니다."
        }

        var recommendations: [StudyHabitRecommendation] = []

        let structureMessage: String
        switch summary.strongestPeriod {
        case .morning:
            structureMessage = "추천 구조: 오전에 40분 몰입 + 10분 휴식 블록을 2회 먼저 배치하고, 오후는 25분 복습 블록으로 가볍게 이어가세요."
        case .afternoon:
            structureMessage = "추천 구조: 오전에는 예열용 20분 계획 정리, 오후에는 35분 몰입 + 7분 휴식 블록을 중심으로 과목 핵심 작업을 배치하세요."
        case .evening:
            structureMessage = "추천 구조: 낮에는 가벼운 예습과 정리, 저녁에는 30분 몰입 + 5분 휴식 블록을 3회 반복하는 방식이 잘 맞습니다."
        case .dawn:
            structureMessage = "추천 구조: 늦은 시간에는 20분 핵심 학습 + 5분 정리처럼 짧은 블록으로 끊고, 무거운 과목은 다른 시간대로 옮기세요."
        }

        recommendations.append(
            StudyHabitRecommendation(
                title: "시간대 구조 추천",
                message: structureMessage,
                tone: .positive
            )
        )

        if summary.highDrowsyDayCount >= max(1, summary.dayCount / 3) {
            recommendations.append(
                StudyHabitRecommendation(
                    title: "피로 대비 구조",
                    message: "졸음이 잦은 날이 많아서 어려운 과목은 \(summary.strongestPeriod.rawValue)에 두고, \(summary.weakestPeriod.rawValue)에는 암기 확인이나 오답 정리처럼 가벼운 작업을 배치하는 편이 좋습니다.",
                    tone: .recovery
                )
            )
        }

        if summary.highAwayDayCount >= max(1, summary.dayCount / 3) {
            recommendations.append(
                StudyHabitRecommendation(
                    title: "환경 고정 루틴",
                    message: "시선 이탈이 잦은 날이 반복돼서 공부 시작 전 3분 동안 책 위치, 알림 차단, 물 준비까지 끝내는 고정 루틴을 두는 것을 추천합니다.",
                    tone: .caution
                )
            )
        }

        if let bestDayKey = summary.bestDayKey, summary.bestDayFocusMinutesPerHour >= 35 {
            recommendations.append(
                StudyHabitRecommendation(
                    title: "최고 기록 재현",
                    message: "\(bestDayKey)에 가장 잘 풀렸던 시간대와 과목 순서를 먼저 다시 써보세요. 그날처럼 시작 블록을 짜는 편이 가장 빠릅니다.",
                    tone: .positive
                )
            )
        }

        if summary.recentFocusTrendPerHour <= -5 {
            recommendations.append(
                StudyHabitRecommendation(
                    title: "최근 집중 하락",
                    message: "최근엔 길게 미는 방식보다 25~30분 블록으로 다시 리듬을 회복하는 편이 더 낫습니다.",
                    tone: .caution
                )
            )
        } else if summary.recentFocusTrendPerHour >= 5 {
            recommendations.append(
                StudyHabitRecommendation(
                    title: "집중 상승 유지",
                    message: "최근 흐름이 좋아지고 있어서 현재 구조를 유지하되, 가장 잘 되는 시간대에 어려운 과목을 먼저 넣는 방식으로 효율을 더 끌어올릴 수 있습니다.",
                    tone: .positive
                )
            )
        }

        return StudyStructureGenerationResult(
            headline: headline,
            recommendations: Array(recommendations.prefix(4))
        )
    }
}
