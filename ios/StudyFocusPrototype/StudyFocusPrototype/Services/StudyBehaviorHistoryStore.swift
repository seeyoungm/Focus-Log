import Foundation

final class StudyBehaviorHistoryStore {
    private let directoryURL: URL
    private let legacyFileURL: URL
    private let encoder: JSONEncoder
    private let decoder: JSONDecoder
    private let analyzer = StudyHabitAnalysisAI()

    init(directoryName: String = "study_behavior_history", legacyFilename: String = "study_behavior_history.json") {
        let documentsURL = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory())
        directoryURL = documentsURL.appendingPathComponent(directoryName, isDirectory: true)
        legacyFileURL = documentsURL.appendingPathComponent(legacyFilename)

        encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601

        decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
    }

    var storageDescription: String {
        "Documents/\(directoryURL.lastPathComponent)/"
    }

    func loadLogs() throws -> [StudyDailyBehaviorLog] {
        var mergedLogsByDay: [String: StudyDailyBehaviorLog] = [:]

        for log in try loadPerDayLogs() {
            mergedLogsByDay[log.dayKey] = preferredLog(between: mergedLogsByDay[log.dayKey], and: log)
        }

        for log in try loadLegacyLogs() {
            mergedLogsByDay[log.dayKey] = preferredLog(between: mergedLogsByDay[log.dayKey], and: log)
        }

        return mergedLogsByDay.values.sorted { $0.dayKey > $1.dayKey }
    }

    @discardableResult
    func append(sample: StudySessionSample) throws -> [StudyDailyBehaviorLog] {
        var logs = try loadLogs()
        let dayKey = Self.dayKey(from: sample.timestamp)

        if let existingIndex = logs.firstIndex(where: { $0.dayKey == dayKey }) {
            logs[existingIndex].samples.append(sample)
            logs[existingIndex].summary = analyzer.analyze(samples: logs[existingIndex].samples)
            logs[existingIndex].savedAt = Date()
        } else {
            let samples = [sample]
            logs.append(
                StudyDailyBehaviorLog(
                    dayKey: dayKey,
                    savedAt: Date(),
                    samples: samples,
                    summary: analyzer.analyze(samples: samples)
                )
            )
        }

        logs.sort { $0.dayKey > $1.dayKey }
        try saveLogs(logs)
        return logs
    }

    func saveLogs(_ logs: [StudyDailyBehaviorLog]) throws {
        let sortedLogs = logs.sorted { $0.dayKey > $1.dayKey }
        try save(sortedLogs)
    }

    private func save(_ logs: [StudyDailyBehaviorLog]) throws {
        try FileManager.default.createDirectory(
            at: directoryURL,
            withIntermediateDirectories: true,
            attributes: nil
        )

        for log in logs {
            let data = try encoder.encode(log)
            let targetURL = fileURL(forDayKey: log.dayKey)
            if let existingData = try? Data(contentsOf: targetURL), existingData == data {
                continue
            }
            try data.write(to: targetURL, options: .atomic)
        }
    }

    private func loadPerDayLogs() throws -> [StudyDailyBehaviorLog] {
        guard FileManager.default.fileExists(atPath: directoryURL.path) else {
            return []
        }

        let fileURLs = try FileManager.default.contentsOfDirectory(
            at: directoryURL,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        )

        return try fileURLs
            .filter { $0.pathExtension.lowercased() == "json" }
            .map { try decoder.decode(StudyDailyBehaviorLog.self, from: Data(contentsOf: $0)) }
    }

    private func loadLegacyLogs() throws -> [StudyDailyBehaviorLog] {
        guard FileManager.default.fileExists(atPath: legacyFileURL.path) else {
            return []
        }

        let data = try Data(contentsOf: legacyFileURL)
        return try decoder.decode([StudyDailyBehaviorLog].self, from: data)
    }

    private func fileURL(forDayKey dayKey: String) -> URL {
        directoryURL.appendingPathComponent("\(dayKey).json")
    }

    private func preferredLog(between existing: StudyDailyBehaviorLog?, and incoming: StudyDailyBehaviorLog) -> StudyDailyBehaviorLog {
        guard let existing else {
            return incoming
        }

        let existingTrackedSeconds = existing.summary.totalFocusedSeconds + existing.summary.totalNonFocusedSeconds + existing.summary.totalDrowsySeconds
        let incomingTrackedSeconds = incoming.summary.totalFocusedSeconds + incoming.summary.totalNonFocusedSeconds + incoming.summary.totalDrowsySeconds

        if incoming.samples.count != existing.samples.count {
            return incoming.samples.count > existing.samples.count ? incoming : existing
        }

        if incomingTrackedSeconds != existingTrackedSeconds {
            return incomingTrackedSeconds > existingTrackedSeconds ? incoming : existing
        }

        return incoming.savedAt >= existing.savedAt ? incoming : existing
    }

    static func dayKey(from date: Date) -> String {
        let formatter = DateFormatter()
        formatter.calendar = Calendar(identifier: .gregorian)
        formatter.locale = Locale(identifier: "ko_KR")
        formatter.timeZone = .current
        formatter.dateFormat = "yyyy-MM-dd"
        return formatter.string(from: date)
    }
}
