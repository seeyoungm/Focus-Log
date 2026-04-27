import AVFoundation
import Charts
import SwiftUI
import UIKit

struct ContentView: View {
    @EnvironmentObject private var viewModel: PrototypeViewModel
    @State private var selectedScreenTab: ScreenTab = .monitor
    @State private var selectedGraphViewMode: GraphViewMode = .current
    @State private var selectedGraphMetric: MinuteGraphMetric = .focused
    @State private var selectedGraphBucket: GraphBucketUnit = .minutes10
    @State private var selectedGraphStyle: GraphDisplayStyle = .bar
    @State private var graphHorizontalZoom: CGFloat = 1.0
    @State private var graphZoomGestureStart: CGFloat?
    @State private var selectedGraphPointID: Int?
    @State private var selectedHistoricalGraphDate: Date?
    @State private var isHistoryDatePickerPresented = false
    @State private var hasPreparedInitialDisplay = false
    private let graphDetailSectionID = "graph-detail-section"

    var body: some View {
        ZStack(alignment: .topTrailing) {
            TabView(selection: $selectedScreenTab) {
                Group {
                    if selectedScreenTab == .monitor {
                        monitorTab
                    } else {
                        Color.clear
                    }
                }
                    .tag(ScreenTab.monitor)
                    .tabItem {
                        Label("실시간", systemImage: "camera.viewfinder")
                    }

                Group {
                    if selectedScreenTab == .analytics {
                        analyticsTab
                    } else {
                        Color.clear
                    }
                }
                    .tag(ScreenTab.analytics)
                    .tabItem {
                        Label("그래프 상세", systemImage: "chart.line.uptrend.xyaxis")
                    }

                Group {
                    if selectedScreenTab == .settings {
                        settingsTab
                    } else {
                        Color.clear
                    }
                }
                    .tag(ScreenTab.settings)
                    .tabItem {
                        Label("설정", systemImage: "gearshape")
                    }
            }
            .onAppear {
                prepareInitialDisplayIfNeeded()
                viewModel.setMonitorScreenActive(selectedScreenTab == .monitor)
            }
            .onChange(of: selectedScreenTab) { _, newValue in
                viewModel.setMonitorScreenActive(newValue == .monitor)
            }

            if viewModel.isFocusTimerOverlayEnabled {
                focusTimerOverlay
            }

            if selectedScreenTab != .analytics {
                focusTimerCornerControl
                    .padding(.top, 10)
                    .padding(.trailing, 12)
                    .zIndex(20)
            }
        }
        .fullScreenCover(
            isPresented: Binding(
                get: { viewModel.isStudyCoachPresented },
                set: { if !$0 { viewModel.dismissStudyCoach() } }
            )
        ) {
            StudyCoachChatView()
                .environmentObject(viewModel)
        }
        .sheet(isPresented: $isHistoryDatePickerPresented) {
            historyGraphDatePickerSheet
        }
    }

    private var monitorTab: some View {
        GeometryReader { geometry in
            let isLandscape = geometry.size.width > geometry.size.height

            ScrollView(.vertical, showsIndicators: false) {
                Group {
                    if isLandscape {
                        HStack(alignment: .top, spacing: 12) {
                            webcamSection(
                                previewHeight: min(max(geometry.size.height * 0.76, 280), 520),
                                layoutMode: .landscape
                            )
                            .frame(maxWidth: geometry.size.width * 0.6, alignment: .top)

                            VStack(spacing: 12) {
                                focusSection(layoutMode: .landscape)
                                learningInsightSection
                            }
                            .frame(maxWidth: .infinity, alignment: .top)
                        }
                    } else {
                        VStack(spacing: 10) {
                            webcamSection(
                                previewHeight: min(max(geometry.size.height * 0.30, 220), 300),
                                layoutMode: .portrait
                            )
                            focusSection(layoutMode: .portrait)
                            learningInsightSection
                        }
                    }
                }
                .padding(16)
                .frame(maxWidth: .infinity, alignment: .top)
            }
            .background(Color(.systemGroupedBackground).ignoresSafeArea())
            .transaction { transaction in
                transaction.animation = nil
            }
            .onAppear { prepareInitialDisplayIfNeeded() }
        }
    }

    private var settingsTab: some View {
        ScrollView(.vertical, showsIndicators: false) {
            LazyVStack(spacing: 12) {
                thresholdSection
                settingsSection
            }
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .top)
        }
        .background(Color(.systemGroupedBackground).ignoresSafeArea())
        .transaction { transaction in
            transaction.animation = nil
        }
        .onAppear { prepareInitialDisplayIfNeeded() }
    }

    private var analyticsTab: some View {
        ScrollViewReader { scrollProxy in
            ScrollView(.vertical, showsIndicators: false) {
                LazyVStack(spacing: 12) {
                    graphDetailSection
                        .id(graphDetailSectionID)
                    recommendationSection
                    dailyBehaviorLogCard(scrollProxy: scrollProxy)
                    structureRecommendationCard
                }
                .padding(16)
                .frame(maxWidth: .infinity, alignment: .top)
            }
            .background(Color(.systemGroupedBackground).ignoresSafeArea())
            .transaction { transaction in
                transaction.animation = nil
            }
            .onAppear { prepareInitialDisplayIfNeeded() }
        }
    }

    private var focusTimerOverlay: some View {
        ZStack {
            Color.black
                .ignoresSafeArea()

            VStack(spacing: 22) {
                Text("총 집중 시간")
                    .font(.system(size: 36, weight: .bold, design: .rounded))
                    .foregroundStyle(.white.opacity(0.82))

                Text(clockDurationText(viewModel.displayedFocusedDuration))
                    .font(.system(size: 112, weight: .bold, design: .rounded))
                    .monospacedDigit()
                    .foregroundStyle(.white)
                    .minimumScaleFactor(0.5)
                    .lineLimit(1)

                Text(focusTimerStatusText)
                    .font(.system(size: 46, weight: .bold, design: .rounded))
                    .foregroundStyle(focusTimerStatusColor)
            }
            .padding(24)
        }
        .transition(.opacity)
        .zIndex(10)
    }

    private var focusTimerCornerControl: some View {
        Button {
            viewModel.isFocusTimerOverlayEnabled.toggle()
        } label: {
            HStack(spacing: 10) {
                Image(systemName: viewModel.isFocusTimerOverlayEnabled ? "timer.circle.fill" : "timer.circle")
                    .font(.headline)
                    .foregroundStyle(viewModel.isFocusTimerOverlayEnabled ? .white : .green)

                VStack(alignment: .leading, spacing: 1) {
                    Text("집중 타이머")
                        .font(.caption.weight(.bold))
                        .foregroundStyle(viewModel.isFocusTimerOverlayEnabled ? .white : .primary)
                    Text(viewModel.isFocusTimerOverlayEnabled ? "검은 화면" : "일반 화면")
                        .font(.caption2)
                        .foregroundStyle(viewModel.isFocusTimerOverlayEnabled ? .white.opacity(0.78) : .secondary)
                }

                timerToggleKnob
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 10)
            .frame(minHeight: 48)
            .background(timerControlBackground, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .stroke(viewModel.isFocusTimerOverlayEnabled ? .white.opacity(0.16) : .black.opacity(0.06), lineWidth: 1)
            )
            .shadow(color: .black.opacity(0.12), radius: 10, x: 0, y: 4)
            .contentShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
        }
        .buttonStyle(.plain)
        .accessibilityLabel("집중 타이머")
        .accessibilityValue(viewModel.isFocusTimerOverlayEnabled ? "켜짐" : "꺼짐")
        .accessibilityHint("누르면 집중 타이머 화면을 켜거나 끕니다")
    }

    private var timerControlBackground: some ShapeStyle {
        viewModel.isFocusTimerOverlayEnabled
            ? AnyShapeStyle(Color.black.opacity(0.74))
            : AnyShapeStyle(.ultraThinMaterial)
    }

    private var timerToggleKnob: some View {
        ZStack(alignment: viewModel.isFocusTimerOverlayEnabled ? .trailing : .leading) {
            Capsule(style: .continuous)
                .fill(viewModel.isFocusTimerOverlayEnabled ? Color.white.opacity(0.24) : Color.black.opacity(0.12))
                .frame(width: 52, height: 32)

            Circle()
                .fill(viewModel.isFocusTimerOverlayEnabled ? Color.white : Color(.systemBackground))
                .frame(width: 28, height: 28)
                .padding(2)
                .shadow(color: .black.opacity(0.16), radius: 2, x: 0, y: 1)
        }
        .animation(.easeInOut(duration: 0.18), value: viewModel.isFocusTimerOverlayEnabled)
    }

    private func webcamSection(previewHeight: CGFloat, layoutMode: LayoutMode) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("웹캠")
                    .font(.title3.weight(.bold))
                Spacer()
                Button {
                    selectedScreenTab = .settings
                } label: {
                    Label("설정", systemImage: "gearshape.fill")
                }
                .buttonStyle(.bordered)
                SmallBadge(title: layoutMode.rawValue, color: .blue)
                SmallBadge(title: viewModel.cameraState.rawValue, color: viewModel.cameraState.color)
            }

            Group {
                switch viewModel.cameraState {
                case .running, .checking:
                    framedPreview(
                        CameraPreview(
                            session: viewModel.captureSession,
                            faceBoundingBox: viewModel.faceBoundingBox,
                            faceLandmarkPoints: viewModel.faceLandmarkPoints,
                            showsFaceMeshOverlay: viewModel.showsFaceMeshOverlay
                        ),
                        previewHeight: previewHeight,
                        layoutMode: layoutMode
                    )
                        .clipShape(RoundedRectangle(cornerRadius: 22, style: .continuous))
                case .ready, .stopped:
                    framedPreview(
                        webcamPlaceholder(
                            icon: "camera.viewfinder",
                            title: "카메라 준비 완료",
                            message: "카메라 시작을 누르면 바로 미리보기가 나옵니다."
                        ),
                        previewHeight: previewHeight,
                        layoutMode: layoutMode
                    )
                case .denied, .unavailable:
                    framedPreview(
                        webcamPlaceholder(
                            icon: "camera.fill.badge.xmark",
                            title: viewModel.cameraState.rawValue,
                            message: viewModel.cameraStatusMessage
                        ),
                        previewHeight: previewHeight,
                        layoutMode: layoutMode
                    )
                }
            }

            HStack(spacing: 8) {
                SmallBadge(title: "졸음 \(viewModel.drowsinessState.rawValue)", color: viewModel.drowsinessState.color)
                if viewModel.faceBoundingBox != nil {
                    SmallBadge(title: "사용자 인식", color: .mint)
                }
                Spacer()
            }

            HStack(spacing: 10) {
                Button {
                    viewModel.startCamera()
                } label: {
                    Label(viewModel.isCameraRunning ? "다시 시작" : "카메라 시작", systemImage: "camera.fill")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)

                Button {
                    viewModel.stopCamera()
                } label: {
                    Label("정지", systemImage: "pause.circle.fill")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .disabled(!viewModel.isCameraRunning)
            }
        }
        .padding(14)
        .cardStyle()
    }

    private var settingsSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("설정")
                .font(.title3.weight(.bold))

            Toggle(
                isOn: Binding(
                    get: { viewModel.usesHeadDirectionForAttention },
                    set: { viewModel.setHeadDirectionForAttentionEnabled($0) }
                )
            ) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("고개 판정 사용")
                        .font(.subheadline.weight(.semibold))
                    Text("켜면 고개 방향도 비집중 판정에 반영합니다. 웹캠 각도가 고정되지 않으면 끄는 편이 더 안정적입니다.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .tint(.orange)

            Toggle(isOn: $viewModel.showsFaceMeshOverlay) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("MediaPipe 점/선 표시")
                        .font(.subheadline.weight(.semibold))
                    Text("켜면 졸음·표정 판단에 쓰는 얼굴 랜드마크를 화면에 그립니다.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .tint(.mint)

            Toggle(isOn: $viewModel.isNonFocusedAlertSoundEnabled) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("비집중 경고음")
                        .font(.subheadline.weight(.semibold))
                    Text("집중에서 비집중으로 바뀌면 삐삐삐 소리로 알려줍니다.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .tint(.yellow)
        }
        .padding(16)
        .cardStyle()
    }

    @ViewBuilder
    private func framedPreview<Preview: View>(
        _ preview: Preview,
        previewHeight: CGFloat,
        layoutMode: LayoutMode
    ) -> some View {
        if layoutMode == .portrait {
            preview
                .frame(width: previewHeight, height: previewHeight)
                .frame(maxWidth: .infinity)
        } else {
            preview
                .frame(height: previewHeight)
        }
    }

    private func focusSection(layoutMode: LayoutMode) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("집중 판정")
                .font(.title3.weight(.bold))

            Group {
                if layoutMode == .landscape {
                    HStack(alignment: .top, spacing: 14) {
                        focusStatusBlock
                    }
                    detailedJudgementBlock
                    faceSignalBlock
                } else {
                    VStack(alignment: .leading, spacing: 10) {
                        focusStatusBlock
                        detailedJudgementBlock
                        faceSignalBlock
                    }
                }
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, minHeight: layoutMode == .landscape ? 164 : 206, alignment: .leading)
        .cardStyle()
    }

    private var focusStatusBlock: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text(primaryFocusTitle)
                .font(.system(size: 34, weight: .bold, design: .rounded))
                .foregroundStyle(primaryFocusColor)
                .frame(maxWidth: .infinity, minHeight: 42, alignment: .leading)
        }
    }

    private var detailedJudgementBlock: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("상세 판정")
                .font(.caption.weight(.bold))
                .foregroundStyle(.secondary)

            Text(viewModel.attentionState.rawValue)
                .font(.system(size: 34, weight: .bold, design: .rounded))
                .foregroundStyle(viewModel.attentionState.color)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
    }

    private var faceSignalBlock: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                SmallBadge(title: "고개 \(viewModel.headDirectionText)", color: signalColor(viewModel.headDirectionText))
                SmallBadge(title: "시선 \(viewModel.gazeDirectionText)", color: signalColor(viewModel.gazeDirectionText))
            }
            HStack(spacing: 8) {
                SmallBadge(title: "표정 \(viewModel.expressionText)", color: expressionColor(viewModel.expressionText))
                SmallBadge(title: "눈동자 \(viewModel.eyeMotionText)", color: eyeMotionColor(viewModel.eyeMotionText))
            }
        }
    }

    private var thresholdSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("멍때림 임계값")
                    .font(.title3.weight(.bold))
                Spacer()
                Text(viewModel.formatted(viewModel.blankThreshold))
                    .font(.headline.monospacedDigit())
                    .foregroundStyle(.orange)
            }

            Slider(value: $viewModel.blankThreshold, in: 0.05...0.95, step: 0.05)
                .tint(.orange)

            Text("값이 낮을수록 멍때림으로 더 쉽게 판단합니다.")
                .font(.footnote)
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
        .padding(16)
        .cardStyle()
    }

    private var learningInsightSection: some View {
        return VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("학습 그래프")
                    .font(.title3.weight(.bold))
                Spacer()
                graphBucketPicker
            }

            if intervalMetricPoints.isEmpty {
                Text("카메라를 켜고 데이터가 쌓이면 그래프가 여기에 표시됩니다.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            } else {
                compactMinuteGraphCard
            }
        }
        .padding(16)
        .cardStyle()
    }

    private var compactMinuteGraphCard: some View {
        Button {
            selectedScreenTab = .analytics
        } label: {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("\(selectedGraphMetric.title) 시간")
                        .font(.headline)
                        .foregroundStyle(.primary)
                    Spacer()
                    SmallBadge(title: selectedGraphMetric.title, color: selectedGraphMetric.color)
                    SmallBadge(title: selectedGraphStyle.title, color: .indigo)
                    SmallBadge(title: selectedGraphBucket.title, color: .blue)
                }

                minuteGraphChart(
                    metrics: [selectedGraphMetric],
                    height: 170,
                    showsHorizontalScroll: false,
                    supportsPinchZoom: false,
                    allowsSelection: false,
                    previewVisibleBucketCount: 10
                )

                durationSummaryStrip

                HStack(spacing: 12) {
                    LegendDot(color: selectedGraphMetric.color, title: selectedGraphMetric.title)
                    Spacer()
                    Text("눌러서 그래프 상세보기")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(12)
            .background(Color(.tertiarySystemBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        }
        .buttonStyle(.plain)
    }

    private var graphDetailSection: some View {
        VStack(alignment: .leading, spacing: 14) {
            Picker("그래프 보기", selection: graphViewModeBinding) {
                ForEach(GraphViewMode.allCases) { mode in
                    Text(mode.title).tag(mode)
                }
            }
            .pickerStyle(.segmented)

            HStack {
                Text("그래프 상세보기")
                    .font(.title3.weight(.bold))
                Spacer()
                if selectedGraphViewMode == .history {
                    Button {
                        isHistoryDatePickerPresented = true
                    } label: {
                        Label(historyGraphDateTitle, systemImage: "calendar")
                            .font(.subheadline.weight(.semibold))
                            .padding(.horizontal, 12)
                            .padding(.vertical, 8)
                            .background(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .fill(Color(.secondarySystemGroupedBackground))
                            )
                    }
                    .buttonStyle(.plain)
                }
                graphStylePicker
                graphBucketPicker
            }

            if intervalMetricPoints.isEmpty {
                Text(graphEmptyMessage)
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            } else {
                graphMetricSelector
                minuteGraphChart(
                    metrics: [selectedGraphMetric],
                    height: 300,
                    showsHorizontalScroll: true,
                    supportsPinchZoom: true,
                    allowsSelection: true,
                    previewVisibleBucketCount: nil,
                    startsFromLatest: true
                )

                durationSummaryStrip

                if selectedGraphViewMode == .history {
                    Text("\(historyGraphDateTitle) 기록을 보고 있습니다.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                Text("구간은 \(selectedGraphBucket.title)로 묶고, y축도 선택한 구간 최대값에 맞춰 표시합니다.")
                    .font(.caption)
                    .foregroundStyle(.secondary)

                Text("그래프를 두 손가락으로 벌리거나 좁혀서 좌우 폭을 늘리거나 줄일 수 있습니다.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(16)
        .cardStyle()
    }

    private var graphBucketPicker: some View {
        Picker("구간", selection: $selectedGraphBucket) {
            ForEach(GraphBucketUnit.allCases) { bucket in
                Text(bucket.title).tag(bucket)
            }
        }
        .pickerStyle(.menu)
        .tint(.blue)
    }

    private var graphStylePicker: some View {
        Picker("그래프 모양", selection: $selectedGraphStyle) {
            ForEach(GraphDisplayStyle.allCases) { style in
                Text(style.title).tag(style)
            }
        }
        .pickerStyle(.menu)
        .tint(.indigo)
    }

    private var graphMetricSelector: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("항목")
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(.secondary)

            Picker("그래프 항목", selection: $selectedGraphMetric) {
                ForEach(MinuteGraphMetric.allCases) { metric in
                    Text(metric.title).tag(metric)
                }
            }
            .pickerStyle(.segmented)
        }
    }

    private var recommendationSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("학습 추천")
                .font(.title3.weight(.bold))

            analysisAICard
            generationAICard
        }
        .padding(16)
        .cardStyle()
    }

    @ViewBuilder
    private func minuteGraphChart(
        metrics: [MinuteGraphMetric],
        height: CGFloat,
        showsHorizontalScroll: Bool,
        supportsPinchZoom: Bool,
        allowsSelection: Bool,
        previewVisibleBucketCount: Int?,
        startsFromLatest: Bool = false
    ) -> some View {
        if intervalMetricPoints.isEmpty || metrics.isEmpty {
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .fill(Color(.secondarySystemGroupedBackground))
                .frame(height: height)
                .overlay {
                    Text(intervalMetricPoints.isEmpty ? "그래프 데이터가 아직 없습니다." : "표시할 항목을 선택해주세요.")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                }
        } else {
            let basePointWidth: CGFloat = showsHorizontalScroll ? 64 : 40
            let zoomScale = supportsPinchZoom ? graphHorizontalZoom : 1.0
            let minimumChartWidth: CGFloat = showsHorizontalScroll ? 120 : 220
            let idealChartWidth = max(minimumChartWidth, CGFloat(intervalMetricPoints.count) * basePointWidth * zoomScale)

            GeometryReader { geometry in
                let availableWidth = max(geometry.size.width, minimumChartWidth)
                let chartWidth = showsHorizontalScroll ? max(availableWidth, idealChartWidth) : availableWidth

                Group {
                    if showsHorizontalScroll {
                        if supportsPinchZoom {
                            ScrollView(.horizontal, showsIndicators: true) {
                                minuteGraphChartBody(
                                    metrics: metrics,
                                    allowsSelection: allowsSelection,
                                    previewVisibleBucketCount: previewVisibleBucketCount
                                )
                                    .frame(width: chartWidth, height: height)
                            }
                            .defaultScrollAnchor(startsFromLatest ? .trailing : .leading)
                            .simultaneousGesture(graphZoomGesture)
                        } else {
                            ScrollView(.horizontal, showsIndicators: true) {
                                minuteGraphChartBody(
                                    metrics: metrics,
                                    allowsSelection: allowsSelection,
                                    previewVisibleBucketCount: previewVisibleBucketCount
                                )
                                    .frame(width: chartWidth, height: height)
                            }
                            .defaultScrollAnchor(startsFromLatest ? .trailing : .leading)
                        }
                    } else {
                        minuteGraphChartBody(
                            metrics: metrics,
                            allowsSelection: allowsSelection,
                            previewVisibleBucketCount: previewVisibleBucketCount
                        )
                            .frame(width: chartWidth, height: height)
                    }
                }
            }
            .frame(height: height)
            .clipped()
        }
    }

    private func minuteGraphChartBody(
        metrics: [MinuteGraphMetric],
        allowsSelection: Bool,
        previewVisibleBucketCount: Int?
    ) -> some View {
        let yMax = graphYUpperBound(for: metrics)
        let yAxisValues = selectedGraphBucket.axisValues
        let selectedPoint = selectedGraphPoint
        let xDomain = graphXDomain(previewVisibleBucketCount: previewVisibleBucketCount)
        let xAxisValues = graphXAxisValues(for: xDomain, previewVisibleBucketCount: previewVisibleBucketCount)
        let averageValue = dayAverageValue(for: selectedGraphMetric)

        return Chart {
            if metrics.contains(.drowsy) {
                metricSeries(for: .drowsy)
            }
            if metrics.contains(.nonFocused) {
                metricSeries(for: .nonFocused)
            }
            if metrics.contains(.focused) {
                metricSeries(for: .focused)
            }

            if metrics.contains(selectedGraphMetric), averageValue > 0 {
                RuleMark(y: .value("평균", averageValue))
                    .foregroundStyle(selectedGraphMetric.color.opacity(0.7))
                    .lineStyle(StrokeStyle(lineWidth: 1.2, dash: [4, 4]))
                    .annotation(position: .trailing, alignment: .leading) {
                        Text("평균 \(selectedGraphBucket.formatValueLabel(averageValue))")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(selectedGraphMetric.color.opacity(0.9))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 3)
                            .background(
                                RoundedRectangle(cornerRadius: 8, style: .continuous)
                                    .fill(Color(uiColor: .secondarySystemBackground).opacity(0.92))
                            )
                    }
            }

            if let selectedPoint, metrics.contains(selectedGraphMetric) {
                PointMark(
                    x: .value("시간", selectedPoint.startOffsetSeconds),
                    y: .value(selectedGraphMetric.title, selectedPoint.value(for: selectedGraphMetric))
                )
                .foregroundStyle(selectedGraphMetric.color)
                .symbolSize(70)
                .annotation(position: .top, spacing: 8, overflowResolution: .init(x: .fit(to: .chart), y: .fit(to: .chart))) {
                    graphSelectionCallout(for: selectedPoint)
                }
            }
        }
        .chartYScale(domain: 0...yMax)
        .chartXScale(domain: xDomain)
        .chartXAxis {
            AxisMarks(values: xAxisValues) { value in
                AxisGridLine()
                AxisTick()
                if let seconds = value.as(Double.self) {
                    AxisValueLabel(clockAxisText(seconds))
                }
            }
        }
        .chartYAxis {
            AxisMarks(position: .leading, values: yAxisValues) { value in
                AxisGridLine()
                AxisTick()
                if let number = value.as(Double.self) {
                    AxisValueLabel(selectedGraphBucket.formatAxisValue(number))
                }
            }
        }
        .chartOverlay { proxy in
            if allowsSelection {
                GeometryReader { geometry in
                    ChartLongPressSelectionOverlay(
                        minimumPressDuration: 0.2,
                        onLocationChanged: { location in
                            updateSelectedGraphPoint(at: location, proxy: proxy, geometry: geometry)
                        },
                        onEnded: {
                            selectedGraphPointID = nil
                        }
                    )
                }
            }
        }
    }

    private var intervalMetricPoints: [MinuteMetricPoint] {
        buildMinuteMetricPoints(from: selectedGraphSamples, bucket: selectedGraphBucket)
    }

    private func buildMinuteMetricPoints(from samples: [StudySessionSample], bucket: GraphBucketUnit) -> [MinuteMetricPoint] {
        guard let firstSampleDate = samples.first?.timestamp else {
            return []
        }

        let sortedSamples = samples.sorted { $0.timestamp < $1.timestamp }
        var focusedAmounts: [Int: Double] = [:]
        var nonFocusedAmounts: [Int: Double] = [:]
        var drowsyAmounts: [Int: Double] = [:]
        let bucketSeconds = bucket.duration
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = .current
        let dayStart = calendar.startOfDay(for: firstSampleDate)
        let latestSampleDate = sortedSamples.last?.timestamp ?? firstSampleDate
        let maxBucketIndex = max(Int(latestSampleDate.timeIntervalSince(dayStart) / bucketSeconds), 0)

        for sample in sortedSamples {
            let bucketIndex = max(Int(sample.timestamp.timeIntervalSince(dayStart) / bucketSeconds), 0)

            guard ![.waiting, .warmingUp, .unavailable, .noFace].contains(sample.attentionState) else {
                continue
            }

            let durationSeconds = min(max(sample.durationSeconds ?? 0.45, 0.15), 1.2)
            let displayDuration = min(durationSeconds, 60)

            if sample.attentionState == .focused {
                focusedAmounts[bucketIndex, default: 0] += displayDuration
            } else {
                nonFocusedAmounts[bucketIndex, default: 0] += displayDuration
            }

            if sample.drowsinessState == .drowsy || sample.attentionState == .drowsy {
                drowsyAmounts[bucketIndex, default: 0] += displayDuration
            }
        }

        return (0...maxBucketIndex).map { bucketIndex in
            let bucketDisplayValue = bucket.duration
            let focusedAmount = min(focusedAmounts[bucketIndex, default: 0], bucketDisplayValue)
            let nonFocusedAmount = min(nonFocusedAmounts[bucketIndex, default: 0], bucketDisplayValue)
            let drowsyAmount = min(drowsyAmounts[bucketIndex, default: 0], bucketDisplayValue)
            let startDate = dayStart.addingTimeInterval(Double(bucketIndex) * bucketSeconds)
            let endDate = startDate.addingTimeInterval(bucketSeconds)

            return MinuteMetricPoint(
                minuteNumber: bucketIndex + 1,
                startOffsetSeconds: Double(bucketIndex) * bucketSeconds,
                startDate: startDate,
                endDate: endDate,
                focusedAmount: focusedAmount,
                nonFocusedAmount: nonFocusedAmount,
                drowsyAmount: drowsyAmount
            )
        }
    }

    private func graphYUpperBound(for metrics: [MinuteGraphMetric]) -> Double {
        selectedGraphBucket.duration
    }

    private func graphXDomain(previewVisibleBucketCount: Int?) -> ClosedRange<Double> {
        let maxX = max(intervalMetricPoints.last.map { $0.startOffsetSeconds + selectedGraphBucket.duration } ?? selectedGraphBucket.duration, selectedGraphBucket.duration)
        if let previewVisibleBucketCount {
            let visibleSpan = Double(max(previewVisibleBucketCount, 1)) * selectedGraphBucket.duration
            let upperBound = max(visibleSpan, maxX)
            let lowerBound = max(0, upperBound - visibleSpan)
            return lowerBound...upperBound
        }
        return 0...maxX
    }

    private func graphXAxisValues(for domain: ClosedRange<Double>, previewVisibleBucketCount: Int?) -> [Double] {
        let step = selectedGraphBucket.duration
        let start = floor(domain.lowerBound / step) * step
        let end = ceil(domain.upperBound / step) * step
        return stride(from: start, through: end, by: step).map { min(max($0, 0), 24 * 3600) }
    }

    private func dayAverageValue(for metric: MinuteGraphMetric) -> Double {
        guard !intervalMetricPoints.isEmpty else { return 0 }
        let total = intervalMetricPoints.reduce(0.0) { $0 + $1.value(for: metric) }
        return total / Double(intervalMetricPoints.count)
    }

    private var selectedGraphSamples: [StudySessionSample] {
        switch selectedGraphViewMode {
        case .current:
            return currentGraphSamples
        case .history:
            return historicalGraphSamples(for: effectiveHistoricalGraphDate)
        }
    }

    private var currentGraphSamples: [StudySessionSample] {
        let todayKey = graphDayKey(for: Date())
        if let todaysLog = viewModel.dailyBehaviorLogs.first(where: { $0.dayKey == todayKey }) {
            return todaysLog.samples.sorted { $0.timestamp < $1.timestamp }
        }
        return viewModel.sessionSamples.sorted { $0.timestamp < $1.timestamp }
    }

    private func historicalGraphSamples(for date: Date) -> [StudySessionSample] {
        let dayKey = graphDayKey(for: date)
        return viewModel.dailyBehaviorLogs.first(where: { $0.dayKey == dayKey })?.samples.sorted { $0.timestamp < $1.timestamp } ?? []
    }

    private var selectedGraphPoint: MinuteMetricPoint? {
        guard let selectedGraphPointID else { return nil }
        return intervalMetricPoints.first(where: { $0.id == selectedGraphPointID })
    }

    private func graphDayKey(for date: Date) -> String {
        let formatter = DateFormatter()
        formatter.calendar = Calendar(identifier: .gregorian)
        formatter.locale = Locale(identifier: "ko_KR")
        formatter.timeZone = .current
        formatter.dateFormat = "yyyy-MM-dd"
        return formatter.string(from: date)
    }

    private func graphDate(from dayKey: String) -> Date? {
        let formatter = DateFormatter()
        formatter.calendar = Calendar(identifier: .gregorian)
        formatter.locale = Locale(identifier: "ko_KR")
        formatter.timeZone = .current
        formatter.dateFormat = "yyyy-MM-dd"
        return formatter.date(from: dayKey)
    }

    private func updateSelectedGraphPoint(
        at location: CGPoint,
        proxy: ChartProxy,
        geometry: GeometryProxy
    ) {
        guard let plotFrameAnchor = proxy.plotFrame else {
            selectedGraphPointID = nil
            return
        }

        let plotFrame = geometry[plotFrameAnchor]
        guard plotFrame.contains(location) else {
            selectedGraphPointID = nil
            return
        }

        let xPosition = location.x - plotFrame.origin.x
        guard let xValue = proxy.value(atX: xPosition, as: Double.self) else {
            selectedGraphPointID = nil
            return
        }

        selectedGraphPointID = intervalMetricPoints.min {
            abs($0.startOffsetSeconds - xValue) < abs($1.startOffsetSeconds - xValue)
        }?.id
    }

    private func graphSelectionCallout(for point: MinuteMetricPoint) -> some View {
        VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 6) {
                Text(selectedGraphMetric.title)
                    .font(.caption.weight(.bold))
                    .foregroundStyle(selectedGraphMetric.color)

                Text(graphClockRangeText(start: point.startDate, end: point.endDate))
                    .font(.caption2)
                    .foregroundStyle(.secondary)

                Text("\(selectedGraphBucket.formatValueLabel(point.value(for: selectedGraphMetric)))")
                    .font(.subheadline.weight(.bold))
                    .foregroundStyle(.primary)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .background(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .fill(Color(.systemBackground))
                    .shadow(color: .black.opacity(0.12), radius: 8, x: 0, y: 3)
            )

            Rectangle()
                .fill(selectedGraphMetric.color.opacity(0.65))
                .frame(width: 1, height: 16)
        }
    }

    private func graphClockRangeText(start: Date, end: Date) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "ko_KR")
        formatter.timeZone = .current
        formatter.dateFormat = "HH:mm:ss"
        return "\(formatter.string(from: start)) - \(formatter.string(from: end))"
    }

    private func clockAxisText(_ seconds: Double) -> String {
        let totalSeconds = max(Int(seconds), 0)
        let hours = (totalSeconds / 3600) % 24
        let minutes = (totalSeconds % 3600) / 60
        return String(format: "%02d:%02d", hours, minutes)
    }

    @ChartContentBuilder
    private func metricSeries(for metric: MinuteGraphMetric) -> some ChartContent {
        switch selectedGraphStyle {
        case .bar:
            ForEach(intervalMetricPoints) { point in
                BarMark(
                    x: .value("시간", point.startOffsetSeconds),
                    y: .value(metric.title, point.value(for: metric)),
                    width: .fixed(14)
                )
                .foregroundStyle(metric.color)
                .position(by: .value("지표", metric.title))
                .opacity(0.9)
            }
        case .line:
            ForEach(intervalMetricPoints) { point in
                LineMark(
                    x: .value("시간", point.startOffsetSeconds),
                    y: .value(metric.title, point.value(for: metric)),
                    series: .value("지표", metric.title)
                )
                .foregroundStyle(metric.color)
                .lineStyle(StrokeStyle(lineWidth: 3))
                .interpolationMethod(.linear)

                PointMark(
                    x: .value("시간", point.startOffsetSeconds),
                    y: .value(metric.title, point.value(for: metric))
                )
                .foregroundStyle(metric.color)
            }
        }
    }

    private var graphZoomGesture: some Gesture {
        MagnificationGesture()
            .onChanged { value in
                if graphZoomGestureStart == nil {
                    graphZoomGestureStart = graphHorizontalZoom
                }
                let startZoom = graphZoomGestureStart ?? graphHorizontalZoom
                graphHorizontalZoom = clampGraphZoom(startZoom * value)
            }
            .onEnded { _ in
                graphZoomGestureStart = nil
            }
    }

    private func clampGraphZoom(_ value: CGFloat) -> CGFloat {
        min(max(value, 0.18), 4.0)
    }

    private func prepareInitialDisplayIfNeeded() {
        guard !hasPreparedInitialDisplay else { return }
        viewModel.prepareForDisplay()
        viewModel.setWebcamExpanded(true)
        hasPreparedInitialDisplay = true
    }

    private var analysisAICard: some View {
        VStack(alignment: .leading, spacing: 10) {
            LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 10) {
                InsightMetricTile(title: "시간당 집중량", value: hourlyMinutesText(viewModel.analysisSummary.focusMinutesPerHour), tint: .green)
                InsightMetricTile(title: "평균 멍때림", value: percentageText(viewModel.analysisSummary.averageBlankProbability), tint: .orange)
                InsightMetricTile(title: "졸음 비율", value: percentageText(viewModel.analysisSummary.drowsyRatio), tint: .red)
                InsightMetricTile(title: "이탈 비율", value: percentageText(viewModel.analysisSummary.awayRatio), tint: .blue)
            }

            Text(viewModel.generationResult.headline)
                .font(.subheadline)
                .foregroundStyle(.secondary)
        }
        .padding(12)
        .background(Color(.tertiarySystemBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    private var generationAICard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Spacer(minLength: 0)
                Button {
                    viewModel.presentStudyCoach()
                } label: {
                    Label("챗봇", systemImage: "sparkles")
                        .font(.subheadline.weight(.semibold))
                }
                .buttonStyle(.borderedProminent)
                .tint(.indigo)
            }

            recommendationList(viewModel.generationResult.recommendations)
        }
        .padding(12)
        .background(Color(.tertiarySystemBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    @ViewBuilder
    private func dailyBehaviorLogCard(scrollProxy: ScrollViewProxy) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("날짜별 행동 로그")
                    .font(.headline)
                Spacer()
                Text("저장: \(viewModel.historyStorageDescription)")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }

            ForEach(viewModel.recentDailyBehaviorLogs) { log in
                let logDate = graphDate(from: log.dayKey)
                let isSelected = logDate.map { Calendar.current.isDate($0, inSameDayAs: effectiveHistoricalGraphDate) } ?? false

                Button {
                    guard let logDate else { return }
                    selectedHistoricalGraphDate = Calendar.current.startOfDay(for: logDate)
                    selectedGraphViewMode = .history
                    selectedGraphPointID = nil
                    withAnimation(.easeInOut(duration: 0.2)) {
                        scrollProxy.scrollTo(graphDetailSectionID, anchor: .top)
                    }
                } label: {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text(log.dayKey)
                                .font(.subheadline.weight(.semibold))
                            Spacer()
                            Text("\(log.samples.count)개 기록")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }

                        HStack(spacing: 8) {
                            SmallBadge(title: "집중 \(summaryDurationText(log.summary.totalFocusedSeconds))", color: .green)
                            SmallBadge(title: "비집중 \(summaryDurationText(log.summary.totalNonFocusedSeconds))", color: .orange)
                        }

                        HStack(spacing: 8) {
                            SmallBadge(title: "졸음 \(summaryDurationText(log.summary.totalDrowsySeconds))", color: .red)
                            SmallBadge(title: "총 기록 \(summaryDurationText(log.summary.totalFocusedSeconds + log.summary.totalNonFocusedSeconds))", color: .blue)
                        }
                    }
                    .padding(10)
                    .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 14, style: .continuous)
                            .stroke(isSelected && selectedGraphViewMode == .history ? Color.indigo : Color.clear, lineWidth: 2)
                    )
                }
                .buttonStyle(.plain)
            }

            Text("같은 앱과 번들 ID를 유지한 채 다시 빌드해도 이 날짜별 로그는 계속 남습니다.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(12)
        .background(Color(.tertiarySystemBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    private var structureRecommendationCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("누적 구조 추천")
                .font(.headline)

            Text(viewModel.structureGenerationResult.headline)
                .font(.subheadline)
                .foregroundStyle(.secondary)

            HStack(spacing: 10) {
                InsightMetricTile(title: "누적 일수", value: "\(viewModel.historyAnalysisSummary.dayCount)일", tint: .blue)
                InsightMetricTile(title: "평균 집중량", value: hourlyMinutesText(viewModel.historyAnalysisSummary.averageFocusMinutesPerHour), tint: .green)
            }

            HStack(spacing: 10) {
                InsightMetricTile(title: "강한 시간대", value: viewModel.historyAnalysisSummary.strongestPeriod.rawValue, tint: .green)
                InsightMetricTile(title: "약한 시간대", value: viewModel.historyAnalysisSummary.weakestPeriod.rawValue, tint: .orange)
            }

            recommendationList(viewModel.structureGenerationResult.recommendations)
        }
        .padding(12)
        .background(Color(.tertiarySystemBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    private var durationSummaryStrip: some View {
        HStack(spacing: 10) {
            InsightMetricTile(
                title: "총 집중",
                value: summaryDurationText(graphSummaryFocusedDuration),
                tint: .green
            )
            InsightMetricTile(
                title: "총 비집중",
                value: summaryDurationText(graphSummaryNonFocusedDuration),
                tint: .red
            )
            InsightMetricTile(
                title: "총 졸음",
                value: summaryDurationText(graphSummaryDrowsyDuration),
                tint: .blue
            )
        }
    }

    @ViewBuilder
    private func recommendationList(_ recommendations: [StudyHabitRecommendation]) -> some View {
        ForEach(recommendations) { recommendation in
            HStack(alignment: .top, spacing: 10) {
                Circle()
                    .fill(recommendationColor(recommendation.tone))
                    .frame(width: 10, height: 10)
                    .padding(.top, 5)

                VStack(alignment: .leading, spacing: 4) {
                    Text(recommendation.title)
                        .font(.subheadline.weight(.semibold))
                    Text(recommendation.message)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
        }
    }

    private var primaryFocusTitle: String {
        switch viewModel.attentionState {
        case .focused:
            return "집중"
        case .noFace:
            return "감지 안됨"
        case .warmingUp:
            return "준비 중"
        case .waiting:
            return "대기 중"
        case .unavailable:
            return "사용 불가"
        case .blank, .gazeAway, .headAway, .expressive, .drowsy:
            return "비집중"
        }
    }

    private var focusTimerStatusText: String {
        switch viewModel.attentionState {
        case .focused:
            return "집중중"
        case .noFace:
            return "감지 안됨"
        default:
            return "비집중"
        }
    }

    private var focusTimerStatusColor: Color {
        switch viewModel.attentionState {
        case .focused:
            return .green
        case .noFace:
            return .red
        default:
            return .yellow
        }
    }

    private var primaryFocusColor: Color {
        switch viewModel.attentionState {
        case .focused:
            return .green
        case .noFace:
            return .gray
        case .drowsy:
            return .red
        case .blank, .gazeAway, .headAway, .expressive:
            return .orange
        case .warmingUp:
            return .yellow
        case .waiting, .unavailable:
            return .gray
        }
    }

    private func signalColor(_ value: String) -> Color {
        switch value {
        case "정면", "아래":
            return .green
        case "미검출", "표시 안함":
            return .secondary
        default:
            return .orange
        }
    }

    private func expressionColor(_ value: String) -> Color {
        switch value {
        case "보통":
            return .green
        case "미검출":
            return .secondary
        default:
            return .orange
        }
    }

    private func eyeMotionColor(_ value: String) -> Color {
        switch value {
        case "고정":
            return .orange
        case "미검출", "표시 안함":
            return .secondary
        default:
            return .green
        }
    }

    private func recommendationColor(_ tone: StudyHabitRecommendation.Tone) -> Color {
        switch tone {
        case .positive:
            return .green
        case .caution:
            return .orange
        case .recovery:
            return .red
        }
    }

    private func percentageText(_ value: Double) -> String {
        String(format: "%.0f%%", value * 100.0)
    }

    private func hourlyMinutesText(_ value: Double) -> String {
        String(format: "%.0f분/시간", value)
    }

    private func elapsedTimeText(_ seconds: Double) -> String {
        let totalSeconds = max(Int(seconds), 0)
        let minutes = totalSeconds / 60
        let remainingSeconds = totalSeconds % 60
        if minutes == 0 {
            return "\(remainingSeconds)초"
        }
        return String(format: "%d:%02d", minutes, remainingSeconds)
    }

    private func clockDurationText(_ duration: TimeInterval) -> String {
        let totalSeconds = max(Int(duration), 0)
        let hours = totalSeconds / 3600
        let minutes = (totalSeconds % 3600) / 60
        let seconds = totalSeconds % 60
        return String(format: "%02d:%02d:%02d", hours, minutes, seconds)
    }

    private func summaryDurationText(_ duration: TimeInterval) -> String {
        let totalSeconds = max(Int(duration), 0)
        let hours = totalSeconds / 3600
        let minutes = (totalSeconds % 3600) / 60
        let seconds = totalSeconds % 60

        if hours > 0 {
            return String(format: "%d시간 %02d분", hours, minutes)
        }
        if minutes > 0 {
            return String(format: "%d분 %02d초", minutes, seconds)
        }
        return "\(seconds)초"
    }

    private func webcamPlaceholder(icon: String, title: String, message: String) -> some View {
        RoundedRectangle(cornerRadius: 22, style: .continuous)
            .fill(
                LinearGradient(
                    colors: [Color(red: 0.10, green: 0.12, blue: 0.16), Color(red: 0.15, green: 0.20, blue: 0.29)],
                    startPoint: .topLeading,
                    endPoint: .bottomTrailing
                )
            )
            .overlay {
                VStack(spacing: 10) {
                    Image(systemName: icon)
                        .font(.system(size: 28, weight: .semibold))
                    Text(title)
                        .font(.headline)
                    Text(message)
                        .font(.footnote)
                        .foregroundStyle(.white.opacity(0.78))
                        .multilineTextAlignment(.center)
                        .lineLimit(2)
                }
                .padding(20)
                .foregroundStyle(.white)
            }
    }

    private var graphViewModeBinding: Binding<GraphViewMode> {
        Binding(
            get: { selectedGraphViewMode },
            set: { newMode in
                selectedGraphViewMode = newMode
                selectedGraphPointID = nil
                if newMode == .history, selectedHistoricalGraphDate == nil {
                    selectedHistoricalGraphDate = defaultHistoricalGraphDate
                }
            }
        )
    }

    private var defaultHistoricalGraphDate: Date {
        let calendar = Calendar.current
        let yesterday = calendar.date(byAdding: .day, value: -1, to: Date()) ?? Date()
        return calendar.startOfDay(for: yesterday)
    }

    private var effectiveHistoricalGraphDate: Date {
        Calendar.current.startOfDay(for: selectedHistoricalGraphDate ?? defaultHistoricalGraphDate)
    }

    private var historyGraphDateTitle: String {
        let formatter = DateFormatter()
        formatter.calendar = Calendar(identifier: .gregorian)
        formatter.locale = Locale(identifier: "ko_KR")
        formatter.timeZone = .current
        formatter.dateFormat = "yyyy년 M월 d일"
        return formatter.string(from: effectiveHistoricalGraphDate)
    }

    private var graphEmptyMessage: String {
        switch selectedGraphViewMode {
        case .current:
            return "카메라를 켜고 데이터를 쌓으면 선택한 구간 안에서 집중, 비집중, 졸음이 차지한 시간을 그래프로 볼 수 있습니다."
        case .history:
            return "\(historyGraphDateTitle) 기록이 아직 없습니다."
        }
    }

    private var graphSummaryFocusedDuration: TimeInterval {
        switch selectedGraphViewMode {
        case .current:
            return viewModel.displayedFocusedDuration
        case .history:
            return summedGraphDuration { $0.attentionState == .focused }
        }
    }

    private var graphSummaryNonFocusedDuration: TimeInterval {
        switch selectedGraphViewMode {
        case .current:
            return viewModel.displayedNonFocusedDuration
        case .history:
            return summedGraphDuration {
                ![.focused, .waiting, .warmingUp, .unavailable, .noFace].contains($0.attentionState)
            }
        }
    }

    private var graphSummaryDrowsyDuration: TimeInterval {
        switch selectedGraphViewMode {
        case .current:
            return viewModel.displayedDrowsyDuration
        case .history:
            return summedGraphDuration {
                $0.drowsinessState == .drowsy || $0.attentionState == .drowsy
            }
        }
    }

    private func summedGraphDuration(where predicate: (StudySessionSample) -> Bool) -> TimeInterval {
        selectedGraphSamples.reduce(into: 0.0) { partialResult, sample in
            guard predicate(sample) else { return }
            partialResult += min(max(sample.durationSeconds ?? 0.45, 0.15), 1.2)
        }
    }

    private var historyGraphDateBinding: Binding<Date> {
        Binding(
            get: { effectiveHistoricalGraphDate },
            set: {
                selectedHistoricalGraphDate = Calendar.current.startOfDay(for: $0)
                selectedGraphPointID = nil
            }
        )
    }

    private var historyGraphDatePickerSheet: some View {
        NavigationStack {
            VStack(spacing: 16) {
                DatePicker(
                    "과거 그래프 날짜",
                    selection: historyGraphDateBinding,
                    in: ...Date(),
                    displayedComponents: .date
                )
                .datePickerStyle(.graphical)
                .labelsHidden()

                Button("어제로 이동") {
                    selectedHistoricalGraphDate = defaultHistoricalGraphDate
                    selectedGraphPointID = nil
                }
                .buttonStyle(.bordered)
            }
            .padding(20)
            .navigationTitle("날짜 선택")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("닫기") {
                        isHistoryDatePickerPresented = false
                    }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("확인") {
                        selectedGraphViewMode = .history
                        isHistoryDatePickerPresented = false
                    }
                }
            }
        }
        .presentationDetents([.medium, .large])
    }
}

private enum ScreenTab: Hashable {
    case monitor
    case analytics
    case settings
}

private enum GraphViewMode: String, CaseIterable, Identifiable {
    case current
    case history

    var id: String { rawValue }

    var title: String {
        switch self {
        case .current:
            return "현재 그래프 보기"
        case .history:
            return "과거 그래프 보기"
        }
    }
}

private enum GraphBucketUnit: String, CaseIterable, Identifiable {
    case minute1
    case minutes5
    case minutes10
    case minutes30
    case hour1
    case day1

    var id: String { rawValue }

    var title: String {
        switch self {
        case .minute1:
            return "1분"
        case .minutes5:
            return "5분"
        case .minutes10:
            return "10분"
        case .minutes30:
            return "30분"
        case .hour1:
            return "1시간"
        case .day1:
            return "1일"
        }
    }

    var duration: Double {
        switch self {
        case .minute1:
            return 60
        case .minutes5:
            return 300
        case .minutes10:
            return 600
        case .minutes30:
            return 1800
        case .hour1:
            return 3600
        case .day1:
            return 86400
        }
    }

    var axisValues: [Double] {
        switch self {
        case .minute1:
            return [0, 15, 30, 45, 60]
        case .minutes5:
            return [0, 60, 120, 180, 240, 300]
        case .minutes10:
            return [0, 120, 240, 360, 480, 600]
        case .minutes30:
            return [0, 600, 1200, 1800]
        case .hour1:
            return [0, 900, 1800, 2700, 3600]
        case .day1:
            return [0, 21600, 43200, 64800, 86400]
        }
    }

    func formatAxisValue(_ value: Double) -> String {
        switch self {
        case .minute1:
            return "\(Int(value.rounded()))초"
        case .minutes5, .minutes10, .minutes30:
            return "\(Int((value / 60).rounded()))분"
        case .hour1:
            let roundedValue = Int(value.rounded())
            if roundedValue == 3600 {
                return "1시간"
            }
            return "\(Int((value / 60).rounded()))분"
        case .day1:
            return "\(Int((value / 3600).rounded()))시간"
        }
    }

    func formatValueLabel(_ value: Double) -> String {
        let roundedValue = Int(value.rounded())

        switch self {
        case .minute1:
            return "\(roundedValue)초"
        case .minutes5, .minutes10, .minutes30, .hour1:
            let minutes = roundedValue / 60
            let seconds = roundedValue % 60
            if minutes > 0, seconds > 0 {
                return "\(minutes)분 \(seconds)초"
            } else if minutes > 0 {
                if self == .hour1, minutes >= 60 {
                    return "\(minutes / 60)시간"
                }
                return "\(minutes)분"
            } else {
                return "\(seconds)초"
            }
        case .day1:
            let hours = roundedValue / 3600
            let minutes = (roundedValue % 3600) / 60
            if hours > 0, minutes > 0 {
                return "\(hours)시간 \(minutes)분"
            } else if hours > 0 {
                return "\(hours)시간"
            } else if minutes > 0 {
                return "\(minutes)분"
            } else {
                return "\(roundedValue)초"
            }
        }
    }
}

private enum GraphDisplayStyle: String, CaseIterable, Identifiable {
    case bar
    case line

    var id: String { rawValue }

    var title: String {
        switch self {
        case .bar:
            return "막대"
        case .line:
            return "꺾은선"
        }
    }
}

private enum MinuteGraphMetric: String, CaseIterable, Identifiable, Hashable {
    case focused
    case nonFocused
    case drowsy

    var id: String { rawValue }

    var title: String {
        switch self {
        case .drowsy:
            return "졸음"
        case .nonFocused:
            return "비집중"
        case .focused:
            return "집중"
        }
    }

    var color: Color {
        switch self {
        case .drowsy:
            return .blue
        case .nonFocused:
            return .red
        case .focused:
            return .green
        }
    }
}

private struct MinuteMetricPoint: Identifiable {
    let minuteNumber: Int
    let startOffsetSeconds: Double
    let startDate: Date
    let endDate: Date
    let focusedAmount: Double
    let nonFocusedAmount: Double
    let drowsyAmount: Double

    var id: Int { minuteNumber }

    func value(for metric: MinuteGraphMetric) -> Double {
        switch metric {
        case .drowsy:
            return drowsyAmount
        case .nonFocused:
            return nonFocusedAmount
        case .focused:
            return focusedAmount
        }
    }
}

private struct ChartLongPressSelectionOverlay: UIViewRepresentable {
    let minimumPressDuration: TimeInterval
    let onLocationChanged: (CGPoint) -> Void
    let onEnded: () -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(
            minimumPressDuration: minimumPressDuration,
            onLocationChanged: onLocationChanged,
            onEnded: onEnded
        )
    }

    func makeUIView(context: Context) -> UIView {
        let view = UIView()
        view.backgroundColor = .clear
        context.coordinator.attachIfNeeded(to: view)
        return view
    }

    func updateUIView(_ uiView: UIView, context: Context) {
        context.coordinator.minimumPressDuration = minimumPressDuration
        context.coordinator.onLocationChanged = onLocationChanged
        context.coordinator.onEnded = onEnded
        context.coordinator.attachIfNeeded(to: uiView)
    }

    static func dismantleUIView(_ uiView: UIView, coordinator: Coordinator) {
        coordinator.detach()
    }

    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        var minimumPressDuration: TimeInterval
        var onLocationChanged: (CGPoint) -> Void
        var onEnded: () -> Void

        private weak var hostingView: UIView?
        private weak var attachedScrollView: UIScrollView?
        private var recognizer: UILongPressGestureRecognizer?

        init(
            minimumPressDuration: TimeInterval,
            onLocationChanged: @escaping (CGPoint) -> Void,
            onEnded: @escaping () -> Void
        ) {
            self.minimumPressDuration = minimumPressDuration
            self.onLocationChanged = onLocationChanged
            self.onEnded = onEnded
        }

        func attachIfNeeded(to view: UIView) {
            hostingView = view
            DispatchQueue.main.async { [weak self] in
                guard let self, let hostingView = self.hostingView else { return }
                let scrollView = self.enclosingScrollView(from: hostingView)

                if self.attachedScrollView !== scrollView {
                    self.detach()
                    guard let scrollView else { return }
                    let recognizer = UILongPressGestureRecognizer(target: self, action: #selector(self.handleLongPress(_:)))
                    recognizer.minimumPressDuration = self.minimumPressDuration
                    recognizer.allowableMovement = 12
                    recognizer.cancelsTouchesInView = false
                    recognizer.delaysTouchesBegan = false
                    recognizer.delegate = self
                    scrollView.addGestureRecognizer(recognizer)
                    self.recognizer = recognizer
                    self.attachedScrollView = scrollView
                } else {
                    self.recognizer?.minimumPressDuration = self.minimumPressDuration
                }
            }
        }

        func detach() {
            if let recognizer, let attachedScrollView {
                attachedScrollView.removeGestureRecognizer(recognizer)
            }
            recognizer = nil
            attachedScrollView = nil
        }

        private func enclosingScrollView(from view: UIView) -> UIScrollView? {
            var current: UIView? = view
            while let currentView = current {
                if let scrollView = currentView as? UIScrollView {
                    return scrollView
                }
                current = currentView.superview
            }
            return nil
        }

        @objc
        private func handleLongPress(_ gesture: UILongPressGestureRecognizer) {
            guard let hostingView else { return }
            let location = gesture.location(in: hostingView)

            switch gesture.state {
            case .began, .changed:
                onLocationChanged(location)
            case .ended, .cancelled, .failed:
                onEnded()
            default:
                break
            }
        }

        func gestureRecognizer(_ gestureRecognizer: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith otherGestureRecognizer: UIGestureRecognizer) -> Bool {
            true
        }
    }
}

private struct SmallBadge: View {
    let title: String
    let color: Color

    var body: some View {
        Text(title)
            .font(.caption.weight(.semibold))
            .foregroundStyle(color)
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(
                Capsule()
                    .fill(Color(.tertiarySystemBackground))
            )
    }
}

private struct LegendDot: View {
    let color: Color
    let title: String

    var body: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(color)
                .frame(width: 8, height: 8)
            Text(title)
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }
}

private struct InsightMetricTile: View {
    let title: String
    let value: String
    let tint: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.headline.monospacedDigit())
                .foregroundStyle(tint)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(Color(.secondarySystemGroupedBackground))
        )
    }
}

private struct ProbabilityTile: View {
    let title: String
    let value: Double?
    let tint: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(value.map { String(format: "%.3f", $0) } ?? "--")
                .font(.headline.monospacedDigit())
                .foregroundStyle(tint)
        }
        .frame(width: 90, alignment: .leading)
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .fill(Color(.tertiarySystemBackground))
        )
    }
}

private struct StudyCoachChatView: View {
    @EnvironmentObject private var viewModel: PrototypeViewModel

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                Button {
                    viewModel.dismissStudyCoach()
                } label: {
                    Image(systemName: "chevron.left")
                        .font(.title3.weight(.semibold))
                        .frame(width: 36, height: 36)
                        .background(Color(.tertiarySystemBackground), in: Circle())
                }
                .buttonStyle(.plain)

                VStack(alignment: .leading, spacing: 2) {
                    Text("학습 구조 챗봇")
                        .font(.title3.weight(.bold))
                    Text("AI가 로그를 바탕으로 공부 구조를 추천합니다.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
            }
            .padding(.horizontal, 16)
            .padding(.top, 12)
            .padding(.bottom, 10)

            Divider()

            ScrollViewReader { proxy in
                ScrollView(.vertical, showsIndicators: false) {
                    LazyVStack(spacing: 12) {
                        ForEach(viewModel.studyCoachMessages) { message in
                            StudyCoachMessageBubble(message: message)
                        }

                        Color.clear
                            .frame(height: 1)
                            .id("studyCoachBottom")
                    }
                    .padding(16)
                }
                .background(Color(.systemGroupedBackground))
                .onAppear {
                    proxy.scrollTo("studyCoachBottom", anchor: .bottom)
                }
                .onChange(of: viewModel.studyCoachMessages.count) { _ in
                    withAnimation(.easeOut(duration: 0.18)) {
                        proxy.scrollTo("studyCoachBottom", anchor: .bottom)
                    }
                }
                .onChange(of: viewModel.studyCoachMessages.last?.displayedText ?? "") { _ in
                    withAnimation(.linear(duration: 0.05)) {
                        proxy.scrollTo("studyCoachBottom", anchor: .bottom)
                    }
                }
            }

            Divider()

            VStack(alignment: .leading, spacing: 10) {
                Text(viewModel.studyCoachStatusText)
                    .font(.caption)
                    .foregroundStyle(.secondary)

                Button {
                    viewModel.refreshStudyCoachRecommendation()
                } label: {
                    Label("다시 추천", systemImage: "arrow.clockwise")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .disabled(viewModel.isStudyCoachResponding)

                HStack(alignment: .bottom, spacing: 10) {
                    TextField("공부 구조, 쉬는 타이밍, 과목 순서를 질문해보세요.", text: $viewModel.studyCoachDraft, axis: .vertical)
                        .textInputAutocapitalization(.sentences)
                        .autocorrectionDisabled(false)
                        .lineLimit(1...4)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 10)
                        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 16, style: .continuous))

                    Button {
                        viewModel.sendStudyCoachDraft()
                    } label: {
                        Image(systemName: "paperplane.fill")
                            .font(.headline)
                            .frame(width: 44, height: 44)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(
                        viewModel.isStudyCoachResponding ||
                        viewModel.studyCoachDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    )
                }
            }
            .padding(16)
            .background(Color(.systemBackground))
        }
        .background(Color(.systemGroupedBackground).ignoresSafeArea())
    }
}

private struct StudyCoachMessageBubble: View {
    let message: StudyCoachChatMessage

    var body: some View {
        HStack {
            if message.role == .user {
                Spacer(minLength: 44)
            }

            VStack(alignment: .leading, spacing: 6) {
                Text(message.role == .assistant ? "AI" : "나")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(message.role == .assistant ? .indigo : .secondary)

                if message.isStreaming && message.displayedText.isEmpty {
                    ProgressView()
                        .progressViewStyle(.circular)
                } else {
                    Text(message.displayedText.isEmpty ? message.text : message.displayedText)
                        .font(.body)
                        .foregroundStyle(messageTextColor)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(12)
            .background(bubbleColor, in: RoundedRectangle(cornerRadius: 18, style: .continuous))

            if message.role == .assistant {
                Spacer(minLength: 44)
            }
        }
    }

    private var bubbleColor: Color {
        switch message.role {
        case .assistant:
            return Color(red: 0.92, green: 0.95, blue: 1.0)
        case .user:
            return Color(.secondarySystemGroupedBackground)
        }
    }

    private var messageTextColor: Color {
        switch message.role {
        case .assistant:
            return Color(red: 0.10, green: 0.12, blue: 0.18)
        case .user:
            return .primary
        }
    }
}

private struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession
    let faceBoundingBox: CGRect?
    let faceLandmarkPoints: [CGPoint]
    let showsFaceMeshOverlay: Bool

    func makeUIView(context: Context) -> CameraPreviewView {
        let view = CameraPreviewView()
        view.updateSession(
            session,
            faceBoundingBox: faceBoundingBox,
            faceLandmarkPoints: faceLandmarkPoints,
            showsFaceMeshOverlay: showsFaceMeshOverlay
        )
        return view
    }

    func updateUIView(_ uiView: CameraPreviewView, context: Context) {
        uiView.updateSession(
            session,
            faceBoundingBox: faceBoundingBox,
            faceLandmarkPoints: faceLandmarkPoints,
            showsFaceMeshOverlay: showsFaceMeshOverlay
        )
    }

    static func dismantleUIView(_ uiView: CameraPreviewView, coordinator: ()) {
        uiView.clearSession()
    }
}

private final class CameraPreviewView: UIView {
    private let overlayLayer = CALayer()
    private let faceBoxLayer = CAShapeLayer()
    private let landmarkLineLayer = CAShapeLayer()
    private let landmarkPointLayer = CAShapeLayer()
    private var faceBoundingBox: CGRect?
    private var faceLandmarkPoints: [CGPoint] = []
    private var showsFaceMeshOverlay = false

    override class var layerClass: AnyClass {
        AVCaptureVideoPreviewLayer.self
    }

    override init(frame: CGRect) {
        super.init(frame: frame)
        previewLayer.videoGravity = .resizeAspectFill
        previewLayer.masksToBounds = true
        backgroundColor = .black
        isUserInteractionEnabled = false
        configureOverlay()
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        previewLayer.frame = bounds
        overlayLayer.frame = bounds
        updatePreviewOrientation()
        updateOverlay()
    }

    func updateSession(
        _ session: AVCaptureSession,
        faceBoundingBox: CGRect?,
        faceLandmarkPoints: [CGPoint],
        showsFaceMeshOverlay: Bool
    ) {
        if previewLayer.session !== session {
            previewLayer.session = session
        }
        self.faceBoundingBox = faceBoundingBox
        self.faceLandmarkPoints = faceLandmarkPoints
        self.showsFaceMeshOverlay = showsFaceMeshOverlay
        updatePreviewOrientation()
        updateOverlay()
    }

    func clearSession() {
        previewLayer.session = nil
        faceBoundingBox = nil
        faceLandmarkPoints = []
        previewLayer.setAffineTransform(.identity)
        updateOverlay()
    }

    private var previewLayer: AVCaptureVideoPreviewLayer {
        guard let layer = layer as? AVCaptureVideoPreviewLayer else {
            fatalError("Expected AVCaptureVideoPreviewLayer")
        }
        return layer
    }

    private func configureOverlay() {
        overlayLayer.masksToBounds = true
        previewLayer.addSublayer(overlayLayer)

        faceBoxLayer.strokeColor = UIColor(red: 0.20, green: 1.0, blue: 0.40, alpha: 1.0).cgColor
        faceBoxLayer.fillColor = UIColor(red: 0.20, green: 1.0, blue: 0.40, alpha: 0.12).cgColor
        faceBoxLayer.lineWidth = 3.0
        faceBoxLayer.shadowColor = UIColor(red: 0.20, green: 1.0, blue: 0.40, alpha: 1.0).cgColor
        faceBoxLayer.shadowOpacity = 0.45
        faceBoxLayer.shadowRadius = 8
        faceBoxLayer.shadowOffset = .zero
        overlayLayer.addSublayer(faceBoxLayer)

        landmarkLineLayer.strokeColor = UIColor(red: 0.18, green: 0.95, blue: 0.55, alpha: 0.95).cgColor
        landmarkLineLayer.fillColor = UIColor.clear.cgColor
        landmarkLineLayer.lineWidth = 1.2
        landmarkLineLayer.lineJoin = .round
        landmarkLineLayer.lineCap = .round
        overlayLayer.addSublayer(landmarkLineLayer)

        landmarkPointLayer.fillColor = UIColor(red: 0.60, green: 1.0, blue: 0.72, alpha: 0.95).cgColor
        landmarkPointLayer.strokeColor = UIColor.clear.cgColor
        overlayLayer.addSublayer(landmarkPointLayer)
    }

    private func updateOverlay() {
        if
            let faceBoundingBox,
            faceBoundingBox.width > 0.01,
            faceBoundingBox.height > 0.01
        {
            let metadataFaceBox = metadataRect(for: faceBoundingBox)
            let convertedRect = previewLayer.layerRectConverted(fromMetadataOutputRect: metadataFaceBox)
            let path = UIBezierPath(
                roundedRect: convertedRect.insetBy(dx: 1.5, dy: 1.5),
                cornerRadius: 18
            )
            faceBoxLayer.path = path.cgPath
        } else {
            faceBoxLayer.path = nil
        }

        guard showsFaceMeshOverlay, !faceLandmarkPoints.isEmpty else {
            landmarkLineLayer.path = nil
            landmarkPointLayer.path = nil
            return
        }

        let convertedPoints = faceLandmarkPoints.map(layerPoint(for:))
        let linePath = UIBezierPath()
        for connection in Self.faceMeshConnections {
            guard connection.count >= 2 else { continue }
            guard let firstPoint = point(at: connection[0], in: convertedPoints) else { continue }
            linePath.move(to: firstPoint)
            for index in connection.dropFirst() {
                guard let point = point(at: index, in: convertedPoints) else { continue }
                linePath.addLine(to: point)
            }
        }
        landmarkLineLayer.path = linePath.cgPath

        let pointPath = UIBezierPath()
        let radius = max(min(bounds.width, bounds.height) * 0.006, 2.0)
        for index in Self.faceMeshPointIndices {
            guard let point = point(at: index, in: convertedPoints) else { continue }
            pointPath.append(UIBezierPath(ovalIn: CGRect(x: point.x - radius, y: point.y - radius, width: radius * 2, height: radius * 2)))
        }
        landmarkPointLayer.path = pointPath.cgPath
    }

    private func updatePreviewOrientation() {
        guard let connection = previewLayer.connection else { return }
        guard let interfaceOrientation = window?.windowScene?.interfaceOrientation else { return }
        guard let videoOrientation = AVCaptureVideoOrientation(interfaceOrientation: interfaceOrientation) else { return }
        if connection.isVideoOrientationSupported {
            connection.videoOrientation = videoOrientation
        }
    }

    private func metadataRect(for faceBoundingBox: CGRect) -> CGRect {
        guard window?.windowScene?.interfaceOrientation.isLandscape == true else {
            return CGRect(
                x: faceBoundingBox.minY,
                y: faceBoundingBox.minX,
                width: faceBoundingBox.height,
                height: faceBoundingBox.width
            ).standardized
        }

        return CGRect(
            x: faceBoundingBox.minX,
            y: 1.0 - faceBoundingBox.maxY,
            width: faceBoundingBox.width,
            height: faceBoundingBox.height
        ).standardized
    }

    private func layerPoint(for point: CGPoint) -> CGPoint {
        let metadataPoint: CGPoint
        if window?.windowScene?.interfaceOrientation.isLandscape == true {
            metadataPoint = CGPoint(x: point.x, y: 1.0 - point.y)
        } else {
            metadataPoint = CGPoint(x: point.y, y: point.x)
        }
        return previewLayer.layerPointConverted(fromCaptureDevicePoint: metadataPoint)
    }

    private func point(at index: Int, in points: [CGPoint]) -> CGPoint? {
        guard points.indices.contains(index) else { return nil }
        return points[index]
    }

    private static let faceMeshConnections: [[Int]] = [
        [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10],
        [70, 63, 105, 66, 107],
        [336, 296, 334, 293, 300],
        [33, 160, 158, 133, 153, 144, 33],
        [362, 385, 387, 263, 373, 380, 362],
        [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61],
        [468, 469, 470, 471, 472, 468],
        [473, 474, 475, 476, 477, 473],
    ]

    private static let faceMeshPointIndices: [Int] = {
        var seen: Set<Int> = []
        var ordered: [Int] = []
        for group in faceMeshConnections {
            for index in group where !seen.contains(index) {
                seen.insert(index)
                ordered.append(index)
            }
        }
        return ordered
    }()
}

private extension AVCaptureVideoOrientation {
    init?(interfaceOrientation: UIInterfaceOrientation) {
        switch interfaceOrientation {
        case .portrait:
            self = .portrait
        case .portraitUpsideDown:
            self = .portraitUpsideDown
        case .landscapeLeft:
            self = .landscapeLeft
        case .landscapeRight:
            self = .landscapeRight
        default:
            return nil
        }
    }
}

private extension View {
    func cardStyle() -> some View {
        background(
            RoundedRectangle(cornerRadius: 24, style: .continuous)
                .fill(Color(.secondarySystemBackground))
        )
    }
}
