import SwiftUI
import UniformTypeIdentifiers

struct CameraView: View {
    @StateObject private var cam = CameraModel()
    @StateObject private var store = StoreManager.shared
    @Environment(\.scenePhase) private var scenePhase
    @State private var showViewer = false
    @State private var showPaywall = false
    @State private var showSettings = false
    @State private var pinchBaseZoom: CGFloat?
    @State private var focusPoint: CGPoint?
    @State private var focusVisible = false
    /// True only while the user is actively dragging the shutter slider.
    @State private var didApplyLaunchShutter = false
    /// Manual capture controls (burst length, shutter) shown above the
    /// viewfinder. Collapsible so the preview can fill the screen.
    @State private var showImporter = false
    @State private var showGallery = false
    /// Shown once at launch when the previous session crashed or was closed by iOS (CrashLog).
    @State private var showCrashAlert = false
    @State private var crashAlertText = ""
    /// Settings > JPEG: the user-imported Google Camera 8.4 library (never bundled) for the RCam 8.4 JPEG finishing.
    @State private var showRcam84LibImporter = false
    @State private var rcam84LibStatus = SRBridge.rcam84LibraryStatus()
    /// Settings > Low Light: the user-imported Google Camera 7.1 library (never bundled) for its Low Light finishing.
    @State private var showRcam71LibImporter = false
    @State private var rcam71LibStatus = SRBridge.rcam71LibraryStatus()
    /// Settings > Noise Model: the user-imported Project Indigo noise tables (never bundled).
    @State private var showDeviceNoiseImporter = false
    @State private var deviceNoiseStatus = SRBridge.deviceNoiseStatus()
    /// RCam-style chrome: the chevron in the top pill opens the quick panel (frames,
    /// import, format); PRO shows the ISO / shutter bar over the viewfinder.
    @State private var showQuickPanel = false
    @State private var showPro = false
    /// Shutter press flash (inner disc lavender for ~100 ms, as in RCam).
    @State private var shutterFlash = false
    /// New-thumbnail animation: pop from half size, plus a fading ripple ring.
    @State private var thumbPop = true
    @State private var thumbRipple: CGFloat = 1
    @State private var thermal = ProcessInfo.processInfo.thermalState
    /// Capture ring: the viewfinder dims and shows the ring while frames are taken.
    @State private var captureOverlay = false
    /// Thumbnail shown in the library button: the burst's preview while it merges,
    /// then the finished capture; `underThumb` is the previous one while the new pops in.
    @State private var heldPreview: UIImage?
    @State private var displayedThumb: UIImage?
    @State private var underThumb: UIImage?
    /// The grey capsule (chevron + gradient disc) behind the thumbnail while merging.
    @State private var capsuleUp = false

    var body: some View {
        GeometryReader { geo in
            // RCam layout: a slim black top bar, the 4:3 viewfinder, and a black
            // bottom bar holding flip / shutter / thumbnail.
            let topBarH: CGFloat = 60
            let bottomH: CGFloat = 112
            let vfWidth = geo.size.width
            // One value for the space below the controls, used both to reserve
            // it and to apply it (see the history of the double-inset overflow).
            let bottomInset = geo.safeAreaInsets.bottom + 6
            let maxVFHeight = geo.size.height - topBarH - bottomH - bottomInset
            let vfHeight = min(maxVFHeight, vfWidth * 4 / 3)

            ZStack {
                Color.black.ignoresSafeArea()

                if cam.permissionDenied {
                    permissionView
                } else {
                    VStack(spacing: 0) {
                        topStrip
                            .padding(.top, geo.safeAreaInsets.top)
                            .frame(height: topBarH + geo.safeAreaInsets.top)
                            .background(Color.black)

                        viewfinder(width: vfWidth, height: vfHeight)

                        bottomPanel
                            .frame(minHeight: bottomH, maxHeight: .infinity)
                            .padding(.bottom, bottomInset)
                            .background(Color.black)
                    }
                }
            }
        }
        .onReceive(NotificationCenter.default.publisher(
            for: ProcessInfo.thermalStateDidChangeNotification)) { _ in
            thermal = ProcessInfo.processInfo.thermalState
        }
        .onChange(of: cam.isCapturing) { capturing in
            if capturing {
                withAnimation(.easeOut(duration: 0.18)) { captureOverlay = true }
            } else {
                // Let the completed ring show for a moment, then fade ring + dim together.
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.08) {
                    withAnimation(.easeIn(duration: 0.2)) { captureOverlay = false }
                }
            }
        }
        .onChange(of: cam.isProcessing) { processing in
            if processing {
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
                    if cam.isProcessing { withAnimation(.easeOut(duration: 0.2)) { capsuleUp = true } }
                }
            } else {
                DispatchQueue.main.asyncAfter(deadline: .now() + 3.0) {
                    if !cam.isProcessing { withAnimation(.easeIn(duration: 0.2)) { capsuleUp = false } }
                }
            }
        }
        .onChange(of: cam.burstPreviewThumb) { p in
            // The new shot pops into the library button as soon as capture ends.
            guard let p = p else { return }
            heldPreview = p
            popThumbnail(to: p)
        }
        .onChange(of: cam.lastThumbnail) { t in
            guard let t = t else { return }
            if heldPreview != nil {
                heldPreview = nil            // same shot, finished: swap without a second pop
                displayedThumb = t
            } else {
                popThumbnail(to: t)          // ZSL / import: no early preview, pop now
            }
        }
        .onChange(of: cam.isBusy) { busy in
            // A failed burst never delivers a final thumbnail: go back to the last one.
            if !busy {
                DispatchQueue.main.asyncAfter(deadline: .now() + 2.0) {
                    if !cam.isBusy && heldPreview != nil {
                        heldPreview = nil
                        displayedThumb = cam.lastThumbnail
                    }
                }
            }
        }
        .onAppear {
            if !didApplyLaunchShutter {
                cam.ensureShutterAutoOnLaunch()
                cam.ensureCaptureDefaultsOnLaunch()   // 48MP · DNG · 8 frames
                didApplyLaunchShutter = true
                if let msg = CrashLog.pendingReportMessage() {
                    crashAlertText = msg
                    showCrashAlert = true
                }
            }
            cam.start()
        }
        .onDisappear { cam.stop() }
        .onChange(of: scenePhase) { phase in
            cam.setAppActive(phase == .active)
            CrashLog.markBackground(phase != .active)
        }
        .onChange(of: showViewer) { open in
            cam.setPreviewSuspended(open)
        }
        .sheet(isPresented: $showViewer) { resultViewer }
        .sheet(isPresented: $showPaywall) { PaywallView(store: store) }
        .sheet(isPresented: $showGallery) { GalleryView() }
        .fileImporter(isPresented: $showImporter,
                      allowedContentTypes: [.image],
                      allowsMultipleSelection: true) { result in
            if case .success(let urls) = result {
                // Picked files sit outside the sandbox and the pipeline reads
                // them on a background queue, so the security scope must stay
                // open past this closure; processImportedDNGs closes it.
                let picked = urls.filter { $0.startAccessingSecurityScopedResource() }
                guard !picked.isEmpty else { return }
                // Importing from storage is "taking a photo" too, so it counts
                // against the free daily limit exactly like a shutter press.
                if outOfFreeCaptures {
                    picked.forEach { $0.stopAccessingSecurityScopedResource() }
                    showPaywall = true
                } else if cam.processImportedDNGs(picked) {
                    store.registerCapture()   // only count imports that actually start
                }
            }
        }
        .sheet(isPresented: $showSettings) { tuningSettingsView }
        .alert("Crash report saved", isPresented: $showCrashAlert) {
            Button("OK", role: .cancel) { }
        } message: {
            Text(crashAlertText)
        }
    }

    // MARK: - Viewfinder

    private func viewfinder(width: CGFloat, height: CGFloat) -> some View {
        ZStack {
            // 2x is a processing-side centre crop, so the preview is zoomed to
            // match the framing that will actually be saved. The zoom is applied
            // to the preview layer inside CameraPreview, not with .scaleEffect
            // here: .clipped() clips rendering but not hit testing, so scaling
            // the view made the magnified preview swallow taps on the settings
            // button and the exposure sliders.
            CameraPreview(
                session: cam.session,
                mirrorFront: cam.cameraSelection == .front,
                zoom: cam.previewZoom,
                zoomDuration: CameraModel.lensZoomDuration
            ) { devicePoint, localPoint in
                guard !cam.isBusy else { return }
                cam.focus(at: devicePoint)
                showFocusIndicator(at: localPoint)
            }
            .frame(width: width, height: height)
            .clipped()

            if cam.isProcessing {
                Color.black.opacity(0.08)
                    .frame(width: width, height: height)
                    .allowsHitTesting(false)
            }

            if focusVisible, let p = focusPoint {
                FocusIndicator()
                    .position(p)
                    .allowsHitTesting(false)
            }

            thirdsGrid
                .frame(width: width, height: height)
                .allowsHitTesting(false)

            // RCam capture progress: the viewfinder dims to ~38% and a 79 pt ring at its
            // centre fills clockwise from 12 o'clock as the frames arrive (faint track
            // underneath), then the ring and the dimming fade out together.
            ZStack {
                Color.black.opacity(0.62)
                Circle()
                    .stroke(Color.white.opacity(0.25), lineWidth: 2.3)
                    .frame(width: 79, height: 79)
                Circle()
                    .trim(from: 0, to: CGFloat(min(1, max(0, cam.captureFraction))))
                    .stroke(Color.white, style: StrokeStyle(lineWidth: 2.3, lineCap: .butt))
                    .rotationEffect(.degrees(-90))
                    .frame(width: 79, height: 79)
                    .animation(.linear(duration: 0.12), value: cam.captureFraction)
            }
            .frame(width: width, height: height)
            .opacity(captureOverlay ? 1 : 0)
            .allowsHitTesting(false)

            // Top of the viewfinder: the 12MP | 48MP output pill, the quick panel (chevron),
            // the PRO exposure bar, and the pipeline status line.
            VStack(spacing: 6) {
                resolutionToggle
                if showQuickPanel {
                    quickPanel
                        .transition(.move(edge: .top).combined(with: .opacity))
                }
                if showPro {
                    exposureBar
                        .background(RoundedRectangle(cornerRadius: 14, style: .continuous)
                                        .fill(Color.black.opacity(0.62)))
                        .padding(.horizontal, 8)
                        .transition(.move(edge: .top).combined(with: .opacity))
                }
                if !cam.statusText.isEmpty && (cam.isProcessing || !cam.isBusy) {
                    Text(cam.statusText)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundColor(.white.opacity(0.85))
                        .lineLimit(2)
                        .minimumScaleFactor(0.75)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 10).padding(.vertical, 5)
                        .background(Capsule().fill(Color.black.opacity(0.45)))
                        .padding(.horizontal, 16)
                        .allowsHitTesting(false)
                }
                if cam.lowLightMode && cam.astroMode && !cam.isBusy && !cam.astroStatus.isEmpty {
                    // RCam's astro decision (tripod flag + darkness) on the viewfinder
                    Text(cam.astroStatus)
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundColor(cam.astroStatus == "Astro on" ? .yellow : .white.opacity(0.8))
                        .padding(.horizontal, 10).padding(.vertical, 4)
                        .background(Capsule().fill(Color.black.opacity(0.45)))
                        .allowsHitTesting(false)
                }
                if cam.astroActive {
                    // Astrophotography: countdown + Cancel (keeps and finishes the frames merged so far)
                    HStack(spacing: 12) {
                        Text(cam.astroCountdown)
                            .font(.system(size: 12, weight: .semibold).monospacedDigit())
                            .foregroundColor(.white)
                            .lineLimit(1)
                            .minimumScaleFactor(0.7)
                        Button("Cancel") { cam.cancelAstro() }
                            .font(.system(size: 12, weight: .bold))
                            .foregroundColor(.orange)
                    }
                    .padding(.horizontal, 14).padding(.vertical, 7)
                    .background(Capsule().fill(Color.black.opacity(0.6)))
                    .padding(.horizontal, 16)
                }
                Spacer(minLength: 0)
            }
            .padding(.top, 8)
            .frame(width: width, height: height)

            // Bottom centre: the lens pill (0.5x | 1x | tele) switching the camera lens;
            // the zoom ruler while zooming.
            VStack {
                Spacer()
                if cam.cameraSelection != .front {
                    if cam.zoomUIVisible {
                        zoomSlider(width: width)
                            .padding(.bottom, 14)
                            .transition(.opacity)
                    } else {
                        backLensPicker
                            .padding(.bottom, 11)
                            .transition(.opacity)
                    }
                }
            }
            .frame(width: width, height: height)
        }
        .frame(width: width, height: height)
        // simultaneousGesture, not gesture: the preview carries its own UIKit
        // tap recogniser for focus, and claiming the gesture outright here
        // would stop taps reaching it.
        .simultaneousGesture(
            MagnificationGesture()
                .onChanged { v in
                    guard !cam.isBusy else { return }
                    let base = pinchBaseZoom ?? cam.zoomFactor
                    if pinchBaseZoom == nil { pinchBaseZoom = base }
                    cam.setZoom(base * v)
                    cam.showZoomUI()
                }
                .onEnded { _ in
                    pinchBaseZoom = nil
                    cam.showZoomUI()
                }
        )
        .background(Color.black)
    }

    private var thirdsGrid: some View {
        GeometryReader { g in
            Path { p in
                for i in 1...2 {
                    let x = g.size.width * CGFloat(i) / 3
                    p.move(to: CGPoint(x: x, y: 0)); p.addLine(to: CGPoint(x: x, y: g.size.height))
                    let y = g.size.height * CGFloat(i) / 3
                    p.move(to: CGPoint(x: 0, y: y)); p.addLine(to: CGPoint(x: g.size.width, y: y))
                }
            }
            .stroke(Color.white.opacity(0.45), lineWidth: 0.6)
        }
    }

    // MARK: - Exposure bar (above the viewfinder)

    /// ISO + shutter, side by side, above the viewfinder. Tap a label to toggle
    /// Auto/Manual; drag a slider to set a manual value. Dragging commits through
    /// setISOFromSlider / setShutterFromSlider, which flip to manual FIRST so the
    /// auto-exposure poll can't revert the change (the old "won't change" bug).
    private var exposureBar: some View {
        HStack(spacing: 10) {
            exposureControl(
                title: "ISO",
                valueLabel: cam.isoLabel,
                isAuto: cam.isoIsAuto,
                slider: Binding(get: { cam.isoSlider },
                                set: { cam.setISOFromSlider($0) }),
                toggle: { cam.isoIsAuto.toggle() })
            Rectangle().fill(Color.white.opacity(0.12)).frame(width: 1, height: 34)
            exposureControl(
                title: "SHUTTER",
                valueLabel: cam.shutterLabel,
                isAuto: cam.shutterIsAuto,
                slider: Binding(get: { cam.shutterSlider },
                                set: { cam.setShutterFromSlider($0) }),
                toggle: { cam.toggleShutterAuto() })
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 9)
    }

    private func exposureControl(title: String, valueLabel: String, isAuto: Bool,
                                 slider: Binding<Double>,
                                 toggle: @escaping () -> Void) -> some View {
        let accentC: Color = isAuto ? Color.white.opacity(0.45) : Color.yellow
        return VStack(alignment: .leading, spacing: 2) {
            Button(action: { if !cam.isBusy { toggle() } }) {
                HStack(spacing: 5) {
                    Text(title)
                        .font(.system(size: 10, weight: .bold))
                        .foregroundColor(.white.opacity(0.5))
                    Text(valueLabel)
                        .font(.system(size: 13, weight: .semibold).monospacedDigit())
                        .foregroundColor(isAuto ? .white.opacity(0.75) : .yellow)
                    Spacer(minLength: 0)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            Slider(value: slider, in: 0...1)
                .tint(accentC)
                .disabled(cam.isBusy)
        }
        .frame(maxWidth: .infinity)
        .opacity(cam.isBusy ? 0.4 : 1)
    }

    /// Vertical track with a round icon handle that rides it. Tapping the
    /// handle toggles the control between auto and manual; dragging anywhere on
    /// the track sets the value, so the handle is not a small hit target.
    private func edgeSlider(value: Binding<Double>,
                            symbol: String,
                            active: Bool,
                            height: CGFloat,
                            toggle: @escaping () -> Void,
                            goManual: @escaping () -> Void) -> some View {
        GeometryReader { g in
            let h = g.size.height
            let knob: CGFloat = 34
            let travel = max(1, h - knob)
            // Top of the track is the high value, as on a physical fader.
            let y = knob / 2 + travel * CGFloat(1 - value.wrappedValue)
            ZStack(alignment: .top) {
                Capsule()
                    .fill(Color.white.opacity(active ? 0.85 : 0.35))
                    .frame(width: 2, height: h)
                    .frame(maxWidth: .infinity)
                ZStack {
                    Circle().fill(Color.black.opacity(0.55)).frame(width: knob, height: knob)
                    Circle().strokeBorder(Color.white.opacity(0.9), lineWidth: 1.5)
                        .frame(width: knob, height: knob)
                    Image(systemName: symbol)
                        .font(.system(size: 15, weight: .medium))
                        .foregroundColor(active ? .white : .white.opacity(0.55))
                }
                .position(x: g.size.width / 2, y: y)
            }
            .contentShape(Rectangle())
            // One gesture handles both roles. The knob used to be a Button,
            // which swallowed any drag beginning on it -- and the knob is
            // exactly where a slider gets grabbed, so dragging did nothing.
            // minimumDistance 0 also means the value tracks the very first
            // touch instead of only after 4pt of travel.
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { v in
                        guard !cam.isBusy else { return }
                        // Below the tap threshold this may still turn out to be
                        // a tap, so do not move the value yet.
                        guard hypot(v.translation.width, v.translation.height) > 4 else { return }
                        let t = 1 - (v.location.y - knob / 2) / travel
                        value.wrappedValue = min(1, max(0, Double(t)))
                        // Dragging leaves Auto, as the previous slider did --
                        // otherwise the handle has to be tapped first and the
                        // drag silently does nothing.
                        if !active { goManual() }
                    }
                    .onEnded { v in
                        guard !cam.isBusy else { return }
                        if hypot(v.translation.width, v.translation.height) <= 4 {
                            toggle()
                        }
                    }
            )
        }
        .frame(width: 44, height: height)
    }

    private func showFocusIndicator(at point: CGPoint) {
        focusPoint = point
        withAnimation(.easeOut(duration: 0.12)) { focusVisible = true }
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) {
            withAnimation(.easeOut(duration: 0.25)) { focusVisible = false }
        }
    }

    // MARK: - Top strip

    /// RCam top bar: a big grey number (here the burst frame count; tap for the quick
    /// panel), the dark pill with settings + chevron, the thermometer (device thermal
    /// state), the format badge (D = DNG, J = JPG; tap to switch) and PRO (ISO / shutter).
    private var topStrip: some View {
        HStack(spacing: 0) {
            Button(action: { withAnimation(.easeOut(duration: 0.2)) { showQuickPanel.toggle() } }) {
                Text("\(cam.frameCount)")
                    .font(.system(size: 22, weight: .bold))
                    .foregroundColor(GC.textGrey)
                    .frame(minWidth: 44, minHeight: 44)
            }
            .accessibilityLabel("Burst frames")
            .padding(.leading, 18)

            Spacer(minLength: 8)

            HStack(spacing: 20) {
                Button(action: { showSettings = true }) {
                    Image(systemName: "gearshape")
                        .font(.system(size: 19, weight: .regular))
                        .foregroundColor(GC.iconGrey)
                }
                .accessibilityLabel("Settings")
                Button(action: { withAnimation(.easeOut(duration: 0.2)) { showQuickPanel.toggle() } }) {
                    Image(systemName: "chevron.down")
                        .font(.system(size: 14, weight: .bold))
                        .foregroundColor(GC.iconGrey)
                        .rotationEffect(.degrees(showQuickPanel ? 180 : 0))
                }
                .accessibilityLabel("Quick settings")
            }
            .padding(.horizontal, 14)
            .frame(height: 39)
            .background(Capsule().fill(GC.pill))

            Spacer(minLength: 10)

            Image(systemName: "thermometer")
                .font(.system(size: 17, weight: .regular))
                .foregroundColor(thermalColor)
                .accessibilityLabel("Device temperature")

            Spacer(minLength: 10)

            Button(action: {
                guard !cam.isBusy else { return }
                cam.exportFormat = (cam.exportFormat == .dng) ? .jpg : .dng
            }) {
                ZStack {
                    Image(systemName: "seal")
                        .font(.system(size: 22, weight: .regular))
                    Text(cam.exportFormat == .dng ? "D" : "J")
                        .font(.system(size: 10, weight: .heavy))
                }
                .foregroundColor(GC.badge)
            }
            .disabled(cam.isBusy)
            .accessibilityLabel("Save format")
            .accessibilityValue(cam.exportFormat.label)

            Spacer(minLength: 10)

            Button(action: { withAnimation(.easeOut(duration: 0.2)) { showPro.toggle() } }) {
                Text("PRO")
                    .font(.system(size: 12, weight: .bold))
                    .foregroundColor(showPro ? GC.badge : GC.textGrey)
            }
            .padding(.trailing, 16)
        }
        .frame(maxHeight: .infinity)
    }

    /// The coarsest-level search radius actually used: 4 + offset (at least 1), or 4 when fixed.
    private var coarsestRadiusLabel: String {
        if cam.tuningParams.coarsest_search_radius_fixed4 { return "±4" }
        let d = cam.tuningParams.coarsest_search_radius_delta
        let sign = d >= 0 ? "+" : ""
        return "±\(max(1, 4 + d)) (\(sign)\(d))"
    }

    private var thermalColor: Color {
        switch thermal {
        case .serious: return .orange
        case .critical: return .red
        default: return GC.thermo
        }
    }

    /// Chevron drop-down: burst length, import from Files, output size and format.
    private var quickPanel: some View {
        HStack(spacing: 14) {
            frameCountControl
            Button(action: { showImporter = true; showQuickPanel = false }) {
                Image(systemName: "square.stack.3d.down.right.fill")
                    .font(.system(size: 16, weight: .medium))
                    .foregroundColor(.white)
                    .frame(width: 34, height: 34)
                    .background(Circle().fill(Color.white.opacity(0.12)))
            }
            .disabled(cam.isBusy)
            .accessibilityLabel("Import burst")
            formatControl
        }
        .padding(.horizontal, 14).padding(.vertical, 8)
        .background(Capsule().fill(Color.black.opacity(0.62)))
    }

    /// Top-of-viewfinder pill: the output size, i.e. the merge factor -- 12MP (1x) or
    /// 48MP (2x super-resolution).
    private var resolutionToggle: some View {
        HStack(spacing: 4) {
            ForEach(OutputResolutionMode.allCases) { mode in
                let selected = cam.outputResolutionMode == mode
                Button(action: { if !cam.isBusy { cam.outputResolutionMode = mode } }) {
                    Text(mode.label)   // "12MP" / "48MP"
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundColor(selected ? Color(white: 0.2) : GC.toggleText)
                        .frame(width: 44, height: 24)
                        .background(Capsule().fill(selected ? GC.toggleSelected : Color.clear))
                }
                .disabled(cam.isBusy)
                .accessibilityLabel(mode.label)
            }
        }
        .padding(2)
        .background(Capsule().fill(GC.toggleCapsule))
    }

    private var frameCountControl: some View {
        HStack(spacing: 2) {
            miniStepper("minus", enabled: cam.frameCount > CameraModel.minFrameCount && !cam.isBusy) {
                cam.frameCount -= 1
            }
            Text("\(cam.frameCount)")
                .font(.system(size: 14, weight: .semibold, design: .rounded))
                .foregroundColor(.white)
                .frame(minWidth: 18)
            Text("frames")
                .font(.system(size: 11, weight: .medium))
                .foregroundColor(.white.opacity(0.45))
            miniStepper("plus", enabled: cam.frameCount < CameraModel.maxFrameCount && !cam.isBusy) {
                cam.frameCount += 1
            }
        }
    }

    /// Output upscale factor: 1× (12MP) or 2× (48MP super-resolution). Sits next
    /// to the frame-count selector; governs both live capture and imports.
    private var resolutionControl: some View {
        HStack(spacing: 0) {
            ForEach(OutputResolutionMode.allCases) { mode in
                let selected = cam.outputResolutionMode == mode
                Button(action: { if !cam.isBusy { cam.outputResolutionMode = mode } }) {
                    Text(mode.label)   // "12MP" / "48MP"
                        .font(.system(size: 11, weight: selected ? .bold : .medium, design: .rounded))
                        .foregroundColor(selected ? .black : .white.opacity(0.8))
                        .padding(.horizontal, 9)
                        .frame(height: 26)
                        .background(selected ? Color.white.opacity(0.92) : Color.clear)
                }
                .disabled(cam.isBusy)
            }
        }
        .background(Capsule().fill(Color.white.opacity(0.12)))
        .clipShape(Capsule())
        .opacity(cam.isBusy ? 0.5 : 1)
    }

    /// What lands in Photos: the linear DNG, or the HDR-finished JPG rendered
    /// from it. The label is the format that will be saved and a tap switches to
    /// the other -- one button rather than a segmented pair, because with only
    /// two states the second chip would never be the answer to anything. The
    /// merge writes the DNG either way; JPG adds the finish pass on top of it.
    private var formatControl: some View {
        Button(action: {
            guard !cam.isBusy else { return }
            cam.exportFormat = (cam.exportFormat == .dng) ? .jpg : .dng
        }) {
            Text(cam.exportFormat.label)   // "DNG" / "JPG"
                .font(.system(size: 11, weight: .bold, design: .rounded))
                .foregroundColor(.black)
                .padding(.horizontal, 10)
                .frame(height: 26)
                .background(Capsule().fill(Color.white.opacity(0.92)))
        }
        .disabled(cam.isBusy)
        .opacity(cam.isBusy ? 0.5 : 1)
        .accessibilityLabel("Save format")
        .accessibilityValue(cam.exportFormat.label)
    }

    private func miniStepper(_ symbol: String, enabled: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: 11, weight: .bold))
                .foregroundColor(enabled ? .white : .white.opacity(0.25))
                .frame(width: 26, height: 26)
        }
        .disabled(!enabled)
    }

    // MARK: - Zoom slider (over viewfinder)

    /// Magnifications that get a labelled, emphasised tick: each physical lens,
    /// plus 2x, plus whatever the crop limit works out to.
    private var zoomStops: [CGFloat] {
        var out: [CGFloat] = []
        if cam.availableCameras.contains(.ultraWide) { out.append(cam.ultraWideNativeZoom) }
        out.append(1)
        out.append(2)
        if cam.availableCameras.contains(.telephoto) { out.append(cam.telephotoNativeZoom) }
        out.append(cam.maxZoom)
        var uniq: [CGFloat] = []
        for z in out.sorted() where z >= cam.minZoom - 1e-4 && z <= cam.maxZoom + 1e-4 {
            if uniq.last.map({ abs($0 - z) > 0.05 }) ?? true { uniq.append(z) }
        }
        return uniq
    }

    private static func zoomLabel(_ z: CGFloat) -> String {
        z < 1 ? String(format: "%.1f×", Double(z))
              : (abs(z - z.rounded()) < 0.05 ? "\(Int(z.rounded()))×"
                                             : String(format: "%.1f×", Double(z)))
    }

    /// Log scale, so each doubling takes the same distance along the track.
    /// A linear one would bunch every useful magnification into the first
    /// tenth of the bar.
    private func zoomPosition(_ z: CGFloat) -> CGFloat {
        let lo = log(max(0.01, cam.minZoom))
        let hi = log(max(cam.minZoom * 1.01, cam.maxZoom))
        return min(1, max(0, (log(max(0.01, z)) - lo) / (hi - lo)))
    }

    private func zoomAt(_ t: CGFloat) -> CGFloat {
        let lo = log(max(0.01, cam.minZoom))
        let hi = log(max(cam.minZoom * 1.01, cam.maxZoom))
        return exp(lo + min(1, max(0, t)) * (hi - lo))
    }

    private func zoomSlider(width: CGFloat) -> some View {
        let trackW = max(120, width - 96)
        let ticks = 29
        let accent = Color(red: 0.62, green: 0.85, blue: 0.88)
        let pos = zoomPosition(cam.zoomFactor)
        return VStack(spacing: 8) {
            // Live magnification in a small tab that rides above the thumb.
            Text(Self.zoomLabel(cam.zoomFactor))
                .font(.system(size: 12, weight: .bold, design: .rounded))
                .foregroundColor(.black)
                .padding(.horizontal, 9).padding(.vertical, 3)
                .background(
                    RoundedRectangle(cornerRadius: 7, style: .continuous).fill(accent)
                )
                .offset(x: (pos - 0.5) * trackW)

            // Tapered "spectrum" ruler: vertical bars that ramp taller toward the
            // long end (a widening wedge that reads as increasing magnification),
            // with a lozenge fader cap riding the track. Deliberately unlike the
            // round-bubble-over-dots pattern.
            ZStack {
                RoundedRectangle(cornerRadius: 2, style: .continuous)
                    .fill(Color.white.opacity(0.16))
                    .frame(height: 3)
                HStack(spacing: 0) {
                    ForEach(0..<ticks, id: \.self) { i in
                        let t = CGFloat(i) / CGFloat(ticks - 1)
                        let onStop = zoomStops.contains {
                            abs(zoomPosition($0) - t) < 0.5 / CGFloat(ticks - 1)
                        }
                        let ramp = 5 + 9 * t            // taller toward telephoto
                        Rectangle()
                            .fill(onStop ? accent.opacity(0.9) : Color.white.opacity(0.35))
                            .frame(width: onStop ? 2.5 : 1.5,
                                   height: onStop ? ramp + 5 : ramp)
                            .frame(maxWidth: .infinity)
                    }
                }
                .padding(.horizontal, 8)

                // Fader cap.
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .fill(accent)
                    .frame(width: 12, height: 28)
                    .overlay(
                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                            .stroke(Color.black.opacity(0.25), lineWidth: 1)
                    )
                    .shadow(color: .black.opacity(0.45), radius: 3, y: 1)
                    .offset(x: (pos - 0.5) * trackW)
            }
            .frame(width: trackW, height: 34)
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { v in
                        guard !cam.isBusy else { return }
                        cam.setZoom(zoomAt(v.location.x / trackW))
                        cam.showZoomUI()
                    }
                    .onEnded { _ in cam.showZoomUI() }
            )

            ZStack(alignment: .topLeading) {
                ForEach(zoomStops, id: \.self) { z in
                    Text(Self.zoomLabel(z))
                        .font(.system(size: 10, weight: .medium, design: .rounded))
                        .foregroundColor(.white.opacity(0.7))
                        .position(x: zoomPosition(z) * trackW, y: 6)
                }
            }
            .frame(width: trackW, height: 12)
        }
        .frame(width: width)
    }

    // MARK: - Lens picker (over viewfinder)

    /// RCam's lens pill: the physical lenses this device has, plus 2x on the main lens. 2x is not a lens: each burst
    /// frame is still a full 12 MP capture, the bridge crops its centre 2016 x 1512 (3 MP, Bayer phase kept) before
    /// the merge, and the merge runs at scale 2 (cropZoom 2 -> SRBridge processRawFrames / processDNGs), so the
    /// 3 MP crop comes out at 12 MP. Night Sight / Astrophotography ignore the zoom (full frame).
    private var backLensPicker: some View {
        HStack(spacing: 14) {
            if cam.availableCameras.contains(.ultraWide) {
                lensChip(title: String(format: "%.1fx", Double(cam.ultraWideNativeZoom)),
                         selected: cam.isAtZoom(cam.ultraWideNativeZoom)) {
                    cam.setLensZoom(.ultraWide)
                }
            }
            if cam.availableCameras.contains(.wide) {
                lensChip(title: "1x", selected: cam.isAtZoom(1)) {
                    cam.setLensZoom(.wide1x)
                }
                // a 2x telephoto (e.g. iPhone 12 / 13 Pro) is the real 2x there: zoom 2 picks that lens, no crop chip
                if !(cam.availableCameras.contains(.telephoto) && cam.telephotoNativeZoom <= 2.01) {
                    lensChip(title: "2x", selected: cam.isAtZoom(2)) {
                        cam.setLensZoom(.wide2x)
                    }
                }
            }
            if cam.availableCameras.contains(.telephoto) {
                lensChip(title: cam.telephotoLensLabel,
                         selected: cam.isAtZoom(cam.telephotoNativeZoom)) {
                    cam.setLensZoom(.telephoto)
                }
            }
        }
        .padding(2)
        .background(Capsule().fill(GC.toggleCapsule))
    }

    private func lensChip(title: String, selected: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: 12, weight: .medium))
                .foregroundColor(selected ? Color(white: 0.2) : GC.toggleText)
                .frame(width: 30, height: 30)
                .background(Circle().fill(selected ? GC.toggleSelected : Color.clear))
        }
        .disabled(cam.isBusy)
    }

    // MARK: - Bottom panel (Apple-style)

    /// RCam bottom bar: flip (left), shutter (centre), last-capture thumbnail (right).
    private var bottomPanel: some View {
        VStack(spacing: 0) {
            freeTierBanner
                .padding(.top, 4)
            Spacer(minLength: 0)
            ZStack {
                flipCameraButton
                    .offset(x: -120)
                shutterButton
                galleryButton
                    .offset(x: 120)
            }
            .frame(maxWidth: .infinity)
            Spacer(minLength: 0)
        }
    }

    private var flipCameraButton: some View {
        let enabled = cam.availableCameras.contains(.front) && !cam.isBusy
        return Button(action: { cam.toggleFrontCamera() }) {
            ZStack {
                Circle()
                    .strokeBorder(GC.flipRing.opacity(enabled ? 1 : 0.3), lineWidth: 2)
                    .frame(width: 52, height: 52)
                Image(systemName: "arrow.triangle.2.circlepath")
                    .font(.system(size: 20, weight: .regular))
                    .foregroundColor(GC.flipRing.opacity(enabled ? 1 : 0.3))
            }
        }
        .disabled(!enabled)
    }

    /// True when a non-paying user has used the day's free captures.
    private var outOfFreeCaptures: Bool {
        !store.isUnlocked && store.photosRemaining == 0
    }

    /// RCam shutter: thin white outer ring, black gap, light-grey disc. Pressing turns
    /// the disc lavender instantly (no scale change) for as long as the finger is down,
    /// and at least ~100 ms for a quick tap, matching the reference recording.
    private var shutterButton: some View {
        Button(action: {
            if cam.isBusy { return }
            // Out of free captures: don't shoot, offer the unlock instead.
            if outOfFreeCaptures { showPaywall = true; return }
            shutterFlash = true
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.1) { shutterFlash = false }
            cam.captureBurst()
            store.registerCapture()
        }) {
            EmptyView()
        }
        .buttonStyle(RCamShutterStyle(flash: shutterFlash, locked: outOfFreeCaptures,
                                      capturing: cam.isCapturing))
        // Kept tappable when out of free captures so the tap can open the paywall;
        // it will not start a capture in that state (handled in the action).
        .disabled(cam.isBusy)
    }

    /// Free-tier status: remaining count, or an unlock prompt once the daily
    /// limit is hit. Hidden entirely for unlocked users.
    @ViewBuilder private var freeTierBanner: some View {
        if !store.isUnlocked {
            if outOfFreeCaptures {
                Button(action: { showPaywall = true }) {
                    HStack(spacing: 6) {
                        Image(systemName: "lock.fill").font(.system(size: 11, weight: .bold))
                        Text("Free limit reached · Unlock Unlimited — \(store.displayPrice)")
                            .font(.system(size: 12, weight: .semibold))
                    }
                    .foregroundColor(MD3.onPrimary)
                    .padding(.horizontal, 14).padding(.vertical, 7)
                    .background(Capsule().fill(MD3.primary))
                }
                .padding(.bottom, 6)
            } else {
                Text("\(store.photosRemaining) of \(StoreManager.freeTotalLimit) free photos left")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundColor(.white.opacity(0.55))
                    .padding(.bottom, 4)
            }
        }
    }

    /// Small circular control on a translucent disc, used for the two utility
    /// buttons that flank the shutter row.
    private func roundIconButton(_ symbol: String,
                                 action: @escaping () -> Void) -> some View {
        Button(action: action) {
            ZStack {
                Circle()
                    .fill(Color.white.opacity(0.12))
                    .frame(width: 42, height: 42)
                Image(systemName: symbol)
                    .font(.system(size: 17, weight: .medium))
                    .foregroundColor(.white)
            }
        }
        .disabled(cam.isBusy)
    }

    /// RCam library button. Thumbnail Ø63 with a 2 pt white ring. While the burst
    /// merges, a steel-blue arc (outer Ø 1.19x, stroke 0.094x the thumbnail) sweeps
    /// clockwise from 12 o'clock with the merge progress, and a grey capsule slides up
    /// from behind the thumbnail carrying a chevron and a pink-violet disc. A new shot
    /// grows from 55% over the previous one with a faint ripple expanding behind.
    private var galleryButton: some View {
        let d: CGFloat = 50
        let shown = displayedThumb ?? cam.lastThumbnail
        let mergeFrac = cam.isProcessing ? max(0.03, min(1, (Double(cam.progress) - 0.15) / 0.85)) : 1
        return Button(action: { if !cam.isBusy { showGallery = true } }) {
            ZStack {
                // Merge progress arc (under the capsule and the thumbnail).
                Circle()
                    .trim(from: 0, to: CGFloat(mergeFrac))
                    .stroke(GC.progress, style: StrokeStyle(lineWidth: d * 0.094, lineCap: .butt))
                    .rotationEffect(.degrees(-90))
                    .frame(width: d * 1.19 - d * 0.094, height: d * 1.19 - d * 0.094)
                    .opacity(cam.isProcessing ? 1 : 0)
                    .animation(.easeInOut(duration: 0.25), value: mergeFrac)
                    .animation(.easeOut(duration: 0.25), value: cam.isProcessing)

                // Capsule: clipped to the area above the thumbnail centre, so it slides
                // up out of the thumbnail rather than appearing below it.
                ZStack(alignment: .top) {
                    RoundedRectangle(cornerRadius: d / 2, style: .continuous)
                        .fill(GC.capsule)
                        .frame(width: d, height: d * 1.25 + d / 2)
                    Image(systemName: "chevron.up")
                        .font(.system(size: 15, weight: .bold))
                        .foregroundColor(GC.chevron)
                        .padding(.top, d * 1.25 - d * 0.96 - 8)
                    ZStack {
                        Circle().fill(GC.discRim).frame(width: d * 0.63, height: d * 0.63)
                        Circle().fill(GC.discGradient).frame(width: d * 0.5, height: d * 0.5)
                    }
                    .padding(.top, d * 1.25 - d * 0.52 - d * 0.315)
                }
                .frame(width: d, height: d * 1.25, alignment: .top)
                .offset(y: capsuleUp ? 0 : d * 1.25)
                .frame(width: d, height: d * 1.25, alignment: .top)
                .clipped()
                .offset(y: -d * 1.25 / 2)

                // Ripple behind the new thumbnail.
                Circle()
                    .stroke(Color.white.opacity(0.22 * Double(1 - thumbRipple)), lineWidth: 4)
                    .frame(width: d, height: d)
                    .scaleEffect(1 + 0.55 * thumbRipple)

                // Previous thumbnail stays underneath while the new one grows in.
                if let u = underThumb {
                    thumbCircle(u, d: d)
                }
                thumbCircle(shown, d: d)
                    .scaleEffect(thumbPop ? 1 : 0.55)
            }
            .frame(width: d * 1.25, height: d * 1.25)
        }
        .disabled(cam.isBusy && shown == nil)
    }

    private func thumbCircle(_ img: UIImage?, d: CGFloat) -> some View {
        Group {
            if let img = img {
                Image(uiImage: img).resizable().scaledToFill()
            } else {
                Circle()
                    .fill(Color.white.opacity(0.1))
                    .overlay(
                        Image(systemName: "photo")
                            .font(.system(size: 18, weight: .light))
                            .foregroundColor(.white.opacity(0.5))
                    )
            }
        }
        .frame(width: d, height: d)
        .clipShape(Circle())
        .overlay(Circle().strokeBorder(GC.ring, lineWidth: 2))
    }

    /// New thumbnail: grows from 55% over the previous one, ripple expands and fades.
    private func popThumbnail(to img: UIImage) {
        var t = Transaction(); t.disablesAnimations = true
        withTransaction(t) {
            underThumb = displayedThumb
            displayedThumb = img
            thumbPop = false
            thumbRipple = 0
        }
        DispatchQueue.main.async {
            withAnimation(.spring(response: 0.3, dampingFraction: 0.78)) { thumbPop = true }
            withAnimation(.easeOut(duration: 0.5)) { thumbRipple = 1 }
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.4) { underThumb = nil }
    }

    // MARK: - Sheets

    private var resultViewer: some View {
        NavigationView {
            ZStack {
                Color.black.ignoresSafeArea()
                if let thumb = cam.lastThumbnail {
                    Image(uiImage: thumb).resizable().scaledToFit().padding()
                }
            }
            .navigationTitle("Last capture")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { showViewer = false }
                }
            }
        }
        .navigationViewStyle(.stack)
        .preferredColorScheme(.dark)
    }

    private var permissionView: some View {
        VStack(spacing: 20) {
            Image(systemName: "camera.fill")
                .font(.system(size: 44, weight: .light))
                .foregroundColor(.white.opacity(0.8))
            Text("Camera access is required")
                .font(.headline)
                .foregroundColor(.white)
            Button("Open Settings") {
                if let u = URL(string: UIApplication.openSettingsURLString) {
                    UIApplication.shared.open(u)
                }
            }
            .buttonStyle(.borderedProminent)
            .tint(.white)
        }
    }

    /// Label, live value and slider as ONE view. Twelve parameters at two
    /// children each would blow SwiftUI's 10-child ViewBuilder limit whatever
    /// way the sections were split.
    /// How the demosaiced reference is upscaled to the output grid where the reference rules apply (Config::
    /// ref_demosaic_steered / ref_demosaic_steer_h). Shown under both reference toggles.
    @ViewBuilder private var refUpscaleControls: some View {
        Picker("Reference Upscale", selection: $cam.tuningParams.ref_demosaic_steered) {
            Text("Steered").tag(true)
            Text("Bicubic").tag(false)
        }
        .pickerStyle(.segmented)
        if cam.tuningParams.ref_demosaic_steered {
            ispRow("Steered upscale size", $cam.tuningParams.ref_demosaic_steer_h, 0.5...2.0, "%.2f")
        }
        Text("How the demosaiced reference is enlarged where it replaces the merge (mostly at 2x / 48MP). Steered: a fit that follows each edge's direction, taken from the merge's own kernels -- it averages along an edge (up to 1.5 px) but barely across it (0.4 px), so a slanted edge comes out as one sharp, smooth line, with the same weights for red, green and blue (no colour fringes), clamped to the nearest pixels (no halos), on exactly the merge's pixel grid (no seam or double edge where merged and reference areas meet). Size: smaller = crisper and noisier, larger = smoother; default 0.75. Bicubic: the previous upscale, single-edged but soft.")
            .font(.footnote).foregroundColor(.secondary)
    }

    private func ispRow(_ title: String, _ value: Binding<Float>,
                        _ range: ClosedRange<Float>, _ fmt: String = "%.2f") -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title)
                Spacer()
                Text(String(format: fmt, value.wrappedValue))
                    .foregroundColor(.secondary)
                    .monospacedDigit()
            }
            Slider(value: value, in: range)
        }
    }

    @ViewBuilder
    private var fineAlignmentSection: some View {
        Toggle("Match 1.4 Alignment", isOn: $cam.tuningParams.align_match_14)
        Text("""
             Switches the three places the aligner (a 460-main derivative) diverges from \
             Handheld-Multi-Frame-Super-Resolution-1.4: finest search radius drops to 1, \
             inter-level flow upscaling becomes a plain bilinear resize (not the 460 \
             three-candidate re-match), and ICA runs on every pyramid level of the FFT grey. \
             Algorithm parity with 1.4, not bit parity (the FFT and GPU float order still \
             differ upstream). Off keeps the current 460 behaviour.
             """)
            .font(.caption2).foregroundColor(.secondary)
        Toggle("Geometry Rejection (rotation)", isOn: $cam.tuningParams.motion_geom_reject_enabled)
        Text("""
             Rejects pixels where the per-tile translation is a poor model of the \
             local motion (flow gradient × distance from tile centre, weighted by \
             edge strength) — the rotation tile-ghosts. Rejected pixels fall back to \
             the reference. Inert under one-direction motion. A hiding fix: trades \
             some burst samples for artifact-free output. Lower threshold rejects more.
             """)
            .font(.caption2).foregroundColor(.secondary)
        HStack {
            Text("Geom Threshold")
            Spacer()
            Text(String(format: "%.4f", cam.tuningParams.motion_geom_reject_threshold))
        }
        Slider(value: $cam.tuningParams.motion_geom_reject_threshold, in: 0.0...0.06)
        Text("~0.02 rejects ~15%, 0.03 ~10%, 0.06 ~3% (near-inert). Lower = cleaner, fewer samples kept.")
            .font(.caption2).foregroundColor(.secondary)
        Toggle("Also catch low-light (exposure-invariant)", isOn: $cam.tuningParams.motion_geom_relative)
        Text(cam.tuningParams.motion_geom_relative
             ? "Adds a CONTRAST criterion (∇g/g) on top of the absolute one above: the absolute test's gradient shrinks in dim scenes so it misses low-light misalignments, while contrast is the same at any exposure. Union — keeps every good-light rejection and adds the low-light ones."
             : "Absolute edge strength only: tuned for good light; misses misalignments in low light where gradients are weaker.")
            .font(.caption2).foregroundColor(.secondary)
        if cam.tuningParams.motion_geom_relative {
            HStack {
                Text("Geom Threshold (relative)")
                Spacer()
                Text(String(format: "%.3f", cam.tuningParams.motion_geom_reject_threshold_relative))
            }
            Slider(value: $cam.tuningParams.motion_geom_reject_threshold_relative, in: 0.0...0.20)
            HStack {
                Text("Noise Floor ×")
                Spacer()
                Text(String(format: "%.2f", cam.tuningParams.motion_geom_noise_floor_mult))
            }
            Slider(value: $cam.tuningParams.motion_geom_noise_floor_mult, in: 0.0...4.0)
            Text("Noise Floor × subtracts k·σ_noise from the gradient before dividing by brightness, so dark noisy flats don't falsely reject. Lower relative threshold rejects more.")
                .font(.caption2).foregroundColor(.secondary)
        }
        Toggle("Guide: Keep White Balance", isOn: $cam.tuningParams.guide_white_balance)
        Toggle("Guide: Colour Matrix (→sRGB)", isOn: $cam.tuningParams.guide_color_matrix)
        Picker("Guide Curve", selection: $cam.tuningParams.guide_curve) {
            Text("Auto").tag(-1)
            Text("None").tag(0)
            Text("Sqrt").tag(1)
            Text("Gamma").tag(2)
            Text("sRGB").tag(3)
        }
        .pickerStyle(.segmented)
        Text("""
             Render the robustness guide as a real display RGB before the colour \
             distance is measured: keep white balance, apply the camera→sRGB matrix, \
             and a transfer curve. Separates true colour mismatches from noise. Run \
             with the noise model OFF — the noise LUT is calibrated in the sqrt-raw \
             guide domain and won't match once WB/matrix change it. All off/Auto = \
             unchanged.
             """)
            .font(.caption2).foregroundColor(.secondary)
        Toggle("Ambiguous-Match Fallback", isOn: $cam.tuningParams.align_ambiguous_fallback_enabled)
        Text("""
             ImageStackAlignator's rule: when a tile's best and second-best block-match              costs are near-tied (flat patch, aperture problem, repeating texture -- no              precise shift can be determined), apply NO shift and keep the seed from the              coarser level or global estimate, instead of trusting a match that is              indistinguishable from noise. Acts on the flow itself -- unlike the ambiguity              demotion in the robustness mask, which is inert under rotation because every              tile is already on the strict prior. Experimental -- A/B on rotating bursts.
             """)
            .font(.caption2).foregroundColor(.secondary)
        Toggle("Linear Kernel Selection (1.4)", isOn: $cam.tuningParams.kernel_selection_linear)
        Text("""
             Merge steerable-kernel selection law. ON = 'linear' (Python 1.4 default):              the kernel anisotropy ramps continuously with the local structure A.              OFF = 'hard_threshold' (460-main): round kernels until A>1.95, then snap to              full stretch. The two agree at A=1 and A=2 and differ only for moderately              anisotropic detail. ON = exact 1.4 parity.
             """)
            .font(.caption2).foregroundColor(.secondary)
        Toggle("Disable Noise Model (Robustness)", isOn: $cam.tuningParams.debug_noise_model_disabled)
        Text("""
             Debug: zeroes the noise model as read by the robustness mask ONLY. R is then              scored from the raw measured local variance and the raw (unshrunk) pixel              difference, isolating whether a tile's colour difference reads small because              the noise model forgave it, or because the content genuinely is that flat.              Unlike the earlier version of this switch, SNR auto-tune, the alignment tile              size and kernel estimation are untouched. Diagnostic only -- leave off.
             """)
            .font(.caption2).foregroundColor(.secondary)
        Toggle("Learned Robustness Mask", isOn: $cam.tuningParams.use_neural_robustness)
            .help("Replaces the analytic robustness mask (Wronski Eq. 5-9) with a small "
                + "trained network. The analytic mask decides from a colour difference "
                + "between 3x3 local means, which cannot see a misalignment that lands on "
                + "similar-looking content or one finer than that window. The network sees "
                + "the same statistics plus the estimated flow, its local spread and a wider "
                + "neighbourhood. Measured against ground truth on synthetic bursts built "
                + "from real raws: analytic AUC 0.638, learned 0.926. Falls back to the "
                + "analytic mask automatically if the model is missing.")
        Toggle("Robustness at Raw Resolution", isOn: $cam.tuningParams.robustness_raw_resolution_enabled)
        Text("""
             Algorithm 6 (Monod/IPOL): the local statistics are computed on the              half-resolution Bayer guide, then Dodgson-x2 upscaled and flow-warped to              every raw pixel, and R is computed there -- so the rejection boundary lands              with raw-pixel precision instead of in 2x2 Bayer blocks. The 5x5 local-min              is applied twice (= 9x9 raw), preserving the paper's ~10x10-raw safety margin              that s/t/Mt were tuned against. Applies under ANY alignment (FFT or decimate)              and composes the global pre-align transform, so it is correct together with              Global Pre-Alignment. Runs host-side, so it declines GPU residency (slower).
             """)
            .font(.caption2).foregroundColor(.secondary)
    }

    // Two of the eight Sections live here rather than inline. The Form body
    // was one 343-line expression and the Swift type checker gave up on it
    // ("unable to type-check this expression in reasonable time"); these are
    // the two largest, and moving them lets each be checked on its own.
    // Out of the ViewBuilder deliberately: an inline ternary in a Text is the
    // shape that has previously pushed this file past the type-checker limit.
    private var chooseReferenceHelp: String {
        if cam.tuningParams.global_prealignment_choose_reference {
            return "Picks the most central frame as the merge base. Costs a separate decode of every frame before the merge starts."
        }
        return "Frame 0 is the merge base, so pre-alignment runs inside the alignment pass at roughly the cost of one thumbnail per frame."
    }

    @ViewBuilder
    private var robustnessSection: some View {
                Section(header: Text("Robustness (Motion Rejection)")) {
                    HStack {
                        Text("Threshold (r_t)")
                        Spacer()
                        Text(String(format: "%.2f", cam.tuningParams.r_t))
                    }
                    Slider(value: $cam.tuningParams.r_t, in: 0.0...1.0)
                    
                    HStack {
                        Text("Penalty (r_s1)")
                        Spacer()
                        Text(String(format: "%.2f", cam.tuningParams.r_s1))
                    }
                    Slider(value: $cam.tuningParams.r_s1, in: 0.0...8.0)
                    
                    HStack {
                        Text("Multiplier (r_s2)")
                        Spacer()
                        Text(String(format: "%.1f", cam.tuningParams.r_s2))
                    }
                    Slider(value: $cam.tuningParams.r_s2, in: 1.0...50.0)
                    
                    HStack {
                        Text("Max Robustness (r_Mt)")
                        Spacer()
                        Text(String(format: "%.2f", cam.tuningParams.r_Mt))
                    }
                    Slider(value: $cam.tuningParams.r_Mt, in: 0.0...1.0)

                    Toggle("Alignment Grey: FFT", isOn: $cam.tuningParams.alignment_grey_fft)
                    Text(cam.tuningParams.alignment_grey_fft
                         ? "Full-res FFT low-pass. Slower."
                         : "2x2 Bayer quad average at half res (Wronski et al.). Much faster.")
                        .font(.caption2).foregroundColor(.secondary)
                }
    }

    @ViewBuilder
    private var kernelsSection: some View {
                Section(header: Text("Steerable Kernels (Merging)")) {
                    Toggle("SNR Auto Tune", isOn: $cam.tuningParams.snr_auto_tune)

                    Toggle("Global Pre-Alignment", isOn: $cam.tuningParams.global_prealignment_enabled)

                    if cam.tuningParams.global_prealignment_enabled {
                        Toggle("Choose Reference Frame", isOn: $cam.tuningParams.global_prealignment_choose_reference)
                        Text(chooseReferenceHelp)
                            .font(.caption)
                            .foregroundColor(.secondary)

                        HStack {
                            Text("Rotation Search")
                            Spacer()
                            Text(String(format: "%.1f deg", cam.tuningParams.global_prealignment_rotation_range_deg))
                        }
                        Slider(value: $cam.tuningParams.global_prealignment_rotation_range_deg,
                               in: 0.0...2.0,
                               step: 0.1)

                        HStack {
                            Text("Rotation Step")
                            Spacer()
                            Text(String(format: "%.2f deg", cam.tuningParams.global_prealignment_rotation_step_deg))
                        }
                        Slider(value: $cam.tuningParams.global_prealignment_rotation_step_deg,
                               in: 0.05...1.0,
                               step: 0.05)

                        Stepper(value: $cam.tuningParams.global_prealignment_max_shift,
                                in: 0...64,
                                step: 4) {
                            HStack {
                                Text("Global Shift")
                                Spacer()
                                Text("\(cam.tuningParams.global_prealignment_max_shift)")
                            }
                        }
                    }

                    Picker("Alignment Tile Size", selection: $cam.tuningParams.alignment_tile_size) {
                        Text("Auto").tag(0)
                        Text("8").tag(8)
                        Text("16").tag(16)
                        Text("32").tag(32)
                        Text("64").tag(64)
                    }
                    .pickerStyle(.segmented)
                    Text("8 can follow smaller local motion in good light, but is slower and less stable on noise, straight edges, and repeated patterns. Auto keeps the SNR-based choice.")
                        .font(.footnote)
                        .foregroundColor(.secondary)

                    HStack {
                        Text("Detail Sharpness (k_detail)")
                        Spacer()
                        Text(String(format: "%.2f", cam.tuningParams.k_detail))
                    }
                    Slider(value: $cam.tuningParams.k_detail, in: 0.1...1.0)
                    
                    HStack {
                        Text("Denoise Strength (k_denoise)")
                        Spacer()
                        Text(String(format: "%.1f", cam.tuningParams.k_denoise))
                    }
                    Slider(value: $cam.tuningParams.k_denoise, in: 0.0...10.0)
                    
                    HStack {
                        Text("Stretch (k_stretch)")
                        Spacer()
                        Text(String(format: "%.1f", cam.tuningParams.k_stretch))
                    }
                    Slider(value: $cam.tuningParams.k_stretch, in: 1.0...10.0)

                    HStack {
                        Text("Shrink (k_shrink)")
                        Spacer()
                        Text(String(format: "%.1f", cam.tuningParams.k_shrink))
                    }
                    Slider(value: $cam.tuningParams.k_shrink, in: 1.0...5.0)
                    Text("Higher shrink sharpens across edges (helps small text). Default 2.")
                        .font(.footnote)
                        .foregroundColor(.secondary)
                }
    }

    private var rcam84LibraryOK: Bool {
        rcam84LibStatus.contains("md5 OK")
    }

    private var rcam71LibraryOK: Bool {
        rcam71LibStatus.contains("md5 OK")
    }

    /// JPG output through RCam 8.4's finishing: the user-imported Google Camera 8.4 library (never bundled).
    private var rcam84JPEGSection: some View {
        Section(header: Text("JPEG Finishing")) {
            Picker("Finishing", selection: $cam.jpegFinishing) {
                ForEach(JPEGFinishing.allCases) { f in Text(f.label).tag(f) }
            }
            .pickerStyle(.menu)
            Text("FuzeFrame (default): our own finishing, built in, no library: our auto-exposure, HDR tone mapping by exposure fusion, colour and sharpening, tuned to look like Google Camera 8.4's JPEG (not bit-exact). GCam 8.4: our reproduction of Google Camera 8.4.167's finishing, byte for byte, with its denoising off. GCam 8.4 Night Sight: Google Camera 8.4.167's Night Sight finishing on this app's merge, byte for byte: Google's learned white balance (FFCC) on the shot's base frame, the night auto-exposure (night exposure boost, HDR ratio up to 17.94), the night colour look, GCam's own denoising, tone mapping and sharpening. Both GCam options need the library below; without it FuzeFrame's finishing is used and the save message says why. Standard: the app's previous renderer. 12 MP at 12MP, 48 MP at 48MP; DNG output is not affected. (Night Sight mode above always makes its own Night Sight JPEG.)")
                .font(.footnote).foregroundColor(.secondary)
            if cam.jpegFinishing.needsRcam84Library && !rcam84LibraryOK {
                Text("\(cam.jpegFinishing.label) needs the Google Camera 8.4 library: import it below. Until then JPGs use the FuzeFrame finishing.")
                    .font(.footnote).foregroundColor(.orange)
            }
            Button("Import Google Camera 8.4 library\u{2026}") { showRcam84LibImporter = true }
                .fileImporter(isPresented: $showRcam84LibImporter,
                              allowedContentTypes: [.data, .item],
                              allowsMultipleSelection: false) { result in
                    guard case .success(let urls) = result, let url = urls.first else { return }
                    // An .apkm is ~370 MB (base.apk is inflated in memory): import off the main thread.
                    let scoped = url.startAccessingSecurityScopedResource()
                    rcam84LibStatus = "Library: importing\u{2026}"
                    DispatchQueue.global(qos: .userInitiated).async {
                        let status = SRBridge.importRcam84Library(fromPath: url.path)
                        if scoped { url.stopAccessingSecurityScopedResource() }
                        DispatchQueue.main.async { rcam84LibStatus = status }
                    }
                }
            Text(rcam84LibStatus)
                .font(.footnote)
                .foregroundColor(rcam84LibraryOK ? .secondary : .orange)
            Text("Only for GCam 8.4. The library is not part of the app: pick libgcastartup.so (arm64), the Google Camera 8.4.167 APK, or the APKMirror .apkm bundle once (the library is taken from base.apk inside it); it is checked (md5 f5e5c600\u{2026}) and kept on this device only.")
                .font(.footnote).foregroundColor(.secondary)
        }
    }

    /// Low Light mode: RCam 8.4.167's whole Low Light shot (CameraModel.captureLowLight).
    private var lowLightSection: some View {
        Section(header: Text("Night Sight")) {
            Toggle("Night Sight", isOn: $cam.lowLightMode)
            Text("The shutter takes a Google Camera 8.4 Night Sight photo: one RAW frame is metered with GCam's Night Sight auto-exposure, Google's shot planner chooses how many frames and their exposure and gain (from the scene brightness, the hand shake the gyro measures, and a tripod schedule when the phone is still), the frames are captured as RAW brackets with optical stabilisation on, then GCam's frame selection, white balance (FFCC), hot-pixel removal, SABRE merge and Night Sight finishing make the photo. Each frame is limited to this camera's longest exposure (1 s on iPhone 15) and highest ISO. Needs the imported Google Camera 8.4 library (JPEG Finishing below). JPG saves the Night Sight JPEG, DNG saves the merge. Zoom crops and the 12MP/48MP choice do not apply: Night Sight is the full 12 MP frame of the current lens.")
                .font(.footnote).foregroundColor(.secondary)
            if cam.lowLightMode && !rcam84LibraryOK && !(cam.lowLightPipeline == .v71 && rcam71LibraryOK) {
                Text("Night Sight needs the Google Camera 8.4 library: import it in JPEG Finishing below. Until then the shutter refuses Night Sight shots.")
                    .font(.footnote).foregroundColor(.orange)
            }
            Picker("Night Sight Pipeline", selection: $cam.lowLightPipeline) {
                ForEach(LowLightPipeline.allCases) { p in Text(p.label).tag(p) }
            }
            .pickerStyle(.menu)
            Text("Which Google Camera's Night Sight takes Night Sight and Astrophotography shots. GCam 7.1: Google Camera 7.1.015's whole Night Sight: its shot planner, frame selection, white balance, hot-pixel removal, SABRE merge (or its Wiener merge for fewer than 6 frames) and Night Sight finishing; on a PC it makes the same JPEG as Google's own code, byte for byte. Its merge runs on the GPU (Metal). Needs the Google Camera 7.1 library below. GCam 8.4: Google Camera 8.4.167's Night Sight, as before (Night Sight Finishing below picks its finishing). Default: GCam 7.1 when its library is imported, else GCam 8.4. If GCam 7.1 cannot run (no library, or it fails on a shot), GCam 8.4 takes the photo and the log says why. Alignment Tile, Merge Sharpness, Hot Pixels and Noise Reduction apply to both (in GCam 7.1, Alignment Tile and Merge Sharpness to its SABRE merge only).")
                .font(.footnote).foregroundColor(.secondary)
            if cam.lowLightPipeline == .v71 && !rcam71LibraryOK {
                Text("The GCam 7.1 pipeline needs the Google Camera 7.1 library: import it below. Until then Night Sight shots use GCam 8.4.")
                    .font(.footnote).foregroundColor(.orange)
            }
            VStack(alignment: .leading) {
                HStack {
                    Text("Night Sight Noise Reduction")
                    Spacer()
                    Text(String(format: "%.2f", cam.lowLightNR)).foregroundColor(.secondary).monospacedDigit()
                }
                Slider(value: $cam.lowLightNR, in: 0.0...1.0, step: 0.01)
            }
            Text("How strongly the Night Sight (and astro) finishing denoises: GCam's luma and chroma denoisers are told the noise is this fraction of what it really is. 1 = Google's own Night Sight denoise (smooth, but fine texture and detail are smeared away on noisy shots); 0 = no denoising at all. Default 0.05: almost none, so texture and fine detail stay and the image keeps a fine grain. Applies to both the GCam 8.4 and the GCam 7.1 finishing, including the astro sky denoise. Everything else in the Night Sight chain is unchanged.")
                .font(.footnote).foregroundColor(.secondary)
            Picker("Alignment Tile", selection: $cam.lowLightAlignTile) {
                Text("GCam auto").tag(0)
                Text("16").tag(16)
                Text("32").tag(32)
                Text("64").tag(64)
            }
            .pickerStyle(.menu)
            Text("Tile size of the frame alignment in Night Sight and Astrophotography. Default 64: larger tiles align noisy night frames more robustly (less noise mistaken for motion). GCam auto: Google's own rule from the base frame's signal-to-noise ratio (16 above SNR 2.7, 64 between 0.5 and 2.7, 32 below), which picks 16 for most night shots.")
                .font(.footnote).foregroundColor(.secondary)
            Picker("Merge Sharpness", selection: $cam.lowLightMergeSNRScale) {
                Text("GCam").tag(1.0)
                Text("Sharper (2x)").tag(2.0)
                Text("Sharpest (4x)").tag(4.0)
            }
            .pickerStyle(.menu)
            Text("How much Google's merge smooths in Night Sight and Astrophotography. Google picks its merge kernels from how noisy a single frame is, so dark, short frames get the widest, most smoothing kernels. Sharper / Sharpest tell the merge the frames are 2x / 4x cleaner: it keeps more fine texture and also more grain (best with many frames, e.g. astro). GCam = Google's own choice.")
                .font(.footnote).foregroundColor(.secondary)
            Picker("Hot Pixels", selection: $cam.lowLightHotPixels) {
                Text("GCam").tag(0)
                Text("Gentle").tag(2)
                Text("Off").tag(1)
            }
            .pickerStyle(.menu)
            Text("Hot-pixel removal in Night Sight and Astrophotography. GCam: Google's rule (a pixel much brighter than its neighbours is replaced by them, in every frame). On dark iPhone frames this also hits noise and point-like stars: hundreds of thousands of pixels on an astro shot, which smooths the image and can erase faint stars. Gentle: only pixels flagged in every one of the first frames (real sensor defects). Off: nothing is replaced.")
                .font(.footnote).foregroundColor(.secondary)
            Toggle("48MP: Smooth Edges", isOn: $cam.lowLight48SmoothEdges)
            Text("Night Sight with 48MP selected (GCam 7.1 pipeline): the 12MP frames are merged onto a 2x finer grid with Google's merge code. Google's merge kernels are sized for 12MP, so on the finer grid edges can stair-step and get colour fringes, which the finishing sharpens into streaks. On: wider merge kernels on the 48MP grid (green 2x, red and blue 3x): smooth, clean edges, slightly less fine texture. Off: Google's kernels.")
                .font(.footnote).foregroundColor(.secondary)
            Toggle("Save Robustness Mask", isOn: $cam.lowLightSaveMask)
            Text("Saves the merge's robustness mask to Photos with each Night Sight and Astrophotography shot (12MP and 48MP), as a grey image: white where the other frames were merged in, black where Google's merge rejected them (motion, misalignment) and the base frame was used alone. Each pixel is the mean over the merged frames, at half the 12MP frame's resolution. GCam 7.1 pipeline with its SABRE merge only (not with fewer than 6 frames, which use the Wiener merge). Off by default.")
                .font(.footnote).foregroundColor(.secondary)
            Toggle("Save Raw Before Resolve", isOn: $cam.lowLightSaveUnresolved)
            Text("Also saves the merged RAW as it is before Google's resolve step, as a second DNG (a JPEG with JPG export). The resolve re-demosaics the areas where few frames were merged; everywhere else the two files are identical, so comparing them shows exactly what the resolve changed. Same size as the main merge (12MP or 48MP). GCam 7.1 pipeline with its SABRE merge only (not with fewer than 6 frames). Off by default.")
                .font(.footnote).foregroundColor(.secondary)
            Toggle("Astrophotography", isOn: $cam.astroMode)
            Text("Forces Google Camera 8.4's astrophotography on (turns Night Sight on): while this is on, EVERY shot is an astro shot, handheld or on a tripod, dark or bright (the viewfinder shows \"Astro on\"). Google Camera itself only takes one after about 2 seconds steady on a tripod in a dark scene; that gate is skipped here, so use a tripod or a steady surface. Google's tripod plan, with one change: Google limits each frame to 1/3 s, here frames are as long as this camera allows (1 s on iPhone 15) and the total exposure Google's plan wants is taken as more frames, up to 4 minutes, merged one by one as they arrive. A countdown shows the frames and time left; Cancel keeps the frames merged so far. The finishing adds Google's sky processing (sky segmentation, sky darkening, sky denoising). Needs the imported Google Camera 8.4 library.")
                .font(.footnote).foregroundColor(.secondary)
            Picker("Astro: Total time", selection: $cam.astroTotalSeconds) {
                ForEach(CameraModel.astroTotalChoices, id: \.self) { s in
                    Text(s == 0 ? "Auto" : (s < 60 ? "\(s) s" : "\(s / 60) min")).tag(s)
                }
            }
            .pickerStyle(.menu)
            .disabled(!cam.astroMode)
            Text("How long an astro shot captures. Auto: Google's tripod plan decides (up to 4 minutes). A fixed time keeps the exposure of each frame Google's plan chose and takes as many frames as fit in that time. Cancel still stops early and keeps what was merged.")
                .font(.footnote).foregroundColor(.secondary)
            Toggle("Astro: Longest Shutter + Max ISO", isOn: $cam.astroMaxAll)
                .disabled(!cam.astroMode)
            Text("Astrophotography only: every astro frame uses this camera's longest shutter speed (1 s on iPhone 15) at its highest ISO, whatever the light. The number of frames keeps the total time Google's plan wanted, or Astro: Total time when you set one. For a dark sky on a tripod; anything brighter than starlight will clip. Overrides Shoot at Max ISO.")
                .font(.footnote).foregroundColor(.secondary)
            Toggle("Astro: Shoot at Max ISO", isOn: $cam.astroMaxISO)
                .disabled(!cam.astroMode || cam.astroMaxAll)
            Text("Astrophotography only: every astro frame is captured at this camera's highest ISO instead of the ISO Google's plan chose. The exposure time of each frame and the number of frames stay as planned, so each frame is brighter and the sensor's read noise matters less (Google's plan keeps astro frames at a low ISO, which on an iPhone leaves a dark, noisy RAW); stars and bright lights clip sooner. Best under a dark sky.")
                .font(.footnote).foregroundColor(.secondary)
            Picker("Night Sight Finishing", selection: $cam.lowLightFinishing) {
                ForEach(LowLightFinishing.allCases) { f in Text(f.label).tag(f) }
            }
            .pickerStyle(.menu)
            Text("Which Google Camera finishing turns the Night Sight and astro merge into the JPEG; the merge itself is GCam 8.4's either way. GCam 7.1 (default): Google Camera 7.1.015's own Night Sight finishing, byte for byte: its white balance, night auto-exposure, denoising, tone mapping, dehaze, sky segmentation and sky darkening (7.1 does its sky processing on every Night Sight shot, not only astro), JPEG quality 95. The Night Sight Noise Reduction slider applies to it as well (at 1 it is Google's own denoising, byte for byte). Needs the Google Camera 7.1 library below; without it GCam 8.4's finishing is used. GCam 8.4: Google Camera 8.4.167's Night Sight finishing, as before. Only for the GCam 8.4 Night Sight Pipeline: the GCam 7.1 pipeline always uses GCam 7.1's finishing.")
                .font(.footnote).foregroundColor(.secondary)
            if cam.lowLightFinishing == .v71 && !rcam71LibraryOK {
                Text("GCam 7.1 finishing needs the Google Camera 7.1 library: import it below. Until then Night Sight shots use GCam 8.4's finishing.")
                    .font(.footnote).foregroundColor(.orange)
            }
            Button("Import Google Camera 7.1 library\u{2026}") { showRcam71LibImporter = true }
                .fileImporter(isPresented: $showRcam71LibImporter,
                              allowedContentTypes: [.data, .item],
                              allowsMultipleSelection: false) { result in
                    guard case .success(let urls) = result, let url = urls.first else { return }
                    // The APK is ~120 MB: import off the main thread.
                    let scoped = url.startAccessingSecurityScopedResource()
                    rcam71LibStatus = "Library: importing\u{2026}"
                    DispatchQueue.global(qos: .userInitiated).async {
                        let status = SRBridge.importRcam71Library(fromPath: url.path)
                        if scoped { url.stopAccessingSecurityScopedResource() }
                        DispatchQueue.main.async {
                            rcam71LibStatus = status
                            cam.refreshLowLightPipeline()   // the default pipeline follows the 7.1 library
                        }
                    }
                }
            Text(rcam71LibStatus)
                .font(.footnote)
                .foregroundColor(rcam71LibraryOK ? .secondary : .orange)
            Text("For the GCam 7.1 Night Sight Pipeline and the GCam 7.1 Night Sight finishing. The library is not part of the app: pick libgcastartup.so (arm64), the Google Camera 7.1.015 APK, or an APKMirror .apkm bundle once; it is checked (md5 7c27ee64\u{2026}) and kept on this device only.")
                .font(.footnote).foregroundColor(.secondary)
        }
    }

    private var deviceNoiseInstalled: Bool {
        deviceNoiseStatus.contains("installed,")
    }

    /// Settings > Noise Model: Adobe Project Indigo's per-camera noise tables for every merge (core/devnoise.h).
    private var noiseModelSection: some View {
        Section(header: Text("Noise Model")) {
            Toggle("Calibrated iPhone Noise Model", isOn: $cam.deviceNoiseModel)
                .disabled(!deviceNoiseInstalled)
            Text("Every merge (FuzeFrame, the GCam 6.3 / 7.1 / 8.4 robustness, Night Sight and astro) judges noise with this iPhone's own calibrated noise model, per colour channel and at the shot's ISO, instead of the DNG's NoiseProfile. The tables come from Adobe's Project Indigo camera app, which measured each iPhone camera (iPhone 12 Pro to 17 Pro Max, wide, ultra wide, telephoto and front). On iPhone 15 the NoiseProfile overstates the noise at low ISO (about 1.3x), so motion rejection sees real differences sooner and flat areas are kept more. Cameras not in the tables keep the NoiseProfile. Needs the tables below; on by default once they are imported.")
                .font(.footnote).foregroundColor(.secondary)
            Button("Import Project Indigo app\u{2026}") { showDeviceNoiseImporter = true }
                .fileImporter(isPresented: $showDeviceNoiseImporter,
                              allowedContentTypes: [.data, .item],
                              allowsMultipleSelection: false) { result in
                    guard case .success(let urls) = result, let url = urls.first else { return }
                    let scoped = url.startAccessingSecurityScopedResource()
                    deviceNoiseStatus = "Noise tables: importing\u{2026}"
                    DispatchQueue.global(qos: .userInitiated).async {
                        let status = SRBridge.importDeviceNoise(fromPath: url.path)
                        if scoped { url.stopAccessingSecurityScopedResource() }
                        DispatchQueue.main.async {
                            // success: the status with this phone's camera; failure: the import's reason
                            deviceNoiseStatus = status.contains("installed,") ? SRBridge.deviceNoiseStatus() : status
                        }
                    }
                }
            Text(deviceNoiseStatus)
                .font(.footnote)
                .foregroundColor(deviceNoiseInstalled ? .secondary : .orange)
            Text("The tables are not part of the app: pick the Project Indigo .ipa (decrypted), its main binary, or its camera JSON once; only the noise tables are kept, on this device.")
                .font(.footnote).foregroundColor(.secondary)
        }
    }

    /// Debug: RCam robustness on the CPU / debug data (rob63s), for comparing the phone's masks with Google's.
    private var robustnessDebugSection: some View {
        Section(header: Text("Debug: GCam Robustness")) {
            Toggle("Run GCam Robustness on CPU", isOn: $cam.tuningParams.rcam63_rob_cpu)
            Text("Runs the GCam SABRE robustness passes on the CPU instead of the GPU (Metal): the same code, slower. Take the same burst once with this on and once off: if only the GPU run's mask looks wrong, the GPU path is at fault. Off by default.")
                .font(.footnote).foregroundColor(.secondary)
            Toggle("Save GCam Robustness Debug Data", isOn: $cam.tuningParams.rob63s_debug_dump)
            Text("For every burst merged with GCam SABRE Robustness, writes the shot parameters and each frame's alignment (flow texture), rejection and dilated masks and exposure gains (about 13 MB per frame at 12 MP) to Files > On My iPhone > FuzeFrame > GCamRobustnessDebug, one folder per burst. Send the folder to compare it with Google's SABRE on the same burst. Off by default; turn it off again afterwards.")
                .font(.footnote).foregroundColor(.secondary)
        }
    }

    /// Debug: what this phone's cameras can do (CameraProbe.swift).
    private var cameraProbeSection: some View {
        Section(header: Text("Debug: Camera Capability Probe")) {
            Text("Lists every back camera and format (sizes, exposure and ISO ranges, RAW formats, bracket limits, stabilisation), and times RAW brackets of 1 s and 1/15 s at ISO 100 and the highest ISO, with optical stabilisation on and off (about a minute; nothing is saved to Photos). Hold the phone still. The report is saved to Files > On My iPhone > FuzeFrame > CameraProbe.")
                .font(.footnote).foregroundColor(.secondary)
            Button("Run Probe") { cam.runCapabilityProbe() }
                .disabled(cam.isBusy || cam.probeRunning)
            if !cam.probeStatus.isEmpty {
                Text(cam.probeStatus).font(.footnote).foregroundColor(.secondary)
            }
        }
    }

    /// Where the crash / kill reports, the activity log and the console output are (CrashLog).
    private var crashLogSection: some View {
        Section(header: Text("Debug: Crash Logs")) {
            Text("Every crash is saved with its exact reason (signal or exception, Swift's error message, the faulting address and the call stack), the app's last activity with memory use, and the console output. When iOS closes the app for running out of memory (which no app can catch), a report is written at the next launch from the last activity. Open Files > On My iPhone > FuzeFrame > CrashLogs and send the newest crash-....txt (plus session-....log and console-....log of the same time).")
                .font(.footnote).foregroundColor(.secondary)
            Button("Test: crash the app now", role: .destructive) {
                CrashLog.breadcrumb("test crash requested from Settings")
                fatalError("FuzeFrame test crash (Settings > Debug: Crash Logs)")
            }
        }
    }

    private var tuningSettingsView: some View {
        NavigationView {
            Form {
                Group {
                    Section(header: Text("Camera")) {
                        Toggle("Shutter Sound", isOn: $cam.shutterSoundEnabled)
                    }
                    noiseModelSection
                    lowLightSection
                    rcam84JPEGSection
                    crashLogSection
                    robustnessDebugSection
                    cameraProbeSection
                }
                Section(header: Text("Unlimited Shooting")) {
                    if store.isUnlocked {
                        HStack {
                            Image(systemName: "checkmark.seal.fill")
                                .foregroundColor(.green)
                            Text("Unlimited shooting unlocked")
                        }
                    } else {
                        HStack {
                            Text("Free photos left")
                            Spacer()
                            Text("\(store.photosRemaining) of \(StoreManager.freeTotalLimit)")
                                .foregroundColor(.secondary)
                        }
                        Button {
                            Task { await store.purchase() }
                        } label: {
                            HStack {
                                Text("Unlock Unlimited Shooting")
                                Spacer()
                                Text(store.displayPrice).foregroundColor(.secondary)
                            }
                        }
                        .disabled(store.purchaseInFlight)
                        Button("Restore Purchases") {
                            Task { await store.restorePurchases() }
                        }
                        .disabled(store.purchaseInFlight)
                        if let err = store.lastErrorMessage {
                            Text(err).font(.footnote).foregroundColor(.red)
                        }
                    }
                    Text("One-time \(store.displayPrice) purchase. Permanently removes the \(StoreManager.freeTotalLimit)-photo free limit.")
                        .font(.footnote).foregroundColor(.secondary)
                }

                Section(header: Text("Merge Engine")) {
                    Toggle("RawLens MFSR Merge", isOn: $cam.tuningParams.rawlens_mfsr)
                    Text("Merges the burst with RawLens's MFSR (Wronski et al. handheld multi-frame super-resolution as RawLens builds it) instead of this app's alignment, robustness and merge. Its motion is a smooth B-spline field instead of one vector per tile, frames are rejected softly, every merge kernel is at least 0.64 px wide and red / blue are rebuilt as colour differences from green (1.5x wider at 2x), so fine lines and wires come out single and sharp instead of doubled or thickened. RawLens's app tuning; reference = the first frame; 1x and 2x. The robustness, kernel, alignment and GCam options below do not apply while it is on (Save Robustness Mask does: RawLens's mean keep weight). Runs on the GPU (RawLens's Vulkan compute shaders through MoltenVK). If it cannot run, the burst is merged as usual and the status says why. Off by default.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Least-Squares SR Merge", isOn: $cam.tuningParams.lsq_merge)
                    if cam.tuningParams.lsq_merge {
                        Stepper("Iterations: \(cam.tuningParams.lsq_merge_iterations)",
                                value: $cam.tuningParams.lsq_merge_iterations, in: 1...8)
                    }
                    Text("After the usual merge, refines the image toward the best weighted least-squares fit of every frame's raw samples: each frame's samples are placed on the output grid with the merge's own alignment and weighted with its own robustness (rejected areas keep the merge), then a few steepest-descent steps with an exact line search pull the image toward all of them at once. The step is smoothed over two raw pixels so colours stay continuous where only one frame contributes. Slightly cleaner, less grainy detail; each iteration reads the burst twice, so it adds a few seconds per iteration (CPU). Bayer bursts, 1x and 2x; not with RawLens MFSR Merge. Off by default.")
                        .font(.footnote).foregroundColor(.secondary)
                }

                Section(header: Text("Advanced")) {
                    Picker("Alignment Tile Size", selection: $cam.tuningParams.alignment_tile_size) {
                        Text("8").tag(8)
                        Text("16").tag(16)
                        Text("32").tag(32)
                        Text("64").tag(64)
                    }
                    Toggle("Save Robustness Mask", isOn: $cam.tuningParams.robustness_save_mask)
                }

                Section(header: Text("Robustness Mask")) {
                    Toggle("Robustness", isOn: $cam.tuningParams.robustness_enabled)
                    Text("""
                         The per-pixel robustness mask (Eq. 5–9) that down-weights moving or misaligned frames during merge. Off merges every frame equally — sharper on perfectly still scenes, but ghosts anything that moved.
                         """)
                        .font(.footnote).foregroundColor(.secondary)
                    if cam.tuningParams.robustness_enabled {
                        Toggle("Consensus Refiner (NN)", isOn: $cam.tuningParams.cref_enabled)
                        Text("A small network refines the robustness mask (Wronski or GCam) by comparing each frame's fine structure with the reference AND with the other frames at their motion-compensated positions: real detail (aliasing) agrees with the other frames, a misaligned or moving sample does not. Can lower or raise the mask. Aligns every frame twice. Inactive until a trained model is built in.")
                            .font(.footnote).foregroundColor(.secondary)
                        Toggle("Demosaiced Reference Fallback", isOn: $cam.tuningParams.ref_demosaic_fallback)
                        Text("Where the comparison frames are rejected the output falls back to the reference alone, which the merge builds per colour from its raw Bayer samples — colour fringes and zipper on edges. With this on, the reference is demosaiced once per burst (edge-directed) and those areas blend toward it. Areas where other frames merged are unchanged. Works with the Wronski and GCam masks.")
                            .font(.footnote).foregroundColor(.secondary)
                        if cam.tuningParams.ref_demosaic_fallback {
                            ispRow("Blend Start", $cam.tuningParams.ref_demosaic_share_lo, 0.1...0.95, "%.2f")
                            ispRow("Blend Full", $cam.tuningParams.ref_demosaic_share_hi, 0.2...1.0, "%.2f")
                            Text("The reference's share of a pixel's merge weight (1 = every other frame rejected; about 1/N when all N frames merge). Below Blend Start the merge is untouched; at Blend Full the pixel is the demosaiced reference. Defaults 0.50 / 0.90.")
                                .font(.footnote).foregroundColor(.secondary)
                            refUpscaleControls
                        }
                        ispRow("Threshold t", $cam.tuningParams.r_t, 0.0...0.5, "%.3f")
                        ispRow("s1 (irregular flow)", $cam.tuningParams.r_s1, 0.0...4.0, "%.2f")
                        ispRow("s2 (regular flow)", $cam.tuningParams.r_s2, 1.0...30.0, "%.1f")
                        ispRow("Mt (motion threshold)", $cam.tuningParams.r_Mt, 0.0...4.0, "%.2f")
                        Text("460-main: t 0.12, s1 2, s2 12, Mt 0.8. Higher t rejects more; higher s1/s2 trust frames more; Mt is the per-tile flow spread that switches s2→s1.")
                            .font(.footnote).foregroundColor(.secondary)
                    }
                }

                Section(header: Text("Steerable Kernels")) {
                    ispRow("k_stretch", $cam.tuningParams.k_stretch, 1.0...8.0, "%.1f")
                    ispRow("k_shrink", $cam.tuningParams.k_shrink, 0.25...4.0, "%.2f")
                    Text("Shape of the merge kernels along/across edges. 460-main: k_stretch 4, k_shrink 2. Higher stretch elongates kernels along edges; higher shrink narrows them across edges (sharper, noisier).")
                        .font(.footnote).foregroundColor(.secondary)
                }

                Section(header: Text("Motion Model")) {
                    Toggle("Per-frame Grid Offset", isOn: $cam.tuningParams.align_grid_offset_enabled)
                    Text("On by default. As Google Camera: every frame's alignment tile grid is shifted by a different few pixels (GCam 8.4's offset tables, as a fraction of the tile: GCam's exact offsets at 16 px, the same fraction of a 32 or 64 px tile), so the small steps a tile's motion vector leaves at tile borders average out instead of stacking into a visible break (e.g. across a number plate). For the full-resolution FFT alignment (the default). Works with the standard robustness and with GCam SABRE Robustness; switches itself off when the GCam unblocker / structure match / merge-res / bilinear options, HF rejection, NN masks, global pre-alignment or bilinear / affine / dense flow are on. While GCam 6.3 Alignment (exact) is on, this setting does not apply: that path always shifts each frame's grid by GCam 8.4's offsets itself.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("GCam SABRE Robustness (exact)", isOn: $cam.tuningParams.robustness_rcam_enabled)
                    Text("""
                         Replaces the robustness mask with Google Camera 6.3.017 SABRE's own, exactly: the same code as our GCam 6.3 reproduction, which matched Google's run bit for bit, run on this app's frames and alignment. Per comparison frame: GCam's guide from the frame's own sensor values (exposure-normalised against the reference), the noise model from the DNG noise profile, the unblocker, the rejection (sqrt colour space, green-only test, ×6 motion boost where the local flow varies) and the 5×5 dilate, all at half the raw resolution with Google's constants. The merge reads each frame's weight the way GCam's merge shader does. Given the same frames and the same flow, every weight is GCam's to the last bit. GCam 6.3's shaders are for BGGR sensors (iPhone main cameras): on another sensor, or if it cannot run, the burst stops with the reason instead of using another mask. Off by default.
                         """)
                        .font(.footnote).foregroundColor(.secondary)
                    if cam.tuningParams.robustness_rcam_enabled {
                        Toggle("Demosaic + Upscale Reference Where Only It Merged", isOn: $cam.tuningParams.ref_demosaic_hard)
                        Text("A hard rule: wherever no other frame contributed to a pixel, the output there is the reference frame fully demosaiced (edge-directed, colour-difference) and upscaled to the output grid (Reference Upscale below), instead of the merge rebuilding each colour from that colour's own sparse Bayer samples, which leaves doubled, colour-fringed edges, zipper and blotchy flat areas. Every pixel that any other frame contributed to keeps the merge unchanged.")
                            .font(.footnote).foregroundColor(.secondary)
                        Toggle("Demosaic + Upscale Reference Where It Dominates", isOn: $cam.tuningParams.ref_demosaic_fallback)
                        Text("The soft version of the rule above: blends toward the demosaiced, upscaled reference by how much of the pixel's merge weight the reference supplies alone -- none below the first share, fully at the second. Catches pixels where only one or two frames survived, whose red and blue are still mostly the reference's own sparse samples (doubled, colour-fringed edges). With both toggles on, a pixel takes the stronger of the two.")
                            .font(.footnote).foregroundColor(.secondary)
                        if cam.tuningParams.ref_demosaic_fallback {
                            ispRow("Reference share: start blending", $cam.tuningParams.ref_demosaic_share_lo, 0.0...1.0)
                            ispRow("Reference share: fully demosaiced", $cam.tuningParams.ref_demosaic_share_hi, 0.0...1.0)
                        }
                        if cam.tuningParams.ref_demosaic_hard || cam.tuningParams.ref_demosaic_fallback {
                            refUpscaleControls
                        }
                        Toggle("Drop Blurry Frames", isOn: $cam.tuningParams.blur_drop_enabled)
                        Text("Like GCam's frame selection, measures each frame's finest detail (green pixel-to-pixel differences in the middle of the frame, minus what noise alone would give, independent of brightness) and drops frames clearly blurrier than the reference: below 80% of its detail. Such frames, from camera shake or a missed focus, would only soften the merge. A frame with 2 px of motion blur measures about 55-65%; sharp frames 95-105%. Dropped frames are not aligned or merged.")
                            .font(.footnote).foregroundColor(.secondary)
                        Toggle("Unblocker", isOn: $cam.tuningParams.rcam63_unblocker)
                        Text("GCam 6.3's variance-loss guard: on tiles whose motion is irregular, where most of the reference's detail is fine, repeated texture (which block matching can lock onto at the wrong period), it lowers the comparison frame's weight. On = exactly GCam 6.3 (which always runs it). Off = the rejection mask without it, so fine repeated texture under irregular motion is rejected less.")
                            .font(.footnote).foregroundColor(.secondary)
                        ispRow("Kernel size (k_detail)", $cam.tuningParams.k_detail, 0.05...1.0, "%.2f")
                        Text("The merge kernel's base size (how far each sample spreads into the output). Smaller = sharper, finer detail and more noise; larger = smoother. App default 0.17; GCam 7.1 uses 0.33 at low SNR down to 0.25 in good light.")
                            .font(.footnote).foregroundColor(.secondary)
                        ispRow("Flat-area smoothing (k_denoise)", $cam.tuningParams.k_denoise, 0.0...10.0, "%.1f")
                        Text("How much wider the kernel gets in flat, noisy areas (where there is no edge to follow): the kernel there is k_detail \u{00D7} this. Higher = cleaner flat areas and smoother fine texture; lower = more grain kept. App default 1; GCam 7.1 uses about 4.2 at low SNR down to 3 in good light.")
                            .font(.footnote).foregroundColor(.secondary)
                        if cam.tuningParams.snr_auto_tune {
                            Text("SNR Auto Tune is on (from an earlier preset): it replaces these two values with its own per-shot choice.")
                                .font(.footnote).foregroundColor(.orange)
                            Button("Use these values (turn off SNR Auto Tune)") { cam.tuningParams.snr_auto_tune = false }
                        }
                        DisclosureGroup("Robustness Values") {
                            Text("GCam 6.3's own rejection constants, to tune. The defaults are Google's: left there, every mask is GCam 6.3's to the bit. Moving any value makes it this app's own robustness.")
                                .font(.footnote).foregroundColor(.secondary)
                            ispRow("Rejection strength (RGB)", $cam.tuningParams.rcam63_rob_cdm_rgb, 0.0...1.0, "%.3f")
                            Text("GCam: 0.15. How hard a colour difference beyond the noise counts: the distance is multiplied by this, and the frame's weight is 2^-distance. Higher rejects more (fewer ghosts, more noise); lower keeps more frames.")
                                .font(.footnote).foregroundColor(.secondary)
                            ispRow("Rejection strength (green-only)", $cam.tuningParams.rcam63_rob_cdm_green, 0.0...12.0)
                            Text("GCam: 1.5. The same for the green-only test, which GCam uses on detailed pixels (green varies more than 3\u{00D7} the noise) instead of the RGB one; in low light (SNR 10 or below) every pixel uses the RGB test.")
                                .font(.footnote).foregroundColor(.secondary)
                            ispRow("Noise scale", $cam.tuningParams.rcam63_rob_noise_scale, 0.25...4.0)
                            Text("GCam: 1. Multiplies the noise the rejection allows for (the guide keeps GCam's). Higher tolerates bigger differences as noise (keeps more frames, more ghost risk); lower rejects sooner.")
                                .font(.footnote).foregroundColor(.secondary)
                            ispRow("Motion boost", $cam.tuningParams.rcam63_rob_boost, 1.0...20.0, "%.1f")
                            Text("GCam: 6. Extra rejection where the motion is uneven: the distance is multiplied by this where the reference is textured and the local motion vectors disagree (both thresholds below). 1 = no boost.")
                                .font(.footnote).foregroundColor(.secondary)
                            ispRow("Boost texture threshold", $cam.tuningParams.rcam63_rob_boost_var, 1.0...100.0, "%.0f")
                            Text("GCam: 25. The boost applies only where the reference's local variance is above this many times the noise. Higher = only strongly textured areas.")
                                .font(.footnote).foregroundColor(.secondary)
                            ispRow("Boost motion threshold (\u{00D7}1e-4)", $cam.tuningParams.rcam63_rob_motion_thresh, 0.1...10.0)
                            Text("GCam: 1. The boost applies only where neighbouring tiles' motion vectors differ by more than this (1 = 0.2 pixels of GCam's half-resolution guide, about 0.4 sensor pixels). Higher = only where motion clearly breaks.")
                                .font(.footnote).foregroundColor(.secondary)
                            ispRow("Unblocker motion threshold (\u{00D7}1e-4)", $cam.tuningParams.rcam63_rob_unb_thresh, 0.1...10.0)
                            Text("GCam: 1. The unblocker acts only where neighbouring tiles' motion differs by more than this. Higher = fewer places.")
                                .font(.footnote).foregroundColor(.secondary)
                            ispRow("Unblocker scale", $cam.tuningParams.rcam63_rob_unb_scale, 0.0...1.0)
                            ispRow("Unblocker offset", $cam.tuningParams.rcam63_rob_unb_offset, 0.0...1.0)
                            Text("GCam: 0.2 and 0.45. The unblocker's weight cut is scale \u{00D7} (detail loss - offset), from 0 to 1. Higher scale = stronger cut; higher offset = only tiles that lose more detail. Needs the Unblocker toggle on.")
                                .font(.footnote).foregroundColor(.secondary)
                            ispRow("Dilate divisor", $cam.tuningParams.rcam63_rob_dilate_div, 1.0...8.0, "%.1f")
                            Text("GCam: 3. The 5\u{00D7}5 spread of rejection: a pixel's weight drops by the rejection summed over its 25 neighbours divided by this. Higher = rejection spreads less (keeps more around moving edges); lower = wider halo.")
                                .font(.footnote).foregroundColor(.secondary)
                            Button("Reset to GCam 6.3 values") {
                                let d = TuningParams.appDefaults
                                cam.tuningParams.rcam63_rob_cdm_rgb = d.rcam63_rob_cdm_rgb
                                cam.tuningParams.rcam63_rob_cdm_green = d.rcam63_rob_cdm_green
                                cam.tuningParams.rcam63_rob_noise_scale = d.rcam63_rob_noise_scale
                                cam.tuningParams.rcam63_rob_boost = d.rcam63_rob_boost
                                cam.tuningParams.rcam63_rob_boost_var = d.rcam63_rob_boost_var
                                cam.tuningParams.rcam63_rob_motion_thresh = d.rcam63_rob_motion_thresh
                                cam.tuningParams.rcam63_rob_unb_thresh = d.rcam63_rob_unb_thresh
                                cam.tuningParams.rcam63_rob_unb_scale = d.rcam63_rob_unb_scale
                                cam.tuningParams.rcam63_rob_unb_offset = d.rcam63_rob_unb_offset
                                cam.tuningParams.rcam63_rob_dilate_div = d.rcam63_rob_dilate_div
                            }
                        }
                        Toggle("Exact GPU Rounding (slow)", isOn: $cam.tuningParams.rcam63_rob_exact)
                        Text("Off (default): the GCam robustness passes run as native GPU kernels -- the same algorithm and operation order as GCam 6.3's shaders, in the iPhone GPU's own math and texture filtering. Fast and power-efficient; the masks differ from Google's run only by rounding (about 1.4% of mask pixels by one step out of 255; about 1 pixel in 17,000 by more). On: every texture fetch, square root, division and exp2 emulates the GPU Google ran on, from measured tables, so the masks equal Google's run bit for bit -- several times slower. For checking against Google only.")
                            .font(.footnote).foregroundColor(.secondary)
                        Toggle("GCam 6.3 Alignment (exact)", isOn: $cam.tuningParams.rcam63_align)
                        Text("Aligns the frames with GCam 6.3's own aligner instead of this app's: a half-resolution grey from a 3×3 tent over the Bayer quad sums, a pyramid of block matching and Lucas-Kanade steps on 16, 32 or 64 grey-pixel tiles chosen by GCam's SNR rule (the Alignment Tile Size setting does not apply while this is on), on GCam's tile grid. Each comparison frame's tile grid is always shifted by a few grey pixels with GCam 8.4's per-frame offsets (8.4's table and rule; GCam 6.3 itself has none), so the small steps a tile's single motion vector leaves at tile borders land in a different place in every frame and average out instead of lining up as stripes or breaks. The robustness and the merge then use 6.3's flow exactly as GCam 6.3 does, through each frame's own offset, so with the offsets at zero the masks equal GCam 6.3's end to end (alignment, rejection, dilate, the merge's weight and motion reads). Runs on the CPU, as in GCam. Options that need this app's own alignment (its grid offset setting, flow refinements, NN masks, global pre-alignment) do not apply while it is on. If GCam's aligner cannot run on a burst, the burst stops with the reason. Off by default.")
                            .font(.footnote).foregroundColor(.secondary)
                        Toggle("OIS During Burst", isOn: $cam.tuningParams.rcam_burst_ois)
                        Text("Keeps optical image stabilization working while the burst is taken. iOS only lets an app turn OIS on explicitly for bracketed captures, so the burst is taken as RAW brackets (as many frames per bracket as the camera allows) at exactly the locked exposure and ISO. After the burst the status line shows how many frames the camera reported OIS active for. Cameras without OIS bracket support capture as before. Off by default.")
                            .font(.footnote).foregroundColor(.secondary)
                        Toggle("Save Reference Frame", isOn: $cam.tuningParams.rcam_save_reference)
                        Text("Saves a second image to Photos with the output: the reference frame on its own, run through the same merge at the same output size (48 MP at 2x) and saved the same way (DNG or JPG). Comparing it with the output shows exactly what the other frames added. With a \"Demosaic + Bicubic Reference\" toggle on it is the reference demosaiced and bicubic-resampled; with both off, the reference rebuilt by the merge from its own Bayer samples. Runs as a second pass after the output is written, so the burst takes longer (roughly one extra frame plus a second merge). Off by default.")
                            .font(.footnote).foregroundColor(.secondary)
                    }
                    Toggle("Global Homography (large roll)", isOn: $cam.tuningParams.global_homography_enabled)
                    Text("""
                         Experimental. Estimates one global homography per frame and warps it into the reference before alignment, so large camera roll/rotation is brought within the matcher's range before per-tile alignment. Helps heavily rolled handheld bursts; does not fix parallax or moving objects.
                         """)
                        .font(.footnote).foregroundColor(.secondary)
                }

                Section(header: Text("High-Frequency Rejection")) {
                    Toggle("HF Artifact Rejection", isOn: Binding(
                        get: { cam.tuningParams.hf_artifact_removal_enabled },
                        set: { v in
                            cam.tuningParams.hf_artifact_removal_enabled = v
                            if v {
                                cam.tuningParams.rcam_unblocker_enabled = false   // exclusive with the MFM Unblocker
                                cam.tuningParams.hfnn_enabled = false             // and with the HF-artifact NN
                                cam.tuningParams.mann_enabled = false             // and the misalignment NN
                            }
                        }))
                    Text("""
                         Wronski et al. Drops a frame's contribution only where BOTH hold: the reference patch is almost entirely high-frequency (most of its local detail vanishes under a blur, above Variance Loss) AND the per-tile motion is locally irregular (the same r_Mt test that drives the motion prior). Targets the blocky ghosts repetitive fine texture causes — roof tiles, fences, fabric weave, resolution charts — where block matching locks onto the wrong period, while leaving cleanly-tracked detail (hair, fur) and smooth noisy areas untouched. The reference frame stays the fallback. Off by default; it changes which pixels merge.
                         """)
                        .font(.footnote).foregroundColor(.secondary)
                    if cam.tuningParams.hf_artifact_removal_enabled {
                        ispRow("Variance Loss", $cam.tuningParams.hf_variance_loss_threshold, 0.50...0.99, "%.2f")
                        Text("Reject above this variance-loss (how much local detail a blur destroys). Lower = rejects more. Reference points: flat wall ~0.04, face ~0.19, brick ~0.83, checkerboard ~0.92.")
                            .font(.footnote).foregroundColor(.secondary)
                        ispRow("Texture SNR", $cam.tuningParams.hf_min_texture_snr, 1.0...30.0, "%.1f")
                        Text("How far above the expected sensor noise a patch's detail must be before it can count as high-frequency texture (signal variance > this × noise variance, from the noise model). Lower = fires on fainter texture and, near 1, on noise itself; higher = only strong texture. Default 4.")
                            .font(.footnote).foregroundColor(.secondary)
                    }
                }
            }
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.inline)
            .md3FormChrome()
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button(action: { showSettings = false }) {
                        Text("Done").font(.system(size: 17, weight: .semibold))
                    }
                    .foregroundColor(MD3.primary)
                }
            }
        }
        .preferredColorScheme(.dark)
    }
}

// MARK: - Focus reticle

/// Colours sampled from the reference RCam screen recording.
fileprivate enum GC {
    static let shutterDisc = Color(red: 233 / 255, green: 233 / 255, blue: 233 / 255)
    static let shutterPressed = Color(red: 231 / 255, green: 190 / 255, blue: 226 / 255)
    static let ring = Color(red: 249 / 255, green: 249 / 255, blue: 249 / 255)
    static let flipRing = Color(white: 210 / 255)
    static let pill = Color(red: 25 / 255, green: 24 / 255, blue: 26 / 255)
    static let iconGrey = Color(white: 200 / 255)
    static let textGrey = Color(white: 206 / 255)
    static let thermo = Color(red: 150 / 255, green: 205 / 255, blue: 217 / 255)
    static let badge = Color(red: 176 / 255, green: 212 / 255, blue: 220 / 255)
    static let lensSelected = Color(red: 172 / 255, green: 185 / 255, blue: 243 / 255)
    static let lensCapsule = Color.black.opacity(0.82)
    static let toggleCapsule = Color(red: 38 / 255, green: 37 / 255, blue: 35 / 255).opacity(0.92)
    static let toggleSelected = Color(red: 182 / 255, green: 186 / 255, blue: 206 / 255)
    static let toggleText = Color(red: 211 / 255, green: 211 / 255, blue: 207 / 255)
    static let progress = Color(red: 125 / 255, green: 162 / 255, blue: 178 / 255)   // merge arc
    static let capturingGrey = Color(white: 142 / 255)
    static let capsule = Color(red: 78 / 255, green: 81 / 255, blue: 87 / 255)
    static let chevron = Color(red: 214 / 255, green: 217 / 255, blue: 221 / 255)
    static let discRim = Color(red: 243 / 255, green: 246 / 255, blue: 250 / 255)
    static let discGradient = LinearGradient(
        colors: [Color(red: 236 / 255, green: 64 / 255, blue: 112 / 255),
                 Color(red: 216 / 255, green: 63 / 255, blue: 139 / 255),
                 Color(red: 150 / 255, green: 60 / 255, blue: 220 / 255)],
        startPoint: .topTrailing, endPoint: .bottomLeading)
}

/// The RCam shutter: 76 pt outer ring (2.8 pt), black gap, 56 pt disc. The disc
/// switches colour with no transition while pressed (or during the post-tap flash).
fileprivate struct RCamShutterStyle: ButtonStyle {
    var flash: Bool
    var locked: Bool
    /// While frames are being captured the ring and disc go grey (#8E8E8E), fading in
    /// over ~0.1 s and snapping back to white when capture ends.
    var capturing: Bool = false
    func makeBody(configuration: Configuration) -> some View {
        let pressed = configuration.isPressed || flash
        let disc: Color = locked ? Color.white.opacity(0.25)
            : (capturing ? GC.capturingGrey : (pressed ? GC.shutterPressed : GC.shutterDisc))
        return ZStack {
            Circle()
                .strokeBorder(capturing ? GC.capturingGrey : GC.ring.opacity(locked ? 0.35 : 1), lineWidth: 2.8)
                .frame(width: 76, height: 76)
                .animation(capturing ? .easeIn(duration: 0.1) : nil, value: capturing)
            Circle()
                .fill(disc)
                .frame(width: 56, height: 56)
                .animation(capturing ? .easeIn(duration: 0.1) : nil, value: capturing)
                .animation(nil, value: pressed)
            if locked {
                // A tap opens the unlock sheet rather than shooting.
                Image(systemName: "lock.fill")
                    .font(.system(size: 22, weight: .semibold))
                    .foregroundColor(.white.opacity(0.8))
            }
        }
        .contentShape(Circle())
    }
}

private struct FocusIndicator: View {
    @State private var scale: CGFloat = 1.35

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 2)
                .stroke(Color.yellow, lineWidth: 1.5)
                .frame(width: 72, height: 72)
            RoundedRectangle(cornerRadius: 1)
                .stroke(Color.yellow.opacity(0.5), lineWidth: 1)
                .frame(width: 6, height: 6)
        }
        .scaleEffect(scale)
        .onAppear {
            withAnimation(.spring(response: 0.28, dampingFraction: 0.62)) {
                scale = 1.0
            }
        }
    }
}
