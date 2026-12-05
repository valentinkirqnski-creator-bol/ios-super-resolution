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
    // GCam 8.4 SABRE: the user-imported Google Camera 8.4 library (never bundled)
    @State private var showGcam84LibImporter = false
    @State private var gcam84LibStatus = SRBridge.gcam84LibraryStatus()
    @State private var showGallery = false
    /// GCam-style chrome: the chevron in the top pill opens the quick panel (frames,
    /// import, format); PRO shows the ISO / shutter bar over the viewfinder.
    @State private var showQuickPanel = false
    @State private var showPro = false
    /// Shutter press flash (inner disc lavender for ~100 ms, as in GCam).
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
            // GCam layout: a slim black top bar, the 4:3 viewfinder, and a black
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
            }
            cam.start()
        }
        .onDisappear { cam.stop() }
        .onChange(of: scenePhase) { phase in
            cam.setAppActive(phase == .active)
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

            // GCam capture progress: the viewfinder dims to ~38% and a 79 pt ring at its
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

    /// GCam top bar: a big grey number (here the burst frame count; tap for the quick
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
    /// 48MP (2x super-resolution). With GCam's 2x digital zoom (the 2x lens button) the engine
    /// merges a quarter of the sensor, so the same two choices give 3MP / 12MP.
    private var resolutionToggle: some View {
        let zoom2x = cam.zoom2xActive
        return HStack(spacing: 4) {
            ForEach(OutputResolutionMode.allCases) { mode in
                let selected = cam.outputResolutionMode == mode
                let title: String = zoom2x ? mode.zoom2xLabel : mode.label
                Button(action: { if !cam.isBusy { cam.outputResolutionMode = mode } }) {
                    Text(title)   // "12MP" / "48MP" (2x zoom: "3MP" / "12MP")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundColor(selected ? Color(white: 0.2) : GC.toggleText)
                        .frame(width: 44, height: 24)
                        .background(Capsule().fill(selected ? GC.toggleSelected : Color.clear))
                }
                .disabled(cam.isBusy)
                .accessibilityLabel(title)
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

    /// The lens pill: the physical lenses this device has, plus "2x" = GCam's 2x digital zoom
    /// on the wide camera (the preview zooms to 2x and the engine merges the sensor's centre
    /// crop: 3 MP at 12MP, 12 MP at 48MP). 2x is offered only when the wide camera serves it
    /// (not on a device whose telephoto is itself ~2x: its own chip covers that).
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
            }
            if cam.zoom2xAvailable {
                lensChip(title: "2x", selected: cam.zoom2xActive) {
                    cam.setLensZoom(.wide2x)
                }
                .accessibilityLabel("2x digital zoom")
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

    /// GCam bottom bar: flip (left), shutter (centre), last-capture thumbnail (right).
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
                // After a stress-test shot: both merged results (robustness ON / OFF) side by side.
                if !cam.lastStressPreviews.isEmpty && !cam.isBusy {
                    stressCompareButton
                        .offset(x: 66)
                        .transition(.opacity)
                }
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

    /// GCam shutter: thin white outer ring, black gap, light-grey disc. Pressing turns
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
        .buttonStyle(GCamShutterStyle(flash: shutterFlash, locked: outOfFreeCaptures,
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

    /// GCam library button. Thumbnail Ø63 with a 2 pt white ring. While the burst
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

    /// Small round button between the shutter and the thumbnail, shown after a stress-test shot:
    /// opens the ON / OFF comparison (resultViewer). Both files are also in Photos / the gallery as
    /// FuzeFrame_<time>_robustness_ON / _OFF.
    private var stressCompareButton: some View {
        Button(action: { if !cam.isBusy { showViewer = true } }) {
            ZStack {
                Circle()
                    .fill(Color.white.opacity(0.14))
                    .frame(width: 34, height: 34)
                Image(systemName: "square.split.2x1")
                    .font(.system(size: 15, weight: .medium))
                    .foregroundColor(.white)
            }
        }
        .accessibilityLabel("Compare robustness ON and OFF")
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

    /// The last capture; after a stress-test shot, both merged results with their captions
    /// (robustness ON / robustness OFF): side by side in landscape, one above the other in portrait
    /// (where side by side would make each image tiny).
    private var resultViewer: some View {
        NavigationView {
            ZStack {
                Color.black.ignoresSafeArea()
                if !cam.lastStressPreviews.isEmpty {
                    stressComparison
                } else if let thumb = cam.lastThumbnail {
                    Image(uiImage: thumb).resizable().scaledToFit().padding()
                }
            }
            .navigationTitle(cam.lastStressPreviews.isEmpty ? "Last capture" : "Robustness ON / OFF")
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

    private var stressComparison: some View {
        GeometryReader { g in
            VStack(spacing: 8) {
                if g.size.width > g.size.height {
                    HStack(spacing: 8) { stressPanels }
                } else {
                    VStack(spacing: 8) { stressPanels }
                }
                Text(verbatim: "Same corrupted alignment, merged with robustness on and off. Both full-size files are in Photos (and the gallery) as FuzeFrame_<time>_robustness_ON / _OFF.")
                    .font(.footnote)
                    .foregroundColor(.white.opacity(0.6))
                    .multilineTextAlignment(.center)
            }
            .padding(8)
            .frame(width: g.size.width, height: g.size.height)
        }
    }

    private var stressPanels: some View {
        ForEach(cam.lastStressPreviews) { p in
            VStack(spacing: 4) {
                Image(uiImage: p.image)
                    .resizable()
                    .scaledToFit()
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                Text(p.label)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundColor(.white)
            }
        }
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

    /// One robustness-tuning value: slider row + its explanation, as ONE view (keeps every ViewBuilder block well
    /// under SwiftUI's 10-child limit and each expression small for the type checker).
    private func gcam84TuningRow(_ title: String, _ value: Binding<Float>, _ range: ClosedRange<Float>,
                                 _ fmt: String, _ help: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            ispRow(title, value, range, fmt)
            Text(help)
                .font(.footnote).foregroundColor(.secondary)
        }
    }

    private var gcam84LibraryOK: Bool {
        gcam84LibStatus.contains("md5 OK")
    }

    /// GCam 8.4 SABRE: the user-imported Google Camera 8.4 library (never bundled) and what the engine does.
    private var gcam84LibrarySection: some View {
        Section(header: Text("GCam 8.4 SABRE")) {
            Button("Import Google Camera 8.4 library\u{2026}") { showGcam84LibImporter = true }
                .fileImporter(isPresented: $showGcam84LibImporter,
                              allowedContentTypes: [.data, .item],
                              allowsMultipleSelection: false) { result in
                    guard case .success(let urls) = result, let url = urls.first else { return }
                    // An .apkm is ~370 MB (base.apk is inflated in memory): import off the main thread.
                    let scoped = url.startAccessingSecurityScopedResource()
                    gcam84LibStatus = "Library: importing\u{2026}"
                    DispatchQueue.global(qos: .userInitiated).async {
                        let status = SRBridge.importGcam84Library(fromPath: url.path)
                        if scoped { url.stopAccessingSecurityScopedResource() }
                        DispatchQueue.main.async { gcam84LibStatus = status }
                    }
                }
            Text(gcam84LibStatus)
                .font(.footnote)
                .foregroundColor(gcam84LibraryOK ? .secondary : .orange)
            Text("The library is not part of the app: pick libgcastartup.so (arm64), the Google Camera 8.4.167 APK, or the APKMirror .apkm bundle once (the library is taken from base.apk inside it); it is checked (md5 f5e5c600\u{2026}) and kept on this device only. Without it no photo can be processed.")
                .font(.footnote).foregroundColor(.secondary)
            Text("Every shot goes through our bit-exact reproduction of Google Camera 8.4.167's SABRE (GCam's frame selection, alignment, robustness, unblocker, merge, resolve) on the GPU, with Google's own tuning read from the imported library. 12MP merges the full frame at 12 MP (JPG: GCam 8.4 finishing at 12 MP); 48MP merges the full frame on the 2x grid (48 MP; JPG: GCam 8.4 finishing at 48 MP). The 2x lens button is GCam's 2x digital zoom: the centre quarter of the sensor, merged at 3 MP (12MP) or on the 2x grid at 12 MP (48MP). Optional RAISR (below, 12MP only) upscales the finished JPEG 2x as GCam does for its real 2x shots. DNG: the merged linear image in the layout Lightroom expects. If it cannot run, nothing is saved and the reason is shown (a report is written to Files > FuzeFrame).")
                .font(.footnote).foregroundColor(.secondary)
            gcam84ShotOptions
        }
    }

    /// RAISR (12MP pill only) and the non-Google global pre-alignment, inside the GCam 8.4 SABRE section.
    @ViewBuilder
    private var gcam84ShotOptions: some View {
        if cam.outputResolutionMode == .native12mp {
            VStack(alignment: .leading, spacing: 4) {
                Toggle("RAISR upscale (12MP JPEG)", isOn: $cam.tuningParams.gcam84_raisr)
                Text("Optional, off by default. After the GCam 8.4 finishing, runs GCam 8.4's own ResampleRAISR2020 x2 on the JPEG: 12MP at 1x becomes a 48 MP JPEG; with the 2x zoom the 3 MP crop becomes a 12 MP JPEG, exactly what GCam 8.4 does for a real 2x shot (its real 1x shots are NOT RAISR-upscaled). JPG only; the DNG is unaffected. Not used at 48MP (that merge is already on the 2x grid).")
                    .font(.footnote).foregroundColor(.secondary)
            }
        }
        VStack(alignment: .leading, spacing: 4) {
            Toggle("Night Sight finishing (JPEG)", isOn: $cam.tuningParams.gcam84_nightsight)
            Text("On by default. JPEG output uses GCam 8.4's Night Sight finishing: Google's own learned white balance (FFCC, Pixel 3 model) computed on the base frame, the Night Sight exposure (night exposure boost, higher HDR ratio) and its colour look, byte-identical to Google's Night Sight on the PC. Off = GCam 8.4's normal finishing (white balance from the DNG). DNG output is not affected.")
                .font(.footnote).foregroundColor(.secondary)
            Toggle("Alignment from 88759c3 (not Google)", isOn: $cam.tuningParams.gcam84_align88)
            Text("NOT Google's; off by default. Replaces GCam 8.4's alignment with the old app's (commit 88759c3, its default settings: full-resolution FFT grey, 16 px tiles, block matching + LK). Each motion vector is used exactly where it was measured. Robustness, merge, DNG and JPEG stay GCam 8.4 (or the Wronski merge if that is on). Overrides global pre-alignment. Slower: the old alignment runs on the CPU. Outputs are stamped \"alignment: 88759c3\".")
                .font(.footnote).foregroundColor(.secondary)
            Toggle("Alignment from 88759c3, rob84s grid (not Google)", isOn: $cam.tuningParams.gcam84_align88_grid)
            Text("NOT Google's; off by default. Replaces GCam 8.4's alignment completely with the old app's (commit 88759c3, the alignment rob84s uses): GCam's aligner does not run, every frame is exposure-matched as 88759c3 does, and 88759c3's 16 px tile vectors are used exactly as they are, on 88759c3's own tile grid (no GCam per-frame grid offset, no 3x3 median). Runs on the GPU, as 88759c3 did. Robustness, merge, DNG and JPEG stay GCam 8.4 (or the Wronski merge if that is on). Takes priority over the option above and over global pre-alignment. Outputs are stamped \"alignment: 88759c3, rob84s grid\".")
                .font(.footnote).foregroundColor(.secondary)
            Toggle("Robustness: Algorithm 6 (not Google)", isOn: $cam.tuningParams.gcam84_alg6)
            Text("NOT Google's; off by default. Replaces SABRE's whole robustness (rejection, unblocker, dilate) with Algorithm 6 of the IPOL / Wronski et al. paper: 3x3 local statistics of the half-resolution guide, Dodgson upsampling and flow warping of the moving frame's statistics, Monte-Carlo noise curves, the flow-irregularity test (s1 2 / s2 12, Mt 0.8 px), R = clamp(s exp(-d²/σ²) - 0.12) and a 5x5 minimum, at raw resolution. GCam's white balance and exposure equalisation are kept. The merge (SABRE's or the Wronski merge) multiplies each frame by this weight. Runs on the CPU (slower). Stamped \"robustness: Algorithm 6\".")
                .font(.footnote).foregroundColor(.secondary)
            Toggle("Disable unblocker (not Google)", isOn: $cam.tuningParams.gcam84_unblocker_off)
            Text("NOT Google's; off by default. Turns off GCam's unblocker, which caps a frame's weight in fine-texture areas where the motion is irregular. Off = fewer rejections in fine texture (more detail kept, more risk of tile artefacts there). Stamped \"unblocker off\".")
                .font(.footnote).foregroundColor(.secondary)
            Toggle("Global pre-alignment (not Google)", isOn: $cam.tuningParams.gcam84_prealign)
            Text("NOT part of Google's algorithm; off by default (off = Google's exact path). Estimates a rotation + scale + translation of every frame against the base frame, then lets SABRE's tile alignment find only the residual; every pixel is sampled at its own rotated position, the RAW is never resampled. Helps the small edge shifts that hand rotation leaves. Outputs made with it are stamped \"+ global prealign\".")
                .font(.footnote).foregroundColor(.secondary)
        }
    }

    /// Robustness on / off and the fifteen GCam 8.4 values behind it.
    private var gcam84RobustnessSection: some View {
        Section(header: Text("Robustness")) {
            Toggle("Robustness", isOn: $cam.tuningParams.gcam84_robustness)
            Text("On: GCam's exact rejection. Off: no rejection, every frame merges with weight 1 everywhere (ghosts show; the masks are all white).")
                .font(.footnote).foregroundColor(.secondary)
            DisclosureGroup("GCam 8.4 SABRE: robustness tuning") {
                Text(cam.tuningParams.gcam84RobustnessIsDefault ? "Exact (GCam 8.4 defaults)" : "Modified (not GCam-exact)")
                    .font(.footnote)
                    .foregroundColor(cam.tuningParams.gcam84RobustnessIsDefault ? .secondary : .orange)
                gcam84TuningRowsA
                gcam84TuningRowsB
                gcam84TuningRowsC
                gcam84KernelRows
                gcam84WronskiRows
                gcam84AlignTileRow
                Button("Reset to GCam 8.4 defaults") {
                    cam.tuningParams.resetGcam84RobustnessTuning()
                }
            }
        }
    }

    @ViewBuilder
    private var gcam84TuningRowsA: some View {
        gcam84TuningRow("RGB colour-difference multiplier", $cam.tuningParams.gcam84_rob_mult_rgb, 0.0...0.5, "%.3f",
                        "Strictness of the colour comparison where all three channels are used (GCam 0.07). Higher = rejects more.")
        gcam84TuningRow("Green-only colour-difference multiplier", $cam.tuningParams.gcam84_rob_mult_green, 0.0...2.0, "%.3f",
                        "Strictness of the green comparison in detailed areas (GCam 0.35). Higher = rejects more.")
        gcam84TuningRow("Green-only trigger (x green noise)", $cam.tuningParams.gcam84_rob_green_ratio, 1.0...10.0, "%.2f",
                        "A pixel is compared on green only when its green variance exceeds this many times the noise (GCam 3). Lower = green-only in more areas.")
        gcam84TuningRow("Motion boost (x)", $cam.tuningParams.gcam84_rob_boost, 1.0...20.0, "%.1f",
                        "Extra strictness where the flow varies locally on textured areas (GCam 6).")
        gcam84TuningRow("Motion-boost variance gate (x noise)", $cam.tuningParams.gcam84_rob_boost_var, 1.0...100.0, "%.0f",
                        "The boost applies only where the local variance exceeds this many times the noise (GCam 25). Lower = boost in more areas.")
        gcam84TuningRow("Motion threshold factor", $cam.tuningParams.gcam84_rob_motion_factor, 0.0...0.01, "%.5f",
                        "Local flow variation above (2016 / guide width) x this enables the boost (GCam 0.0001). Lower = more areas boosted.")
    }

    @ViewBuilder
    private var gcam84TuningRowsB: some View {
        gcam84TuningRow("Unblocker threshold factor", $cam.tuningParams.gcam84_rob_unb_factor, 0.0...0.01, "%.5f",
                        "The unblocker acts only where the flow variation exceeds (2016 / guide width) x this (GCam 0.0001).")
        gcam84TuningRow("Unblocker scale", $cam.tuningParams.gcam84_rob_unb_scale, 0.0...1.0, "%.2f",
                        "How strongly lost fine detail caps the merge (GCam 0.2). Higher = caps more.")
        gcam84TuningRow("Unblocker offset", $cam.tuningParams.gcam84_rob_unb_offset, 0.0...1.0, "%.2f",
                        "Detail-loss ratio at which the unblocker starts (GCam 0.45). Lower = starts earlier.")
        gcam84TuningRow("Filter variance scale, green-only", $cam.tuningParams.gcam84_rob_fvs_green, 0.0...1.0, "%.4f",
                        "Scales the noise and variance terms of the green-only comparison (GCam kFilterVarianceScale 0.211665). Higher = tolerates more difference.")
        gcam84TuningRow("Filter variance scale, RGB", $cam.tuningParams.gcam84_rob_fvs_rgb, 0.0...1.0, "%.4f",
                        "Scales the noise and variance terms of the RGB comparison (GCam kFilterVarianceScale 0.0898866). Higher = tolerates more difference.")
    }

    @ViewBuilder
    private var gcam84TuningRowsC: some View {
        gcam84TuningRow("Dilate bias", $cam.tuningParams.gcam84_rob_dilate_bias, 0.0...1.0, "%.2f",
                        "Dilated weight = 1 - (5x5 rejection sum - bias) / divisor (GCam bias 0.2). Higher = less spread of the rejection.")
        gcam84TuningRow("Dilate divisor", $cam.tuningParams.gcam84_rob_dilate_div, 1.0...8.0, "%.2f",
                        "A frame is fully rejected when its 5x5 rejection sum reaches bias + this (GCam 2). Lower = rejection spreads further.")
        gcam84TuningRow("Noise model (x GCam)", $cam.tuningParams.gcam84_rob_noise_mult, 0.25...4.0, "%.2f",
                        "Scales the noise estimate used by the guide and the rejection (GCam x1). Higher = tolerates more difference (rejects less).")
        gcam84TuningRow("Accumulated weight scale (x GCam)", $cam.tuningParams.gcam84_rob_wscale_mult, 0.5...2.0, "%.2f",
                        "Scales the frame-count normalisation of the accumulated mask (GCam x1: 15 for 4..15 frames); changes where the demosaic fallback blends in.")
    }

    /// "GCam's value of the last shot: x" for kernel value `index` (k_detail, k_denoise, k_stretch, k_shrink).
    private func gcamKernelValueText(_ index: Int) -> String {
        let v = cam.lastGcamKernelValues
        if index < v.count { return String(format: "GCam's own value in the last shot: %.3f", Double(v[index])) }
        return "GCam's own value is shown here after the first shot."
    }

    /// Override toggle of one kernel value. Turning it on starts the slider at GCam's own value of the last shot
    /// (clamped to the slider range) when that is known.
    private func kernelOverrideBinding(_ flag: WritableKeyPath<TuningParams, Bool>,
                                       _ value: WritableKeyPath<TuningParams, Float>,
                                       _ index: Int, _ range: ClosedRange<Float>) -> Binding<Bool> {
        Binding<Bool>(
            get: { cam.tuningParams[keyPath: flag] },
            set: { on in
                var tp = cam.tuningParams
                tp[keyPath: flag] = on
                let last = cam.lastGcamKernelValues
                if on && index < last.count {
                    tp[keyPath: value] = min(range.upperBound, max(range.lowerBound, last[index]))
                }
                cam.tuningParams = tp
            })
    }

    /// One merge-kernel value: "GCam auto" unless its override is on, then a slider; GCam's own value of the last
    /// shot and the explanation underneath. One view (keeps the ViewBuilder blocks small).
    private func gcam84KernelRow(_ title: String, _ flag: WritableKeyPath<TuningParams, Bool>,
                                 _ value: WritableKeyPath<TuningParams, Float>, _ index: Int,
                                 _ range: ClosedRange<Float>, _ help: String) -> some View {
        let overridden = cam.tuningParams[keyPath: flag]
        return VStack(alignment: .leading, spacing: 4) {
            Toggle(title + (overridden ? ": override" : ": GCam auto"),
                   isOn: kernelOverrideBinding(flag, value, index, range))
            if overridden {
                ispRow(title, Binding<Float>(get: { cam.tuningParams[keyPath: value] },
                                             set: { cam.tuningParams[keyPath: value] = $0 }), range, "%.2f")
            }
            Text(gcamKernelValueText(index))
                .font(.footnote).foregroundColor(.secondary)
            Text(help)
                .font(.footnote).foregroundColor(.secondary)
        }
    }

    /// Merge kernel (k_detail, k_denoise, k_stretch, k_shrink): GCam auto by default.
    @ViewBuilder
    private var gcam84KernelRows: some View {
        Text(verbatim: "Merge kernel. GCam derives k_detail and k_denoise per shot from an SNR curve; k_stretch (3) and k_shrink (1.5) are constants. Each value stays GCam's own unless you override it.")
            .font(.footnote).foregroundColor(.secondary)
        gcam84KernelRow("k_detail", \.gcam84_k_detail_override, \.gcam84_k_detail, 0, 0.1...1.0,
                        "Base size of the merge kernel. Larger = wider kernel = softer, smoother result; smaller = sharper but noisier.")
        gcam84KernelRow("k_denoise", \.gcam84_k_denoise_override, \.gcam84_k_denoise, 1, 1.0...8.0,
                        "How much the kernel widens (blurs) in flat, noisy areas. Higher = stronger smoothing there.")
        gcam84KernelRow("k_stretch", \.gcam84_k_stretch_override, \.gcam84_k_stretch, 2, 1.0...6.0,
                        "Elongation of the kernel ALONG edges (GCam 3). Higher = smoother edges, less noise along them.")
        gcam84KernelRow("k_shrink", \.gcam84_k_shrink_override, \.gcam84_k_shrink, 3, 0.5...4.0,
                        "Narrowing of the kernel ACROSS edges (GCam 1.5). Higher = crisper edges.")
    }

    /// "Wronski merge": commit 88759c3's kernel-regression merge in place of SABRE's merge, with its own fixed kernel
    /// values (defaults 0.17 / 1.0 / 3 / 1). One view (keeps the ViewBuilder blocks small).
    private var gcam84WronskiRows: some View {
        let on = cam.tuningParams.gcam84_wronski
        return VStack(alignment: .leading, spacing: 6) {
            Toggle("Wronski merge (88759c3, not Google)", isOn: $cam.tuningParams.gcam84_wronski)
            Text("Replaces only SABRE's merge with the Wronski et al. kernel regression of FuzeFrame commit 88759c3. GCam's frame selection, alignment and robustness masks stay exactly GCam's and feed it; the merge goes to the DNG and finishing without GCam's resolve (88759c3's style) unless \"GCam resolve after Wronski\" is on. Outputs are stamped \"merge: Wronski (88759c3)\". The four kernel values below are fixed (no SNR auto-tune); the SABRE kernel values above do not apply while this is on.")
                .font(.footnote).foregroundColor(.secondary)
            if on {
                Toggle("GCam resolve after Wronski", isOn: $cam.tuningParams.gcam84_wronski_resolve)
                Text("Off (default): the Wronski merge is written to the DNG unchanged, as in 88759c3. On: GCam's resolve runs on it (re-demosaics where GCam merged few frames and averages the greens), which looks softer and more denoised.")
                    .font(.footnote).foregroundColor(.secondary)
                ispRow("Wronski k_detail", $cam.tuningParams.gcam84_wronski_k_detail, 0.05...1.0, "%.2f")
                Text("Base kernel size (default 0.17). Larger = softer and less noisy; smaller = sharper but noisier.")
                    .font(.footnote).foregroundColor(.secondary)
                ispRow("Wronski k_denoise", $cam.tuningParams.gcam84_wronski_k_denoise, 0.5...8.0, "%.2f")
                Text("Kernel growth in flat areas (default 1.0; 88759c3's own SNR tuning used 3-5). Higher = smoother flat areas.")
                    .font(.footnote).foregroundColor(.secondary)
                ispRow("Wronski k_stretch", $cam.tuningParams.gcam84_wronski_k_stretch, 1.0...6.0, "%.2f")
                Text("Elongation along edges (default 3).")
                    .font(.footnote).foregroundColor(.secondary)
                ispRow("Wronski k_shrink", $cam.tuningParams.gcam84_wronski_k_shrink, 0.5...4.0, "%.2f")
                Text("Narrowing across edges (default 1).")
                    .font(.footnote).foregroundColor(.secondary)
                Button("Reset Wronski kernel to 0.17 / 1.0 / 3 / 1") {
                    cam.tuningParams.resetGcam84Wronski()
                }
            }
        }
    }

    /// Alignment tile size: GCam auto (its SNR curve) or a fixed 16 / 32 / 64.
    private var gcam84AlignTileRow: some View {
        let lastTile = cam.lastGcamAlignTile
        let lastTileText: String = lastTile > 0
            ? "GCam's own tile in the last shot: \(lastTile) px"
            : "GCam's own tile is shown here after the first shot."
        return VStack(alignment: .leading, spacing: 6) {
            Text("Alignment tile size")
            Picker("Alignment tile size", selection: $cam.tuningParams.gcam84_align_tile) {
                Text("GCam auto").tag(0)
                Text("16").tag(16)
                Text("32").tag(32)
                Text("64").tag(64)
            }
            .pickerStyle(.segmented)
            Text(lastTileText)
                .font(.footnote).foregroundColor(.secondary)
            Text("GCam picks 16 px in daylight and 32 / 64 px in low light from the shot's SNR. Larger tiles are more robust to noise but follow local motion less. Only the alignment tile changes; the merge tile is unchanged.")
                .font(.footnote).foregroundColor(.secondary)
        }
    }

    /// JPEG look on top of GCam 8.4's finishing (FuzeFrame controls; 1.0 = GCam's byte-identical JPEG).
    private var gcam84LookSection: some View {
        Section(header: Text("JPEG look (GCam 8.4 finishing)")) {
            Text(cam.tuningParams.gcam84LookIsDefault ? "GCam 8.4 defaults" : "Modified (not GCam's look)")
                .font(.footnote)
                .foregroundColor(cam.tuningParams.gcam84LookIsDefault ? .secondary : .orange)
            ispRow("Saturation", $cam.tuningParams.gcam84_look_saturation, 0.0...2.0, "%.2f")
            ispRow("Contrast", $cam.tuningParams.gcam84_look_contrast, 0.5...1.5, "%.2f")
            ispRow("Luma noise reduction", $cam.tuningParams.gcam84_nr_luma, 0.0...3.0, "%.2f")
            ispRow("Chroma noise reduction", $cam.tuningParams.gcam84_nr_chroma, 0.0...3.0, "%.2f")
            Text("JPEG only; the DNG is unaffected. These are FuzeFrame controls, not GCam's: saturation scales the colour (U / V) in GCam's 3D colour LUT, contrast is an S-curve through mid-grey on the LUT's luma, and noise reduction scales the noise thresholds of GCam's luma / chroma denoisers (0 = off). At 1.0 each, the JPEG is byte-identical to GCam's finishing.")
                .font(.footnote).foregroundColor(.secondary)
            Button("Reset JPEG to GCam 8.4 defaults") {
                cam.tuningParams.resetGcam84Look()
            }
        }
    }

    /// Google's alignment-corruption hook, reproduced exactly: merges the shot twice (robustness on / off).
    private var gcam84StressSection: some View {
        Section(header: Text("Robustness stress test")) {
            Toggle("Robustness stress test (Google's alignment corruption)", isOn: $cam.tuningParams.gcam84_stress)
            Text(verbatim: "Switches on Google Camera 8.4's own debug hook (at the start of ConvertAlignment) that corrupts the alignment before the merge (reproduced bit-exactly): a fraction of the tiles is thrown about 64 px off at random and every tile vector gets random noise. The shot is then merged twice with the SAME corrupted alignment, robustness on and robustness off, so you can see what the rejection catches. BOTH results are saved to Photos in the chosen format (DNG: both DNGs; JPG: both JPEGs) as separate photos named FuzeFrame_<time>_robustness_ON and FuzeFrame_<time>_robustness_OFF; after the shot the split button next to the thumbnail shows them side by side. A saved mask is the robustness-on run's. Off by default.")
                .font(.footnote).foregroundColor(.secondary)
            if cam.tuningParams.gcam84_stress {
                gcam84StressControls
            }
        }
    }

    @ViewBuilder
    private var gcam84StressControls: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text("Corrupted tile fraction")
                Spacer()
                Text(String(format: "%.1f %%", Double(cam.tuningParams.gcam84_stress_p) * 100.0))
                    .foregroundColor(.secondary)
                    .monospacedDigit()
            }
            Slider(value: $cam.tuningParams.gcam84_stress_p, in: 0.0...1.0)
        }
        Text("Google's corrupted-fraction flag: each tile is thrown 64 x N(0,1) px off with this probability (default 20 %).")
            .font(.footnote).foregroundColor(.secondary)
        ispRow("Vector noise \u{03C3} (px)", $cam.tuningParams.gcam84_stress_sigma, 0.0...8.0, "%.2f")
        Text("Google's noise flag: N(0,1) times this many pixels added to every tile vector (default 1.0).")
            .font(.footnote).foregroundColor(.secondary)
        Button("Reset stress test to defaults") {
            cam.tuningParams.resetGcam84Stress()
        }
    }

    /// The one GCam-style mask PNG saved to Photos beside the output.
    private var gcam84MaskSection: some View {
        Section(header: Text("Robustness mask")) {
            Toggle("Save robustness mask", isOn: $cam.tuningParams.gcam84_sabre_save_mask)
            Text(verbatim: "Saves ONE extra PNG to Photos beside the output (FuzeFrame_<time>_robustness_mask.png): GCam's accumulated robustness mask over all frames, i.e. per pixel the fraction of frames that were merged (white = every frame merged, darker = fewer frames merged there, i.e. frames rejected). With the stress test it is the robustness-ON run's mask. Off by default.")
                .font(.footnote).foregroundColor(.secondary)
        }
    }

    /// OIS during burst: the toggle, whether the current camera / format supports it, and what it does.
    private var oisRows: some View {
        VStack(alignment: .leading, spacing: 4) {
            Toggle("OIS during burst", isOn: $cam.tuningParams.gcam84_burst_ois)
            Text(cam.oisBracketSupported
                 ? "Supported on the current camera."
                 : "Not supported on this camera/format: bursts are captured without OIS (the engine records \"requested but not supported\").")
                .font(.footnote)
                .foregroundColor(cam.oisBracketSupported ? .secondary : .orange)
            Text("Keeps optical image stabilization on while the burst is taken. iOS only lets an app turn OIS on explicitly for bracketed captures, so the burst is taken as RAW brackets (as many frames per bracket as the camera allows) at exactly the locked exposure and ISO. After the shot the status line says on how many frames the camera reported OIS active; the state is recorded in the DNG's provenance. Zero-shutter-lag frames (taken before the shutter) cannot use it and are reported as not applied. Off by default.")
                .font(.footnote).foregroundColor(.secondary)
        }
    }

    private var unlimitedShootingSection: some View {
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
    }

    private var tuningSettingsView: some View {
        NavigationView {
            Form {
                Section(header: Text("Camera")) {
                    Toggle("Shutter Sound", isOn: $cam.shutterSoundEnabled)
                    oisRows
                }
                unlimitedShootingSection
                gcam84LibrarySection
                gcam84RobustnessSection
                gcam84LookSection
                gcam84MaskSection
                gcam84StressSection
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

/// Colours sampled from the reference GCam screen recording.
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

/// The GCam shutter: 76 pt outer ring (2.8 pt), black gap, 56 pt disc. The disc
/// switches colour with no transition while pressed (or during the post-tap flash).
fileprivate struct GCamShutterStyle: ButtonStyle {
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
