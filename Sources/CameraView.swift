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
    @State private var showLibraryImporter = false   // Settings > RCam 8.4 Finishing > Import
    @State private var showLibrary71Importer = false // Settings > RCam 7.1 Night Finishing > Import
    @State private var showGallery = false

    var body: some View {
        GeometryReader { geo in
            let topBarH: CGFloat = 88
            let exposureBarH: CGFloat = 58
            // Tall enough that the 78pt shutter sits fully inside the black bar
            // with a clear margin above it (it is centered below), rather than
            // flush against the bottom edge of the live preview.
            let bottomH: CGFloat = 122
            let vfWidth = geo.size.width
            // One value for the space below the controls, used both to reserve
            // it and to apply it. They were computed separately before, and the
            // panel ended up claiming the safe-area inset twice -- once in its
            // frame and again as padding -- while the viewfinder only reserved
            // it once, so the whole stack overflowed by an inset and the shutter
            // ran under the home indicator. The extra 10 lifts it clear rather
            // than merely flush.
            let bottomInset = geo.safeAreaInsets.bottom + 10
            let maxVFHeight = geo.size.height - topBarH - exposureBarH - bottomH - bottomInset
            // Slightly taller than square (4:3) — uses more screen without ultra-wide chrome.
            let vfHeight = min(maxVFHeight, vfWidth * 4 / 3)

            ZStack {
                Color.black.ignoresSafeArea()

                if cam.permissionDenied {
                    permissionView
                } else {
                    VStack(spacing: 0) {
                        topStrip
                            .padding(.top, geo.safeAreaInsets.top + 4)
                            .frame(height: topBarH + geo.safeAreaInsets.top)
                            .background(Color.black)

                        exposureBar
                            .background(Color.black)

                        viewfinder(width: vfWidth, height: vfHeight)

                        bottomPanel
                            .frame(height: bottomH)
                            .padding(.bottom, bottomInset)
                            .background(Color.black)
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
        .onDisappear { cam.cancelSelfTimer(); cam.stop() }
        .onChange(of: scenePhase) { phase in
            // Don't let a pending self-timer fire a capture in the background.
            if phase != .active { cam.cancelSelfTimer() }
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

            if cam.gridEnabled {
                thirdsGrid
                    .frame(width: width, height: height)
                    .allowsHitTesting(false)
            }

            if cam.astroEnabled && !cam.isBusy && !cam.astroHint.isEmpty {
                VStack {
                    Text(cam.astroHint)
                        .font(.system(size: 13, weight: .medium))
                        .foregroundColor(.white)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(Capsule().fill(Color.black.opacity(0.45)))
                        .padding(.top, 14)
                    Spacer()
                }
                .frame(width: width, height: height)
                .allowsHitTesting(false)
            }

            if cam.astroActive {
                VStack(spacing: 6) {
                    Text(cam.astroRemainingText)
                        .font(.system(size: 64, weight: .thin, design: .rounded).monospacedDigit())
                    Text(cam.astroFramesTaken > 0
                         ? "\(cam.astroFramesTaken) frames · tap ✕ to stop and save"
                         : "Keep the phone still · tap ✕ to stop")
                        .font(.system(size: 13, weight: .medium))
                        .foregroundColor(.white.opacity(0.8))
                }
                .foregroundColor(.white)
                .shadow(color: .black.opacity(0.5), radius: 8)
                .frame(width: width, height: height)
                .allowsHitTesting(false)
                .transition(.opacity)
            }

            if cam.nightActive {
                // Night mode capture: the ring fills as the frames come in; "Hold still" below it.
                VStack(spacing: 14) {
                    ZStack {
                        Circle()
                            .stroke(Color.white.opacity(0.3), lineWidth: 4)
                        Circle()
                            .trim(from: 0, to: max(0.01, CGFloat(cam.astroProgress)))
                            .stroke(Color.white, style: StrokeStyle(lineWidth: 4, lineCap: .round))
                            .rotationEffect(.degrees(-90))
                            .animation(.linear(duration: 0.1), value: cam.astroProgress)
                    }
                    .frame(width: 96, height: 96)
                    Text(cam.nightTripodShot ? "Tripod: don't touch the phone" : "Hold still")
                        .font(.system(size: 17, weight: .semibold))
                }
                .foregroundColor(.white)
                .shadow(color: .black.opacity(0.5), radius: 8)
                .frame(width: width, height: height)
                .allowsHitTesting(false)
                .transition(.opacity)
            }

            if cam.isCountingDown {
                Text("\(cam.countdownRemaining)")
                    .font(.system(size: 92, weight: .thin, design: .rounded).monospacedDigit())
                    .foregroundColor(.white)
                    .shadow(color: .black.opacity(0.5), radius: 8)
                    .frame(width: width, height: height)
                    .allowsHitTesting(false)
                    .transition(.opacity)
            }

            // ISO/shutter controls live in the exposure bar ABOVE the viewfinder
            // (see `exposureBar`), so nothing covers the preview here.

            VStack {
                Spacer()
                if cam.cameraSelection != .front {
                    // One or the other, never both: the slider is the zoomed-in
                    // form of the same control, as on the reference UI.
                    if cam.zoomUIVisible {
                        zoomSlider(width: width)
                            .padding(.bottom, 14)
                            .transition(.opacity)
                    } else {
                        backLensPicker
                            .padding(.bottom, 14)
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
            .stroke(Color.white.opacity(0.28), lineWidth: 0.5)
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

    private var topStrip: some View {
        VStack(spacing: 8) {
            HStack(spacing: 14) {
                roundIconButton("gearshape.fill") { showSettings = true }
                // A stack of frames collapsing into one output is the closest
                // symbol to "merge several files into a larger image".
                roundIconButton("square.stack.3d.down.right.fill") { showImporter = true }
                Spacer()
            }

            // The chips keep their natural size (every label is fixedSize, so
            // none can be squeezed into "1..." / "48..." as happened at 14 pt
            // spacing on an iPhone 15). If the row is still wider than the
            // screen -- iPhone SE / mini, Zoom display mode, split view -- the
            // whole row is scaled down uniformly to fit, never truncated.
            // ISO/shutter live in the exposure bar below the top strip.
            FitRowToWidth {
                HStack(spacing: 8) {
                    frameCountControl
                    resolutionControl
                    formatControl
                    timerControl
                }
            }
        }
        .padding(.horizontal, 20)
    }

    private var frameCountControl: some View {
        HStack(spacing: 2) {
            miniStepper("minus", enabled: cam.frameCount > CameraModel.minFrameCount && !cam.isBusy) {
                cam.frameCount -= 1
            }
            // No "frames" caption: it did not fit beside the other chips (it was
            // already being squeezed out of the row) and "- 8 +" reads on its own.
            Text("\(cam.frameCount)")
                .font(.system(size: 14, weight: .semibold, design: .rounded))
                .foregroundColor(.white)
                .lineLimit(1)
                .fixedSize()
                .frame(minWidth: 18)
            miniStepper("plus", enabled: cam.frameCount < cam.effectiveMaxFrameCount && !cam.isBusy) {
                cam.frameCount += 1
            }
        }
        .fixedSize()
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Frames: \(cam.frameCount)")
    }

    /// Output upscale factor: 1× (12MP) or 2× (48MP super-resolution). Sits next
    /// to the frame-count selector; governs both live capture and imports.
    private var resolutionControl: some View {
        let locked = cam.isBusy
        return HStack(spacing: 0) {
            ForEach(OutputResolutionMode.allCases) { mode in
                let selected = cam.outputResolutionMode == mode
                Button(action: { if !locked { cam.outputResolutionMode = mode } }) {
                    Text(mode.label)   // "12MP" / "48MP"
                        .font(.system(size: 11, weight: selected ? .bold : .medium, design: .rounded))
                        .foregroundColor(selected ? .black : .white.opacity(0.8))
                        .lineLimit(1)
                        .fixedSize()
                        .padding(.horizontal, 9)
                        .frame(height: 26)
                        .background(selected ? Color.white.opacity(0.92) : Color.clear)
                }
                .disabled(locked)
            }
        }
        .background(Capsule().fill(Color.white.opacity(0.12)))
        .clipShape(Capsule())
        .fixedSize()
        .layoutPriority(1)
        .opacity(locked ? 0.5 : 1)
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
                .lineLimit(1)
                .fixedSize()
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

    /// Self-timer chip: taps cycle Off → 3s → 5s → 10s → Off. The same value is
    /// editable in Settings (both bind `cam.selfTimerSeconds`), so the two stay
    /// in sync. When armed, the shutter starts a countdown before the burst.
    private var timerControl: some View {
        let secs = cam.selfTimerSeconds
        let on = secs > 0
        return Button(action: {
            guard !cam.isBusy else { return }
            let ladder = [0, 3, 5, 10]
            let idx = ladder.firstIndex(of: secs) ?? 0
            cam.selfTimerSeconds = ladder[(idx + 1) % ladder.count]
        }) {
            HStack(spacing: 3) {
                Image(systemName: "timer")
                    .font(.system(size: 11, weight: .bold))
                if on {
                    Text("\(secs)s")
                        .font(.system(size: 11, weight: .bold, design: .rounded))
                        .lineLimit(1)
                        .fixedSize()
                }
            }
            .foregroundColor(on ? .black : .white.opacity(0.8))
            .padding(.horizontal, 9)
            .frame(height: 26)
            .background(Capsule().fill(on ? Color.white.opacity(0.92) : Color.white.opacity(0.12)))
        }
        .disabled(cam.isBusy)
        .opacity(cam.isBusy ? 0.5 : 1)
        .accessibilityLabel("Self-timer")
        .accessibilityValue(on ? "\(secs) seconds" : "Off")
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

    private var backLensPicker: some View {
        VStack(spacing: 8) {
            HStack(spacing: 6) {
                if cam.availableCameras.contains(.ultraWide) {
                    lensChip(title: "0.5×", selected: cam.isAtZoom(cam.ultraWideNativeZoom)) {
                        cam.setLensZoom(.ultraWide)
                    }
                }
                if cam.availableCameras.contains(.wide) {
                    lensChip(title: "1×", selected: cam.isAtZoom(1)) {
                        cam.setLensZoom(.wide1x)
                    }
                    // 2x mode: each RAW frame of the burst keeps only the wide sensor's centre 3 MP as it arrives, and
                    // that 3 MP burst is merged at 2x (12 MP). Hidden where the telephoto is itself the 2x lens
                    // (e.g. iPhone 12 / 13 Pro): zoom 2 selects that lens there.
                    if !(cam.availableCameras.contains(.telephoto) && cam.telephotoNativeZoom <= 2.01) {
                        lensChip(title: "2×", selected: cam.isAtZoom(2)) {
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
            .padding(.horizontal, 6)
            .padding(.vertical, 5)
            .background(Capsule().fill(Color.black.opacity(0.45)))
        }
    }

    private func lensChip(title: String, selected: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: 12, weight: selected ? .bold : .medium))
                .foregroundColor(selected ? .black : .white.opacity(0.92))
                .frame(width: 38, height: 38)
                .background(
                    Circle().fill(selected
                                  ? Color(red: 0.86, green: 0.78, blue: 0.60)
                                  : Color.white.opacity(0.14))
                )
        }
        .disabled(cam.isBusy)
    }

    // MARK: - Bottom panel (Apple-style)

    private var bottomPanel: some View {
        VStack(spacing: 0) {
            freeTierBanner
            if cam.isProcessing, !cam.statusText.isEmpty {
                Text(cam.statusText)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundColor(.white.opacity(0.5))
                    .lineLimit(2)
                    .minimumScaleFactor(0.75)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 12)
                    .padding(.bottom, 6)
            } else if !cam.statusText.isEmpty, !cam.isBusy {
                Text(cam.statusText)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundColor(.white.opacity(0.5))
                    .lineLimit(2)
                    .minimumScaleFactor(0.75)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 12)
                    .padding(.bottom, 6)
            }

            Spacer(minLength: 12)

            HStack(alignment: .center) {
                galleryButton
                    .frame(width: 72)

                Spacer()

                shutterButton

                Spacer()

                flipCameraButton
                    .frame(width: 72)
            }
            .padding(.horizontal, 28)

            Spacer(minLength: 12)
        }
        .frame(maxHeight: .infinity)
    }

    private var flipCameraButton: some View {
        let enabled = cam.availableCameras.contains(.front) && !cam.isBusy
        return Button(action: { cam.toggleFrontCamera() }) {
            ZStack {
                Circle()
                    .strokeBorder(enabled ? Color.white : Color.white.opacity(0.25),
                                  lineWidth: 2)
                    .frame(width: 48, height: 48)
                Image(systemName: "arrow.triangle.2.circlepath")
                    .font(.system(size: 20, weight: .medium))
                    .foregroundColor(enabled ? .white : .white.opacity(0.25))
            }
        }
        .disabled(!enabled)
    }

    /// True when a non-paying user has used the day's free captures.
    private var outOfFreeCaptures: Bool {
        !store.isUnlocked && store.photosRemaining == 0
    }

    private var shutterButton: some View {
        Button(action: {
            // A tap during the self-timer countdown cancels it.
            if cam.isCountingDown { cam.cancelSelfTimer(); return }
            // A tap during an astro capture (the X) stops it; what was captured is merged and saved.
            if cam.astroActive || (cam.nightActive && cam.nightTripodShot) { cam.stopAstro(); return }
            if cam.isBusy { return }
            // Out of free captures: don't shoot, offer the unlock instead.
            if outOfFreeCaptures { showPaywall = true; return }
            // Arm the self-timer (fires immediately when the timer is off), then
            // shoot + count the capture once the countdown reaches zero.
            cam.startSelfTimer {
                if cam.astroEnabled {
                    cam.captureAstro()
                } else if cam.nightEnabled {
                    cam.captureNight()
                } else {
                    cam.captureBurst()
                }
                store.registerCapture()
            }
        }) {
            ZStack {
                Circle()
                    .strokeBorder(Color.white.opacity(cam.isBusy || outOfFreeCaptures ? 0.35 : 1), lineWidth: 5)
                    .frame(width: 78, height: 78)
                Circle()
                    .fill(outOfFreeCaptures ? Color.white.opacity(0.25) : shutterFill)
                    .frame(width: cam.isCapturing ? 50 : 58, height: cam.isCapturing ? 50 : 58)
                    .animation(.spring(response: 0.22, dampingFraction: 0.6), value: cam.isCapturing)
                if outOfFreeCaptures {
                    // The shutter is "disabled" for capture — a lock marks that a
                    // tap now opens the unlock sheet rather than shooting.
                    Image(systemName: "lock.fill")
                        .font(.system(size: 22, weight: .semibold))
                        .foregroundColor(.white.opacity(0.8))
                }
                if cam.astroActive {
                    // Astro capture: the ring fills over the chosen total time; the X stops the capture early.
                    Circle()
                        .trim(from: 0, to: max(0.01, CGFloat(cam.astroProgress)))
                        .stroke(Color.accentColor, style: StrokeStyle(lineWidth: 5, lineCap: .round))
                        .rotationEffect(.degrees(-90))
                        .frame(width: 78, height: 78)
                        .animation(.linear(duration: 0.25), value: cam.astroProgress)
                    Image(systemName: "xmark")
                        .font(.system(size: 22, weight: .bold))
                        .foregroundColor(.black.opacity(0.75))
                } else if cam.nightActive && cam.nightTripodShot {
                    // A tripod Night mode shot can take 15 s: the X ends it early, like astro.
                    Image(systemName: "xmark")
                        .font(.system(size: 22, weight: .bold))
                        .foregroundColor(.black.opacity(0.75))
                } else if cam.astroEnabled && !cam.isBusy && !outOfFreeCaptures {
                    Image(systemName: "moon.stars.fill")
                        .font(.system(size: 20, weight: .semibold))
                        .foregroundColor(.black.opacity(0.6))
                } else if cam.nightEnabled && !cam.isBusy && !outOfFreeCaptures {
                    Image(systemName: "moon.fill")
                        .font(.system(size: 20, weight: .semibold))
                        .foregroundColor(.black.opacity(0.6))
                }
                if cam.isProcessing {
                    // Progress reads on the control the user is waiting on,
                    // rather than only in the status line above.
                    Circle()
                        .trim(from: 0, to: max(0.02, CGFloat(cam.progress)))
                        .stroke(Color.accentColor, style: StrokeStyle(lineWidth: 5, lineCap: .round))
                        .rotationEffect(.degrees(-90))
                        .frame(width: 78, height: 78)
                        .animation(.easeInOut(duration: 0.2), value: cam.progress)
                }
            }
        }
        // Kept tappable when out of free captures so the tap can open the paywall;
        // it will not start a capture in that state (handled in the action).
        // Kept tappable during an astro capture and a tripod Night mode capture: the tap is the stop.
        .disabled(cam.isBusy && !cam.astroActive && !(cam.nightActive && cam.nightTripodShot))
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

    private var shutterFill: Color {
        if cam.isProcessing { return Color.white.opacity(0.25) }
        if cam.isBusy { return Color.white.opacity(0.35) }
        return .white
    }

    private var galleryButton: some View {
        Button(action: { if !cam.isBusy { showGallery = true } }) {
            ZStack {
                Group {
                    if let thumb = cam.lastThumbnail {
                        Image(uiImage: thumb).resizable().scaledToFill()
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
                .frame(width: 46, height: 46)
                .clipShape(Circle())
                .overlay(Circle().strokeBorder(Color.white.opacity(0.55), lineWidth: 1.5))
                // Processing progress is shown only on the shutter button.
            }
        }
        .disabled(cam.isBusy && cam.lastThumbnail == nil)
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

    /// Learned Robustness: turning it on also sets what it needs (one of the merges that keep the sensor values, and
    /// robustness itself).
    private var learnedRobustness: Binding<Bool> {
        Binding(
            get: { cam.tuningParams.rcam61_learned_rob },
            set: { on in
                var p = cam.tuningParams
                p.rcam61_learned_rob = on
                if on {
                    if !p.rcam61_hhsr_merge && !p.rcam61_sr_merge { p.rcam61_hhsr_merge = true }
                    p.rcam61_robustness_off = false
                }
                cam.tuningParams = p
            })
    }

    /// RCam 8.4 Finishing and RCam 7.1 Night Finishing: only one makes the JPEGs, so turning one on turns the other off.
    private var finishing84: Binding<Bool> {
        Binding(
            get: { cam.tuningParams.rcam84_finish },
            set: { on in
                var p = cam.tuningParams
                p.rcam84_finish = on
                if on { p.rcam71_finish = false }
                cam.tuningParams = p
            })
    }

    private var finishing71: Binding<Bool> {
        Binding(
            get: { cam.tuningParams.rcam71_finish },
            set: { on in
                var p = cam.tuningParams
                p.rcam71_finish = on
                if on { p.rcam84_finish = false }
                cam.tuningParams = p
            })
    }

    private var tuningSettingsView: some View {
        NavigationView {
            Form {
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

                Section(header: Text("Zero Shutter Lag")) {
                    Toggle(isOn: $cam.zslEnabled) {
                        settingsRowLabel("Zero Shutter Lag") {
                            Image(systemName: "bolt")
                                .foregroundColor(.secondary)
                        }
                    }
                    Text("Off by default. The camera keeps the last few RAW frames in memory while the viewfinder is open, and the shutter merges those from just before you pressed, starting from the newest. If too few are ready, a normal burst is taken. Not used in Night mode and Astrophotography. Uses more battery and warms the phone.")
                        .font(.footnote).foregroundColor(.secondary)
                    if cam.zslEnabled && !cam.zslNote.isEmpty {
                        Text(cam.zslNote)
                            .font(.footnote).foregroundColor(.orange)
                    }
                }

                Section(header: Text("Night mode")) {
                    Toggle(isOn: $cam.nightEnabled) {
                        settingsRowLabel("Night mode") {
                            Image(systemName: "moon")
                                .foregroundColor(.secondary)
                        }
                    }
                    Toggle("Optical Image Stabilization", isOn: $cam.nightOIS)
                        .disabled(!cam.nightEnabled)
                    Toggle("Focus Before the Shot", isOn: $cam.nightFocusRun)
                        .disabled(!cam.nightEnabled)
                    Text("The lowlight planner picks the frame count (at most 15), the exposure time (at most 0.33 s, 1 s on a tripod) and the ISO from the metering, the hand shake and how fast things move in the picture; two short frames before the shot measure that and the bright lights, so that they keep their detail; the camera focuses once first, unless you tapped to focus; the sharpest frame is the reference. On a tripod, leave the phone still for 2 seconds before you press the shutter, or use the self-timer.")
                        .font(.footnote).foregroundColor(.secondary)
                }

                Section(header: Text("Astrophotography")) {
                    Toggle(isOn: $cam.astroEnabled) {
                        settingsRowLabel("Astrophotography") {
                            Image(systemName: "moon.stars")
                                .foregroundColor(.secondary)
                        }
                    }
                    Toggle("Like RCam 7.1", isOn: $cam.astroLike71)
                        .disabled(!cam.rcam71LibraryInstalled)
                    Text(cam.rcam71LibraryInstalled
                         ? "On: the shot is planned, selected, cleaned, merged and finished by 7.1's own steps: 15 frames of up to 16 s each, up to 4 minutes, added up from the exposures this phone can take. It needs a dark scene and a phone that has been still for 2 seconds; otherwise a Night mode shot is taken, as there. JPGs get 7.1's finishing at its own strength. The settings below do not apply."
                         : "Needs the 7.1 library: import it under RCam 7.1 Night Finishing below.")
                        .font(.footnote).foregroundColor(.secondary)
                    Picker("Total time", selection: $cam.astroTotalSeconds) {
                        ForEach(CameraModel.astroTotalChoices, id: \.self) { s in
                            Text(s < 60 ? "\(s) s" : "\(s / 60) min").tag(s)
                        }
                    }
                    .disabled(!cam.astroEnabled || cam.astro71Available)
                    Toggle("Optical Image Stabilization", isOn: $cam.astroOIS)
                        .disabled(!cam.astroEnabled)
                    Toggle("Longest Shutter + Max ISO", isOn: $cam.astroMaxAll)
                        .disabled(!cam.astroEnabled || cam.astro71Available)
                    Toggle("Remove Hot Pixels", isOn: $cam.tuningParams.hot_pixels)
                    Text("Remove Hot Pixels also counts for Night mode: sensor pixels that glow by themselves in long exposures (blue, red or green dots) are taken out before the merge. Frames of 0.1 s or longer.")
                        .font(.footnote).foregroundColor(.secondary)
                    Text("For a tripod or a steady surface. The shutter takes long exposures for the total time (at most 15 frames, the most the merge takes) and merges them when the capture ends; tap the shutter again (✕) to stop early and save what was captured. Always merged at 1x (native resolution), even with 48MP selected. Optical image stabilization is on by default (cameras that support it in bracketed RAW captures). Turning it on turns Night mode off.")
                        .font(.footnote).foregroundColor(.secondary)
                }

                Section(header: Text("Timer length")) {
                    Picker("Self-Timer", selection: $cam.selfTimerSeconds) {
                        Text("Off").tag(0)
                        Text("3s").tag(3)
                        Text("5s").tag(5)
                        Text("10s").tag(10)
                    }
                    .pickerStyle(.segmented)
                }


                Section(header: Text("RCam 6.1 MFM")) {
                    Toggle("RCam 6.1 Merge", isOn: $cam.tuningParams.rcam61)
                    Text("On by default. Every photo (normal, Night mode, Astrophotography, imported DNGs) is aligned and merged from its burst by the RCam 6.1 multi-frame merge. Off = the base frame alone, nothing merged. Photos merged by RCam 7.1 (below) do not depend on this switch.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Save Robustness Mask", isOn: $cam.tuningParams.robustness_save_mask)
                    Text("Off by default. Also saves the merge's robustness images to Photos next to the photo: the accumulated mask, i.e. the fraction of the other frames merged at each pixel (white = all merged, black = reference only).")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Save Reference Frame", isOn: $cam.tuningParams.rcam61_save_reference)
                    Text("Off by default. Also saves the reference frame on its own, at the same output size, to Photos (DNG or JPG, like the photo). Comparing it with the photo shows what the other frames added.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Sharpest Reference Frame", isOn: $cam.tuningParams.rcam61_sharp_base)
                    Text("Off by default. Uses the sharpest of the first 4 frames as the reference instead of the first (the newest 4 with Zero Shutter Lag). Save Reference Frame then saves that frame. Moving subjects may be shown slightly before or after the press.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Tile Grid Offset", isOn: $cam.tuningParams.rcam61_grid_offset)
                    Text("Off by default. Shifts each frame's alignment tile grid by its own offset, so tile borders fall in different places in each frame. Off = the reference behaviour.")
                        .font(.footnote).foregroundColor(.secondary)
                    if cam.tuningParams.rcam61_grid_offset {
                        Toggle("Separate Frame 1 and 3 Grids", isOn: $cam.tuningParams.rcam61_grid_offset_fix3)
                        Text("Off by default. Frame 3's tile grid is moved from +4 to −3 alignment pixels vertically, so its tile borders no longer fall on the same rows as frame 1's. Frames 1–8 then all have different grid rows and columns.")
                            .font(.footnote).foregroundColor(.secondary)
                    }
                    Toggle("Centred Flow Lookup", isOn: $cam.tuningParams.rcam61_centred_lookup)
                    Text("Off by default. Picks the flow tile whose centre is nearest each pixel instead of the default lookup, which drifts up to 4 alignment pixels toward the frame edges. Applies to rejection and merge alike.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Global Pre-Alignment", isOn: $cam.tuningParams.rcam61_prealign)
                    Text("Off by default. Finds each frame's overall shift and roll before the tile alignment, so bursts with a strong roll still match. Works best together with Rigid Flow.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Rigid Flow", isOn: $cam.tuningParams.rcam61_rigid_flow)
                    Text("Off by default. Aligns every tile with a small rotation as well as a shift, so frames taken while the phone rolled line up better. Applies to rejection and merge alike. Alignment takes longer.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Robustness Off", isOn: $cam.tuningParams.rcam61_robustness_off)
                    Text("Off by default. Turns robustness off: nothing is rejected, every frame is merged with full weight wherever it covers the photo, with either merge. Misaligned or moving areas will ghost.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Learned Robustness", isOn: learnedRobustness)
                    Text("Experimental, off by default. A small neural network decides what is merged instead of the RCam 6.1 robustness. It lets fewer small misalignments through and keeps more of the well-aligned pixels, but can be too strict on very sharp edges. Works with Wronski Merge or SR Merge: turning it on also turns on Wronski Merge if neither is on, and turns off Robustness Off. Runs on the Neural Engine, needs iOS 16 and takes longer; if it cannot run, the normal robustness is used. Green Difference Impact has no effect on it.")
                        .font(.footnote).foregroundColor(.secondary)
                    lookSliderRow("Green Difference Impact", $cam.tuningParams.rcam61_green_impact, 0...20, "%.1f")
                    Button("Reset to 10") { cam.tuningParams.rcam61_green_impact = 10 }
                        .disabled(cam.tuningParams.rcam61_green_impact == 10)
                    Text("Default 10 (the reference value). Robustness compares frames on a guide image that blends from full colour toward green-only brightness where the two greens of each Bayer quad differ (fine detail, moiré), by min(value × green difference, 1). 0 = always full colour; higher = switches to green-only sooner, so colour moiré is rejected less.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Wronski Merge", isOn: $cam.tuningParams.rcam61_hhsr_merge)
                    Text("Off by default. Only the merge is switched to the Wronski kernel merge (k_detail and k_denoise below, k_stretch 3, k_shrink 1); RCam 6.1 alignment and robustness stay, its base merge and denoise are skipped.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Wider Reference Kernel", isOn: $cam.tuningParams.rcam61_wr_ref_kernel)
                        .disabled(!cam.tuningParams.rcam61_hhsr_merge || cam.tuningParams.rcam61_sr_merge)
                    Text("Off by default. Wronski Merge only. Where fewer than 4 frames were merged, the reference frame's kernel becomes about 1.8 times wider, the same rule RCam 6.1's own merge uses. Fewer zipper lines there, but slightly softer edges.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("SR Merge", isOn: $cam.tuningParams.rcam61_sr_merge)
                    Text("Off by default. Only the merge changes: it starts from the demosaiced reference frame, enlarged 2x, and corrects it until it agrees with every raw frame. Cleaner edges and fewer colour fringes where few frames were merged. Alignment and robustness stay as set above. 2x output only. When on, it replaces the Wronski Merge; k_detail, k_denoise and Few-Frame Clean-Up are not used.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("RCam 9.8 Resolve", isOn: $cam.tuningParams.rcam61_resolve)
                    Text("Off by default. Works with either merge, Wronski Merge included. Where 3 frames or fewer were merged, the merged photo is demosaiced again along its edges to reduce colour fringes; from 3 to 4 frames it blends out, and areas with 4 or more frames are not touched. Also applies to the saved reference frame.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Few-Frame Clean-Up", isOn: $cam.tuningParams.rcam61_few_frame)
                        .disabled(!cam.tuningParams.rcam61_hhsr_merge || cam.tuningParams.rcam61_sr_merge)
                    Text("Experimental, off by default. A small neural network cleans the finished photo where only the reference or a few frames were merged: smoother, thinner edges and fewer colour fringes. Runs on the Neural Engine and needs iOS 16; if it cannot run, the photo is saved without it. Areas with 5 or more frames are not touched, unless Clean Up Whole Photo is on. Works with Wronski Merge at 2x output only. The saved reference frame is never cleaned.")
                        .font(.footnote).foregroundColor(.secondary)
                    if cam.tuningParams.rcam61_few_frame {
                        Toggle("Clean Up Whole Photo", isOn: $cam.tuningParams.rcam61_few_frame_all)
                            .disabled(!cam.tuningParams.rcam61_hhsr_merge || cam.tuningParams.rcam61_sr_merge)
                        Text("Off by default. The clean-up works on every pixel, however many frames were merged. Less noise and fewer colour fringes everywhere, but fine, faint detail can get softer. Takes longer.")
                            .font(.footnote).foregroundColor(.secondary)
                    }
                    lookSliderRow("k_detail", $cam.tuningParams.rcam61_wr_k_detail, 0.05...0.40, "%.2f")
                    lookSliderRow("k_denoise", $cam.tuningParams.rcam61_wr_k_denoise, 0...4, "%.2f")
                    Button("Reset to 0.17 / 1.0") {
                        cam.tuningParams.rcam61_wr_k_detail = 0.17
                        cam.tuningParams.rcam61_wr_k_denoise = 1.0
                    }
                    .disabled(cam.tuningParams.rcam61_wr_k_detail == 0.17 && cam.tuningParams.rcam61_wr_k_denoise == 1.0)
                    Text("Wronski Merge only (defaults 0.17 and 1.0). The merge kernel size is k_detail × ((1 − D) × edge size + D × k_denoise), D = how flat the area is. Lower k_detail = sharper, more detail and more noise; higher = smoother. Higher k_denoise = more smoothing in flat areas only; edges are unchanged.")
                        .font(.footnote).foregroundColor(.secondary)
                }

                Section(header: Text("RCam 7.1 MFM")) {
                    Toggle("RCam 7.1 Merge", isOn: $cam.tuningParams.rcam71_merge)
                        .disabled(!cam.rcam71LibraryInstalled)
                    Toggle("Night Mode and Astro", isOn: $cam.tuningParams.rcam71_merge_night)
                        .disabled(!cam.rcam71LibraryInstalled)
                    Toggle("Rigid Flow (7.1)", isOn: $cam.tuningParams.rcam71_rigid_flow)
                        .disabled(!cam.rcam71LibraryInstalled)
                    Text("Off by default. Not part of 7.1: finds how much the phone rolled between the frames and lets every tile rotate as well as shift, for all three kinds of 7.1 photos. Off = 7.1's own alignment.")
                        .font(.footnote).foregroundColor(.secondary)
                    Text(cam.rcam71LibraryInstalled
                         ? "Replaces the whole RCam 6.1 merge with our reproduction of the 7.1 one: its alignment, robustness, merge and resolve. RCam 7.1 Merge is for normal photos and imported DNGs, off by default. Night Mode and Astro is for those two modes only, on by default. 12MP merges on the 1x grid like the original; 48MP uses exactly the same merge on the 2x grid, where edges can show small steps. Save Robustness Mask, Save Reference Frame and Sharpest Reference Frame work with it; every other RCam 6.1 option is ignored. If it cannot run on a shot, RCam 6.1 merges it and the status line says why."
                         : "Needs the 7.1 library: import it under RCam 7.1 Night Finishing below. Until then RCam 6.1 merges every photo.")
                        .font(.footnote).foregroundColor(.secondary)
                }

                Section(header: Text("RCam 8.4 Finishing")) {
                    Button("Import 8.4 Library…") { showLibraryImporter = true }
                    Text(cam.rcam84LibraryStatus.isEmpty
                         ? (cam.rcam84LibraryInstalled ? "Library: checking…" : "Library: not installed")
                         : cam.rcam84LibraryStatus)
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("RCam 8.4 Finishing", isOn: finishing84)
                        .disabled(!cam.rcam84LibraryInstalled)
                    if cam.tuningParams.rcam84_finish {
                        Toggle("RAISR Upscale (2x)", isOn: $cam.tuningParams.rcam84_raisr)
                    }
                    Text("Off by default. Replaces the JPG Look once the 8.4 library is imported (version 8.4.167: the .so, the APK or an .apkm bundle; md5-checked, kept on this phone only). JPG export only: every JPEG (normal photos, Night mode, Astrophotography, imported DNGs, the reference frame) is finished from the merged DNG by our reproduction of the 8.4 finishing, including its own luminance and colour noise reduction, at any zoom. With 12MP selected, a zoomed photo is always enlarged to 12 MP: from 2x zoom with the finishing's own upscaler (RAISR), below 2x with a plain one. RAISR Upscale makes all other JPEGs twice as wide and high (at most 48 MP; skipped for larger pictures or when memory is short). DNG export is unchanged. When it cannot run on a shot, the JPG Look is used and the status line says why.")
                        .font(.footnote).foregroundColor(.secondary)
                }
                .onAppear { cam.refreshRcam84LibraryStatus() }

                Section(header: Text("RCam 7.1 Night Finishing")) {
                    Button("Import 7.1 Library…") { showLibrary71Importer = true }
                        .fileImporter(isPresented: $showLibrary71Importer,
                                      allowedContentTypes: [.item],
                                      allowsMultipleSelection: false) { result in
                            if case .success(let urls) = result, let url = urls.first {
                                cam.importRcam71Library(from: url)
                            }
                        }
                    Text(cam.rcam71LibraryStatus.isEmpty
                         ? (cam.rcam71LibraryInstalled ? "Library: checking…" : "Library: not installed")
                         : cam.rcam71LibraryStatus)
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("RCam 7.1 Night Finishing", isOn: finishing71)
                        .disabled(!cam.rcam71LibraryInstalled)
                    if cam.tuningParams.rcam71_finish {
                        lookSliderRow("Pixel Colours", $cam.tuningParams.night71_pixel_colours, 0...1)
                        lookSliderRow("Brightness", $cam.tuningParams.night71_brightness, 0.7...1.6)
                        lookSliderRow("Sharpness", $cam.tuningParams.night71_sharpness, 0...2)
                        lookSliderRow("Vibrance", $cam.tuningParams.night71_vibrance, 0.5...2)
                        lookSliderRow("Contrast", $cam.tuningParams.night71_contrast, 0.7...1.5)
                        lookSliderRow("Noise Reduction", $cam.tuningParams.night71_nr, 0...1.5)
                        Toggle("Clean Up Few-Frame Areas", isOn: $cam.tuningParams.night71_area_nr)
                        Text("Clean Up Few-Frame Areas: more noise reduction only where something moved and few frames were merged (7.1 merge only). Pixel Colours: the finishing's own white balance and livelier colours, converted for this camera; 0 = the camera's own, 1 = the strongest. For the other sliders 1.00 is the finishing's own value, for Sharpness 0. 12MP photos are merged with RCam 7.1 as well. Correct Dark Corners under JPG Look counts here too.")
                            .font(.footnote).foregroundColor(.secondary)
                    }
                    Text("Off by default. JPG export only. Once the 7.1 library is imported (version 7.1.015: the .so, the APK or an .apkm bundle; md5-checked, kept on this phone only), every JPEG, day or night, at any zoom, is finished from the merged DNG by our reproduction of the 7.1 night finishing: the camera's white balance and colours, lifted shadows, noise reduction set by how many frames were merged and a separate treatment of the sky. Vibrance, Contrast and Noise Reduction adjust it; 1.00 is the finishing's own value. Turning it on turns RCam 8.4 Finishing off. DNG export is unchanged. When it cannot run on a shot, the JPG Look is used and the status line says why.")
                        .font(.footnote).foregroundColor(.secondary)
                }
                .onAppear { cam.refreshRcam71LibraryStatus() }

                Section(header: Text("Viewfinder")) {
                    Toggle(isOn: $cam.gridEnabled) {
                        settingsRowLabel("Viewfinder Grid") {
                            Image(systemName: "square.grid.3x3")
                                .foregroundColor(.secondary)
                        }
                    }
                }

                Section {
                    NavigationLink(destination: JPGLookView(cam: cam)) {
                        settingsRowLabel("JPG Look") {
                            Image(systemName: "photo.on.rectangle.angled")
                                .foregroundColor(.secondary)
                        }
                    }
                }
            }
            .fileImporter(isPresented: $showLibraryImporter,
                          allowedContentTypes: [.item],
                          allowsMultipleSelection: false) { result in
                if case .success(let urls) = result, let url = urls.first {
                    cam.importRcam84Library(from: url)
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

// MARK: - Settings rows

/// A settings row with a fixed-width leading glyph so titles line up, matching
/// the iconed rows in the Settings design.
private func settingsRowLabel<Icon: View>(_ title: String,
                                          @ViewBuilder icon: () -> Icon) -> some View {
    HStack(spacing: 12) {
        icon().frame(width: 26, height: 22)
        Text(title)
    }
}

// MARK: - Settings sub-pages

/// A labelled slider row for the Look sub-pages.
private func lookSliderRow(_ title: String, _ value: Binding<Float>,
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

/// JPG Look controls, pushed from Settings (system back button returns).
private struct JPGLookView: View {
    @ObservedObject var cam: CameraModel

    var body: some View {
        Form {
            Section {
                lookSliderRow("Exposure", $cam.tuningParams.look_exposure, -3...1, "%+.2f")
                Toggle("Correct Dark Corners", isOn: $cam.tuningParams.look_corners)
            }
            Section {
                Button("Reset JPG Look") {
                    cam.tuningParams.look_exposure = TuningParams.appDefaults.look_exposure
                    cam.tuningParams.look_corners = TuningParams.appDefaults.look_corners
                }
            }
            Section {
                Text("""
                     Every JPG gets lifted shadows, pulled-down highlights and no \
                     sharpening. Exposure is in stops and defaults to -1.00. Correct \
                     Dark Corners evens out the light the lens loses towards the \
                     corners (iPhone 15 main camera only). Both apply to the JPG export \
                     and the DNG's in-app/Photos preview; the DNG itself is unchanged. \
                     RCam 8.4 Finishing, when on, replaces this look in the JPG export.
                     """)
                    .font(.footnote).foregroundColor(.secondary)
            }
        }
        .navigationTitle("JPG Look")
        .navigationBarTitleDisplayMode(.inline)
        .md3FormChrome()
    }
}

// MARK: - Focus reticle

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

/// Lays a row out at its natural (ideal) width and, only when that is wider
/// than the space offered, scales the whole row down uniformly so it fits.
/// Text is never truncated and the chips keep their proportions; hit testing
/// follows the scale. Leading-aligned; iOS 15 compatible (no ViewThatFits).
private struct FitRowToWidth<Content: View>: View {
    @ViewBuilder let content: () -> Content
    @State private var natural: CGSize = .zero

    var body: some View {
        GeometryReader { geo in
            let scale = natural.width > 0 ? min(1, geo.size.width / natural.width) : 1
            content()
                .fixedSize()
                .background(GeometryReader { g in
                    Color.clear.preference(key: FitRowNaturalSize.self, value: g.size)
                })
                .scaleEffect(scale, anchor: .leading)
                .frame(width: geo.size.width, height: geo.size.height, alignment: .leading)
        }
        .frame(height: heightForCurrentScale)
        .onPreferenceChange(FitRowNaturalSize.self) { natural = $0 }
    }

    // Height before the first measurement: the chips are 26 pt tall.
    private var heightForCurrentScale: CGFloat {
        natural.height > 0 ? natural.height : 26
    }
}

private struct FitRowNaturalSize: PreferenceKey {
    static var defaultValue: CGSize = .zero
    static func reduce(value: inout CGSize, nextValue: () -> CGSize) {
        let n = nextValue()
        if n != .zero { value = n }
    }
}
