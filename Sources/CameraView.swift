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
    // RCam 8.4 MFSR: the library import and RCam's own kernel values of the last shot
    @State private var showMfsr84LibImporter = false
    @State private var mfsr84LibStatus = SRBridge.rcam84LibraryStatus()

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
                cam.ensureCaptureDefaultsOnLaunch()   // HDR off · 48MP · DNG · 8 frames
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
                    Text("Hold still")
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
                    hdrControl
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
        // Disabled while HDR mode is on: HDR+ runs at native 12MP, so the
        // 12/48 choice does not apply.
        let locked = cam.isBusy || cam.hdrMode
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

    /// HDR toggle beside the 12/48 switch. On = route capture through the HDR+
    /// pipeline (a different algorithm); the 12/48 control greys out.
    private var hdrControl: some View {
        Button(action: { if !cam.isBusy { cam.hdrMode.toggle() } }) {
            Text("HDR")
                .font(.system(size: 11, weight: .bold, design: .rounded))
                .lineLimit(1)
                .fixedSize()
                .foregroundColor(cam.hdrMode ? .black : .white.opacity(0.8))
                .padding(.horizontal, 10)
                .frame(height: 26)
                .background(Capsule().fill(cam.hdrMode ? Color.yellow.opacity(0.92)
                                                       : Color.white.opacity(0.12)))
        }
        .disabled(cam.isBusy)
        .opacity(cam.isBusy ? 0.5 : 1)
        .accessibilityLabel("HDR mode")
        .accessibilityValue(cam.hdrMode ? "On" : "Off")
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
            if cam.astroActive { cam.stopAstro(); return }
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
        // Kept tappable during an astro capture: the tap is the stop.
        .disabled(cam.isBusy && !cam.astroActive)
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

    /// Label, live value and slider as ONE view. Twelve parameters at two
    /// children each would blow SwiftUI's 10-child ViewBuilder limit whatever
    /// way the sections were split.
    /// Settings > Robustness > Robustness Values: the rejection constants of the robustness in use (8.4 with Newer
    /// Robustness, else 6.3; TuningParams.rcam84_rob / rcam63_rob in robValueNames order) and a reset of both sets.
    @ViewBuilder private func robustnessValueRows() -> some View {
        let v84 = cam.tuningParams.rcam84_robustness
        let ver = v84 ? "8.4" : "6.3"
        let def = v84 ? TuningParams.rob84Defaults : TuningParams.rob63Defaults
        let vals: Binding<[Float]> = v84 ? $cam.tuningParams.rcam84_rob : $cam.tuningParams.rcam63_rob
        let dv = { (i: Int) -> String in String(format: "%g", def[i]) }
        Text("The \(ver) robustness's own rejection constants (Newer Robustness switches between the 8.4 and 6.3 sets; each keeps its own values). At the defaults every mask is bit-identical to the PC reference build; moving any value makes it this app's own robustness. Astrophotography always uses the defaults.")
            .font(.footnote).foregroundColor(.secondary)
        ispRow("Rejection strength (RGB)", robValue(vals, 0), 0.0...1.0, "%.3f")
        Text("Default \(dv(0)). How hard a colour difference beyond the noise counts: the distance is multiplied by this, and the frame's weight falls off with the distance. Higher rejects more (fewer ghosts, more noise); lower keeps more frames.")
            .font(.footnote).foregroundColor(.secondary)
        ispRow("Rejection strength (green-only)", robValue(vals, 1), 0.0...16.0)
        Text("Default \(dv(1)). The same for the green-only test, used on detailed pixels (green varies more than 3\u{00D7} the noise) instead of the RGB one; in low light (SNR 10 or below) every pixel uses the RGB test.")
            .font(.footnote).foregroundColor(.secondary)
        ispRow("Noise scale", robValue(vals, 2), 0.25...4.0)
        Text("Default \(dv(2)). Multiplies the noise the rejection allows for (the structure and kernels keep the real noise). Higher tolerates bigger differences as noise (keeps more frames, more ghost risk); lower rejects sooner.")
            .font(.footnote).foregroundColor(.secondary)
        ispRow("Motion boost", robValue(vals, 3), 1.0...20.0, "%.1f")
        Text("Default \(dv(3)). Extra rejection where the motion is uneven: the distance is multiplied by this where the reference is textured and the local motion vectors disagree (both thresholds below). 1 = no boost.")
            .font(.footnote).foregroundColor(.secondary)
        ispRow("Boost texture threshold", robValue(vals, 4), 1.0...100.0, "%.0f")
        Text("Default \(dv(4)). The boost applies only where the reference's local variance is above this many times the noise. Higher = only strongly textured areas.")
            .font(.footnote).foregroundColor(.secondary)
        ispRow("Boost motion threshold (\u{00D7})", robValue(vals, 5), 0.1...10.0)
        Text("Default \(dv(5)). Multiplies the motion threshold of the boost: it applies only where neighbouring tiles' motion vectors differ by more than this (1 = about 0.4 sensor pixels). Higher = only where motion clearly breaks.")
            .font(.footnote).foregroundColor(.secondary)
        ispRow("Unblocker motion threshold (\u{00D7})", robValue(vals, 6), 0.1...10.0)
        Text("Default \(dv(6)). Multiplies the unblocker's motion threshold: it acts only where neighbouring tiles' motion differs by more than this. Higher = fewer places.")
            .font(.footnote).foregroundColor(.secondary)
        ispRow("Unblocker scale", robValue(vals, 7), 0.0...1.0)
        ispRow("Unblocker offset", robValue(vals, 8), 0.0...1.0)
        Text("Defaults \(dv(7)) and \(dv(8)). The unblocker caps a frame's weight in tiles that would lose detail, by scale \u{00D7} (detail loss - offset), from 0 to 1. Higher scale = stronger cut; higher offset = only tiles that lose more detail.")
            .font(.footnote).foregroundColor(.secondary)
        ispRow("Dilate divisor", robValue(vals, 9), 1.0...8.0, "%.1f")
        Text("Default \(dv(9)). How far rejection spreads to neighbouring pixels: the rejection summed around a pixel is divided by this before it lowers the weight. Higher = rejection spreads less (keeps more around moving edges); lower = a wider halo.")
            .font(.footnote).foregroundColor(.secondary)
        Button("Reset to Defaults") {
            cam.tuningParams.rcam63_rob = TuningParams.rob63Defaults
            cam.tuningParams.rcam84_rob = TuningParams.rob84Defaults
        }
        .disabled(cam.tuningParams.rcam63_rob == TuningParams.rob63Defaults &&
                  cam.tuningParams.rcam84_rob == TuningParams.rob84Defaults)
        Text("Resets every Robustness Value, of both the 8.4 and the 6.3 robustness, to the defaults.")
            .font(.footnote).foregroundColor(.secondary)
    }

    /// Settings > Robustness > Handheld MFSR Merge: k_detail / k_denoise overrides (off = the merge's own per-shot values).
    /// Turning the toggle on starts both sliders at the merge's own values of the last shot when known.
    @ViewBuilder private func ssrKernelRows() -> some View {
        let last = SRBridge.ssrLastKernelValues().map { $0.floatValue }
        let toggle = Binding<Bool>(get: { cam.tuningParams.ssr_k_override }, set: { v in
            if v && last.count >= 2 {
                cam.tuningParams.ssr_k_detail = min(1.0, max(0.05, last[0]))
                cam.tuningParams.ssr_k_denoise = min(8.0, max(0.5, last[1]))
            }
            cam.tuningParams.ssr_k_override = v
        })
        Toggle("Handheld MFSR k_detail / k_denoise", isOn: toggle)
        Text("Off by default (the merge's own values, chosen per shot from its noise level and frame count: k_detail 0.33 down to 0.25, k_denoise 4.2 down to 3.0 as the shot gets cleaner). On = these two values instead. k_detail is the merge kernel's base size: larger = smoother and less noisy, smaller = sharper but noisier. k_denoise is how much the kernel widens in flat, noisy areas: higher = stronger smoothing there. Only the merge kernel changes, not alignment or rejection.")
            .font(.footnote).foregroundColor(.secondary)
        if cam.tuningParams.ssr_k_override {
            ispRow("k_detail", $cam.tuningParams.ssr_k_detail, 0.05...1.0, "%.3f")
            ispRow("k_denoise", $cam.tuningParams.ssr_k_denoise, 0.5...8.0, "%.2f")
        }
        Text(last.count >= 2 ? String(format: "The merge's own values in the last shot: k_detail %.3f, k_denoise %.2f", Double(last[0]), Double(last[1]))
                             : "The merge's own values are shown here after the first shot.")
            .font(.footnote).foregroundColor(.secondary)
    }

    /// Settings > Robustness > RCam 9.8 MFSR: the toggle and (when on) its Save Reference Frame and Resolve.
    @ViewBuilder private func mfsr98Rows() -> some View {
        Toggle("RCam 9.8 MFSR (2x DNG)", isOn: $cam.tuningParams.mfsr98)
        Text("Off by default. The whole burst goes through the RCam 9.8 MFM engine instead of this app's alignment, robustness and merge: its own frame selection (base frame and order), the 9.8 tile alignment, noise-aware robustness, steerable-kernel merge and resolve. Our own code with every tuning value built in: nothing to import. Runs on the GPU with fast maths by default (Exact GPU Model below for the bit-identical reproduction). Always a 2x DNG: the full frame on the doubled grid (12 MP in, 48 MP out), from the first 8 frames. Takes precedence over RCam 8.4 MFSR. Save Robustness Mask saves its accumulated mask (white = every frame merged). Needs the DNG noise profile. Not in Astrophotography.")
            .font(.footnote).foregroundColor(.secondary)
        if cam.tuningParams.mfsr98 {
            Toggle("RCam 9.8 MFSR Save Reference Frame", isOn: $cam.tuningParams.mfsr98_save_reference)
            Text("Off by default. Saves a second DNG to Photos with the output: the base frame the engine selected, on its own, through the same RCam 9.8 MFSR engine with the same settings at the same 2x size. Comparing it with the output shows exactly what the other frames added. Runs as a second pass after the output, so the burst takes longer.")
                .font(.footnote).foregroundColor(.secondary)
            Toggle("RCam 9.8 MFSR Save Robustness Mask", isOn: $cam.tuningParams.robustness_save_mask)
            Text("Off by default. Saves the 9.8 engine's accumulated robustness mask to Photos as a separate JPEG next to the photo: white = every other frame was merged there, black = only the base frame was used. One value per 4 x 4 block of raw pixels, the map the merge itself uses. Same switch as Settings > Robustness Mask > Save Robustness Mask.")
                .font(.footnote).foregroundColor(.secondary)
            Toggle("RCam 9.8 MFSR Resolve", isOn: $cam.tuningParams.mfsr98_resolve)
            Text("On by default. After the merge, the resolve blends every pixel between the merged colour and a demosaic of the merged mosaic: where few frames merged (motion, rejected areas, frame edges) the demosaic takes over, where many merged the merge is kept. Off = the merge without the resolve: the merged colour everywhere (same white balance, black and white level), no demosaic blend and no green-imbalance correction.")
                .font(.footnote).foregroundColor(.secondary)
            Toggle("Fix 9.8 Flow Lookup", isOn: $cam.tuningParams.mfsr98_lookup_fix)
            Text("On by default. RCam 9.8, like 8.4, measures each tile's motion over a window centred on the tile but looks it up without the tile grid's own offset, so every pixel takes the motion of a tile about 8 px left and 6 to 12 px up of it. Where motion changes across the picture (hand rotation, parallax, moving subjects) frames are then placed slightly wrong: softer detail and doubled edges. On = each pixel reads the tile whose window is centred on it. Off = RCam 9.8 exactly.")
                .font(.footnote).foregroundColor(.secondary)
            Toggle("RCam 9.8 MFSR Exact GPU Model", isOn: $cam.tuningParams.mfsr98_exact)
            Text("Off by default (fast): the GPU passes use the phone's native maths and texture filtering, the same algorithm and order of operations, so the result differs from the exact reproduction only in the last bits (about 1 DN at most for 99% of values). On = every GPU rounding emulated exactly, bit-identical to the reference, several times slower.")
                .font(.footnote).foregroundColor(.secondary)
            DisclosureGroup("RCam 9.8 MFSR Values") {
                mfsr98ValueRows()
            }
        }
    }

    /// The 15 robustness values and the two merge-kernel overrides of RCam 9.8 MFSR (TuningParams.mfsr98_rob in
    /// mfsr84RobNames order; same meanings as 8.4). Defaults = the 9.8 reference's own, sent as -1 (its exact values).
    @ViewBuilder private func mfsr98ValueRows() -> some View {
        let values = cam.tuningParams.mfsr98IsDefault && cam.tuningParams.rcam_rejection
        let fixed = cam.tuningParams.mfsr98_lookup_fix
        Text(!values ? "Modified (not the RCam 9.8 values)"
             : fixed ? "RCam 9.8 values, flow lookup fixed (Fix 9.8 Flow Lookup off = exact)"
             : cam.tuningParams.mfsr98_exact ? "Exact (RCam 9.8 defaults)" : "RCam 9.8 defaults (fast GPU maths)")
            .font(.footnote)
            .foregroundColor(values ? .secondary : .orange)
        ForEach(0..<Self.mfsr84ValueInfo.count, id: \.self) { i in
            let info = Self.mfsr84ValueInfo[i]
            ispRow(info.title, robValue($cam.tuningParams.mfsr98_rob, i), info.range, info.fmt)
            Text("Default \(String(format: "%g", TuningParams.mfsr98RobDefaults[i])). \(info.help)")
                .font(.footnote).foregroundColor(.secondary)
        }
        mfsr98KernelRow("k_detail", $cam.tuningParams.mfsr98_k_detail_override, $cam.tuningParams.mfsr98_k_detail, 0, 0.05...1.0,
                        "Base size of the merge kernel. Larger = wider kernel, smoother and less noisy; smaller = sharper but noisier.")
        mfsr98KernelRow("k_denoise", $cam.tuningParams.mfsr98_k_denoise_override, $cam.tuningParams.mfsr98_k_denoise, 1, 0.5...8.0,
                        "How much the kernel widens in flat, noisy areas. Higher = stronger smoothing there.")
        Button("Reset to RCam 9.8 Defaults") {
            cam.tuningParams.mfsr98_rob = TuningParams.mfsr98RobDefaults
            cam.tuningParams.mfsr98_k_detail_override = false
            cam.tuningParams.mfsr98_k_denoise_override = false
            cam.tuningParams.mfsr98_resolve = true
        }
        .disabled(cam.tuningParams.mfsr98IsDefault)
    }

    /// One merge-kernel value of RCam 9.8 MFSR: the reference's own per-shot value unless overridden, then a slider.
    /// Turning the override on starts the slider at the last shot's own value (clamped to the range) when known.
    private func mfsr98KernelRow(_ title: String, _ on: Binding<Bool>, _ value: Binding<Float>, _ index: Int,
                                 _ range: ClosedRange<Float>, _ help: String) -> some View {
        let last = SRBridge.mfsr98LastKernelValues().map { $0.floatValue }
        let lastText = index < last.count ? String(format: "RCam 9.8's own value in the last shot: %.3f", Double(last[index]))
                                          : "RCam 9.8's own value is shown here after the first shot."
        let toggle = Binding<Bool>(get: { on.wrappedValue }, set: { v in
            if v && index < last.count { value.wrappedValue = min(range.upperBound, max(range.lowerBound, last[index])) }
            on.wrappedValue = v
        })
        return VStack(alignment: .leading, spacing: 4) {
            Toggle(title + (on.wrappedValue ? ": override" : ": auto"), isOn: toggle)
            if on.wrappedValue { ispRow(title, value, range, "%.2f") }
            Text(lastText).font(.footnote).foregroundColor(.secondary)
            Text(help).font(.footnote).foregroundColor(.secondary)
        }
    }

    /// Settings > Robustness > RCam 8.4 MFSR: the toggle, the library import and (when on) its tuning.
    @ViewBuilder private func mfsr84Rows() -> some View {
        Toggle("RCam 8.4 MFSR (2x DNG)", isOn: $cam.tuningParams.mfsr84)
        Text("Off by default. The whole burst goes through the RCam 8.4 MFM engine instead of this app's alignment, robustness and merge: its own frame selection (base frame and order), tile alignment, noise-aware robustness, steerable-kernel merge and resolve, the same code as the PC reference build (bit-identical DNG there with Fix 8.4 Flow Lookup off). Always a 2x DNG: the full frame on the doubled grid (12 MP in, 48 MP out), from the first 8 frames. Save Robustness Mask saves its accumulated mask (white = every frame merged). Fix 8.4 Flow Lookup (above) applies here too: switch it off for RCam's exact output. Needs the RCam 8.4 library below and the DNG noise profile. Not in Astrophotography.")
            .font(.footnote).foregroundColor(.secondary)
        if cam.tuningParams.mfsr84 {
            Button("Import RCam 8.4 library\u{2026}") { showMfsr84LibImporter = true }
                .fileImporter(isPresented: $showMfsr84LibImporter,
                              allowedContentTypes: [.data, .item],
                              allowsMultipleSelection: false) { result in
                    guard case .success(let urls) = result, let url = urls.first else { return }
                    // an .apkm is several hundred MB (its base.apk is inflated in memory): off the main thread
                    let scoped = url.startAccessingSecurityScopedResource()
                    mfsr84LibStatus = "Library: importing\u{2026}"
                    DispatchQueue.global(qos: .userInitiated).async {
                        let status = SRBridge.importRcam84Library(fromPath: url.path)
                        if scoped { url.stopAccessingSecurityScopedResource() }
                        DispatchQueue.main.async { mfsr84LibStatus = status }
                    }
                }
            Text(mfsr84LibStatus)
                .font(.footnote)
                .foregroundColor(mfsr84LibStatus.contains("md5 OK") ? .secondary : .orange)
            Text("The engine reads RCam 8.4's tuning from its library, which is not part of the app: pick libgcastartup.so (arm64, version 8.4.167), its APK, or the .apkm bundle once; it is checked (md5 f5e5c600\u{2026}) and kept on this device only.")
                .font(.footnote).foregroundColor(.secondary)
            Toggle("RCam 8.4 MFSR Save Reference Frame", isOn: $cam.tuningParams.mfsr84_save_reference)
            Text("Off by default. Saves a second DNG to Photos with the output: the base frame the engine selected, on its own, through the same RCam 8.4 MFSR engine with the same settings (kernels, robustness values, resolve) at the same 2x size. Comparing it with the output shows exactly what the other frames added. Runs as a second pass after the output, so the burst takes longer. (The Save Reference Frame toggle above is for the other merges.)")
                .font(.footnote).foregroundColor(.secondary)
            Toggle("RCam 8.4 MFSR Resolve", isOn: $cam.tuningParams.mfsr84_resolve)
            Text("On by default (RCam's exact output). After the merge, RCam's resolve blends every pixel between the merged colour and a demosaic of the merged mosaic: where few frames merged (motion, rejected areas, edges of the frame) the demosaic takes over, where many merged the merge is kept. Off = the merge without the resolve: the merged colour everywhere (same white balance gains, black and white level), no demosaic blend and no green-imbalance correction. Not RCam-exact.")
                .font(.footnote).foregroundColor(.secondary)
            DisclosureGroup("RCam 8.4 MFSR Values") {
                mfsr84ValueRows()
            }
        }
    }

    /// The 15 robustness values and the two merge-kernel overrides of RCam 8.4 MFSR (TuningParams.mfsr84_rob in
    /// mfsr84RobNames order). Defaults = RCam 8.4's own, sent as "RCam's value" (the exact path).
    @ViewBuilder private func mfsr84ValueRows() -> some View {
        let values = cam.tuningParams.mfsr84IsDefault && cam.tuningParams.rcam_rejection
        let exact = values && !cam.tuningParams.rcam84_lookup_fix
        Text(exact ? "Exact (RCam 8.4 defaults)"
             : values ? "RCam 8.4 values, flow lookup fixed (Fix 8.4 Flow Lookup off = exact)"
             : "Modified (not RCam-exact)")
            .font(.footnote)
            .foregroundColor(exact || values ? .secondary : .orange)
        ForEach(0..<Self.mfsr84ValueInfo.count, id: \.self) { i in
            let info = Self.mfsr84ValueInfo[i]
            ispRow(info.title, robValue($cam.tuningParams.mfsr84_rob, i), info.range, info.fmt)
            Text("Default \(String(format: "%g", TuningParams.mfsr84RobDefaults[i])). \(info.help)")
                .font(.footnote).foregroundColor(.secondary)
        }
        mfsr84KernelRow("k_detail", $cam.tuningParams.mfsr84_k_detail_override, $cam.tuningParams.mfsr84_k_detail, 0, 0.05...1.0,
                        "Base size of the merge kernel. Larger = wider kernel, smoother and less noisy; smaller = sharper but noisier.")
        mfsr84KernelRow("k_denoise", $cam.tuningParams.mfsr84_k_denoise_override, $cam.tuningParams.mfsr84_k_denoise, 1, 0.5...8.0,
                        "How much the kernel widens in flat, noisy areas. Higher = stronger smoothing there.")
        Button("Reset to RCam 8.4 Defaults") {
            cam.tuningParams.mfsr84_rob = TuningParams.mfsr84RobDefaults
            cam.tuningParams.mfsr84_k_detail_override = false
            cam.tuningParams.mfsr84_k_denoise_override = false
            cam.tuningParams.mfsr84_resolve = true
        }
        .disabled(cam.tuningParams.mfsr84IsDefault)
    }

    /// One merge-kernel value of RCam 8.4 MFSR: RCam's own per-shot value unless overridden, then a slider. Turning the
    /// override on starts the slider at RCam's value of the last shot (clamped to the range) when known.
    private func mfsr84KernelRow(_ title: String, _ on: Binding<Bool>, _ value: Binding<Float>, _ index: Int,
                                 _ range: ClosedRange<Float>, _ help: String) -> some View {
        let last = SRBridge.mfsr84LastKernelValues().map { $0.floatValue }
        let lastText = index < last.count ? String(format: "RCam's own value in the last shot: %.3f", Double(last[index]))
                                          : "RCam's own value is shown here after the first shot."
        let toggle = Binding<Bool>(get: { on.wrappedValue }, set: { v in
            if v && index < last.count { value.wrappedValue = min(range.upperBound, max(range.lowerBound, last[index])) }
            on.wrappedValue = v
        })
        return VStack(alignment: .leading, spacing: 4) {
            Toggle(title + (on.wrappedValue ? ": override" : ": RCam auto"), isOn: toggle)
            if on.wrappedValue { ispRow(title, value, range, "%.2f") }
            Text(lastText).font(.footnote).foregroundColor(.secondary)
            Text(help).font(.footnote).foregroundColor(.secondary)
        }
    }

    /// Title, slider range, format and explanation of each RCam 8.4 MFSR robustness value (mfsr84RobNames order).
    private struct Mfsr84ValueInfo { let title: String; let range: ClosedRange<Float>; let fmt: String; let help: String }
    private static let mfsr84ValueInfo: [Mfsr84ValueInfo] = [
        Mfsr84ValueInfo(title: "Rejection strength (RGB)", range: 0.0...0.5, fmt: "%.3f",
                        help: "Strictness of the colour comparison where all three channels are used. Higher = rejects more (fewer ghosts, more noise)."),
        Mfsr84ValueInfo(title: "Rejection strength (green-only)", range: 0.0...2.0, fmt: "%.3f",
                        help: "Strictness of the green comparison used on detailed pixels. Higher = rejects more."),
        Mfsr84ValueInfo(title: "Motion boost", range: 1.0...20.0, fmt: "%.1f",
                        help: "Extra strictness where the reference is textured and the local motion vectors disagree. 1 = no boost."),
        Mfsr84ValueInfo(title: "Boost texture threshold", range: 1.0...100.0, fmt: "%.0f",
                        help: "The boost applies only where the local variance is above this many times the noise. Lower = boost in more areas."),
        Mfsr84ValueInfo(title: "Boost motion threshold", range: 0.0...0.01, fmt: "%.5f",
                        help: "Local flow variation above (2016 / guide width) x this enables the boost. Lower = more areas boosted."),
        Mfsr84ValueInfo(title: "Unblocker motion threshold", range: 0.0...0.01, fmt: "%.5f",
                        help: "The unblocker acts only where the flow variation exceeds (2016 / guide width) x this."),
        Mfsr84ValueInfo(title: "Unblocker scale", range: 0.0...1.0, fmt: "%.2f",
                        help: "How strongly lost fine detail caps a frame's weight. Higher = caps more."),
        Mfsr84ValueInfo(title: "Unblocker offset", range: 0.0...1.0, fmt: "%.2f",
                        help: "Detail-loss ratio at which the unblocker starts. Lower = starts earlier."),
        Mfsr84ValueInfo(title: "Noise allowance, green-only", range: 0.0...1.0, fmt: "%.4f",
                        help: "Scales the noise and variance terms of the green-only comparison. Higher = tolerates more difference."),
        Mfsr84ValueInfo(title: "Noise allowance, RGB", range: 0.0...1.0, fmt: "%.4f",
                        help: "Scales the noise and variance terms of the RGB comparison. Higher = tolerates more difference."),
        Mfsr84ValueInfo(title: "Green-only trigger (x noise)", range: 1.0...10.0, fmt: "%.2f",
                        help: "A pixel is compared on green only when its green variance exceeds this many times the noise. Lower = green-only in more areas."),
        Mfsr84ValueInfo(title: "Dilate bias", range: 0.0...1.0, fmt: "%.2f",
                        help: "Dilated weight = 1 - (5 x 5 rejection sum - bias) / divisor. Higher = less spread of the rejection."),
        Mfsr84ValueInfo(title: "Dilate divisor", range: 1.0...8.0, fmt: "%.2f",
                        help: "A frame is fully rejected where its 5 x 5 rejection sum reaches bias + this. Lower = rejection spreads further."),
        Mfsr84ValueInfo(title: "Noise model (x)", range: 0.25...4.0, fmt: "%.2f",
                        help: "Scales the noise estimate used by the guide and the rejection. Higher = tolerates more difference (rejects less)."),
        Mfsr84ValueInfo(title: "Accumulated weight scale (x)", range: 0.5...2.0, fmt: "%.2f",
                        help: "Scales the frame-count normalisation of the accumulated mask; changes where the resolve's demosaic fallback blends in."),
    ]

    /// One value of a Robustness Values set (out-of-range index: 0, ignored on write)
    private func robValue(_ a: Binding<[Float]>, _ i: Int) -> Binding<Float> {
        Binding(get: { i < a.wrappedValue.count ? a.wrappedValue[i] : 0 },
                set: { v in if i < a.wrappedValue.count { a.wrappedValue[i] = v } })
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
             Evaluates the robustness mask at raw Bayer resolution instead of the              half-resolution guide grid: the guide-resolution local statistics are              Dodgson-upscaled and flow-warped to every raw pixel, and R is computed there,              so the rejection boundary lands with raw-pixel precision instead of in 2x2              Bayer blocks. The 5x5 local-min is applied twice (= 9x9 raw), preserving the              paper's ~10x10-raw physical safety margin that s/t/Mt were tuned against,              while the boundary stays raw-precision. The statistics themselves stay              half-resolution either way. Only takes effect with "Alignment Grey: FFT" below              turned OFF (Decimate) -- silently does nothing otherwise. ~4x the pixel count              for the mask itself.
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

                Section(header: Text("Night mode")) {
                    Toggle(isOn: $cam.nightEnabled) {
                        settingsRowLabel("Night mode") {
                            Image(systemName: "moon")
                                .foregroundColor(.secondary)
                        }
                    }
                    Toggle("Optical Image Stabilization", isOn: $cam.nightOIS)
                        .disabled(!cam.nightEnabled)
                    Picker("Alignment Tile", selection: $cam.nightAlignTile) {
                        Text("Auto").tag(0)
                        Text("16").tag(16)
                        Text("32").tag(32)
                        Text("64").tag(64)
                    }
                    .pickerStyle(.segmented)
                    Text("Alignment tile size for Night mode and Astrophotography shots. Default 64: larger tiles align noisy night frames more robustly. Normal photos always use 16.")
                        .font(.footnote).foregroundColor(.secondary)
                }

                Section(header: Text("Astrophotography")) {
                    Toggle(isOn: $cam.astroEnabled) {
                        settingsRowLabel("Astrophotography") {
                            Image(systemName: "moon.stars")
                                .foregroundColor(.secondary)
                        }
                    }
                    Picker("Total time", selection: $cam.astroTotalSeconds) {
                        ForEach(CameraModel.astroTotalChoices, id: \.self) { s in
                            Text(s < 60 ? "\(s) s" : "\(s / 60) min").tag(s)
                        }
                    }
                    .disabled(!cam.astroEnabled)
                    Toggle("Optical Image Stabilization", isOn: $cam.astroOIS)
                        .disabled(!cam.astroEnabled)
                    Toggle("Longest Shutter + Max ISO", isOn: $cam.astroMaxAll)
                        .disabled(!cam.astroEnabled)
                    Text("For a tripod or a steady surface. The shutter takes long exposures for the total time and merges them as they arrive; tap the shutter again (✕) to stop early and save what was captured. Always merged at 1x (native resolution), even with 48MP selected. Optical image stabilization is on by default (cameras that support it in bracketed RAW captures). Turning it on turns Night mode off.")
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


                Section(header: Text("Reference Frame")) {
                    Toggle("Save Reference Frame", isOn: $cam.tuningParams.rcam_save_reference)
                    Text("Off by default. Saves a second image to Photos with the output: the reference frame on its own, run through the same merge at the same output size (48 MP at 2x) and saved the same way (DNG or JPG). Comparing it with the output shows exactly what the other frames added. Runs as a second pass after the output is written, so the burst takes longer. Not in Night mode, Astrophotography or HDR mode.")
                        .font(.footnote).foregroundColor(.secondary)
                }

                Section(header: Text("Robustness")) {
                    Toggle("Robustness", isOn: $cam.tuningParams.rcam_rejection)
                    Text("On by default. Off = nothing is rejected: every frame is merged at full weight everywhere, with the same alignment and merge. Moving subjects and badly aligned areas then ghost or double, which shows what the robustness was removing. Astrophotography always keeps it on.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("CNN Robustness", isOn: $cam.tuningParams.rob_cnn)
                    Text("Off by default. Experimental. A small learned network looks at each 3 x 3 neighbourhood of the reference and of every aligned frame, removes the expected noise, and decides how much of the frame to merge there. Its weight replaces the 6.3 / 8.4 robustness mask (8.4: averaged to its coarser grid); alignment and merge stay the same, and Save Robustness Mask saves the network's mask. It catches small misalignments better but also rejects some clean edges. Needs Robustness on. Not in Astrophotography.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Fix 8.4 Flow Lookup", isOn: $cam.tuningParams.rcam84_lookup_fix)
                    Text("On by default. The 8.4 aligner measures each tile's motion over a 16 px window, but RCam 8.4's rejection and merge look the motion up one tile to the left and one and a half tiles up from where it was measured (its lookup leaves out the tile grid's own offset). Where motion changes across the picture (hand rotation, parallax, moving subjects) every pixel then gets the wrong tile's motion: extra misalignment that grows with rotation, and steps at tile borders. On = each pixel reads the tile whose window is centred on it. Off = RCam 8.4 exactly. Also used by RCam 8.4 MFSR.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Forward-Backward Check", isOn: $cam.tuningParams.align_fb_check)
                    if cam.tuningParams.align_fb_check {
                        ispRow("Tolerance (raw px)", $cam.tuningParams.align_fb_tolerance, 0.25...4.0)
                    }
                    Text("Off by default. Each frame is also aligned the other way, the reference back to the frame. A tile whose shift, followed by the backward shift where it lands, does not come back to where it started (within the tolerance) is an outlier and gets no shift at all. Smaller tolerance = more tiles lose their shift. About doubles the alignment time. Not in Astrophotography.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Biquadratic Sampling", isOn: $cam.tuningParams.rcam_biquadratic)
                    Text("Off by default. The robustness compares the reference and each aligned frame through a smaller 3 x 3 biquadratic filter instead of the 4 x 4 bicubic, so it sees finer detail and is stricter on edges that do not line up. The guide, noise model and Robustness Values are unchanged. Works with the 6.3 and 8.4 robustness, exact and fast. Not in Astrophotography.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Bit-Exact Robustness", isOn: $cam.tuningParams.rcam_rob_exact)
                    Text("On by default. The robustness runs the exact GPU model, so its masks and the values the merge reads are bit-identical to the PC reference build. Off = faster native kernels whose masks differ slightly (about 1.4% of pixels, almost all by a few codes). Astrophotography always uses the fast kernels.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Save Debug Data", isOn: $cam.tuningParams.save_debug_data)
                    Text("Off by default. Each burst also writes its alignment, robustness masks and a fingerprint of the merge to Files > On My iPhone > this app > debug, one folder per burst (a few hundred MB), for comparing the phone with the PC on the same DNGs.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Newer Robustness (8.4)", isOn: $cam.tuningParams.rcam84_robustness)
                    Text("On by default. Decides which frames and areas are merged with the 8.4 robustness: noise from both frames, a coarser 4x4-pixel mask with a dead zone, so small differences are kept and real motion is rejected in blocks. Off = the 6.3 robustness used before. Same alignment either way. Astrophotography always uses 6.3.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("8.4 Merge", isOn: $cam.tuningParams.rcam84_merge)
                        .disabled(!cam.tuningParams.rcam84_robustness)
                    Text("On by default (needs Newer Robustness). The merge itself is 8.4's: the edge direction and strength come from a structure tensor of 16 green gradients per pixel quad, the kernel shape from 8.4's noise-aware rules, and each frame is gathered from the 3x3 raw pixels around its aligned position and accumulated in half precision, bit-identical to the PC reference build. Off = this app's own merge kernels. Outputs above about 55 MP, the Save Reference Frame image and Astrophotography use this app's merge.")
                        .font(.footnote).foregroundColor(.secondary)
                    Toggle("Handheld MFSR Merge", isOn: $cam.tuningParams.ssr_merge)
                    Text("Off by default. The whole burst goes through a separate super-resolution merge instead of this app's alignment, robustness and merge: the 2026 revision of the open-source handheld multi-frame super-resolution (Wronski et al. 2019, MIT licence), reproduced stage for stage on the GPU. Its own pyramid alignment, noise-aware rejection with a soft 5 x 5 dilation, and steerable kernels. 1x and 2x; the other merge and robustness options do not apply to it, and Save Robustness Mask saves its accumulated mask. Needs the DNG noise profile. Not in Astrophotography.")
                        .font(.footnote).foregroundColor(.secondary)
                    if cam.tuningParams.ssr_merge {
                        Toggle("Handheld MFSR Grid Offset", isOn: $cam.tuningParams.ssr_grid_offset)
                        Text("Off by default (= the merge exactly as published). Each comparison frame is aligned on its own tile grid, shifted by up to half a grid step (4 guide pixels), and the merge reads that frame's motion through the same shift. A tile has one motion vector, so where the motion changes across the frame (rotation, depth) its borders leave small steps; with the offset they fall in a different place in every frame and average out instead of stacking into visible lines. Same rejection and kernels.")
                            .font(.footnote).foregroundColor(.secondary)
                    }
                    if cam.tuningParams.ssr_merge {
                        ssrKernelRows()
                    }
                    mfsr98Rows()
                    mfsr84Rows()
                    Toggle("Reject High-Frequency Artifacts", isOn: $cam.tuningParams.rcam_hf_reject)
                    if cam.tuningParams.rcam_hf_reject {
                        HStack {
                            Text("Detail Loss Threshold")
                            Spacer()
                            Text(String(format: "%.2f", cam.tuningParams.rcam_hf_loss_threshold))
                        }
                        Slider(value: $cam.tuningParams.rcam_hf_loss_threshold, in: 0.0...1.0)
                        HStack {
                            Text("Noise Threshold (texture SNR)")
                            Spacer()
                            Text(String(format: "%.1f", cam.tuningParams.rcam_hf_texture_snr))
                        }
                        Slider(value: $cam.tuningParams.rcam_hf_texture_snr, in: 0.0...20.0)
                    }
                    Text("Off by default. Fully rejects a comparison frame where the reference is almost all fine repeating detail (fences, roofs, fabric, charts) AND the alignment is irregular there, so a wrong lock on the pattern cannot merge. Detail Loss Threshold: how much of the local detail a small blur must remove (0..1; lower rejects more, 1 never). Noise Threshold: how far the detail must stand above the sensor noise before it is tested (higher ignores more noise). Not in Astrophotography.")
                        .font(.footnote).foregroundColor(.secondary)
                    DisclosureGroup("Robustness Values") {
                        robustnessValueRows()
                    }
                }

                Section(header: Text("Robustness Mask")) {
                    Toggle("Save Robustness Mask", isOn: $cam.tuningParams.robustness_save_mask)
                    Text("Off by default. When on, each burst also saves its robustness mask (white = the other frames were merged, black = rejected, so only the reference frame was used) to Photos as a separate JPEG next to the photo.")
                        .font(.footnote).foregroundColor(.secondary)
                }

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

/// A labelled slider row, matching `CameraView.ispRow`, for the Look sub-pages.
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
                lookSliderRow("Black Level", $cam.tuningParams.hdr_black_percentile, 0...0.05, "%.3f")
                lookSliderRow("Vibrance", $cam.tuningParams.hdr_vibrance, 0...1)
            }
            Section {
                Button("Reset JPG Look") {
                    cam.tuningParams.hdr_black_percentile = TuningParams.appDefaults.hdr_black_percentile
                    cam.tuningParams.hdr_vibrance = TuningParams.appDefaults.hdr_vibrance
                }
            }
            Section {
                Text("""
                     Black Level sets how deep the shadows render \u{2014} higher crushes \
                     more of the darkest tones to pure black. Vibrance lifts muted colours \
                     without over-saturating skin or blown highlights. Both apply to the \
                     JPG export and the DNG's in-app/Photos preview.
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
