import AVFoundation
import CoreMotion
import Darwin
import ImageIO
import UIKit

/// Settings > Debug: Camera Capability Probe (CameraModel.runCapabilityProbe). Writes a plain-text report to
/// Documents/CameraProbe/probe-<yyyyMMdd-HHmmss>.txt (Files > On My iPhone > FuzeFrame > CameraProbe):
///   1. device model, iOS version, app build;
///   2. every back camera (physical and virtual): every format with its size, max photo sizes, exposure / ISO range,
///      highest-photo-quality support, video stabilisation modes and -- with that format active on the session -- the
///      photo output's RAW pixel formats, max bracket count and ProRAW support; the format the app's RAW bursts use is
///      marked;
///   3. the photo output with the app's own format: maxBracketedCapturePhotoCount, lens stabilisation during
///      bracketed capture, ProRAW, RAW pixel formats;
///   4. a timing test on the wide camera through the app's bracketed RAW capture path (AVCapturePhotoBracketSettings
///      with manual-exposure entries, the app's RAW limits and shutter-sound handling): 1 s and 1/15 s, at ISO 100 and
///      at the maximum ISO, lens stabilisation on and off, min(8, maxBracketedCapturePhotoCount) frames each; per frame
///      the sensor timestamp, requested vs applied exposure / ISO (EXIF), lens stabilisation status, frame interval
///      and the gap between exposures; total wall time. Frames are never saved or kept: only their metadata is read;
///   5. CoreMotion: gyro / device-motion availability, update interval and the measured rate, mean angular speed.
/// run() is called on the camera queue and blocks it (the UI stays live); it restores the session's input and its
/// .photo preset afterwards (CameraModel then re-applies its RAW limits and device modes).
final class CameraProbe: NSObject, AVCapturePhotoCaptureDelegate {
    struct MotionInfo {
        var deviceMotionAvailable = false
        var deviceMotionActive = false
        var gyroAvailable = false
        var requestedIntervalSeconds = 0.0
        var measuredRateHz: Double?
        var bufferedSamples = 0
        var meanAngularSpeed: Double?
    }

    private let session: AVCaptureSession
    private let photoOutput: AVCapturePhotoOutput
    private let originalInput: AVCaptureDeviceInput?
    private let rawFormat: OSType?
    private let configure: (AVCapturePhotoSettings) -> Void
    private var report = ""

    // timing-test state (photo delegate queue)
    private struct FrameRecord {
        var arrival = 0.0
        var timestamp = 0.0
        var reqExposure = 0.0
        var reqISO: Float = 0
        var exifExposure = 0.0
        var exifISO = 0.0
        var lensStabilization = ""
        var isRaw = false
        var error = ""
    }
    private let lock = NSLock()
    private var records: [FrameRecord] = []
    private var captureT0 = 0.0
    private var captureEnd = 0.0
    private var captureError = ""
    private var done = DispatchSemaphore(value: 0)

    init(session: AVCaptureSession, photoOutput: AVCapturePhotoOutput, currentInput: AVCaptureDeviceInput?,
         rawFormat: OSType?, configure: @escaping (AVCapturePhotoSettings) -> Void) {
        self.session = session
        self.photoOutput = photoOutput
        self.originalInput = currentInput
        self.rawFormat = rawFormat
        self.configure = configure
    }

    private func line(_ s: String = "") { report += s + "\n" }

    private static func fourCC(_ v: OSType) -> String {
        let bytes = [UInt8((v >> 24) & 0xff), UInt8((v >> 16) & 0xff), UInt8((v >> 8) & 0xff), UInt8(v & 0xff)]
        let printable = bytes.allSatisfy { $0 >= 32 && $0 < 127 }
        let s = printable ? String(bytes: bytes, encoding: .ascii) ?? "" : ""
        return printable ? "'\(s)' (0x\(String(v, radix: 16)))" : "0x\(String(v, radix: 16))"
    }

    private static func seconds(_ t: CMTime) -> Double { CMTimeGetSeconds(t) }

    private static func expText(_ s: Double) -> String {
        if s >= 0.5 { return String(format: "%.3f s", s) }
        if s > 0 { return String(format: "1/%.0f s (%.6f s)", 1.0 / s, s) }
        return "0"
    }

    private static func machine() -> String {
        var u = utsname()
        uname(&u)
        let size = MemoryLayout.size(ofValue: u.machine)
        return withUnsafePointer(to: &u.machine) { p in
            p.withMemoryRebound(to: CChar.self, capacity: size) { String(cString: $0) }
        }
    }

    private static func stabilizationModes(_ f: AVCaptureDevice.Format) -> String {
        var modes: [(AVCaptureVideoStabilizationMode, String)] = [
            (.off, "off"), (.standard, "standard"), (.cinematic, "cinematic"), (.cinematicExtended, "cinematicExtended"),
        ]
        if #available(iOS 17.0, *) { modes.append((.previewOptimized, "previewOptimized")) }
        if #available(iOS 18.0, *) { modes.append((.cinematicExtendedEnhanced, "cinematicExtendedEnhanced")) }
        let names = modes.filter { f.isVideoStabilizationModeSupported($0.0) }.map { $0.1 }
        return names.isEmpty ? "none" : names.joined(separator: ", ")
    }

    private static func lensStatus(_ s: AVCaptureDevice.LensStabilizationStatus) -> String {
        switch s {
        case .unsupported: return "unsupported"
        case .off: return "off"
        case .active: return "active"
        case .outOfRange: return "outOfRange"
        case .unavailable: return "unavailable"
        @unknown default: return "unknown(\(s.rawValue))"
        }
    }

    private func rawFormatsText() -> String {
        let types = photoOutput.availableRawPhotoPixelFormatTypes
        if types.isEmpty { return "none" }
        return types.map { t -> String in
            var kind = ""
            if #available(iOS 14.3, *) {
                if AVCapturePhotoOutput.isBayerRAWPixelFormat(t) { kind = " Bayer" }
                if AVCapturePhotoOutput.isAppleProRAWPixelFormat(t) { kind = " ProRAW" }
            }
            return Self.fourCC(t) + kind
        }.joined(separator: ", ")
    }

    // MARK: - session helpers (camera queue)

    /// Puts `device` on the session as its only video input. false (reason in the report) when it cannot.
    private func use(_ device: AVCaptureDevice) -> Bool {
        session.beginConfiguration()
        for i in session.inputs { session.removeInput(i) }
        guard let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input) else {
            session.commitConfiguration()
            return false
        }
        session.addInput(input)
        session.commitConfiguration()
        return true
    }

    private func restoreOriginal() {
        session.beginConfiguration()
        for i in session.inputs { session.removeInput(i) }
        if let o = originalInput, session.canAddInput(o) { session.addInput(o) }
        if session.canSetSessionPreset(.photo) { session.sessionPreset = .photo }
        session.commitConfiguration()
    }

    private func setFormat(_ device: AVCaptureDevice, _ f: AVCaptureDevice.Format) -> Bool {
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        guard (try? device.lockForConfiguration()) != nil else { return false }
        device.activeFormat = f
        device.unlockForConfiguration()
        return true
    }

    // MARK: - run

    /// Blocking (camera queue). Returns the status line for Settings.
    func run(motion: MotionInfo) -> String {
        let started = Date()
        let df = DateFormatter()
        df.locale = Locale(identifier: "en_US_POSIX")
        df.dateFormat = "yyyyMMdd-HHmmss"
        let stamp = df.string(from: started)
        let info = Bundle.main.infoDictionary ?? [:]
        line("FuzeFrame Camera Capability Probe")
        line("date: \(started)")
        line()
        line("== 1. Device")
        line("model identifier: \(Self.machine()) (\(UIDevice.current.model))")
        line("system: \(UIDevice.current.systemName) \(UIDevice.current.systemVersion)")
        line("app: \(info["CFBundleShortVersionString"] as? String ?? "?") (build \(info["CFBundleVersion"] as? String ?? "?"))")
        line()

        let appDevice = originalInput?.device
        let appFormat = appDevice?.activeFormat
        line("app camera: \(appDevice?.localizedName ?? "none") (\(appDevice?.deviceType.rawValue ?? "-")), session preset \(session.sessionPreset.rawValue)")
        line()

        // ---- 2. back cameras and their formats
        var types: [AVCaptureDevice.DeviceType] = [.builtInWideAngleCamera, .builtInUltraWideCamera, .builtInTelephotoCamera,
                                                   .builtInDualCamera, .builtInDualWideCamera, .builtInTripleCamera]
        if #available(iOS 15.4, *) { types.append(.builtInLiDARDepthCamera) }
        let devices = AVCaptureDevice.DiscoverySession(deviceTypes: types, mediaType: .video, position: .back).devices
        line("== 2. Back cameras (\(devices.count))")
        for d in devices {
            line()
            var head = "-- \(d.localizedName) [\(d.deviceType.rawValue)] id \(d.uniqueID)"
            if d.isVirtualDevice {
                head += ", virtual of: " + d.constituentDevices.map { $0.deviceType.rawValue }.joined(separator: " + ")
            }
            line(head)
            line(String(format: "   lens aperture f/%.2f, %d formats", d.lensAperture, d.formats.count))
            let original = d.activeFormat
            let onSession = use(d)
            if !onSession { line("   (cannot be put on the session: RAW / bracket values below are not available)") }
            for (i, f) in d.formats.enumerated() {
                let dims = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
                let sub = CMFormatDescriptionGetMediaSubType(f.formatDescription)
                var s = "   [\(i)] \(dims.width)x\(dims.height) \(Self.fourCC(sub))"
                if let r = f.videoSupportedFrameRateRanges.first {
                    s += String(format: " %.0f-%.0f fps", r.minFrameRate, r.maxFrameRate)
                }
                if #available(iOS 16.0, *) {
                    s += " | max photo " + f.supportedMaxPhotoDimensions.map { "\($0.width)x\($0.height)" }.joined(separator: ", ")
                }
                s += " | exposure " + Self.expText(Self.seconds(f.minExposureDuration)) + " .. " +
                     Self.expText(Self.seconds(f.maxExposureDuration))
                s += String(format: " | ISO %.0f..%.0f", f.minISO, f.maxISO)
                s += " | highest photo quality " + (f.isHighestPhotoQualitySupported ? "yes" : "no")
                s += " | stabilization: " + Self.stabilizationModes(f)
                if onSession {
                    if setFormat(d, f) {
                        s += " | RAW: " + rawFormatsText()
                        s += " | max bracket \(photoOutput.maxBracketedCapturePhotoCount)"
                        s += " | OIS in brackets " + (photoOutput.isLensStabilizationDuringBracketedCaptureSupported ? "yes" : "no")
                        s += " | ProRAW " + (photoOutput.isAppleProRAWSupported ? "yes" : "no")
                    } else {
                        s += " | (format could not be activated)"
                    }
                }
                if d.uniqueID == appDevice?.uniqueID && f == appFormat { s += "   <== the app's RAW bursts (.photo preset)" }
                line(s)
            }
            if onSession { _ = setFormat(d, original) }
        }
        restoreOriginal()
        line()

        // ---- 3. the photo output with the app's own camera and format
        line("== 3. Photo output (app camera, .photo preset)")
        line("maxBracketedCapturePhotoCount: \(photoOutput.maxBracketedCapturePhotoCount)")
        line("isLensStabilizationDuringBracketedCaptureSupported: \(photoOutput.isLensStabilizationDuringBracketedCaptureSupported)")
        line("isAppleProRAWSupported: \(photoOutput.isAppleProRAWSupported), isAppleProRAWEnabled: \(photoOutput.isAppleProRAWEnabled)")
        line("availableRawPhotoPixelFormatTypes: \(rawFormatsText())")
        line("maxPhotoQualityPrioritization: \(photoOutput.maxPhotoQualityPrioritization.rawValue)")
        if #available(iOS 16.0, *) {
            line("maxPhotoDimensions: \(photoOutput.maxPhotoDimensions.width)x\(photoOutput.maxPhotoDimensions.height)")
        }
        line()

        // ---- 4. timing test on the wide camera
        line("== 4. Timing test (wide camera, the app's bracketed RAW path)")
        timingTest()
        restoreOriginal()
        line()

        // ---- 5. motion
        line("== 5. Device motion (CoreMotion)")
        line("deviceMotion available: \(motion.deviceMotionAvailable), active: \(motion.deviceMotionActive), gyro available: \(motion.gyroAvailable)")
        line(String(format: "requested update interval: %.4f s (%.0f Hz)", motion.requestedIntervalSeconds,
                    motion.requestedIntervalSeconds > 0 ? 1.0 / motion.requestedIntervalSeconds : 0))
        if let hz = motion.measuredRateHz {
            line(String(format: "measured rate: %.1f Hz over %d buffered samples", hz, motion.bufferedSamples))
        } else {
            line("measured rate: no samples")
        }
        if let w = motion.meanAngularSpeed {
            line(String(format: "mean angular speed (last 1 s, 50 ms bins): %.5f rad/s (GCam tripod threshold 0.0025)", w))
        }
        line()
        line(String(format: "probe time: %.1f s", Date().timeIntervalSince(started)))

        // ---- write Documents/CameraProbe/probe-<stamp>.txt
        let name = "probe-\(stamp).txt"
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return "Probe finished, but Documents is not available"
        }
        let dir = docs.appendingPathComponent("CameraProbe", isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try report.write(to: dir.appendingPathComponent(name), atomically: true, encoding: .utf8)
        } catch {
            return "Could not write \(name): \(error.localizedDescription)"
        }
        return "Saved \(name)"
    }

    // MARK: - timing test

    private func timingTest() {
        guard let wide = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            line("no wide camera")
            return
        }
        guard use(wide) else {
            line("the wide camera cannot be put on the session")
            return
        }
        if session.canSetSessionPreset(.photo) {
            session.beginConfiguration()
            session.sessionPreset = .photo
            session.commitConfiguration()
        }
        guard let raw = photoOutput.availableRawPhotoPixelFormatTypes.first(where: { t in
            if #available(iOS 14.3, *) { return AVCapturePhotoOutput.isBayerRAWPixelFormat(t) }
            return true
        }) ?? rawFormat else {
            line("no RAW pixel format on the wide camera")
            return
        }
        let fmt = wide.activeFormat
        let maxN = photoOutput.maxBracketedCapturePhotoCount
        let n = max(1, min(8, maxN))
        let oisSupported = photoOutput.isLensStabilizationDuringBracketedCaptureSupported
        let minE = Self.seconds(fmt.minExposureDuration), maxE = Self.seconds(fmt.maxExposureDuration)
        line("RAW format \(Self.fourCC(raw)), \(n) frames per bracket (maxBracketedCapturePhotoCount \(maxN)), " +
             "OIS in brackets supported: \(oisSupported), exposure \(Self.expText(minE)) .. \(Self.expText(maxE)), " +
             String(format: "ISO %.0f..%.0f", fmt.minISO, fmt.maxISO))
        for exposure in [1.0, 1.0 / 15.0] {
            for isoWanted in [Float(100), fmt.maxISO] {
                for ois in [true, false] {
                    let e = min(max(exposure, minE), maxE)
                    let iso = min(max(isoWanted, fmt.minISO), fmt.maxISO)
                    line()
                    line("-- \(Self.expText(e)) at ISO \(Int(iso)), lens stabilisation \(ois ? "ON" : "OFF")" +
                         (ois && !oisSupported ? " (requested, not supported: off)" : "") +
                         (e != exposure ? " (exposure clamped from \(Self.expText(exposure)))" : ""))
                    runBracket(raw: raw, n: n, exposure: e, iso: iso, ois: ois && oisSupported)
                }
            }
        }
    }

    private func runBracket(raw: OSType, n: Int, exposure: Double, iso: Float, ois: Bool) {
        let items: [AVCaptureBracketedStillImageSettings] = (0..<n).map { _ in
            AVCaptureManualExposureBracketedStillImageSettings.manualExposureSettings(
                exposureDuration: CMTime(seconds: exposure, preferredTimescale: 1_000_000_000), iso: iso)
        }
        // CameraModel.captureNextRaw's bracket (OIS During Burst / Night Sight): the same settings
        let bracket = AVCapturePhotoBracketSettings(rawPixelFormatType: raw, processedFormat: nil, bracketedSettings: items)
        bracket.isLensStabilizationEnabled = ois
        bracket.flashMode = .off
        bracket.photoQualityPrioritization = .speed
        bracket.isAutoStillImageStabilizationEnabled = false
        configure(bracket)
        lock.lock()
        records = []
        captureError = ""
        captureEnd = 0
        lock.unlock()
        done = DispatchSemaphore(value: 0)
        captureT0 = CACurrentMediaTime()
        photoOutput.capturePhoto(with: bracket, delegate: self)
        let timeout = Double(n) * exposure * 4 + 15
        if done.wait(timeout: .now() + timeout) == .timedOut {
            line(String(format: "   TIMED OUT after %.0f s", timeout))
        }
        lock.lock()
        let recs = records
        let end = captureEnd
        let err = captureError
        lock.unlock()
        if !err.isEmpty { line("   error: \(err)") }
        var prevTs = 0.0, prevExp = 0.0
        for (k, r) in recs.enumerated() {
            var s = String(format: "   frame %d: arrival %.3f s, timestamp %.6f s, requested %@ ISO %.0f, applied (EXIF) %@ ISO %.0f, lens stabilisation %@%@",
                           k, r.arrival, r.timestamp, Self.expText(r.reqExposure), r.reqISO, Self.expText(r.exifExposure),
                           r.exifISO, r.lensStabilization, r.isRaw ? "" : ", NOT RAW")
            if k > 0 {
                let interval = r.timestamp - prevTs
                // gap = time between the previous exposure's end and this one's start, if the timestamps mark exposure
                // starts (or both ends) -- the report gives both numbers so it can be checked
                s += String(format: ", interval %.1f ms, gap %.1f ms", interval * 1000, (interval - prevExp) * 1000)
            }
            if !r.error.isEmpty { s += ", error \(r.error)" }
            line(s)
            prevTs = r.timestamp
            prevExp = r.exifExposure > 0 ? r.exifExposure : r.reqExposure
        }
        if recs.count >= 2 {
            let span = recs[recs.count - 1].timestamp - recs[0].timestamp
            line(String(format: "   sensor span first..last timestamp %.1f ms, mean interval %.1f ms", span * 1000,
                        span * 1000 / Double(recs.count - 1)))
        }
        line(String(format: "   total wall time (capturePhoto .. didFinishCapture): %.3f s, %d of %d frames", end, recs.count, n))
    }

    // MARK: AVCapturePhotoCaptureDelegate (only metadata is read; the photo is not kept)

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        var r = FrameRecord()
        r.arrival = CACurrentMediaTime() - captureT0
        r.timestamp = CMTimeGetSeconds(photo.timestamp)
        r.isRaw = photo.isRawPhoto
        r.lensStabilization = Self.lensStatus(photo.lensStabilizationStatus)
        if let m = photo.bracketSettings as? AVCaptureManualExposureBracketedStillImageSettings {
            r.reqExposure = CMTimeGetSeconds(m.exposureDuration)
            r.reqISO = m.iso
        }
        let exif = (photo.metadata[kCGImagePropertyExifDictionary as String] as? [String: Any])
            ?? (photo.metadata["{Exif}"] as? [String: Any]) ?? [:]
        if let e = exif[kCGImagePropertyExifExposureTime as String] as? NSNumber { r.exifExposure = e.doubleValue }
        if let isos = exif[kCGImagePropertyExifISOSpeedRatings as String] as? [NSNumber], let i = isos.first {
            r.exifISO = i.doubleValue
        }
        if let error = error { r.error = error.localizedDescription }
        lock.lock()
        records.append(r)
        lock.unlock()
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishCaptureFor resolvedSettings: AVCaptureResolvedPhotoSettings,
                     error: Error?) {
        lock.lock()
        captureEnd = CACurrentMediaTime() - captureT0
        if let error = error { captureError = error.localizedDescription }
        lock.unlock()
        done.signal()
    }
}
