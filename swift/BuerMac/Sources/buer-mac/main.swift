// buer-mac: the macOS bridge for Buer. Every command prints one JSON object on stdout.
// GUI: windows, accessibility elements, screenshots with marks, mouse/keyboard input, OCR.
// Audio: microphone recording with voice-activity detection, and playback.
import AppKit
import ApplicationServices
import AVFoundation
import Foundation
import Vision

struct Failure: Error { let message: String }

// MARK: own permission identity

/// macOS charges privacy permissions (Screen Recording, Accessibility, Microphone) to the
/// "responsible" app: the terminal when Buer runs in one, nothing usable under launchd. So the
/// helper re-runs itself with that responsibility disclaimed, and the permissions belong to
/// Buer.app wherever Buer runs: one grant covers the terminal, the daemon, cron and Discord.
/// BUER_MAC_INHERIT=1 keeps the old behaviour (permissions of the calling app).
func disclaimResponsibility() {
    let env = ProcessInfo.processInfo.environment
    if env["BUER_MAC_DISCLAIMED"] != nil {
        // The parent is only a relay: if it is killed (Ctrl+C in Buer), stop too.
        let parent = getppid()
        Thread.detachNewThread { while true { usleep(200_000); if getppid() != parent { exit(130) } } }
        return
    }
    // Only the installed Buer.app has an identity to give permissions to (and the Info.plist
    // with the reasons macOS shows); a bare development build keeps the caller's permissions.
    if env["BUER_MAC_INHERIT"] == "1" || appBundle() == nil { return }
    guard let sym = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "responsibility_spawnattrs_setdisclaim") else { return }
    typealias SetDisclaim = @convention(c) (UnsafeMutablePointer<posix_spawnattr_t?>, Int32) -> Int32
    let setDisclaim = unsafeBitCast(sym, to: SetDisclaim.self)
    var attr: posix_spawnattr_t? = nil
    guard posix_spawnattr_init(&attr) == 0 else { return }
    defer { posix_spawnattr_destroy(&attr) }
    guard setDisclaim(&attr, 1) == 0 else { return }
    let exe = executablePath()
    var childEnv = env
    childEnv["BUER_MAC_DISCLAIMED"] = "1"
    let argv: [UnsafeMutablePointer<CChar>?] = ([exe] + Array(CommandLine.arguments.dropFirst())).map { strdup($0) } + [nil]
    let envp: [UnsafeMutablePointer<CChar>?] = childEnv.map { strdup("\($0.key)=\($0.value)") } + [nil]
    var pid: pid_t = 0
    let rc = posix_spawn(&pid, exe, nil, &attr, argv, envp)
    argv.forEach { free($0) }
    envp.forEach { free($0) }
    guard rc == 0 else { return }  // run in this process instead
    var status: Int32 = 0
    while waitpid(pid, &status, 0) < 0 && errno == EINTR {}
    exit(status & 0x7f == 0 ? (status >> 8) & 0xff : 128 + (status & 0x7f))
}

func executablePath() -> String {
    (Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0])).resolvingSymlinksInPath().path
}

/// The Buer.app this helper runs from (…/Buer.app/Contents/MacOS/buer-mac), if any.
func appBundle() -> String? {
    let app = URL(fileURLWithPath: executablePath()).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    return app.pathExtension == "app" ? app.path : nil
}

func micStatus() -> String {
    switch AVCaptureDevice.authorizationStatus(for: .audio) {
    case .authorized: return "authorized"
    case .denied: return "denied"
    case .restricted: return "restricted"
    default: return "not_determined"
    }
}

func emit(_ obj: Any) {
    let data = (try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])) ?? Data("{}".utf8)
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write(Data("\n".utf8))
}

var args = Array(CommandLine.arguments.dropFirst())
func opt(_ name: String) -> String? {
    guard let i = args.firstIndex(of: "--\(name)"), i + 1 < args.count else { return nil }
    return args[i + 1]
}
func flag(_ name: String) -> Bool { args.contains("--\(name)") }
func num(_ name: String) -> Double? { opt(name).flatMap(Double.init) }
func need(_ name: String) throws -> String {
    guard let v = opt(name) else { throw Failure(message: "missing --\(name)") }
    return v
}

// MARK: windows and apps

func windowList() -> [[String: Any]] {
    guard let info = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else { return [] }
    return info.compactMap { w in
        guard (w[kCGWindowLayer as String] as? Int) == 0,
              let b = w[kCGWindowBounds as String] as? [String: Double],
              let pid = w[kCGWindowOwnerPID as String] as? Int32 else { return nil }
        let width = b["Width"] ?? 0, height = b["Height"] ?? 0
        guard width > 60, height > 40 else { return nil }
        return ["id": w[kCGWindowNumber as String] as? Int ?? 0, "pid": pid,
                "app": w[kCGWindowOwnerName as String] as? String ?? "",
                "title": w[kCGWindowName as String] as? String ?? "",
                "x": b["X"] ?? 0, "y": b["Y"] ?? 0, "w": width, "h": height]
    }
}

func findApp(_ name: String) -> NSRunningApplication? {
    let apps = NSWorkspace.shared.runningApplications.filter { $0.activationPolicy == .regular }
    if let pid = Int32(name) { return NSRunningApplication(processIdentifier: pid) }
    return apps.first { $0.localizedName?.caseInsensitiveCompare(name) == .orderedSame }
        ?? apps.first { $0.bundleIdentifier?.caseInsensitiveCompare(name) == .orderedSame }
        ?? apps.first { ($0.localizedName ?? "").localizedCaseInsensitiveContains(name) }
}

func activate(pid: Int32) {
    guard NSWorkspace.shared.frontmostApplication?.processIdentifier != pid, let app = NSRunningApplication(processIdentifier: pid) else { return }
    app.activate(options: [.activateAllWindows])
    for _ in 0..<40 where NSWorkspace.shared.frontmostApplication?.processIdentifier != pid {
        usleep(25_000)
    }
    usleep(150_000) // let the window finish becoming key before input arrives
}

// MARK: accessibility

func attr(_ el: AXUIElement, _ name: String) -> AnyObject? {
    var v: AnyObject?
    return AXUIElementCopyAttributeValue(el, name as CFString, &v) == .success ? v : nil
}

func frame(_ el: AXUIElement) -> CGRect? {
    guard let p = attr(el, kAXPositionAttribute), let s = attr(el, kAXSizeAttribute) else { return nil }
    var pt = CGPoint.zero, sz = CGSize.zero
    AXValueGetValue(p as! AXValue, .cgPoint, &pt)
    AXValueGetValue(s as! AXValue, .cgSize, &sz)
    return CGRect(origin: pt, size: sz)
}

func actions(_ el: AXUIElement) -> [String] {
    var names: CFArray?
    guard AXUIElementCopyActionNames(el, &names) == .success, let list = names as? [String] else { return [] }
    return list
}

let interactiveRoles: Set<String> = ["AXButton", "AXCheckBox", "AXRadioButton", "AXTextField", "AXTextArea", "AXComboBox",
    "AXPopUpButton", "AXMenuButton", "AXLink", "AXMenuItem", "AXMenuBarItem", "AXTab", "AXSlider", "AXIncrementor",
    "AXDisclosureTriangle", "AXCell", "AXRow", "AXSearchField", "AXSecureTextField", "AXSwitch", "AXToggle", "AXColorWell", "AXDateField"]

func collect(_ root: AXUIElement, bounds: CGRect?, limit: Int, deadline: Date) -> [[String: Any]] {
    var out: [[String: Any]] = []
    var queue: [(AXUIElement, Int)] = [(root, 0)]
    var visited = 0
    while !queue.isEmpty && out.count < limit && visited < 6000 && Date() < deadline {
        let (el, depth) = queue.removeFirst()
        visited += 1
        let role = attr(el, kAXRoleAttribute) as? String ?? ""
        let title = (attr(el, kAXTitleAttribute) as? String) ?? ""
        let desc = (attr(el, kAXDescriptionAttribute) as? String) ?? ""
        var value = ""
        if let v = attr(el, kAXValueAttribute) { value = (v as? String) ?? ((v as? NSNumber)?.stringValue ?? "") }
        let help = (attr(el, kAXHelpAttribute) as? String) ?? ""
        let placeholder = (attr(el, kAXPlaceholderValueAttribute) as? String) ?? ""
        if let f = frame(el), f.width >= 4, f.height >= 4, bounds.map({ $0.intersects(f) }) ?? true {
            let label = [title, desc, placeholder, help].first { !$0.isEmpty } ?? ""
            let isText = role == "AXStaticText" && !value.isEmpty
            if interactiveRoles.contains(role) || isText || (!label.isEmpty && actions(el).contains("AXPress")) {
                out.append(["role": role, "label": String(label.prefix(120)), "value": String(value.prefix(200)),
                            "enabled": (attr(el, kAXEnabledAttribute) as? Bool) ?? true,
                            "focused": (attr(el, kAXFocusedAttribute) as? Bool) ?? false,
                            "x": f.minX, "y": f.minY, "w": f.width, "h": f.height])
            }
        }
        if depth < 40, let kids = attr(el, kAXChildrenAttribute) as? [AXUIElement] {
            queue.append(contentsOf: kids.map { ($0, depth + 1) })
        }
    }
    return out
}

// MARK: input

func mouse(_ type: CGEventType, _ p: CGPoint, _ button: CGMouseButton, clicks: Int = 1) {
    let e = CGEvent(mouseEventSource: CGEventSource(stateID: .hidSystemState), mouseType: type, mouseCursorPosition: p, mouseButton: button)
    e?.setIntegerValueField(.mouseEventClickState, value: Int64(clicks))
    e?.post(tap: .cghidEventTap)
}

func click(_ p: CGPoint, right: Bool, count: Int) {
    let (down, up, b): (CGEventType, CGEventType, CGMouseButton) = right ? (.rightMouseDown, .rightMouseUp, .right) : (.leftMouseDown, .leftMouseUp, .left)
    mouse(.mouseMoved, p, b)
    usleep(30_000)
    for i in 1...max(count, 1) {
        mouse(down, p, b, clicks: i)
        usleep(20_000)
        mouse(up, p, b, clicks: i)
        usleep(40_000)
    }
}

let keyCodes: [String: CGKeyCode] = [
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11, "q": 12, "w": 13, "e": 14, "r": 15,
    "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28, "0": 29,
    "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43, "/": 44,
    "n": 45, "m": 46, ".": 47, "`": 50, "return": 36, "enter": 36, "tab": 48, "space": 49, "delete": 51, "backspace": 51,
    "escape": 53, "esc": 53, "forwarddelete": 117, "home": 115, "end": 119, "pageup": 116, "pagedown": 121,
    "left": 123, "right": 124, "down": 125, "up": 126, "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97,
    "f7": 98, "f8": 100, "f9": 101, "f10": 109, "f11": 103, "f12": 111]

func pressKey(_ combo: String) throws {
    var flags: CGEventFlags = []
    var key: CGKeyCode?
    for raw in combo.lowercased().split(separator: "+").map({ $0.trimmingCharacters(in: .whitespaces) }) {
        switch raw {
        case "cmd", "command", "meta", "super": flags.insert(.maskCommand)
        case "shift": flags.insert(.maskShift)
        case "alt", "option", "opt": flags.insert(.maskAlternate)
        case "ctrl", "control": flags.insert(.maskControl)
        case "fn": flags.insert(.maskSecondaryFn)
        default:
            let name = raw.replacingOccurrences(of: "arrow", with: "")
            guard let k = keyCodes[name] else { throw Failure(message: "unknown key \(raw) in \(combo)") }
            key = k
        }
    }
    guard let k = key else { throw Failure(message: "no key in \(combo)") }
    let src = CGEventSource(stateID: .hidSystemState)
    let down = CGEvent(keyboardEventSource: src, virtualKey: k, keyDown: true)
    let up = CGEvent(keyboardEventSource: src, virtualKey: k, keyDown: false)
    down?.flags = flags
    up?.flags = flags
    down?.post(tap: .cghidEventTap)
    usleep(15_000)
    up?.post(tap: .cghidEventTap)
}

func typeText(_ text: String) {
    let src = CGEventSource(stateID: .hidSystemState)
    for chunk in Array(text.utf16).chunked(16) {
        let down = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: true)
        let up = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: false)
        chunk.withUnsafeBufferPointer { b in
            down?.keyboardSetUnicodeString(stringLength: b.count, unicodeString: b.baseAddress)
            up?.keyboardSetUnicodeString(stringLength: b.count, unicodeString: b.baseAddress)
        }
        down?.post(tap: .cghidEventTap)
        up?.post(tap: .cghidEventTap)
        usleep(12_000)
    }
}

extension Array {
    func chunked(_ n: Int) -> [[Element]] { stride(from: 0, to: count, by: n).map { Array(self[$0..<Swift.min($0 + n, count)]) } }
}

// MARK: images

func loadImage(_ path: String) throws -> CGImage {
    guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil), let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        throw Failure(message: "cannot read image \(path)")
    }
    return img
}

func savePNG(_ img: CGImage, _ path: String) throws {
    guard let dst = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, "public.png" as CFString, 1, nil) else { throw Failure(message: "cannot write \(path)") }
    CGImageDestinationAddImage(dst, img, nil)
    guard CGImageDestinationFinalize(dst) else { throw Failure(message: "cannot write \(path)") }
}

func resized(_ img: CGImage, maxSide: Int) -> CGImage {
    let scale = min(1.0, Double(maxSide) / Double(max(img.width, img.height)))
    if scale >= 1.0 { return img }
    let w = Int(Double(img.width) * scale), h = Int(Double(img.height) * scale)
    guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return img }
    ctx.interpolationQuality = .high
    ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
    return ctx.makeImage() ?? img
}

/// Draw numbered boxes (image pixel coordinates, origin top-left).
func drawMarks(_ img: CGImage, _ boxes: [[String: Double]]) -> CGImage {
    let w = img.width, h = img.height
    guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return img }
    ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
    let ns = NSGraphicsContext(cgContext: ctx, flipped: false)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = ns
    let palette: [NSColor] = [.systemRed, .systemBlue, .systemGreen, .systemOrange, .systemPurple, .systemPink, .systemTeal]
    for (i, b) in boxes.enumerated() {
        let color = palette[i % palette.count]
        let r = CGRect(x: b["x"] ?? 0, y: Double(h) - (b["y"] ?? 0) - (b["h"] ?? 0), width: b["w"] ?? 0, height: b["h"] ?? 0)
        ctx.setStrokeColor(color.cgColor)
        ctx.setLineWidth(2)
        ctx.stroke(r)
        let label = NSAttributedString(string: "\(Int(b["n"] ?? Double(i + 1)))", attributes: [.font: NSFont.boldSystemFont(ofSize: 13), .foregroundColor: NSColor.white])
        let size = label.size()
        let tag = CGRect(x: r.minX, y: min(r.maxY, Double(h) - size.height - 2), width: size.width + 6, height: size.height + 2)
        ctx.setFillColor(color.cgColor)
        ctx.fill(tag)
        label.draw(at: CGPoint(x: tag.minX + 3, y: tag.minY + 1))
    }
    NSGraphicsContext.restoreGraphicsState()
    return ctx.makeImage() ?? img
}

func capture(windowID: Int?, out: String) throws {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
    p.arguments = ["-x", "-t", "png"] + (windowID.map { ["-o", "-l", String($0)] } ?? ["-m"]) + [out]
    try p.run()
    p.waitUntilExit()
    guard p.terminationStatus == 0, FileManager.default.fileExists(atPath: out) else {
        throw Failure(message: "screen capture failed: Buer has no Screen Recording permission (run `buer setup`)")
    }
}

func ocr(_ img: CGImage) throws -> [[String: Any]] {
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.recognitionLanguages = ["ko-KR", "en-US", "ja-JP"]
    req.usesLanguageCorrection = true
    try VNImageRequestHandler(cgImage: img).perform([req])
    let w = Double(img.width), h = Double(img.height)
    return (req.results ?? []).compactMap { r in
        guard let c = r.topCandidates(1).first else { return nil }
        let b = r.boundingBox
        return ["text": c.string, "conf": Double(c.confidence), "x": b.minX * w, "y": (1 - b.maxY) * h, "w": b.width * w, "h": b.height * h]
    }
}

// MARK: audio

func writeWav16(_ samples: [Float], rate: Int, path: String) throws {
    var d = Data()
    func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
    func u16(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
    d.append(contentsOf: Array("RIFF".utf8)); u32(UInt32(36 + samples.count * 2)); d.append(contentsOf: Array("WAVEfmt ".utf8))
    u32(16); u16(1); u16(1); u32(UInt32(rate)); u32(UInt32(rate * 2)); u16(2); u16(16)
    d.append(contentsOf: Array("data".utf8)); u32(UInt32(samples.count * 2))
    for s in samples { u16(UInt16(bitPattern: Int16(max(-1, min(1, s)) * 32767))) }
    try d.write(to: URL(fileURLWithPath: path))
}

/// Record from the default microphone until speech is followed by silence (or the limit).
func record(out: String, maxSeconds: Double, silence: Double, threshold: Float, waitSeconds: Double) throws -> [String: Any] {
    let status = AVCaptureDevice.authorizationStatus(for: .audio)
    if status == .notDetermined {
        let sem = DispatchSemaphore(value: 0)
        AVCaptureDevice.requestAccess(for: .audio) { _ in sem.signal() }
        sem.wait()
    }
    guard AVCaptureDevice.authorizationStatus(for: .audio) == .authorized else {
        throw Failure(message: "microphone access denied: Buer has no Microphone permission (run `buer setup`)")
    }
    let engine = AVAudioEngine()
    let input = engine.inputNode
    let fmt = input.outputFormat(forBus: 0)
    guard let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false),
          let conv = AVAudioConverter(from: fmt, to: target) else { throw Failure(message: "audio format unsupported") }
    var samples: [Float] = []
    let lock = NSLock()
    input.installTap(onBus: 0, bufferSize: 2048, format: fmt) { buf, _ in
        let cap = AVAudioFrameCount(Double(buf.frameLength) * 16000 / fmt.sampleRate) + 32
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: cap) else { return }
        var fed = false
        conv.convert(to: outBuf, error: nil) { _, st in
            if fed { st.pointee = .noDataNow; return nil }
            fed = true; st.pointee = .haveData; return buf
        }
        if let ch = outBuf.floatChannelData?[0] {
            lock.lock(); samples.append(contentsOf: UnsafeBufferPointer(start: ch, count: Int(outBuf.frameLength))); lock.unlock()
        }
    }
    try engine.start()
    let start = Date()
    var spoke = false, lastVoice = Date(), endReason = "limit"
    while Date().timeIntervalSince(start) < maxSeconds {
        usleep(50_000)
        lock.lock()
        let tail = samples.suffix(1600)
        lock.unlock()
        let rms = tail.isEmpty ? 0 : sqrt(tail.reduce(0) { $0 + $1 * $1 } / Float(tail.count))
        if rms > threshold { spoke = true; lastVoice = Date() }
        if spoke && Date().timeIntervalSince(lastVoice) > silence { endReason = "silence"; break }
        if !spoke && Date().timeIntervalSince(start) > waitSeconds { endReason = "no-speech"; break }
    }
    input.removeTap(onBus: 0)
    engine.stop()
    lock.lock(); let all = samples; lock.unlock()
    try writeWav16(all, rate: 16000, path: out)
    return ["path": out, "seconds": Double(all.count) / 16000, "speech": spoke, "end": endReason]
}

final class PlayDelegate: NSObject, AVAudioPlayerDelegate {
    let done = DispatchSemaphore(value: 0)
    func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) { done.signal() }
}

// MARK: commands

func run() throws {
    guard let cmd = args.first else { throw Failure(message: "usage: buer-mac <command> [--options]") }
    switch cmd {
    case "permissions":
        emit(["screen_recording": CGPreflightScreenCaptureAccess(), "accessibility": AXIsProcessTrusted(), "microphone": micStatus(),
              "own_identity": ProcessInfo.processInfo.environment["BUER_MAC_DISCLAIMED"] != nil,
              "app": appBundle() ?? "", "executable": executablePath()])
    case "request":
        // Ask macOS for one permission: it adds Buer to the list in System Settings (and for the
        // microphone shows its dialog). The user decides there; nothing here answers for them.
        switch try need("kind") {
        case "screen": emit(["kind": "screen", "granted": CGRequestScreenCaptureAccess()])
        case "accessibility":
            emit(["kind": "accessibility", "granted": AXIsProcessTrustedWithOptions([kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary)])
        case "microphone":
            if AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined {
                let sem = DispatchSemaphore(value: 0)
                AVCaptureDevice.requestAccess(for: .audio) { _ in sem.signal() }
                _ = sem.wait(timeout: .now() + 300)
            }
            emit(["kind": "microphone", "status": micStatus()])
        case let k: throw Failure(message: "unknown permission \(k) (screen, accessibility, microphone)")
        }
    case "request-permissions":
        CGRequestScreenCaptureAccess()
        _ = AXIsProcessTrustedWithOptions([kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary)
        emit(["ok": true])
    case "windows":
        var list = windowList()
        if let app = opt("app") { list = list.filter { ($0["app"] as? String ?? "").localizedCaseInsensitiveContains(app) } }
        emit(["windows": list, "frontmost": NSWorkspace.shared.frontmostApplication?.localizedName ?? ""])
    case "activate":
        guard let app = findApp(try need("app")) else { throw Failure(message: "app not running") }
        activate(pid: app.processIdentifier)
        emit(["ok": true, "pid": app.processIdentifier, "app": app.localizedName ?? ""])
    case "elements":
        guard AXIsProcessTrusted() else { throw Failure(message: "Buer has no Accessibility permission (run `buer setup`)") }
        let pid = Int32(try need("pid")) ?? 0
        let bounds = num("x").map { CGRect(x: $0, y: num("y") ?? 0, width: num("w") ?? 1e5, height: num("h") ?? 1e5) }
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, 1.0)
        let roots = (attr(app, kAXWindowsAttribute) as? [AXUIElement] ?? []) + [attr(app, kAXMenuBarAttribute)].compactMap { $0 as! AXUIElement? }
        var els: [[String: Any]] = []
        let deadline = Date().addingTimeInterval(num("timeout") ?? 2.5)
        for r in roots where els.count < Int(num("max") ?? 250) {
            if let f = frame(r), let b = bounds, !b.intersects(f), (attr(r, kAXRoleAttribute) as? String) != "AXMenuBar" { continue }
            els += collect(r, bounds: (attr(r, kAXRoleAttribute) as? String) == "AXMenuBar" ? nil : bounds, limit: Int(num("max") ?? 250) - els.count, deadline: deadline)
        }
        emit(["elements": els])
    case "capture":
        let out = try need("out")
        let wid = opt("window").flatMap(Int.init)
        let raw = out + ".raw.png"
        try capture(windowID: wid, out: raw)
        defer { try? FileManager.default.removeItem(atPath: raw) }
        let img = try loadImage(raw)
        let small = resized(img, maxSide: Int(num("max") ?? 1600))
        try savePNG(small, out)
        emit(["path": out, "width": small.width, "height": small.height, "raw_width": img.width, "raw_height": img.height])
    case "mark":
        let img = try loadImage(try need("in"))
        let boxes = (try JSONSerialization.jsonObject(with: Data(try need("boxes").utf8)) as? [[String: Double]]) ?? []
        try savePNG(drawMarks(img, boxes), try need("out"))
        emit(["ok": true, "marks": boxes.count])
    case "click":
        let p = CGPoint(x: num("x") ?? 0, y: num("y") ?? 0)
        if let pid = opt("pid").flatMap(Int32.init) { activate(pid: pid) }
        click(p, right: opt("button") == "right", count: Int(num("count") ?? 1))
        emit(["ok": true, "x": p.x, "y": p.y])
    case "press":
        // AX press at a screen point; falls back to a mouse click
        let p = CGPoint(x: num("x") ?? 0, y: num("y") ?? 0)
        let pid = opt("pid").flatMap(Int32.init)
        if let pid { activate(pid: pid) }
        var how = "click"
        if AXIsProcessTrusted(), let pid {
            var el: AXUIElement?
            if AXUIElementCopyElementAtPosition(AXUIElementCreateApplication(pid), Float(p.x), Float(p.y), &el) == .success, let el,
               actions(el).contains(kAXPressAction as String), AXUIElementPerformAction(el, kAXPressAction as CFString) == .success {
                how = "ax-press"
            }
        }
        if how == "click" { click(p, right: false, count: 1) }
        emit(["ok": true, "method": how])
    case "value":
        // AX value of the element at a screen point (to confirm typed text)
        let pid = Int32(try need("pid")) ?? 0
        var el: AXUIElement?
        guard AXUIElementCopyElementAtPosition(AXUIElementCreateApplication(pid), Float(num("x") ?? 0), Float(num("y") ?? 0), &el) == .success, let el else {
            throw Failure(message: "no element at that point")
        }
        var v = ""
        if let x = attr(el, kAXValueAttribute) { v = (x as? String) ?? ((x as? NSNumber)?.stringValue ?? "") }
        emit(["value": v, "role": attr(el, kAXRoleAttribute) as? String ?? "", "focused": (attr(el, kAXFocusedAttribute) as? Bool) ?? false])
    case "type":
        if let pid = opt("pid").flatMap(Int32.init) { activate(pid: pid) }
        typeText(try need("text"))
        emit(["ok": true])
    case "key":
        if let pid = opt("pid").flatMap(Int32.init) { activate(pid: pid) }
        for combo in try need("combo").split(separator: " ") { try pressKey(String(combo)); usleep(60_000) }
        emit(["ok": true])
    case "scroll":
        let p = CGPoint(x: num("x") ?? 0, y: num("y") ?? 0)
        mouse(.mouseMoved, p, .left)
        let dy = Int32(num("dy") ?? -5)
        for _ in 0..<abs(dy) {
            CGEvent(scrollWheelEvent2Source: nil, units: .line, wheelCount: 1, wheel1: dy > 0 ? 3 : -3, wheel2: 0, wheel3: 0)?.post(tap: .cghidEventTap)
            usleep(15_000)
        }
        emit(["ok": true])
    case "ocr":
        emit(["lines": try ocr(try loadImage(try need("in")))])
    case "record":
        emit(try record(out: try need("out"), maxSeconds: num("max") ?? 20, silence: num("silence") ?? 1.0, threshold: Float(num("threshold") ?? 0.012), waitSeconds: num("wait") ?? 8))
    case "play":
        let player = try AVAudioPlayer(contentsOf: URL(fileURLWithPath: try need("in")))
        let d = PlayDelegate()
        player.delegate = d
        player.play()
        DispatchQueue.global().async { while player.isPlaying { usleep(50_000) }; d.done.signal() }
        _ = d.done.wait(timeout: .now() + player.duration + 2)
        emit(["ok": true, "seconds": player.duration])
    default:
        throw Failure(message: "unknown command \(cmd)")
    }
}

disclaimResponsibility()
do { try run() } catch let f as Failure {
    emit(["error": f.message]); exit(1)
} catch {
    emit(["error": "\(error)"]); exit(1)
}
