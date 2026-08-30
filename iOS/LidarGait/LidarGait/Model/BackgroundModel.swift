import Foundation
import simd

/// A depth photograph of the empty scene, captured before the subject steps
/// into frame, used to tell foreground from background during the walk.
///
/// **Why depth rather than motion.** A person who has stopped walking — a
/// Parkinson's patient in a freezing episode, which is the event the exam
/// most wants — is motionless but still physically standing in front of the
/// room. They break the depth reference just as clearly standing still as
/// walking. See [PoseValidator] for the longer argument.
///
/// The model stores a per-pixel reference distance and a per-pixel tolerance.
/// The tolerance matters: LiDAR noise grows with range and at glancing angles,
/// so a single global threshold is either too tight near the camera or too
/// loose across the room.
struct BackgroundModel {
    let width: Int
    let height: Int
    /// Median depth in millimetres per pixel. 0 means the LiDAR never got a
    /// usable reading there — an unknown, not a distance.
    var reference: [UInt16]
    /// Per-pixel spread in millimetres, from the same capture.
    var tolerance: [UInt16]
    /// Where the phone was standing when this was captured. If it moves, the
    /// reference stops describing what the camera is looking at.
    var cameraTransform: simd_float4x4
    var frameCount: Int

    /// Minimum how-much-nearer-than-background, in millimetres, before a
    /// pixel counts as foreground. Sits on top of the per-pixel tolerance so
    /// sensor noise alone can never look like a person.
    var minimumMargin: UInt16 = 120
    /// Multiplier on the measured per-pixel spread.
    var toleranceMultiplier: Float = 3.0

    /// True when this pixel is nearer than the empty scene was — i.e. some
    /// thing is standing in front of the room.
    ///
    /// Only *nearer* counts. A pixel reading further away than the reference
    /// means the LiDAR lost the surface it saw before, which is a dropout,
    /// not a subject.
    func isForeground(index: Int, depthMM: UInt16) -> Bool {
        guard index < reference.count, depthMM > 0 else { return false }
        let ref = reference[index]
        // Nothing was ever measured here, so there is no background to be in
        // front of. Treated as foreground: refusing to track a subject
        // standing against an unmeasured patch would be worse than the
        // occasional false accept.
        guard ref > 0 else { return true }

        let spread = index < tolerance.count ? Float(tolerance[index]) : 0
        let margin = Swift.max(Float(minimumMargin), spread * toleranceMultiplier)
        return Float(ref) - Float(depthMM) > margin
    }

    /// How far the phone has drifted from where the background was taken.
    func displacement(from transform: simd_float4x4) -> Float {
        let a = cameraTransform.columns.3
        let b = transform.columns.3
        return simd_length(SIMD3<Float>(a.x - b.x, a.y - b.y, a.z - b.z))
    }

    // MARK: - Persistence

    /// reference then tolerance, both UInt16, written flat. Stored alongside
    /// the bundle rather than folded into depth/ — the Stray-Scanner files
    /// stay byte-identical to what they would have been without any of this.
    func write(to url: URL) throws {
        var data = Data(capacity: reference.count * 4)
        reference.withUnsafeBufferPointer { data.append(Data(buffer: $0)) }
        tolerance.withUnsafeBufferPointer { data.append(Data(buffer: $0)) }
        try data.write(to: url, options: .atomic)
    }

    static func read(from url: URL, width: Int, height: Int,
                     cameraTransform: simd_float4x4, frameCount: Int) -> BackgroundModel? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        let pixels = width * height
        guard data.count >= pixels * 4 else { return nil }

        let values = data.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
        return BackgroundModel(width: width, height: height,
                               reference: Array(values[0..<pixels]),
                               tolerance: Array(values[pixels..<(pixels * 2)]),
                               cameraTransform: cameraTransform,
                               frameCount: frameCount)
    }
}

/// Accumulates frames of the empty scene into a BackgroundModel.
///
/// Uses a per-pixel median rather than a mean. LiDAR depth flickers to zero
/// or to a wild value on reflective and glancing surfaces, and a handful of
/// those would drag a mean far enough to punch a person-shaped hole in the
/// reference.
final class BackgroundAccumulator {
    let width: Int
    let height: Int
    /// Target sample count. About a second and a half at 30-60 fps — long
    /// enough to average out flicker, short enough that no one has to stand
    /// still holding a phone.
    let targetFrames: Int

    private var samples: [[UInt16]] = []

    init(width: Int, height: Int, targetFrames: Int = 45) {
        self.width = width
        self.height = height
        self.targetFrames = targetFrames
        samples.reserveCapacity(targetFrames)
    }

    var count: Int { samples.count }
    var isComplete: Bool { samples.count >= targetFrames }
    var progress: Double { Double(samples.count) / Double(targetFrames) }

    func add(_ frame: [UInt16]) {
        guard !isComplete, frame.count == width * height else { return }
        samples.append(frame)
    }

    func reset() { samples.removeAll(keepingCapacity: true) }

    /// Per-pixel median and spread. Zeros are excluded rather than treated as
    /// "very close" — a dropout is a missing measurement, and averaging it in
    /// as 0 mm would make the whole pixel read as permanently foreground.
    func build(cameraTransform: simd_float4x4) -> BackgroundModel? {
        guard !samples.isEmpty else { return nil }
        let pixels = width * height
        var reference = [UInt16](repeating: 0, count: pixels)
        var tolerance = [UInt16](repeating: 0, count: pixels)
        var scratch = [UInt16](); scratch.reserveCapacity(samples.count)

        for i in 0..<pixels {
            scratch.removeAll(keepingCapacity: true)
            for sample in samples where sample[i] > 0 { scratch.append(sample[i]) }
            guard !scratch.isEmpty else { continue }

            scratch.sort()
            let median = scratch[scratch.count / 2]
            reference[i] = median

            // Spread as the median absolute deviation, which shrugs off the
            // occasional wild sample the way the median itself does.
            var deviations = scratch.map { UInt16(abs(Int($0) - Int(median))) }
            deviations.sort()
            tolerance[i] = deviations[deviations.count / 2]
        }

        return BackgroundModel(width: width, height: height,
                               reference: reference, tolerance: tolerance,
                               cameraTransform: cameraTransform,
                               frameCount: samples.count)
    }
}
