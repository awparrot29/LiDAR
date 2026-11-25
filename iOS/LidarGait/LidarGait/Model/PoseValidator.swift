import Foundation
import simd

/// Rejects false-positive body detections.
///
/// Vision will happily find a person in a poster, a coat on a hook, or a
/// chair across the room. Left alone those land in the CSVs as a second
/// "subject" jittering in the background.
///
/// **Why this gates on size and distance rather than on motion.** The obvious
/// filter — "anything that isn't moving is background" — is wrong for this
/// study specifically. Freezing of gait is MDS-UPDRS item 3.11 and a cardinal
/// Parkinson's sign: the patient stops dead, sometimes for several seconds.
/// A motion gate would classify a frozen patient as background and delete the
/// single most clinically significant event in the recording. Worse,
/// bradykinesia means the more severely affected the patient the less they
/// move, so a motion threshold would discriminate hardest against exactly the
/// subjects the study cares most about. It also assumes a fixed camera, which
/// stops holding the moment anyone records handheld.
///
/// Physical plausibility has none of those problems. A frozen patient is
/// still human-sized and still at a human distance; a poster on the far wall
/// is not. The LiDAR measures both directly, which is the whole reason this
/// project uses it.
struct PoseValidator {

    /// Why a frame's detection was thrown away. Surfaced in the record HUD so
    /// a bad setup is diagnosable in the field rather than in the CSVs a day
    /// later.
    enum Rejection: Equatable {
        case lowConfidence(Float)
        case tooFar(Float)
        case tooClose(Float)
        case notHumanSized(torso: Float)
        case implausibleShoulders(Float)
        case bodyTooDeep(Float)
        case teleported(Float)
        case tooFewJoints(Int)
        case background(foregroundFraction: Float)

        var hudDescription: String {
            switch self {
            case .lowConfidence(let c):      return String(format: "low confidence %.2f", c)
            case .tooFar(let d):             return String(format: "%.1f m away — beyond range", d)
            case .tooClose(let d):           return String(format: "%.1f m — too close", d)
            case .notHumanSized(let t):      return String(format: "torso %.2f m — not a person", t)
            case .implausibleShoulders(let w): return String(format: "shoulders %.2f m — not a person", w)
            case .bodyTooDeep(let d):        return String(format: "%.1f m front-to-back — not one body", d)
            case .teleported(let d):         return String(format: "jumped %.1f m — background flicker", d)
            case .tooFewJoints(let n):       return "only \(n) joints resolved"
            case .background(let f):         return String(format: "background — only %.0f%% in front", f * 100)
            }
        }
    }

    // Anthropometric bounds, generous on purpose. These exist to separate a
    // human from a chair, not to screen out unusual body shapes — a filter
    // that rejects real patients is far more damaging than one that lets an
    // occasional false positive through.
    var minDistance: Float = 0.6
    /// Apple's LiDAR degrades badly past about 5 m and returns nothing much
    /// beyond it, so a subject further out cannot be measured however well
    /// Vision tracks them in the image.
    var maxDistance: Float = 5.0
    /// Shoulder centre to hip centre. Adult range is roughly 0.40-0.60 m;
    /// the bounds here also have to admit a seated or child subject.
    var torsoRange: ClosedRange<Float> = 0.20...0.85
    var shoulderRange: ClosedRange<Float> = 0.15...0.70
    /// A real body occupies a limited slab of depth. A detection smeared
    /// across a person and the wall behind them will not.
    var maxBodyDepth: Float = 2.0
    var minConfidence: Float = 0.25
    /// Metres the subject's centre may move between accepted frames. A person
    /// walks ~1.5 m/s; anything past this is the detector jumping to a
    /// different object, not a patient sprinting.
    var maxJump: Float = 0.9
    /// How fast the allowance grows while no frame is accepted, m/s. Above
    /// walking speed, so a stale reference can never lock the subject out.
    var maxSubjectSpeed: Float = 2.5
    var minJoints: Int = 8
    /// Fraction of resolved joints that must sit in front of the captured
    /// empty scene. Not 1.0: a real subject's outline always has a few joints
    /// whose landmark lands a pixel or two off the body and onto the wall
    /// behind them, and demanding every joint be foreground would reject real
    /// people at the edges of the frame.
    var minForegroundFraction: Float = 0.6
    /// Anatomical spans needed before the scale check means anything.
    var minimumSpans: Int = 3
    /// Fraction of measurable spans that must be human-sized.
    var minimumPlausibleSpans: Float = 0.6

    /// Checks one frame's metric skeleton. Returns nil when the detection
    /// looks like a real person.
    /// - Parameter foreground: per-joint result of testing against the
    ///   captured empty scene, or nil when no background was captured. When
    ///   present this is the strongest signal available: it is the only check
    ///   that knows what the room actually looks like.
    func reject(positions: [Joint: SIMD3<Float>],
                confidence: Float,
                previousCentre: SIMD3<Float>?,
                secondsSincePrevious: Float = 0,
                foreground: [Joint: Bool]? = nil) -> Rejection? {

        let resolved = positions.filter { $0.value.z > 0 && $0.value.z.isFinite }
        guard resolved.count >= minJoints else { return .tooFewJoints(resolved.count) }

        if confidence < minConfidence { return .lowConfidence(confidence) }

        if let foreground {
            let judged = resolved.keys.compactMap { foreground[$0] }
            if !judged.isEmpty {
                let fraction = Float(judged.filter { $0 }.count) / Float(judged.count)
                if fraction < minForegroundFraction { return .background(foregroundFraction: fraction) }
            }
        }

        let depths = resolved.values.map(\.z).sorted()
        let nearest = depths.first ?? 0
        let furthest = depths.last ?? 0
        // Judge distance on the body's median rather than its nearest sample:
        // one stray near pixel used to make a subject at 3 m look like 1 m.
        let bodyDepth = depths[depths.count / 2]
        if bodyDepth < minDistance { return .tooClose(bodyDepth) }
        if bodyDepth > maxDistance { return .tooFar(bodyDepth) }
        if furthest - nearest > maxBodyDepth { return .bodyTooDeep(furthest - nearest) }

        // Human scale, judged by consensus across every anatomical span that
        // can be measured — not by the torso alone.
        //
        // A single span is not safe here now that individual joints can be
        // pruned: dropping a joint can leave the torso unmeasurable, and a
        // check that silently skips is not a check. A poster scaled to 15%
        // sailed through exactly that way. Every span fails for a poster and
        // at most a couple fail for a real body with one bad joint, so the
        // fraction in range separates them cleanly and no single joint can
        // switch the test off.
        let spans = measuredSpans(resolved)
        if spans.count >= minimumSpans {
            let inRange = spans.filter { $0.plausible }.count
            let fraction = Float(inRange) / Float(spans.count)
            if fraction < minimumPlausibleSpans {
                let worst = spans.first { !$0.plausible }
                return .notHumanSized(torso: worst?.length ?? .nan)
            }
        }

        // The allowance grows with the time since the reference was taken.
        // A fixed 0.9 m deadlocked: the reference only updates on an accepted
        // frame, so once one bad frame was accepted (the subject entering at
        // the edge of the view, 2026-11-25) every real frame after it was a
        // "jump" from it, and 209 frames in a row were thrown away until the
        // subject happened to walk back near that spot. Same remedy as
        // MotionGate's per-joint budget.
        if let previousCentre, let centre = centre(of: positions) {
            let jump = simd_length(centre - previousCentre)
            let allowed = maxJump + maxSubjectSpeed * Swift.max(0, secondsSincePrevious)
            if jump > allowed { return .teleported(jump) }
        }

        return nil
    }

    /// One measurable bone or body span, and whether it is human-sized.
    struct Span {
        let name: String
        let length: Float
        let plausible: Bool
    }

    /// Every span that can be measured from the joints present. Ranges are
    /// wide on purpose — the job is to tell a person from a chair, not to
    /// police body shape.
    func measuredSpans(_ positions: [Joint: SIMD3<Float>]) -> [Span] {
        var spans: [Span] = []

        func pair(_ name: String, _ a: Joint, _ b: Joint, _ range: ClosedRange<Float>) {
            guard let p = positions[a], let q = positions[b], p.z > 0, q.z > 0 else { return }
            let length = simd_length(p - q)
            spans.append(Span(name: name, length: length, plausible: range.contains(length)))
        }

        pair("shoulders", .leftShoulder, .rightShoulder, shoulderRange)
        pair("hips", .leftHip, .rightHip, 0.10...0.50)
        pair("left thigh", .leftHip, .leftKnee, 0.20...0.70)
        pair("right thigh", .rightHip, .rightKnee, 0.20...0.70)
        pair("left shank", .leftKnee, .leftAnkle, 0.20...0.70)
        pair("right shank", .rightKnee, .rightAnkle, 0.20...0.70)
        pair("left upper arm", .leftShoulder, .leftElbow, 0.15...0.55)
        pair("right upper arm", .rightShoulder, .rightElbow, 0.15...0.55)
        pair("left forearm", .leftElbow, .leftWrist, 0.15...0.50)
        pair("right forearm", .rightElbow, .rightWrist, 0.15...0.50)
        pair("left side", .leftShoulder, .leftHip, torsoRange)
        pair("right side", .rightShoulder, .rightHip, torsoRange)

        if let ls = positions[.leftShoulder], let rs = positions[.rightShoulder],
           let lh = positions[.leftHip], let rh = positions[.rightHip],
           ls.z > 0, rs.z > 0, lh.z > 0, rh.z > 0 {
            let torso = simd_length((ls + rs) / 2 - (lh + rh) / 2)
            spans.append(Span(name: "torso", length: torso, plausible: torsoRange.contains(torso)))
        }

        return spans
    }

    /// Hip midpoint where available, otherwise the mean of what resolved.
    func centre(of positions: [Joint: SIMD3<Float>]) -> SIMD3<Float>? {
        if let lh = positions[.leftHip], let rh = positions[.rightHip], lh.z > 0, rh.z > 0 {
            return (lh + rh) / 2
        }
        let resolved = positions.values.filter { $0.z > 0 && $0.z.isFinite }
        guard !resolved.isEmpty else { return nil }
        return resolved.reduce(SIMD3<Float>(repeating: 0), +) / Float(resolved.count)
    }
}

extension PoseValidator {

    /// Why an individual joint was dropped.
    enum JointRejection: Equatable {
        case offBody(Float)
        case brokenTorso(Float)
        case brokenShoulders(Float)
    }

    /// How far from the body's median depth a single joint may sit before it
    /// is treated as being on some other surface. An arm reaching toward the
    /// camera is the widest legitimate case.
    var jointDepthTolerance: Float { 0.9 }

    /// Drops the joints that don't belong to this body, instead of throwing
    /// away the whole frame.
    ///
    /// The anthropometric checks are about whether a *body* is plausible, but
    /// the cause is almost always one bad joint. Rejecting the frame for it
    /// discarded everything else in that frame too — in one recording 24 of
    /// 28 rejected frames failed on a torso or shoulder check, taking
    /// perfectly good knees and ankles with them, and every gap that created
    /// showed up later as the skeleton freezing and then lurching.
    ///
    /// Frame-level rejection still exists and still matters: it is what keeps
    /// a poster or a coat from being tracked as a person. This runs first, so
    /// the frame is judged on what actually survived.
    func prune(_ positions: [Joint: SIMD3<Float>]) -> (kept: [Joint: SIMD3<Float>],
                                                        dropped: [Joint: JointRejection]) {
        var kept = positions
        var dropped: [Joint: JointRejection] = [:]

        func bodyDepth(_ p: [Joint: SIMD3<Float>]) -> Float? {
            let zs = p.values.map(\.z).filter { $0 > 0 && $0.isFinite }.sorted()
            guard zs.count >= 4 else { return nil }
            return zs[zs.count / 2]
        }

        // 1. Anything sitting well off the body's depth is on another surface.
        if let body = bodyDepth(kept) {
            for (joint, position) in kept where abs(position.z - body) > jointDepthTolerance {
                dropped[joint] = .offBody(position.z - body)
                kept[joint] = nil
            }
        }

        // 2. If the torso still measures wrong, blame the endpoint that
        // disagrees most with the body rather than the whole frame. Two
        // passes at most: if removing two joints hasn't fixed it, the frame
        // itself is suspect and frame-level rejection should have it.
        for _ in 0..<2 {
            guard let body = bodyDepth(kept) else { break }

            if let ls = kept[.leftShoulder], let rs = kept[.rightShoulder],
               let lh = kept[.leftHip], let rh = kept[.rightHip] {
                let torso = simd_length((ls + rs) / 2 - (lh + rh) / 2)
                if !torsoRange.contains(torso) {
                    let worst = [Joint.leftShoulder, .rightShoulder, .leftHip, .rightHip]
                        .max { abs((kept[$0]?.z ?? body) - body) < abs((kept[$1]?.z ?? body) - body) }
                    if let worst {
                        dropped[worst] = .brokenTorso(torso)
                        kept[worst] = nil
                        continue
                    }
                }
            }

            if let ls = kept[.leftShoulder], let rs = kept[.rightShoulder] {
                let span = simd_length(ls - rs)
                if !shoulderRange.contains(span) {
                    let worst = abs(ls.z - body) >= abs(rs.z - body) ? Joint.leftShoulder : .rightShoulder
                    dropped[worst] = .brokenShoulders(span)
                    kept[worst] = nil
                    continue
                }
            }
            break
        }

        return (kept, dropped)
    }
}

/// Throws out per-joint positions that would require impossible motion.
///
/// **Deliberately not a smoothing filter.** A moving average or a low-pass
/// would flatten the half-metre depth spikes beautifully and would also
/// flatten what this app exists to measure: Parkinsonian tremor sits at
/// 4-6 Hz, and the onset of a freezing episode is a sharp edge. Any filter
/// wide enough to kill a spike is wide enough to blunt those.
///
/// So nothing is averaged and nothing is blurred. A sample is either
/// physically possible and kept exactly as measured, or impossible and
/// dropped. A knee travelling half a metre in one 60 fps frame is 30 m/s;
/// that is not a fast walk, it is the depth sample landing on the floor
/// behind the leg.
struct MotionGate {

    /// Generous: a sprinting limb's peak is around 5 m/s, and ordinary gait
    /// is far below that. This is here to reject 30 m/s, not to police speed.
    var maxSpeed: Float = 5.0

    /// After this many frames missing, a joint is allowed to reappear
    /// somewhere new — otherwise one bad lock strands it for the rest of the
    /// recording. Re-locking is *not* unconditional: it still has to agree
    /// with where the body is. Blind re-locking was letting a joint reappear
    /// up to 1.5 m in front of the subject and then become the reference for
    /// everything after it.
    var relockAfter: Int = 6

    /// How far from the body's own median depth a re-locking joint may sit.
    var relockTolerance: Float = 0.7

    private(set) var rejectedSamples = 0

    /// Last sample kept for each joint, and the frame it came from.
    ///
    /// The gate keeps its own memory rather than being handed the last
    /// *frame-accepted* pose. Tying it to frame acceptance created a
    /// deadlock: reject a frame, so the reference never updates, so the next
    /// frame looks like an even bigger jump, so it is rejected too. One
    /// recording lost 4289 of 6900 samples that way and tracked 4 frames out
    /// of 575 — the gate had locked onto a stale position and refused
    /// everything that disagreed with it.
    private var lastKept: [Joint: (position: SIMD3<Float>, frame: Int)] = [:]

    /// Keeps the joints whose movement since they were last seen is possible.
    ///
    /// The budget scales with how long the joint has been missing: a joint
    /// unseen for ten frames is allowed ten frames' worth of travel, which is
    /// what makes occlusion recoverable without opening the door to a single
    /// frame teleporting.
    mutating func filter(_ candidate: [Joint: SIMD3<Float>],
                         frame: Int,
                         dt: Float,
                         bodyDepth: Float? = nil) -> [Joint: SIMD3<Float>] {
        guard dt > 0 else { return candidate }

        var kept: [Joint: SIMD3<Float>] = [:]
        for (joint, position) in candidate {
            guard let last = lastKept[joint], last.position.z > 0 else {
                kept[joint] = position
                lastKept[joint] = (position, frame)
                continue
            }

            let elapsed = Float(Swift.max(frame - last.frame, 1))
            let budget = maxSpeed * dt * elapsed

            let moved = simd_length(position - last.position)
            let mayRelock = elapsed >= Float(relockAfter)
                && (bodyDepth.map { abs(position.z - $0) <= relockTolerance } ?? false)

            if moved <= budget || mayRelock {
                kept[joint] = position
                lastKept[joint] = (position, frame)
            } else {
                rejectedSamples += 1
            }
        }
        return kept
    }

    mutating func reset() {
        lastKept.removeAll()
        rejectedSamples = 0
    }
}
