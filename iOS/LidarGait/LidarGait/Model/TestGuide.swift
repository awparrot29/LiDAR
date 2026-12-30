import Foundation

/// How to do and film a test, in plain words, for whoever is holding the
/// phone. The movements follow the MDS-UPDRS instructions; the distances are
/// ones that gave good recordings with this app.
struct TestGuide {
    /// One or two sentences: the movement itself.
    var summary: String
    var steps: [String]
    var camera: [String]
    /// Said first and in orange, where someone could be hurt.
    var safety: String?
}

extension MDSTest {
    /// "right" or "left"; nil for tests of the whole body.
    var side: String? {
        guard isHand || isFoot else { return nil }
        return rawValue.hasSuffix("a") ? "right" : "left"
    }

    /// What the measurements look for, for messages.
    var subject: String { isHand ? "hand" : isFoot ? "feet" : isSpine ? "spine" : "body" }

    /// "Right hand", "Left foot"; nil for tests of the whole body.
    var sideLabel: String? {
        side.map { "\($0.capitalized) \(isHand ? "hand" : "foot")" }
    }

    /// The test's name without the side: "Toe Tapping".
    var familyTitle: String {
        side == nil ? title : (title.components(separatedBy: " – ").first ?? title)
    }

    /// The test's number without the side: "3.7".
    var familyNumber: String { side == nil ? rawValue : String(rawValue.dropLast()) }

    /// `groups` with each right/left pair together.
    static let families: [(name: String, tests: [[MDSTest]])] = groups.map { group in
        var families: [[MDSTest]] = []
        for test in group.tests {
            if let last = families.last?.first, last.familyNumber == test.familyNumber {
                families[families.count - 1].append(test)
            } else {
                families.append([test])
            }
        }
        return (group.name, families)
    }

    var guide: TestGuide {
        let handCamera = [
            "Put the phone upright on a stand, about 30 cm (1 foot) from the hand.",
            "Only the hand being tested should be in view, and all of it, the whole time.",
        ]
        let seatedCamera = [
            "Put the phone upright on something steady, about knee height, 1.5 m (5 feet) away.",
            "Keep the whole body in view, head to feet. A close-up of the foot does not work.",
            "Turn the chair partly sideways, so the camera sees the side of the foot.",
            "Bare feet, with the ankle uncovered.",
        ]
        switch self {
        case .fingerTapRight, .fingerTapLeft:
            return TestGuide(
                summary: "Tap the index finger on the thumb 10 times, as fast and as wide as possible.",
                steps: ["Hold the hand up and keep it in one place.",
                        "Open the finger and thumb as wide as you can, then tap them together.",
                        "Do 10 taps, as fast and as big as you can."],
                camera: handCamera + ["Turn the hand so the camera sees the gap between finger and thumb."])
        case .handMovementsRight, .handMovementsLeft:
            return TestGuide(
                summary: "Make a tight fist, then open the hand all the way. Do it 10 times, as fast as possible.",
                steps: ["Bend the elbow and hold the hand up, palm facing the phone.",
                        "Make a tight fist, then open the hand fully with the fingers spread.",
                        "Do it 10 times, as fast and as fully as you can."],
                camera: handCamera)
        case .pronationRight, .pronationLeft:
            return TestGuide(
                summary: "Hold the arm out and turn the palm up, then down, 10 times, as fast as possible.",
                steps: ["Hold the arm out in front, palm down.",
                        "Turn the hand all the way over so the palm faces up, then back down.",
                        "Do it 10 times, as fast and as fully as you can. Keep the hand in one place."],
                camera: handCamera)
        case .toeTapRight, .toeTapLeft:
            let foot = "\(side ?? "") foot"
            return TestGuide(
                summary: "Keep the heel on the floor. Lift the whole front of the foot and tap it down, 10 times.",
                steps: ["Sit in a firm chair with both feet flat on the floor.",
                        "Keep the \(side ?? "") heel on the floor the whole time.",
                        "Lift the ball of the \(foot) and all the toes together, like letting go of a gas pedal. Not just the big toe.",
                        "Tap it down 10 times, as high and as fast as you can. Keep the other foot still."],
                camera: seatedCamera)
        case .legAgilityRight, .legAgilityLeft:
            return TestGuide(
                summary: "Lift the whole foot off the floor and stomp it down, 10 times, as high and as fast as possible.",
                steps: ["Sit in a firm chair with both feet flat on the floor.",
                        "Lift the \(side ?? "") foot straight up, heel and toes together, by raising the knee.",
                        "Stomp it down 10 times, as high and as fast as you can. Keep the other foot still."],
                camera: seatedCamera)
        case .arising:
            return TestGuide(
                summary: "Stand up from a chair with the arms crossed over the chest.",
                steps: ["Sit all the way back in a firm chair, feet on the floor.",
                        "Cross the arms over the chest.",
                        "Sit still for 2 seconds, then stand up without using the hands.",
                        "Stand still for 2 seconds."],
                camera: ["Put the phone upright on something steady, about waist height, 2 to 3 m (7 to 10 feet) away.",
                         "The whole body must fit in view both sitting and standing."],
                safety: "If standing up is difficult, have someone beside the chair.")
        case .gait:
            return TestGuide(
                summary: "Walk toward the phone at a normal pace, then turn around and walk back.",
                steps: ["Start about 4 m (13 feet) from the phone, facing it. Beyond 5 m the phone can't measure.",
                        "Walk toward it at your normal pace, arms swinging freely.",
                        "Turn around about 1.5 m (5 feet) before the phone, while your feet are still in view.",
                        "Walk back to where you started."],
                camera: ["Put the phone upright on something steady, about waist height.",
                         "The whole body, head to feet, must stay in view.",
                         "Clear the path. Nobody else should be in view."],
                safety: "If there is any risk of falling, have someone walk nearby, out of view.")
        case .freezing:
            return TestGuide(
                summary: "Walk through a doorway and turn around, to see whether the feet get stuck.",
                steps: ["Start on the far side of a doorway, facing the phone.",
                        "Walk through the doorway toward the phone at your normal pace.",
                        "Turn all the way around, walk back, and turn around again.",
                        "If the feet get stuck, keep recording."],
                camera: ["Put the phone upright on something steady, about waist height, no more than 4 m (13 feet) from the doorway.",
                         "The whole body, head to feet, must stay in view."],
                safety: "Falls are common in this test. Have someone close enough to help.")
        case .postural:
            return TestGuide(
                summary: "Stand still while an examiner behind gives one quick pull back on the shoulders.",
                steps: ["Stand with the feet comfortably apart and the eyes open.",
                        "The examiner stands behind, ready to catch, and explains what will happen.",
                        "The examiner gives one quick, firm pull back on the shoulders.",
                        "Step back if needed to keep your balance, then stand still for 2 seconds."],
                camera: ["Put the phone upright on something steady, about waist height, 2 to 3 m (7 to 10 feet) in front.",
                         "The whole body must be in view, with room behind to step back.",
                         "The examiner should be hidden behind the person as much as possible."],
                safety: "Only with a trained examiner who can catch the person. Never do this one alone.")
        case .posture:
            return TestGuide(
                summary: "Stand naturally and keep still for 10 seconds.",
                steps: ["Stand the way you normally do, arms at your sides, eyes open.",
                        "Don't straighten up for the camera.",
                        "Keep still for 10 seconds."],
                camera: ["Put the phone upright on something steady, about waist height, 1.5 to 2 m (5 to 7 feet) away.",
                         "Keep the whole body in view, head to feet.",
                         "Avoid loose clothing, which hides the shape of the back."])
        case .posturalTremorRight, .posturalTremorLeft:
            return TestGuide(
                summary: "Hold the arm straight out in front, palm down, and keep it as still as possible for 10 seconds.",
                steps: ["Stretch the \(side ?? "") arm out in front, palm down.",
                        "Keep the wrist straight and the fingers slightly apart.",
                        "Hold it there for 10 seconds. Don't rest the arm on anything."],
                camera: handCamera)
        case .kineticTremorRight, .kineticTremorLeft:
            return TestGuide(
                summary: "Touch your nose, then reach out and touch a target, slowly, at least 3 times.",
                steps: ["Place a target, such as another person's fingertip, as far as the \(side ?? "") arm can reach.",
                        "Touch your nose with the \(side ?? "") index finger.",
                        "Reach out and touch the target, then go back to your nose.",
                        "Do it at least 3 times. Go slowly: speed hides a tremor."],
                camera: ["Put the phone upright on a stand, to the side, so it sees the whole path from nose to target.",
                         "The hand must stay in view the whole time, and be the only hand in view if possible."])
        case .restTremor:
            return TestGuide(
                summary: "Sit quietly with the hands on the chair arms and do nothing for 10 seconds.",
                steps: ["Sit in a chair that has arms, feet flat on the floor.",
                        "Rest the hands on the chair arms, not in the lap.",
                        "Relax and keep still for 10 seconds. If a tremor comes, let it happen."],
                camera: ["Put the phone upright on something steady, about waist height, 1.5 m (5 feet) away.",
                         "Keep the whole body in view, with both hands and both feet showing."])
        }
    }
}
