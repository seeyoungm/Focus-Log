import unittest

from study_focus.drowsiness import DrowsinessDetector


class DrowsinessDetectorTest(unittest.TestCase):
    def test_stays_awake_when_ear_is_high(self) -> None:
        detector = DrowsinessDetector(ear_threshold=0.21, alert_duration=1.2)

        metrics = detector.update(ear=0.3, now=10.0)

        self.assertEqual(metrics.state, "AWAKE")
        self.assertEqual(metrics.eyes_closed_duration, 0.0)

    def test_flags_drowsy_after_long_eye_closure(self) -> None:
        detector = DrowsinessDetector(ear_threshold=0.21, alert_duration=1.2)

        detector.update(ear=0.18, now=10.0)
        metrics = detector.update(ear=0.18, now=11.3)

        self.assertEqual(metrics.state, "DROWSY")
        self.assertAlmostEqual(metrics.eyes_closed_duration, 1.3, places=5)

    def test_no_face_resets_eye_closure_timer(self) -> None:
        detector = DrowsinessDetector(ear_threshold=0.21, alert_duration=1.2)

        detector.update(ear=0.18, now=10.0)
        detector.update(ear=None, now=10.5)
        metrics = detector.update(ear=0.18, now=11.0)

        self.assertEqual(metrics.state, "AWAKE")
        self.assertEqual(metrics.eyes_closed_duration, 0.0)


if __name__ == "__main__":
    unittest.main()
