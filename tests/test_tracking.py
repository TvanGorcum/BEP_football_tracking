import unittest

import cv2
import numpy as np

from Tool.keypoint_detection import FIELD, fit_pitch, project
from Tool.models import preprocess
from Tool.object_detection import BallTracker, Detection, Tracker, detect


class GeometryTests(unittest.TestCase):
    def test_projective_view_with_an_outlier(self):
        camera = np.array([[8, 1, 150], [1, 4, 90], [0.002, -0.003, 1.0]])
        pixels = cv2.perspectiveTransform(FIELD[None], camera)[0]
        pixels[4] = (1, 2)
        matrix = fit_pitch(pixels, FIELD)
        a, b, w = camera @ (52.5, 34, 1)
        xy, status = project(matrix, (a / w, b / w))
        self.assertEqual(status, "ok")
        np.testing.assert_allclose(xy, (52.5, 34), atol=0.01)

    def test_missing_data_does_not_create_coordinates(self):
        self.assertIsNone(fit_pitch(FIELD[:3], FIELD[:3]))
        self.assertIsNone(fit_pitch(FIELD[:6], FIELD[:6]))  # One goal line.
        self.assertEqual(project(None, (1, 1)), (None, "uncalibrated"))
        self.assertEqual(project(np.zeros((3, 3)), (1, 1)), (None, "uncalibrated"))
        self.assertEqual(project(np.eye(3), (-1, 10)), (None, "outside"))
        self.assertEqual(project(np.eye(3), (105, 68)), ((105, 68), "ok"))

    def test_unpad_boxes_and_separate_ball_from_people(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        blob, offset, scale = preprocess(frame)
        self.assertEqual(blob.shape, (1, 3, 640, 640))
        raw = np.array(
            [
                [120, 200, 30, 80, 0, 0, 0.9, 0],  # Player
                [121, 201, 30, 80, 0, 0, 0, 0.6],  # Conflicting referee
                [120, 200, 10, 10, 0.2, 0, 0, 0],  # Ball overlaps player
                [200, 200, 10, 10, 0.15, 0, 0, 0],  # Weaker ball
                [400, 200, 30, 80, 0, 0.3, 0, 0],
            ]
        ).T
        people = detect(raw, offset, scale, frame.shape, 0.35, 0.12)
        self.assertEqual(
            [(d.label, d.anchor) for d in people],
            [
                ("player", (240, 200)),
                ("ball", (240, 120)),
            ],
        )
        self.assertEqual(detect(raw, offset, scale, frame.shape, 1, 1), [])


class TrackingTests(unittest.TestCase):
    def test_identity_survives_short_gaps_and_role_flicker(self):
        tracker = Tracker()
        first = Detection("referee", 0.9, (10, 20, 20, 40))
        second = Detection("referee", 0.9, (12, 20, 22, 40))
        other = Detection("player", 0.8, (50, 20, 60, 40))
        tracker.update([first, other], 0)
        tracker.update([second], 0.05)
        tracker.update([], 0.1)
        current = Detection("player", 0.8, (16, 20, 26, 40))
        tracker.update([current], 0.15)
        self.assertEqual((current.label, current.track_id), ("referee", first.track_id))
        self.assertNotEqual(other.track_id, current.track_id)
        later = Detection("player", 0.9, current.box)
        tracker.update([later], 1)
        self.assertNotEqual(current.track_id, later.track_id)

    def test_ball_requires_image_evidence_and_expires(self):
        ball = BallTracker()
        frame = np.zeros((90, 90, 3), np.uint8)
        cv2.circle(frame, (40, 35), 5, (255, 255, 255), -1)
        ball.update([Detection("ball", 0.8, (35, 30, 45, 40))], frame, 0)
        detections = []
        ball.update(detections, np.roll(frame, 4, axis=1), 0.04)
        self.assertEqual(detections[0].method, "template")
        self.assertEqual(detections[0].anchor, (44, 35))
        missing = []
        ball.update(missing, frame, 0.3)
        self.assertEqual(missing, [])
        ball.update([Detection("ball", 0.8, (35, 30, 45, 40))], frame, 0.5)
        ball.update(missing, np.zeros_like(frame), 0.55)
        self.assertEqual(missing, [])
