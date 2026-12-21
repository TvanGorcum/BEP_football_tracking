import csv
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np

from Tool import models
from Tool.keypoint_detection import FIELD
from Tool.video_processor import Settings, run


def fake_model(name, report):
    # Source pixels = (2 * x_m + 30, 2 * y_m + 40). The 320 x 240 input
    # becomes 640 x 480 with 80 rows of padding above and below it.
    if name == "pitch.onnx":
        points = np.column_stack((4 * FIELD + [60, 160], np.ones(32)))
        pitch = np.r_[320, 320, 640, 480, 1, points.ravel()]
        return lambda blob: pitch[:, None]
    objects = np.array(
        [
            [260, 260, 20, 40, 0, 0, 0.8, 0],
            [180, 200, 20, 40, 0, 0, 0, 0.9],
            [160, 240, 10, 10, 0.7, 0, 0, 0],
        ]
    ).T
    return lambda blob: objects


class ExportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.video = Path(folder.name) / "game.mp4"
        self.output = Path(folder.name) / "results"
        with av.open(str(self.video), "w") as video:
            stream = video.add_stream("libx264", rate=10)
            stream.width, stream.height = 320, 240
            for index in range(5):
                image = np.full((240, 320, 3), index * 10, np.uint8)
                video.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")))
            video.mux(stream.encode())
        self.models = self.enterContext(
            patch("Tool.video_processor.load_model", side_effect=fake_model)
        )

    def export(self, **kwargs):
        return run(Settings(self.video, self.output, **kwargs), report=lambda _: None)

    def test_clip_uses_source_time_and_preserves_playback_rate(self):
        result = self.export(start=0.1, duration=0.2, visualize=True)
        with (result / "positions.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 6)
        self.assertEqual({row["time_s"] for row in rows}, {"0.100000", "0.200000"})
        self.assertEqual([row["frame"] for row in rows], ["0"] * 3 + ["1"] * 3)
        expected = {"player": (50, 30), "referee": (30, 15), "ball": (25, 20)}
        for row in rows:
            self.assertEqual(row["status"], "ok")
            self.assertEqual((float(row["x_m"]), float(row["y_m"])), expected[row["class"]])
        self.assertEqual([r["track_id"] for r in rows[:3]], [r["track_id"] for r in rows[3:]])
        with av.open(str(result / "preview.mp4")) as preview:
            frames = list(preview.decode(video=0))
        self.assertEqual([frame.time for frame in frames], [0, 0.1])
        self.assertGreater(frames[0].width, 320)

    def test_csv_only_empty_frames_and_repeat_run(self):
        first = self.export(confidence=1, ball_confidence=1)
        second = self.export()
        self.assertNotEqual(first, second)
        self.assertFalse((first / "preview.mp4").exists())
        with (first / "positions.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(r["status"] == "no_detections" and not r["x_m"] for r in rows))

    def test_incomplete_run_is_not_published(self):
        with self.assertRaisesRegex(ValueError, "No frames"):
            self.export(start=10, visualize=True)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_loss_of_calibration_keeps_pixels_without_reusing_old_projection(self):
        pitch = fake_model("pitch.onnx", None)
        sequence = iter([pitch(None), np.zeros((101, 1))])
        self.models.side_effect = [fake_model("football.onnx", None), lambda _: next(sequence)]
        result = self.export(duration=0.2)
        with (result / "positions.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(r["status"] == "ok" for r in rows[:3]))
        for row in rows[3:]:
            self.assertEqual(row["status"], "uncalibrated")
            self.assertTrue(row["x_px"] and row["y_px"])
            self.assertEqual((row["x_m"], row["y_m"]), ("", ""))

    def test_invalid_inputs_before_model_load(self):
        for kwargs in (
            {"duration": 0},
            {"start": -1},
            {"confidence": 1.5},
            {"ball_confidence": float("nan")},
        ):
            with self.assertRaises(ValueError):
                self.export(**kwargs)
        self.models.assert_not_called()


class CacheTests(unittest.TestCase):
    def test_reject_invalid_download_and_reuse_verified_cache(self):
        url = "https://example.invalid/test.onnx"
        digest = hashlib.sha256(b"model").hexdigest()
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(models, "CACHE", Path(folder)),
            patch.dict(models.MODELS, {"test.onnx": (url, digest)}),
            patch.object(
                models, "urlopen", side_effect=[io.BytesIO(b"bad"), io.BytesIO(b"model")]
            ) as get,
        ):
            with self.assertRaisesRegex(ValueError, "Checksum"):
                models.model_path("test.onnx", lambda _: None)
            self.assertEqual(list(Path(folder).iterdir()), [])
            path = models.model_path("test.onnx", lambda _: None)
            self.assertEqual(path.read_bytes(), b"model")
            self.assertEqual(models.model_path("test.onnx", lambda _: None), path)
            self.assertEqual(get.call_count, 2)
