"""Stream video frames through detection, calibration and export."""

import csv
import math
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av

from .keypoint_detection import calibrate, project
from .models import load_model, preprocess
from .object_detection import BallTracker, Tracker, detect
from .visualization import Preview

CSV_FIELDS = (
    "frame",
    "time_s",
    "track_id",
    "class",
    "method",
    "confidence",
    "x_px",
    "y_px",
    "x_m",
    "y_m",
    "status",
)


@dataclass(frozen=True)
class Settings:
    video: Path
    output: Path = Path("outputs")
    visualize: bool = False
    start: float = 0
    duration: float | None = None
    confidence: float = 0.35
    ball_confidence: float = 0.12

    def validate(self):
        if not self.video.is_file():
            raise ValueError(f"Video file not found: {self.video}")
        if not math.isfinite(self.start) or self.start < 0:
            raise ValueError("Start time must be zero or more seconds.")
        if self.duration is not None and (not math.isfinite(self.duration) or self.duration <= 0):
            raise ValueError("Duration must be a positive number of seconds.")
        if not (0 < self.confidence <= 1 and 0 < self.ball_confidence <= 1):
            raise ValueError("Confidence thresholds must be greater than 0 and at most 1.")


def frames(source, stream, settings):
    """Seek to a preceding keyframe, then select by source presentation time."""
    origin = stream.start_time or 0
    start = Fraction(str(settings.start))
    end = start + Fraction(str(settings.duration)) if settings.duration is not None else None
    if start:
        source.seek(origin + int(start / stream.time_base), stream=stream)
    for frame in source.decode(stream):
        if frame.pts is None:
            raise ValueError("The video is missing frame timestamps.")
        seconds = (frame.pts - origin) * stream.time_base
        if seconds < start:
            continue
        if end is not None and seconds >= end:
            break
        yield float(seconds), frame


def write_frame(writer, index, seconds, detections):
    timestamp = {"frame": index, "time_s": f"{seconds:.6f}"}
    if not detections:
        writer.writerow({**timestamp, "status": "no_detections"})
    for d in detections:
        x, y = d.anchor
        writer.writerow(
            {
                **timestamp,
                "track_id": d.track_id,
                "class": d.label,
                "method": d.method,
                "confidence": f"{d.confidence:.4f}",
                "x_px": f"{x:.2f}",
                "y_px": f"{y:.2f}",
                "x_m": f"{d.xy[0]:.3f}" if d.xy else "",
                "y_m": f"{d.xy[1]:.3f}" if d.xy else "",
                "status": d.status,
            }
        )


def process(source, stream, settings, folder, report):
    objects = load_model("football.onnx", report)
    pitch = load_model("pitch.onnx", report)
    tracker = Tracker()
    ball = BallTracker()
    preview = Preview(folder / "preview.mp4", stream) if settings.visualize else nullcontext()
    count = calibrated = positions = 0
    with (
        (folder / "positions.csv").open("w", newline="", encoding="utf-8") as file,
        preview as movie,
    ):
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for index, (seconds, frame) in enumerate(frames(source, stream, settings)):
            report(f"Frame {index + 1}  |  {seconds:.2f} s")
            image = frame.to_ndarray(format="bgr24")
            blob, offset, scale = preprocess(image)
            matrix = calibrate(pitch(blob), offset, scale, image.shape)
            detections = detect(
                objects(blob),
                offset,
                scale,
                image.shape,
                settings.confidence,
                settings.ball_confidence,
            )
            ball.update(detections, image, seconds)
            tracker.update(detections, seconds)
            calibrated += int(matrix is not None)
            for d in detections:
                d.xy, d.status = project(matrix, d.anchor)
                positions += int(d.xy is not None)
            write_frame(writer, index, seconds, detections)
            if movie:
                movie.add(image, detections, frame.pts, seconds, matrix is not None)
            count += 1
        if not count:
            raise ValueError("No frames in this interval. Check the video and start time.")
    report(f"{positions} pitch positions, {calibrated}/{count} frames calibrated")


def run(settings, report=print):
    """Publish a complete run together, preserving all previous runs."""
    settings.validate()
    with av.open(str(settings.video)) as source:
        if not source.streams.video:
            raise ValueError("The selected file has no video stream.")
        stream = source.streams.video[0]
        settings.output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=settings.output) as tmp:
            folder = Path(tmp)
            process(source, stream, settings, folder, report)
            target = settings.output / settings.video.stem
            suffix = 2
            while target.exists():
                target = settings.output / f"{settings.video.stem}-{suffix}"
                suffix += 1
            folder.rename(target)
    return target.resolve()
