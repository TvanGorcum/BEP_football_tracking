"""Render the same on-pitch observations as the CSV beside the source video."""

from collections import Counter
from functools import lru_cache

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .keypoint_detection import (
    GOAL_HALF_WIDTH,
    LENGTH,
    PENALTY_HALF_WIDTH,
    RADIUS,
    WIDTH,
)

# Draw the side panel in RGB at a fixed design size, then scale it to the video.
INK = "#101E25"
TEXT = "#F3F8F9"
SUBTLE = "#A6BCC7"
PLAYER, REF, BALL = (108, 213, 255), (255, 202, 71), (255, 101, 100)
COLORS = {"player": PLAYER, "goalkeeper": PLAYER, "referee": REF, "ball": BALL}
LEFT, TOP, SCALE = 34, 111, 4
RIGHT = LEFT + int(LENGTH * SCALE)
BOTTOM = TOP + int(WIDTH * SCALE)


def point(x, y):
    return round(LEFT + x * SCALE), round(TOP + y * SCALE)


@lru_cache
def font(size):
    return ImageFont.load_default(size=size)


def marker(draw, centre, color):
    x, y = centre
    r = 9 if color == BALL else 7
    if color == REF:
        draw.polygon(
            [(x, y - 11), (x + 10, y), (x, y + 11), (x - 10, y)], fill=REF, outline=INK, width=2
        )
    else:
        draw.ellipse(
            (x - r, y - r, x + r, y + r), color, outline="white" if color == BALL else INK, width=2
        )


def background():
    image = Image.new("RGB", (488, 720), INK)
    draw = ImageDraw.Draw(image)
    draw.text((LEFT, 50), "Pitch map", TEXT, font(33), anchor="lm", stroke_width=1)
    for i in range(10):
        x = LEFT + i * 42
        draw.rectangle((x, TOP, x + 42, BOTTOM), fill=("#1D5449", "#205D51")[i % 2])

    line = "#93B7A9"
    draw.rectangle((LEFT, TOP, RIGHT, BOTTOM), outline=line, width=2)
    draw.line((point(LENGTH / 2, 0), point(LENGTH / 2, WIDTH)), line, width=2)
    y = WIDTH / 2
    r = RADIUS * SCALE
    draw.circle(point(LENGTH / 2, y), r, outline=line, width=2)
    draw.circle(point(LENGTH / 2, y), 2, fill=line)
    for side, sign in ((0, 1), (LENGTH, -1)):
        for depth, half in ((16.5, PENALTY_HALF_WIDTH), (5.5, GOAL_HALF_WIDTH), (-1.6, 3.66)):
            x1, x2 = sorted((side, side + sign * depth))
            draw.rectangle((point(x1, y - half), point(x2, y + half)), outline=line, width=2)
        cx, cy = point(side + sign * 11, y)
        draw.circle((cx, cy), 2, fill=line)
        angle = 0 if sign == 1 else 180
        draw.arc((cx - r, cy - r, cx + r, cy + r), angle - 53, angle + 53, line, width=2)

    draw.text((LEFT, 418), "105 x 68 m", SUBTLE, font(19), anchor="lm")
    for row, (label, color) in enumerate((("Players", PLAYER), ("Referees", REF), ("Ball", BALL))):
        y = 506 + row * 74
        draw.line((LEFT, y - 37, RIGHT, y - 37), fill="#31434B")
        marker(draw, (LEFT + 10, y), color)
        draw.text((LEFT + 38, y), label, TEXT, font(24), anchor="lm")
    return image


def panel(base, detections, seconds, calibrated):
    panel = base.copy()
    draw = ImageDraw.Draw(panel)
    minutes, s = divmod(round(seconds * 100), 6000)
    draw.text((RIGHT, 51), f"{minutes:02d}:{s / 100:05.2f}", SUBTLE, font(25), anchor="rm")
    state = "On pitch" if calibrated else "No calibration"
    draw.text((RIGHT, 418), state, SUBTLE if calibrated else REF, font(19), anchor="rm")
    counts = Counter()
    ball = "Unseen"
    for d in detections:
        if d.xy is None:
            continue
        marker(draw, point(*d.xy), COLORS[d.label])
        counts[d.label] += 1
        if d.label == "ball":
            ball = f"x {d.xy[0]:.1f}   y {d.xy[1]:.1f} m"

    values = (str(counts["player"] + counts["goalkeeper"]), str(counts["referee"]), ball)
    for i, value in enumerate(values):
        draw.text((RIGHT, 506 + i * 74), value if calibrated else "-", TEXT, font(24), anchor="rm")
    return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)


def annotate(image, detections):
    for d in detections:
        if d.xy is None:
            continue
        x, y = map(round, d.anchor)
        color = COLORS[d.label][::-1]
        radius = max(4, round((d.box[2] - d.box[0]) * 0.65))
        width = max(1, round(image.shape[0] / 360))
        if d.label == "ball":
            radius = max(radius + 2 * width, 5 * width)
            cv2.circle(image, (x, y), radius, (15, 20, 20), width + 2, cv2.LINE_AA)
            cv2.circle(image, (x, y), radius, color, width, cv2.LINE_AA)
        else:
            axes = radius, max(2, round(radius * 0.28))
            cv2.ellipse(image, (x, y), axes, 0, -30, 210, (15, 20, 20), width + 2, cv2.LINE_AA)
            cv2.ellipse(image, (x, y), axes, 0, -30, 210, color, width, cv2.LINE_AA)


class Preview:
    """Write a silent H.264 video using relative source timestamps."""

    def __init__(self, path, source):
        self.path = path
        self.source = source
        self.base = background()
        self.first_pts = None

    def __enter__(self):
        self.container = av.open(str(self.path), mode="w", options={"movflags": "+faststart"})
        return self

    def add(self, image, detections, pts, seconds, calibrated):
        annotate(image, detections)
        sidebar = panel(self.base, detections, seconds, calibrated)
        h = image.shape[0]
        sidebar = cv2.resize(sidebar, (round(h * 488 / 720), h), interpolation=cv2.INTER_AREA)
        combined = np.hstack((image, sidebar))
        # H.264's 4:2:0 format requires even dimensions.
        combined = cv2.copyMakeBorder(
            combined, 0, h % 2, 0, combined.shape[1] % 2, cv2.BORDER_REPLICATE
        )
        if self.first_pts is None:
            self.first_pts = pts
            self.stream = self.container.add_stream("libx264", rate=self.source.average_rate or 30)
            self.stream.height, self.stream.width = combined.shape[:2]
            self.stream.pix_fmt = "yuv420p"
            self.stream.codec_context.time_base = self.source.time_base
            self.stream.options = {"crf": "20", "preset": "veryfast"}
        frame = av.VideoFrame.from_ndarray(combined, format="bgr24")
        frame.pts = pts - self.first_pts
        frame.time_base = self.source.time_base
        self.container.mux(self.stream.encode(frame))

    def __exit__(self, error, *args):
        try:
            if error is None and self.first_pts is not None:
                self.container.mux(self.stream.encode())
        finally:
            self.container.close()
