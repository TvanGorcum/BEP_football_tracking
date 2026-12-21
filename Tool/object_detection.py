"""Decode the football detector and associate visible people between frames."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

LABELS = ("ball", "goalkeeper", "player", "referee")


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]
    method: str = "detector"
    track_id: int = 0
    xy: tuple[float, float] | None = None
    status: str = "uncalibrated"

    @property
    def anchor(self):
        left, top, right, bottom = self.box
        y = (top + bottom) / 2 if self.label == "ball" else bottom
        return (left + right) / 2, y

    @property
    def height(self):
        return self.box[3] - self.box[1]


def detect(prediction, offset, scale, shape, confidence, ball_confidence):
    """Apply NMS across human classes. A ball overlapping a player is valid."""
    scores = prediction[4:].max(axis=0)
    classes = prediction[4:].argmax(axis=0)
    keep = scores >= np.where(classes == 0, ball_confidence, confidence)
    candidates = []
    for (cx, cy, w, h), cls, score in zip(prediction[:4, keep].T, classes[keep], scores[keep]):
        centre = (np.array([cx, cy]) - offset) * scale
        radius = np.array([w, h]) * scale / 2
        left, top = np.maximum(centre - radius, 0)
        right, bottom = np.minimum(centre + radius, (shape[1], shape[0]))
        if right > left and bottom > top:
            candidates.append(Detection(LABELS[cls], float(score), (left, top, right, bottom)))

    people = [d for d in candidates if d.label != "ball"]
    boxes = [(x, y, r - x, b - y) for x, y, r, b in (d.box for d in people)]
    indices = cv2.dnn.NMSBoxes(boxes, [d.confidence for d in people], 0.0, 0.5)
    result = [people[i] for i in indices]
    ball = max(
        (d for d in candidates if d.label == "ball"), key=lambda d: d.confidence, default=None
    )
    if ball is not None:
        result.append(ball)
    return result


class BallTracker:
    """Reacquire a small ball from local image evidence between detections."""

    def __init__(self):
        self.template = None

    def update(self, detections, image, time):
        ball = next((d for d in detections if d.label == "ball"), None)
        height, width = image.shape[:2]
        if ball:
            x, y = map(round, ball.anchor)
            radius = round(max(ball.height, ball.box[2] - ball.box[0]) * 0.7)
            self.template = None
            if radius >= 3 and radius <= min(x, y, width - x, height - y):
                patch = image[y - radius : y + radius, x - radius : x + radius]
                if patch.std(axis=(0, 1)).max() > 5:
                    self.template = patch.copy()
                    self.last = x, y
                    self.time = time
            return
        if self.template is None or time - self.time > 0.2:
            return
        # Compare with the last detector patch, never a previous template match.
        radius = self.template.shape[0] // 2
        x, y = self.last
        reach = 4 * radius
        left, top = max(x - reach, 0), max(y - reach, 0)
        region = image[top : y + reach, left : x + reach]
        if min(region.shape[:2]) < 2 * radius:
            self.template = None
            return
        scores = cv2.matchTemplate(region, self.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
        if score < 0.8:
            self.template = None
            return
        x, y = left + dx + radius, top + dy + radius
        self.last = x, y
        box = (x - radius, y - radius, x + radius, y + radius)
        detections.append(Detection("ball", score, box, method="template"))


@dataclass
class Track:
    detection: Detection
    time: float
    velocity: np.ndarray
    role: str | None = None


class Tracker:
    """Short, clip-local identities. Predictions are only for matching."""

    def __init__(self):
        self.tracks = {}
        self.next_id = 1  # Zero is reserved for the single match ball.

    def update(self, detections, time):
        people = [d for d in detections if d.label != "ball"]
        self.tracks = {i: t for i, t in self.tracks.items() if time - t.time <= 0.4}
        ids = list(self.tracks)
        cost = np.full((len(ids), len(people)), 1e6)
        for i, track in enumerate(self.tracks.values()):
            old = track.detection
            predicted = old.anchor + track.velocity * (time - track.time)
            for j, person in enumerate(people):
                distance = np.linalg.norm(person.anchor - predicted)
                size = max(old.height, person.height)
                if distance < size:
                    cost[i, j] = distance / size

        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] < 1:
                people[j].track_id = ids[i]

        for person in people:
            velocity = np.zeros(2)
            role = None
            if person.track_id:
                prev = self.tracks[person.track_id]
                # The detector sometimes flips officials and keepers to "player".
                # Keep a specialised role after two consecutive observations.
                role = prev.role
                if person.label != "player" and person.label == prev.detection.label:
                    role = person.label
                elif person.label == "player" and role:
                    person.label = role
                if time > prev.time:
                    delta = np.subtract(person.anchor, prev.detection.anchor)
                    velocity = 0.5 * (prev.velocity + delta / (time - prev.time))
            else:
                person.track_id = self.next_id
                self.next_id += 1
            self.tracks[person.track_id] = Track(person, time, velocity, role)
