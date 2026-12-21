"""Estimate the image-to-ground homography for the current camera view."""

import cv2
import numpy as np

LENGTH, WIDTH = 105.0, 68.0
RADIUS = 9.15
PENALTY_HALF_WIDTH, GOAL_HALF_WIDTH = 20.16, 9.16


def landmarks():
    """The pose model's 32 landmarks in label order, measured in metres."""
    x, y = LENGTH / 2, WIDTH / 2
    arc = np.sqrt(RADIUS**2 - (16.5 - 11) ** 2)
    box, goal = PENALTY_HALF_WIDTH, GOAL_HALF_WIDTH
    goal_line = [0, y - box, y - goal, y + goal, y + box, WIDTH]
    penalty_area = [y - box, y - arc, y + arc, y + box]
    return np.array(
        [
            *[(0, v) for v in goal_line],
            (5.5, y - goal),
            (5.5, y + goal),
            (11, y),
            *[(16.5, v) for v in penalty_area],
            (x, 0),
            (x, y - RADIUS),
            (x, y + RADIUS),
            (x, WIDTH),
            *[(LENGTH - 16.5, v) for v in penalty_area],
            (LENGTH - 11, y),
            (LENGTH - 5.5, y - goal),
            (LENGTH - 5.5, y + goal),
            *[(LENGTH, v) for v in goal_line],
            (x - RADIUS, y),
            (x + RADIUS, y),
        ],
        dtype=np.float32,
    )


FIELD = landmarks()


def fit_pitch(pixels, metres):
    # A fifth correspondence gives us a check beyond the four required to fit.
    if len(pixels) < 5:
        return None
    matrix, mask = cv2.findHomography(pixels, metres, cv2.USAC_MAGSAC, 2.0)
    if matrix is None or not np.isfinite(matrix).all():
        return None
    inliers = mask.ravel().astype(bool)
    if inliers.sum() < max(5, 0.6 * len(pixels)):
        return None
    # A single painted line cannot constrain a 2D projective mapping.
    if cv2.contourArea(cv2.convexHull(metres[inliers])) < 50:
        return None
    return matrix


def calibrate(prediction, offset, scale, shape):
    # [box centre, size, pitch score, 32 x (x, y, score)] per candidate.
    best = prediction[:, prediction[4].argmax()]
    if best[4] < 0.5:
        return None
    points = best[5:].reshape(-1, 3)
    pixels = (points[:, :2] - offset) * scale
    visible = (
        (points[:, 2] >= 0.5)
        & (pixels >= 0).all(axis=1)
        & (pixels < (shape[1], shape[0])).all(axis=1)
    )
    return fit_pitch(pixels[visible], FIELD[visible])


def project(matrix, point):
    """Never clip out-of-play or uncalibrated positions onto a touchline."""
    if matrix is None:
        return None, "uncalibrated"
    a, b, w = matrix @ (*point, 1)
    if abs(w) < 1e-8:
        return None, "uncalibrated"
    x, y = a / w, b / w
    if not (0 <= x <= LENGTH and 0 <= y <= WIDTH):
        return None, "outside"
    return (x, y), "ok"
