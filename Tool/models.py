"""Load the two pinned YOLO exports and share their letterboxed input."""

import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import onnxruntime as ort

CACHE = Path(__file__).resolve().parents[1] / "YOLO_weights"
MODELS = {
    "football.onnx": (
        (
            "https://huggingface.co/boxerab/gst-python-ml-football/resolve/"
            "6ff6c36efe5d319d53dde44b2a93377caba74172/football.onnx"
        ),
        "80c093f8f67e866232f3e31e71809071cf4f6c97914ab7c0cd82cbb8d6e30dfb",
    ),
    "pitch.onnx": (
        (
            "https://huggingface.co/SzymonKulpinski/football-pitch-detection-onnx/resolve/"
            "43bbb4cae8fd525e4dbdc91f456262c7c67dbe45/football-pitch-detection.onnx"
        ),
        "49a3363bd132752d4b96751ab4b69eadcd5135f65fae0cc43d81ed2537b44484",
    ),
}
SIZE = 640


def verify(path, expected):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Checksum mismatch for {path}. Move it aside and retry.")


def model_path(name, report):
    url, digest = MODELS[name]
    path = CACHE / name
    if path.exists():
        verify(path, digest)
        return path

    report(f"Downloading {name}...")
    CACHE.mkdir(parents=True, exist_ok=True)
    # A failed or interrupted download must never be treated as a cached model.
    with tempfile.TemporaryDirectory(dir=CACHE) as folder:
        tmp = Path(folder) / name
        try:
            with urlopen(url, timeout=60) as response, tmp.open("wb") as file:
                shutil.copyfileobj(response, file, length=1024 * 1024)
        except OSError as exc:
            raise OSError(f"Could not download {name}. Save {url} to {path}. {exc}") from exc
        verify(tmp, digest)
        tmp.replace(path)
    return path


def load_model(name, report):
    path = model_path(name, report)
    report(f"Loading {name}...")
    providers = [
        p
        for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
        if p in ort.get_available_providers()
    ]
    session = ort.InferenceSession(str(path), providers=providers)
    input_name = session.get_inputs()[0].name

    def predict(blob):
        return session.run(None, {input_name: blob})[0][0]

    return predict


def preprocess(frame):
    """Return one RGB tensor plus the transform back to source pixels."""
    height, width = frame.shape[:2]
    ratio = SIZE / max(width, height)
    w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
    x, y = (SIZE - w) // 2, (SIZE - h) // 2
    padded = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    padded[y : y + h, x : x + w] = cv2.resize(frame, (w, h))
    blob = cv2.dnn.blobFromImage(padded, 1 / 255, swapRB=True)
    return blob, np.array([x, y]), np.array([width / w, height / h])
