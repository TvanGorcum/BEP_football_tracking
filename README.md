# Football tracking

Turn a match video into timestamped pitch coordinates for players, goalkeepers, referees and the ball. Export a CSV or add a silent MP4 with a synchronized minimap. Processing stays on your computer.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/pitch-map.jpg">
  <img src="docs/demo.webp" alt="Netherlands–Türkiye. Blue markers follow players, a gold diamond marks the referee and a red circle follows the ball on the pitch map.">
</picture>

[Watch the MP4](docs/netherlands-turkiye.mp4) · [Full-size still](docs/pitch-map.jpg) · [Matching CSV](docs/positions.csv)

## Run it

From the repository root, use a Python 3.11 or 3.12 virtual environment. Install the dependencies and open the desktop form.

```sh
python -m pip install -r requirements.txt
python -m Tool
```

Choose a video, output folder and optional time range. Check **Include MP4 with pitch map** for the preview. The form needs Tk. The command line works without it.

To reproduce the example or process your own clip, pass a video path directly.

```sh
python -m Tool No-Bells-Just-Whistles-main/examples/short_sample_nl_match.mp4 --duration 1.8 --visualize
python -m Tool "match.mp4" --start 120 --duration 15 --output results
```

Omit `--start` and `--duration` for the whole video. Try a short clip first, especially on CPU. Run `python -m Tool --help` for detection thresholds.

The first run downloads and verifies the [object detector](https://huggingface.co/boxerab/gst-python-ml-football) and [pitch model](https://huggingface.co/SzymonKulpinski/football-pitch-detection-onnx) in `YOLO_weights/` (381 MB total, AGPL-3.0). Subsequent runs work offline.

## Read the results

Each run creates a new folder under `outputs/` by default. In `positions.csv`, filter for `status=ok` to get the same positions shown in `preview.mp4`.

| Columns | Meaning |
| --- | --- |
| `frame`, `time_s` | Zero-based frame within the export and seconds from the start of the source video. |
| `class`, `track_id` | Object type and short-term ID. The ball uses 0. People can switch IDs after cuts or occlusion. |
| `x_m`, `y_m` | Metres from the upper-left corner of the map. X increases right to 105, Y increases down to 68. |
| `x_px`, `y_px` | Source pixel at the bottom centre of a person's box or the centre of the ball. |
| `method`, `confidence` | Detector score or image similarity for a `template` ball match up to 0.2 s after a detection. |

Use wide shots with visible pitch markings. A fresh projection is fitted each frame. Close-ups, airborne balls and misclassifications can produce gaps or errors. Off-camera players have no estimated positions. Blank metre values mean `outside` the pitch or `uncalibrated`. A `no_detections` row preserves an empty frame's timestamp.

Run the offline tests with `python -m unittest discover -s tests`. The original notebooks and [research dependencies](requirements-research.txt) are separate from the tracking app.
