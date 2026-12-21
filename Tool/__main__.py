"""Run with a video path for the CLI or without arguments for the desktop form."""

import argparse
import sys
from pathlib import Path

import av

from .video_processor import Settings, run


def parser():
    cli = argparse.ArgumentParser(
        prog="python -m Tool",
        description="Export pitch positions from a football video. Omit the path for the desktop form.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    cli.add_argument("video", type=Path, help="Local match video")
    cli.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Settings.output,
        help="Parent directory for the new run",
    )
    cli.add_argument("--visualize", action="store_true", help="Also write an MP4 with a pitch map")
    cli.add_argument("--start", type=float, default=Settings.start, help="Start time in seconds")
    cli.add_argument("--duration", type=float, help="Seconds to process, otherwise to the end")
    cli.add_argument(
        "--confidence",
        type=float,
        default=Settings.confidence,
        help="Player and referee score threshold",
    )
    cli.add_argument(
        "--ball-confidence",
        type=float,
        default=Settings.ball_confidence,
        help="Ball score threshold",
    )
    return cli


def progress(message):
    if sys.stdout.isatty():
        end = "" if message.startswith("Frame ") else "\n"
        print(f"\r{message:<48}", end=end, flush=True)
    else:
        print(message, flush=True)


def main():
    cli = parser()
    if len(sys.argv) == 1:
        try:
            from .gui import launch
        except ImportError:
            cli.error("The form requires Tk. Install tkinter or pass a video path instead.")
        launch()
        return

    settings = Settings(**vars(cli.parse_args()))
    try:
        folder = run(settings, progress)
    except (ValueError, OSError, av.FFmpegError) as exc:
        cli.error(str(exc))
    except KeyboardInterrupt:
        raise SystemExit("Export cancelled.") from None
    print(f"Saved to {folder}")


if __name__ == "__main__":
    main()
