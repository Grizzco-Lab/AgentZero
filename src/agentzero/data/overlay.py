"""Render a session's video with its aligned actions drawn on every frame.

Meant for eyeballing the alignment: pressed buttons light up, the two stick
dots move and two bars show the gyro rotation over each frame. Frames with
no controller report are marked. A segment's sound, if recorded, is kept so
it can be checked against the picture. Usage::

    uv run agentzero-overlay <session_dir> [-o out.mp4]
"""

import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.dataset import HEIGHT, WIDTH, decodable_frames, open_video
from agentzero.data.session import Segment, load_session

GYRO_FULL_SCALE_DPS = 300.0
"""Angular rate that fills a gyro bar."""

CHUNK = 64
"""Frames decoded at a time."""

SHORT_NAMES = {
    "sr_right": "SR-R",
    "sl_right": "SL-R",
    "r_stick": "RS",
    "l_stick": "LS",
    "capture": "CAP",
    "sr_left": "SR-L",
    "sl_left": "SL-L",
}
"""Button labels that would not fit their box."""


def draw_actions(image: Image.Image, segment: Segment, index: int, title: str) -> None:
    """Draw the actions of frame ``index`` of ``segment`` onto ``image``."""
    actions = segment.actions
    w, h = image.size
    s = h / 360  # the layout below is sized for 360 pixels tall
    font = ImageFont.load_default(size=10 * s)
    draw = ImageDraw.Draw(image, "RGBA")

    seconds = (actions.time_ms[index] - segment.start_unix_ms) / 1000
    draw.rectangle((0, 0, w, 38 * s), (0, 0, 0, 190))
    draw.text((8 * s, 6 * s), f"{title}  frame {index}  {seconds:.3f} s", "white", font)
    if not actions.mask[index]:
        draw.text((8 * s, 22 * s), "NO REPORTS", "red", font)

    top = h - 110 * s
    draw.rectangle((0, top, w, h), (0, 0, 0, 190))

    # Sticks: raw 12-bit, y grows upward
    for (cx, cy), (x, y) in zip(
        ((50 * s, h - 55 * s), (w - 50 * s, h - 55 * s)),
        actions.sticks[index].reshape(2, 2),
    ):
        r = 40 * s
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline="gray", width=2)
        dx, dy = (x - 2048) / 2048 * r, -(y - 2048) / 2048 * r
        draw.ellipse(
            (cx + dx - 5 * s, cy + dy - 5 * s, cx + dx + 5 * s, cy + dy + 5 * s),
            "yellow",
        )

    # Buttons in two rows
    left, right = 100 * s, w - 100 * s
    cols = (len(BUTTON_NAMES) + 1) // 2
    box = (right - left) / cols
    for i, (name, pressed) in enumerate(zip(BUTTON_NAMES, actions.buttons[index])):
        x = left + (i % cols) * box
        y = top + 6 * s + (i // cols) * 26 * s
        rect = (x + 1, y, x + box - 1, y + 22 * s)
        if pressed:
            draw.rectangle(rect, "yellow")
        else:
            draw.rectangle(rect, outline="gray")
        draw.text(
            ((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2),
            SHORT_NAMES.get(name, name.upper()),
            "black" if pressed else "gray",
            font,
            anchor="mm",
        )

    # Gyro bars: rotation over the frame, full scale GYRO_FULL_SCALE_DPS
    full = GYRO_FULL_SCALE_DPS / segment.fps
    mid = (left + right) / 2
    half = (right - left) / 2
    for row, (label, axis) in enumerate((("yaw (gyro z)", 2), ("pitch (gyro y)", 1))):
        y = h - 42 * s + row * 20 * s
        degrees = float(actions.gyro[index, axis])
        end = mid + np.clip(degrees / full, -1, 1) * half
        draw.rectangle((left, y, right, y + 12 * s), outline="gray")
        draw.rectangle((min(mid, end), y, max(mid, end), y + 12 * s), "cyan")
        draw.line((mid, y, mid, y + 12 * s), "white")
        draw.text(
            (left + 4 * s, y + 6 * s),
            f"{label} {degrees:+.2f}°",
            "white",
            font,
            anchor="lm",
        )


def render(
    segment: Segment, output: Path, title: str, h: int = HEIGHT, w: int = WIDTH
) -> None:
    """Write ``segment`` with its actions drawn on every frame to ``output``,
    at ``h`` x ``w`` pixels."""
    decoder = open_video(segment, h, w, dimension_order="NHWC")
    frames = decodable_frames(segment)
    command = ["ffmpeg", "-v", "error", "-y"]
    command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}"]
    command += ["-r", str(segment.fps), "-i", "-"]
    if segment.has_audio:
        # The sound starts with the first frame; keep the frames' span of it
        command += ["-t", str(frames / segment.fps), "-i", str(segment.video)]
        command += ["-map", "0:v", "-map", "1:a:0", "-c:a", "aac"]
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20"]
    ffmpeg = subprocess.Popen([*command, str(output)], stdin=subprocess.PIPE)
    for start in range(0, frames, CHUNK):
        batch = decoder.get_frames_in_range(start, min(start + CHUNK, frames)).data
        for offset, frame in enumerate(batch.numpy()):
            image = Image.fromarray(frame)
            draw_actions(image, segment, start + offset, title)
            ffmpeg.stdin.write(image.tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {output}")


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("session", type=Path, help="session folder")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="output video (default out/<session>.mp4); with several "
        "segments each gets a -01, -02, ... suffix",
    )
    parser.add_argument("--height", type=int, default=HEIGHT, help="output height")
    parser.add_argument("--width", type=int, default=WIDTH, help="output width")
    parser.add_argument("--controller-shift-ms", type=float, default=0.0)
    parser.add_argument(
        "--video-delay-ms", type=float, help="default: the calibrated delay, or 0"
    )
    args = parser.parse_args()

    session = load_session(args.session, args.controller_shift_ms, args.video_delay_ms)
    for k, segment in enumerate(session.segments, 1):
        output = args.output or Path("out") / f"{session.name}.mp4"
        if len(session.segments) > 1:
            output = output.with_stem(f"{output.stem}-{k:02d}")
        output.parent.mkdir(parents=True, exist_ok=True)
        render(segment, output, f"{session.name} #{k}", args.height, args.width)
        print(output)


if __name__ == "__main__":
    main()
