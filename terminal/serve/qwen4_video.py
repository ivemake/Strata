"""Finite inline MP4 input for the Qwen4 GGUF reader. No network or audio."""
import base64
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from serve.server_parts.engines import ClientGone
from serve.server_parts.http_api import BadBody

MAX_BYTES = 64 << 20
MAX_TOKENS = 8192
MAX_PACKETS = 65536  # Bound ffprobe output even for files with many tiny samples.
PAD = 248057
_decoder = threading.BoundedSemaphore(1)  # Video preparation runs before the engine FIFO.


@dataclass(frozen=True)
class Pair:
    first: bytes
    second: bytes

    def key(self):
        # The PNGs already include the selected size. Order matters.
        h = hashlib.sha256(b"ENCV1" + len(self.first).to_bytes(8, "little"))
        h.update(self.first)
        h.update(self.second)
        return h.hexdigest()[:32]


def available():
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def _run(args, cancel):
    if cancel is not None and cancel.is_set():
        raise ClientGone()
    with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as proc:
        deadline = time.monotonic() + 30
        try:
            while True:
                try:
                    output, _ = proc.communicate(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    if cancel is not None and cancel.is_set():
                        raise ClientGone()
                    if time.monotonic() > deadline:
                        raise ValueError("video decoding timed out")
        finally:
            if proc.poll() is None:
                proc.kill()
        if proc.returncode:
            raise ValueError("cannot decode the MP4 video")
        return output


def decode(url, limit, cancel):
    while cancel is None or not cancel.is_set():
        if _decoder.acquire(timeout=0.1):
            try:
                return _decode(url, limit, cancel)
            finally:
                _decoder.release()
    raise ClientGone()


def _decode(url, limit, cancel):
    prefix = "data:video/mp4;base64,"
    if not isinstance(url, str) or not url.startswith(prefix):
        raise ValueError("video_url requires an inline data:video/mp4;base64 URL")
    if len(url) - len(prefix) > 4 * ((MAX_BYTES + 2) // 3):
        raise BadBody(413, "video exceeds 64 MiB")
    try:
        data = base64.b64decode(url[len(prefix):], validate=True)
    except ValueError:
        raise ValueError("invalid base64 video") from None
    if len(data) > MAX_BYTES:
        raise BadBody(413, "video exceeds 64 MiB")
    if data[4:8] != b"ftyp":
        raise ValueError("expected an MP4 video")
    try:
        with tempfile.TemporaryDirectory(prefix="strata-video-") as tmp:
            clip = Path(tmp) / "clip.mp4"
            clip.write_bytes(data)
            # Force the MOV demuxer. Never follow external data references or playlists.
            source = ["-v", "error", "-protocol_whitelist", "file", "-f", "mov", "-max_pixels", str(4096 * 2160),
                      "-enable_drefs", "0", "-threads", "1", "-i", str(clip)]
            w, h, duration, span, interval = _probe(source, cancel)
            count, fps, vf = _sampling(w, h, duration, limit)
            _run(["ffmpeg", "-nostdin", "-filter_threads", "1", *source, "-map", "0:V:0", "-an", "-sn",
                  "-vf", vf, "-frames:v", str(count), "-threads", "1", "-pix_fmt", "rgb24",
                  str(Path(tmp) / "%03d.png")], cancel)
            frames = [p.read_bytes() for p in sorted(Path(tmp).glob("*.png"))]
            # An edit can end exactly on the last sampling boundary even when
            # the MP4 duration extends slightly beyond it. Use the actual samples.
            if len(frames) != count:
                boundary = (count - 1) / fps
                tolerance = min(0.25, interval)
                if (not frames or len(frames) != count - 1 or duration - boundary > tolerance
                        or abs(span + interval - boundary) > tolerance):
                    raise ValueError("incomplete video or inconsistent video duration")
                count = len(frames)
    except OSError as e:
        raise ValueError("cannot read video with FFmpeg and ffprobe") from e
    pairs = []
    for i in range(0, count, 2):
        j = min(i + 1, count - 1)
        pairs.append(((i + j) / (2 * fps), Pair(frames[i], frames[j])))
    return pairs


def _probe(source, cancel):
    raw = _run(["ffprobe", "-select_streams", "V:0", "-read_intervals", f"%+#{MAX_PACKETS + 1}",
                "-show_entries", "packet=pts_time,duration_time,flags:"
                "stream=width,height,duration,sample_aspect_ratio:stream_side_data=rotation",
                "-of", "json", *source], cancel)
    try:
        probe = json.loads(raw)
        stream = probe["streams"][0]
        packets = probe["packets"]
        # Presentation order can differ from packet order. Ignore samples discarded by MP4 edits.
        samples = [(float(p["pts_time"]), float(p.get("duration_time", 0)))
                   for p in packets if "D" not in p.get("flags", "")]
        w, h, duration = int(stream["width"]), int(stream["height"]), float(stream["duration"])
        sar = stream.get("sample_aspect_ratio", "1:1")
        a, b = map(int, sar.split(":")) if sar != "N/A" else (1, 1)
        rotated = any(int(item.get("rotation", 0)) % 180 == 90 for item in stream.get("side_data_list", []))
    except (KeyError, IndexError, TypeError, ValueError):
        raise ValueError("cannot read the video dimensions or duration") from None
    if not 0 < duration <= 60 or min(w, h) <= 0 or max(w, h) > 8192 or w * h > 4096 * 2160:
        raise ValueError("video must be at most 60 seconds and 8,847,360 pixels per frame")
    # -frames:v stops at the requested count even if the stream duration omits a long gap.
    if len(packets) > MAX_PACKETS:
        raise ValueError(f"video exceeds {MAX_PACKETS:,} video packets")
    if not samples:
        raise ValueError("video has no presentation timestamps")
    start, _ = min(samples)
    last, interval = max(samples)
    # Stream-copy cuts can retain a future reference frame past the edit.
    span = last - start
    slack = min(0.25, 3 * duration / len(samples))
    if span > min(60, duration + slack):
        raise ValueError("incomplete video or inconsistent video duration")
    # The reader ignores pixel aspect metadata. Fit the displayed picture in square pixels.
    if a > 0 and b > 0:
        w, h = w * min(1, a / b), h * min(1, b / a)
    if rotated:
        w, h = h, w
    return w, h, duration, span, interval


def _sampling(w, h, duration, limit):
    count = min(32, math.ceil(duration * 2))
    fps = min(2, count / duration)
    budget = min(limit or MAX_TOKENS, MAX_TOKENS // ((count + 1) // 2))
    scale = min(1, math.sqrt(budget * 1024 / (w * h)))
    nx, ny = max(1, int(w * scale / 32)), max(1, int(h * scale / 32))
    if nx * ny > budget:
        raise ValueError("video aspect ratio exceeds the visual token budget")
    fit = min(32 * nx / w, 32 * ny / h)
    sw, sh = max(1, round(w * fit)), max(1, round(h * fit))
    # Sample from the first video frame even when an audio track starts earlier.
    vf = (f"setpts=PTS-STARTPTS,fps={fps:.12g}:start_time=0:round=up,scale={sw}:{sh}:flags=bicubic,"
          f"setsar=1,pad={32 * nx}:{32 * ny}:(ow-iw)/2:(oh-ih)/2")
    return count, fps, vf


def expand(messages, pairs):
    """Render one timestamp per pair and collect all media in prompt order."""
    result, media = [], []
    for msg in messages:
        if isinstance(msg.get("content"), list):
            items = []
            for part in msg["content"]:
                if part["type"] == "video":
                    # Qwen4VLProcessor c93e56b uses the midpoint of each pair.
                    for timestamp, pair in pairs:
                        items.extend([{"type": "text", "text": f"<{timestamp:.1f} seconds>"}, {"type": "video"}])
                        media.append(pair)
                else:
                    items.append(part)
                    if part["type"] == "image":
                        media.append(part["source"])
            msg = dict(msg, content=items)
        result.append(msg)
    return result, media
