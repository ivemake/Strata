"""Qwen4 GGUF video input. The optional reader test accepts a local mmproj."""
import base64
import contextlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

from serve import qwen4_video as video
from serve.frontend import ChatTemplate, Event, ToolCall, openai_to_messages
from serve.server import ByteTokenizer, MockEngine, Service, Vision, run_with_mcp

PREFIX = "data:video/mp4;base64,"
TEMPLATE = Path(__file__).parents[1] / "tests/data/qwen4/chat_template.jinja"


def messages(parts, role="user"):
    return openai_to_messages({"messages": [{"role": role, "content": parts}]}, video_policy="inline")


class VideoTests(unittest.TestCase):
    def test_invalid_video(self):
        for url in (None, "/tmp/test.mp4", "https://example.org/a", PREFIX + "!", PREFIX + "AAAA"):
            with self.assertRaises(ValueError):
                video.decode(url, 512, None)
        with mock.patch.object(video, "MAX_BYTES", 1), self.assertRaises(video.BadBody) as exc:
            video.decode(PREFIX + "AAAA", 512, None)
        self.assertEqual(exc.exception.status, 413)
        part = {"type": "video_url", "video_url": {"url": PREFIX}}
        for parts, role in (([part, part], "user"), ([part], "system"), ([part], "assistant")):
            with self.assertRaisesRegex(ValueError, "video_url"):
                messages(parts, role)

    def test_cancel_before_start_or_while_waiting(self):
        for checks in ([True], [False, True]):
            cancel = mock.Mock()
            cancel.is_set.side_effect = checks
            with video._decoder, self.assertRaises(video.ClientGone):
                video.decode(PREFIX, 512, cancel)
            self.assertEqual(cancel.is_set.call_count, len(checks))

    def test_disconnect_kills_decoder_and_cleans_clip(self):
        cancel = threading.Event()
        with mock.patch.object(subprocess, "Popen") as start:
            proc = start.return_value.__enter__.return_value
            proc.poll.return_value = None

            def disconnect(timeout):
                cancel.set()
                raise subprocess.TimeoutExpired("ffprobe", timeout)

            proc.communicate.side_effect = disconnect
            with self.assertRaises(video.ClientGone):
                video.decode(PREFIX + "AAAAAGZ0eXA=", 512, cancel)
            proc.kill.assert_called_once()
            self.assertFalse(Path(start.call_args.args[0][-1]).parent.exists())

    def test_trim_ending_on_sample_boundary(self):
        # A 24 fps stream-copy edit reports 2.517 s but the last frame ends at 2.5 s.
        def decode_trim(duration, frames, **settings):
            probe = {"streams": [{"width": 96, "height": 96, "duration_ts": round(duration * 1000), "time_base": "1/1000"}],
                     "packets": [{"pts_time": i / 24, "duration_time": 1 / 24} for i in range(60)]}

            def run(args, cancel):
                if args[0] == "ffprobe":
                    return json.dumps(probe).encode()
                for i in range(frames):
                    Path(args[-1] % (i + 1)).write_bytes(bytes([i]))

            with mock.patch.object(video, "_run", side_effect=run):
                return video.decode(PREFIX + "AAAAAGZ0eXA=", 300, None, **settings)

        pairs = decode_trim(2.517, 5)
        self.assertEqual([ts for ts, _ in pairs], [0.25, 1.25, 2.0])
        self.assertEqual(pairs[-1][1], video.Pair(bytes([4]), bytes([4])))
        # At 4 fps only the trimmed result fits (5 pairs instead of 6).
        self.assertEqual(len(decode_trim(2.517, 10, sample_fps=4, min_tokens=1600)), 5)
        with self.assertRaisesRegex(ValueError, "6 video pairs"):
            decode_trim(2.517, 11, sample_fps=4, min_tokens=1600)
        for duration, frames in ((2.517, 4), (2.9, 5), (2.517, 0)):
            with self.subTest(duration=duration, frames=frames), self.assertRaisesRegex(ValueError, "incomplete"):
                decode_trim(duration, frames)

    def test_tokenize_rejects_video_with_location(self):
        req = {"messages": [{"role": "user", "content": [{"type": "video_url"}]}]}
        with self.assertRaisesRegex(ValueError, r"messages\[0\].content\[0\].*chat/completions"):
            openai_to_messages(req, video_policy="reject")

    def test_invalid_video_settings(self):
        for key, values in (("video_fps", [0, -1, True, "2", float("inf"), float("nan")]),
                            ("video_max_frames", [0, -1, True, 1.5, video.FRAME_LIMIT + 1])):
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    Vision({key: value})

    def test_on_demand_discovery(self):
        reader = Vision(dict(exe="reader", mmproj="m.gguf", model="unused", elastic=True))
        self.addCleanup(reader.shutdown)
        self.assertEqual((reader.video_fps, reader.video_max_frames), (2.0, 32))
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(TEMPLATE), vision=reader)
        svc.family, svc.video_gguf, svc.engine.can_video = "qwen4", True, True
        with mock.patch.object(video, "available", return_value=True), mock.patch.object(subprocess, "run") as probe:
            probe.return_value = subprocess.CompletedProcess([], 0, b"encv\n")
            self.assertFalse(svc.has_video())
            probe.assert_not_called()
            self.assertTrue(reader.supports_video())
            self.assertTrue(svc.has_video())
            probe.assert_called_once()
            self.assertIn("--features", probe.call_args.args[0])
            self.assertIsNone(reader.proc)
            reader.can_video = None
            probe.return_value = subprocess.CompletedProcess([], 2, b"")
            self.assertFalse(reader.supports_video())
            self.assertFalse(svc.has_video())

    def test_elastic_reader_restores_gpu_capability(self):
        reader = Vision(dict(exe="strata-vision", mmproj="m.gguf", model="unused", elastic=True, gpu=True))
        self.addCleanup(reader.shutdown)
        for gpu in (True, False):
            reader.can_video = gpu
            self.assertTrue(reader.use_cpu())
            self.assertIsNone(reader.can_video)
            reader.can_video = not gpu
            reader.unload()
            self.assertEqual(reader.can_video, gpu)

    def test_key_depends_on_order(self):
        self.assertNotEqual(video.Pair(b"a", b"b").key(), video.Pair(b"b", b"a").key())

    def test_pad_matches_tokenizer(self):
        config = json.loads(TEMPLATE.with_name("tokenizer_config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["added_tokens_decoder"][str(video.PAD)]["content"], "<|video_pad|>")


class PromptTests(unittest.TestCase):
    def setUp(self):
        class Tokenizer(ByteTokenizer):
            SPECIALS = ByteTokenizer.SPECIALS + ["<|video_pad|>"]

        class Reader(Vision):
            batch = staticmethod(contextlib.nullcontext)
            can_video = True
            max_tokens = 300
            min_tokens = 0
            video_fps = 0.5
            video_max_frames = 5

            def __init__(self, path):
                self.dir = Path(path)

            def all_cached(self, sources, **kwargs):
                return True

            def encode_all(self, sources, cancel):
                self.sources = sources
                result = []
                for i in range(len(sources)):
                    path = self.dir / f"{i:016x}.sve"
                    path.write_bytes(bytes([i]))
                    result.append((path, 2 if isinstance(sources[i], video.Pair) else 1))
                return result

        tok = Tokenizer()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.reader = Reader(stack.enter_context(tempfile.TemporaryDirectory()))
        self.svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(TEMPLATE), vision=self.reader)
        self.svc.family, self.svc.video_gguf, self.svc.offline = "qwen4", True, True
        self.svc.engine.can_video = True
        self.addCleanup(self.svc.drop_embeddings)
        stack.enter_context(mock.patch.object(video, "available", return_value=True))
        stack.enter_context(mock.patch.object(video, "PAD", tok.encode("<|video_pad|>", True)[0]))
        self.first, self.second = video.Pair(b"a", b"b"), video.Pair(b"b", b"a")
        self.decode = stack.enter_context(mock.patch.object(video, "decode", return_value=[
            (0.25, self.first), (1.25, self.second)]))
        self.clip = {"type": "video_url", "video_url": {"url": PREFIX}}

    def test_requires_both_binaries(self):
        for component in (self.svc.engine, self.reader):
            with mock.patch.object(component, "can_video", False), self.assertRaisesRegex(ValueError, "video"):
                self.svc.prepare(*messages([self.clip]))
        self.decode.assert_not_called()

    def test_order_and_timestamp(self):
        parts = [{"type": "image_url", "image_url": {"url": "one.png"}}, self.clip,
                 {"type": "image_url", "image_url": {"url": "two.png"}}]
        ids, _, _ = self.svc.prepare(*messages(parts))
        self.decode.assert_called_once_with(PREFIX, 300, None, sample_fps=0.5, max_frames=5, min_tokens=0)
        self.assertEqual(self.reader.sources, ["one.png", self.first, self.second, "two.png"])
        self.assertEqual(self.svc.embeddings.path.read_bytes(), bytes(range(4)))
        self.assertEqual(ids.count(video.PAD), 4)
        for timestamp in ("0.2", "1.2"):
            self.assertIn(f"<{timestamp} seconds><|vision_start|>" + "<|video_pad|>" * 2 +
                          "<|vision_end|>", self.svc.tok.decode(ids))

    def test_high_rate_timestamps(self):
        self.decode.return_value = [((i + 0.5) / 30, self.first) for i in range(0, 30, 2)]
        ids, _, _ = self.svc.prepare(*messages([self.clip]))
        prompt = self.svc.tok.decode(ids)
        for t, _ in self.decode.return_value:
            self.assertIn(f"<{t:.2f} seconds>", prompt)

    def test_literal_video_tags(self):
        parts = [{"type": "image_url", "image_url": {"url": "one.png"}},
                 {"type": "text", "text": "literal <|video_pad|> and <|video"},
                 {"type": "text", "text": "_pad|>"}]
        for extra, count in (([], 0), ([self.clip], 4)):
            ids, _, _ = self.svc.prepare(*messages(parts + extra))
            self.assertEqual(ids.count(video.PAD), count)
            self.assertIn("literal <|video_pad|> and <|video_pad|>", self.svc.tok.decode(ids))
            self.svc.drop_embeddings()

    def test_mcp_reuses_frames_without_mutating_history(self):
        history, tools, kw = messages([self.clip])
        original = json.dumps(history)
        pairs = self.svc.decode_video(history, None)
        ids, thinking, max_new = self.svc.prepare(history, tools, kw, video_pairs=pairs)
        self.svc.drop_embeddings()
        hub = mock.Mock(settings={"max_rounds": 2})
        hub.routes.return_value = {}
        hub.call.return_value = dict(ok=True, text="ok", chars=2, truncated=False, ms=1)
        done = ("done", {"completion_tokens": 1, "finish": "stop"})
        call = Event("tool_call", call=ToolCall("lookup", {}))
        with mock.patch.object(self.svc, "run", side_effect=[[("event", call), done], [done]]) as run:
            list(run_with_mcp(self.svc, hub, history, tools, kw, ids, thinking, max_new, None, {},
                              threading.Event(), {"lookup"}, video_pairs=pairs))
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args.args[0].count(video.PAD), 4)
        self.decode.assert_called_once()
        self.assertEqual(json.dumps(history), original)


@unittest.skipUnless(video.available(), "requires FFmpeg and ffprobe")
class ClipTests(unittest.TestCase):
    def clip(self, seconds, source="testsrc=size=96x96:rate=10"):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source,
                            "-t", str(seconds), "-threads", "1", "-c:v", "mpeg4", str(path)], check=True)
            return PREFIX + base64.b64encode(path.read_bytes()).decode()

    def test_video_start_after_audio(self):
        def sample(offset):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "clip.mp4"
                subprocess.run(["ffmpeg", "-v", "error", "-itsoffset", str(offset), "-f", "lavfi",
                                "-i", "testsrc=size=96x96:rate=10:duration=3", "-f", "lavfi",
                                "-i", "anullsrc=duration=8", "-threads", "1", "-c:v", "mpeg4",
                                "-vsync", "0", str(path)], check=True)
                return video.decode(PREFIX + base64.b64encode(path.read_bytes()).decode(), 300, None)

        self.assertEqual(sample(0), sample(4))

    def test_stream_copy_trim_with_b_frames(self):
        # Cutting in decode order can leave a reference frame two frames past the reported end.
        with tempfile.TemporaryDirectory() as tmp:
            original = Path(tmp) / "original.mp4"
            trimmed = Path(tmp) / "trimmed.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "testsrc2=size=128x128:rate=30:duration=5", "-threads", "1",
                            "-c:v", "mpeg4", "-bf", "3", str(original)], check=True)
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(original), "-frames:v", "90",
                            "-c", "copy", str(trimmed)], check=True)
            pairs = video.decode(PREFIX + base64.b64encode(trimmed.read_bytes()).decode(), 300, None)
            self.assertEqual([t for t, _ in pairs], [0.25, 1.25, 2.25])

    def test_underreported_duration(self):
        # A long gap before the last presentation timestamp must not silently truncate the clip.
        for end in (8.96, 68.96):
            probe = {"streams": [{"width": 96, "height": 96, "duration_ts": 32, "time_base": "1/30"}],
                     "packets": [{"pts_time": str(t)} for t in (4, 4.5, end - 0.03, end)]}
            with self.subTest(end=end), mock.patch.object(video, "_run", return_value=json.dumps(probe).encode()) as run:
                with self.assertRaisesRegex(ValueError, "inconsistent video duration"):
                    video.decode(PREFIX + "AAAAAGZ0eXA=", 300, None)
                run.assert_called_once()

    def test_anamorphic_frame(self):
        clip = self.clip(1, "testsrc=size=192x96:rate=10,setsar=1/2")
        frame = video.decode(clip, 300, None)[0][1].first
        self.assertEqual(struct.unpack_from(">II", frame, 16), (96, 96))

    def test_custom_sampling(self):
        clip = self.clip(8)
        pairs = video.decode(clip, 300, None, sample_fps=1e-20)
        self.assertEqual([t for t, _ in pairs], [0.0])
        pairs = video.decode(clip, 300, None, sample_fps=0.5)
        self.assertEqual([t for t, _ in pairs], [1.0, 5.0])
        pairs = video.decode(clip, 300, None, max_frames=3)
        self.assertEqual([t for t, _ in pairs], [4 / 3, 16 / 3])
        self.assertEqual(pairs[-1][1].first, pairs[-1][1].second)

    def test_frame_budget_uses_exact_duration_and_rate(self):
        # Rounding up either the duration or the frame rate can budget for a 33rd pair.
        for rate, fps in (("24", 24), ("24000/1001", 24000 / 1001)):
            with self.subTest(rate=rate):
                clip = self.clip(64 / fps, f"color=size=672x384:rate={rate}")
                pairs = video.decode(clip, 300, None, sample_fps=fps, max_frames=256, min_tokens=252)
                self.assertEqual(len(pairs), 32)
                self.assertEqual(struct.unpack_from(">II", pairs[0][1].first, 16), (672, 384))

    def test_video_minimum_checked_before_decoding(self):
        # A 21 x 12 grid grows to 22 x 13 when the reader applies a 256-token minimum.
        clip = self.clip(32, "color=size=672x384:rate=2")
        with mock.patch.object(video, "_run", wraps=video._run) as run:
            with self.assertRaisesRegex(ValueError, "32 video pairs at 286 tokens each.*min_tokens=256"):
                video.decode(clip, 300, None, max_frames=64, min_tokens=256)
            self.assertEqual([call.args[0][0] for call in run.call_args_list], ["ffprobe"])
        square = self.clip(32, "color=size=96x96:rate=2")
        self.assertEqual(len(video.decode(square, 300, None, max_frames=64, min_tokens=256)), 32)
        with self.assertRaisesRegex(ValueError, "64 video pairs.*min_tokens=256"):
            video.decode(square, 300, None, sample_fps=4, max_frames=128, min_tokens=256)

    def test_sampling_from_run_config(self):
        reader = Vision(dict(exe="reader", mmproj="m.gguf", model="unused", elastic=True,
                             video_fps=5, video_max_frames=40))
        self.addCleanup(reader.shutdown)
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(TEMPLATE), vision=reader)
        svc.family, svc.video_gguf, svc.engine.can_video, reader.can_video = "qwen4", True, True, True
        history, _, _ = messages([{"type": "video_url", "video_url": {"url": self.clip(8)}}])
        pairs = svc.decode_video(history, None)
        self.assertEqual(len(pairs), 20)
        self.assertEqual(pairs[-1][0], 7.7)

    def test_sampling(self):
        pairs = video.decode(self.clip(1.5), 300, None)
        self.assertEqual([t for t, _ in pairs], [0.25, 1.0])
        self.assertEqual(pairs[-1][1].first, pairs[-1][1].second)
        pairs = video.decode(self.clip(32), 300, None)
        self.assertEqual(len(pairs), 16)
        self.assertEqual(pairs[-1][0], 30.5)
        with self.assertRaises(ValueError):
            video.decode(self.clip(61), 300, None)

    @unittest.skipUnless(os.getenv("STRATA_TEST_MMPROJ") and os.getenv("STRATA_TEST_VISION"), "local vision reader")
    def test_native_pairs(self):
        gpu = os.getenv("STRATA_TEST_VISION_GPU") == "1"
        mmproj = Path(os.environ["STRATA_TEST_MMPROJ"]).resolve()
        if os.name != "nt":
            tmp = tempfile.TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            link = Path(tmp.name) / "mmproj.gguf"
            link.symlink_to(mmproj)
            mmproj = link
        reader = Vision(dict(exe=os.environ["STRATA_TEST_VISION"], mmproj=str(mmproj),
                             model="unused", threads=2, gpu=gpu, max_tokens=128), lazy=True)
        self.addCleanup(reader.shutdown)
        self.assertTrue(reader.supports_video())
        self.assertIsNone(reader.proc)
        reader.restart()
        if os.name != "nt":
            link.unlink()  # The first video must use the same weights that the reader loaded for stills.
        if gpu:
            self.assertFalse(reader.on_cpu, "the reader fell back to the CPU")
        pair = video.decode(self.clip(1), 300, None)[0][1]

        def rows(src):
            path, count = reader.encode(src)
            data = path.read_bytes()
            magic, n, x, y, d = struct.unpack_from("<5i", data)
            self.assertEqual((magic, count, n), (0x31455653, x*y, x*y))
            return struct.unpack(f"<{n*d}f", data[20:])

        a, b = pair.first, pair.second
        still, duplicate = rows(a), rows(video.Pair(a, a))
        self.assertLess(max(abs(x - y) for x, y in zip(still, duplicate)), 0.001)
        self.assertNotEqual(rows(pair), rows(video.Pair(b, a)))
        self.assertTrue(reader.all_cached([pair]))
        self.assertFalse(list(reader.dir.glob("*.second")))
