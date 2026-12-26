"""Visual media preparation, checked with real FFmpeg on generated clips."""

import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from summarizer import media_cache, reuse, visual
from summarizer.exceptions import AudioProcessingError, VideoValidationError

# Fixture commands use the original function so the runs fixture does not count them.
run_tool = subprocess.run

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg is required"
)


def make_profile(**overrides):
    return {**visual.get_visual_profile({}), "max_duration_seconds": 10, **overrides}


def make_clip(path, *, seconds, rate="30", size="64x64", source="testsrc", audio=False, options=()):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"{source}=s={size}:r={rate}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", "sine=r=44100", "-c:a", "aac"]
    cmd += ["-t", str(seconds), "-c:v", "libx264", "-preset", "ultrafast", *options, str(path)]
    run_tool(cmd, check=True, capture_output=True)
    return str(path)


def frame_count(path):
    output = run_tool(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    return int(json.loads(output)["streams"][0]["nb_read_frames"])


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """Keep outputs in tmp_path and record every FFmpeg and ffprobe command."""
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(visual.tempfile, "gettempdir", lambda: str(out))
    commands = []

    def record(cmd, **kwargs):
        commands.append(cmd[cmd.index("ffmpeg"):] if "ffmpeg" in cmd else cmd)
        return run_tool(cmd, **kwargs)

    monkeypatch.setattr(visual.subprocess, "run", record)
    return commands


def count(commands, tool):
    return sum(cmd[0] == tool for cmd in commands)


def prepare(source, profile, config):
    """Run the same sequence as core.main."""
    path = visual.normalize_video(source, profile, config)
    segments = visual.build_visual_segments(path, profile, config)
    results = visual.split_video_segments(path, segments, config)
    for segment in results:
        visual.validate_video_limits(segment["path"], profile, config)
    return path, results


@needs_ffmpeg
@pytest.mark.parametrize("extension, rate, audio", [
    ("mp4", "24000/1001", True),
    ("mp4", "30000/1001", False),
    ("mp4", "60000/1001", False),
    ("webm", "30000/1001", False),
    ("webm", "25", True),
])
def test_segments_stay_within_limit_and_keep_every_frame(tmp_path, runs, rate, audio, extension):
    if extension == "webm":
        # Matroska timestamps are whole milliseconds; an MKV stream has the same grid.
        clip = make_clip(tmp_path / "clip.mkv", seconds=25, rate=rate, audio=audio)
        clip = shutil.move(clip, tmp_path / "clip.webm")
    else:
        clip = make_clip(tmp_path / "clip.mp4", seconds=25, rate=rate, audio=audio)

    _, segments = prepare(str(clip), make_profile(), {})

    assert len(segments) == 3
    assert [s["index"] for s in segments] == [1, 2, 3]
    assert {s["total"] for s in segments} == {3}
    assert sum(frame_count(s["path"]) for s in segments) == frame_count(clip)
    assert all(a["end"] == b["start"] for a, b in zip(segments, segments[1:]))
    # Planning alone must be right: one encode per segment, one probe per file.
    assert count(runs, "ffmpeg") == 3
    assert count(runs, "ffprobe") == 4


@needs_ffmpeg
@pytest.mark.parametrize("limit", [120, 600])
@pytest.mark.parametrize("rate", ["24000/1001", "30000/1001"])
def test_shipped_limits_with_fractional_rates(tmp_path, runs, limit, rate):
    clip = make_clip(tmp_path / "clip.mp4", seconds=limit + 3, rate=rate, size="32x32")
    _, segments = prepare(clip, make_profile(max_duration_seconds=limit), {})
    assert len(segments) == 2
    assert sum(frame_count(s["path"]) for s in segments) == frame_count(clip)


@needs_ffmpeg
def test_unmodified_video_is_probed_once(tmp_path, runs):
    clip = make_clip(tmp_path / "clip.mp4", seconds=2)
    path, segments = prepare(clip, make_profile(), {})
    assert path == segments[0]["path"] == clip
    assert segments[0]["should_delete"] is False
    assert [cmd[0] for cmd in runs] == ["ffprobe"]


@needs_ffmpeg
def test_preparation_cache_respects_current_upload_suffix(tmp_path, runs):
    clip = make_clip(tmp_path / "source.mp4", seconds=2)
    profile = make_profile(visual_input_mode="upload", supported_mime_types={"video/mp4"})
    config = {
        "cache_scope": tmp_path.name, "cache_source_id": "same-bytes",
        "type_of_source": "Local File", "output_dir": str(tmp_path),
    }
    try:
        for name in ("a.mp4", "b.mov", "c.MOV"):
            uploaded = shutil.copy(clip, tmp_path / name)
            config["source_url_or_path"] = uploaded
            with reuse.job(config), media_cache.segments(config, profile) as segments:
                path = Path(segments[0]["path"])
                assert path.is_file() and path.suffix == ".mp4"
            Path(uploaded).unlink()
        assert count(runs, "ffmpeg") == 1  # only the first MOV needs remuxing
    finally:
        reuse.clear_cache(config["cache_scope"], config)


@needs_ffmpeg
def test_replaced_file_is_probed_again(tmp_path, runs):
    config = {}
    clip = make_clip(tmp_path / "clip.mp4", seconds=2)
    visual.validate_video_limits(clip, make_profile(), config)
    make_clip(clip, seconds=12)
    with pytest.raises(VideoValidationError, match="duration is 12s"):
        visual.validate_video_limits(clip, make_profile(), config)


@needs_ffmpeg
@pytest.mark.parametrize("speed, audio, rate", [
    (2, True, "30000/1001"), (1.25, False, "30000/1001"), (0.5, True, "30"),
])
def test_speed_is_applied_while_splitting(tmp_path, runs, speed, audio, rate):
    clip = make_clip(tmp_path / "clip.mp4", seconds=25 * speed, rate=rate, audio=audio)
    path, segments = prepare(clip, make_profile(), {"speed": speed})

    assert path == clip
    assert len(segments) == 3
    assert count(runs, "ffmpeg") == 3
    total = sum(visual.probe_video(s["path"])["duration"] for s in segments)
    assert total == pytest.approx(25, abs=0.15)
    assert bool(visual.probe_video(segments[0]["path"])["audio_codec"]) is audio
    # Labels follow the original video, not the sped-up one.
    second = segments[1]
    assert second["source_start"] == pytest.approx(10 * speed, abs=0.1)
    assert second["timestamp"] == visual.format_visual_timestamp(second["source_start"])


@needs_ffmpeg
def test_short_sped_up_video_keeps_source_labels(tmp_path, runs):
    clip = make_clip(tmp_path / "clip.mp4", seconds=8)
    path, segments = prepare(clip, make_profile(), {"speed": 2})
    assert path != clip
    assert count(runs, "ffmpeg") == 1
    assert (segments[0]["timestamp"], segments[0]["end_timestamp"]) == ("00:00:00", "00:00:08")


@needs_ffmpeg
def test_variable_rate_video_keeps_every_frame(tmp_path, runs):
    # The frame at 9.5 s is held across the first cut, until 12 s.
    clip = make_clip(
        tmp_path / "clip.mp4", seconds=25,
        options=("-vf", "select='lt(t,9.51)+gte(t,12)'", "-fps_mode", "vfr"),
    )
    _, segments = prepare(clip, make_profile(), {})
    assert segments[-1]["end"] == pytest.approx(25, abs=0.1)
    assert sum(frame_count(s["path"]) for s in segments) == frame_count(clip)


@needs_ffmpeg
def test_slow_split_preserves_dense_frames_of_variable_rate_video(tmp_path, runs):
    # Two seconds at 30 fps followed by 58 seconds at 1 fps. The ~2 fps
    # whole-file average is not representative of the opening passage.
    clip = make_clip(
        tmp_path / "dense.mp4", seconds=60,
        options=("-vf", "select='lt(t,2)+not(mod(n,30))'", "-fps_mode", "vfr"),
    )
    path, segments = prepare(clip, make_profile(), {"speed": 0.5})
    assert path == clip and len(segments) > 1
    frames = run_tool(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "frame=pts_time", "-of", "json", segments[0]["path"]],
        check=True, capture_output=True, text=True,
    )
    timestamps = [float(f["pts_time"]) for f in json.loads(frames.stdout)["frames"]]
    assert timestamps[:60] == pytest.approx([n / 15 for n in range(60)], abs=0.001)
    assert sum(frame_count(s["path"]) for s in segments) == frame_count(clip)


@needs_ffmpeg
def test_segment_over_the_limit_is_shortened_without_a_gap(tmp_path, runs, monkeypatch):
    # Unaligned cuts reproduce the original bug: 10 s of 29.97 fps video lasts 10.01 s.
    monkeypatch.setattr(visual, "_frame_boundary", lambda target, *_: target)
    clip = make_clip(tmp_path / "clip.mp4", seconds=25, rate="30000/1001")
    _, segments = prepare(clip, make_profile(), {})
    assert count(runs, "ffmpeg") == len(segments) + 1
    assert all(a["end"] == b["start"] for a, b in zip(segments, segments[1:]))
    assert len(list((tmp_path / "out").iterdir())) == len(segments) == 3


def make_uneven_clip(path):
    """Black video with noise from 10 s to 20 s, so only the second segment is large."""
    run_tool(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=black:s=1280x720:r=2",
         "-vf", "noise=alls=60:allf=t:enable='between(t,10,20)'", "-t", "30",
         "-c:v", "libx264", "-preset", "ultrafast", str(path)],
        check=True, capture_output=True,
    )
    return str(path)


@needs_ffmpeg
def test_only_oversized_segment_is_compressed_or_shortened(tmp_path, runs):
    clip = make_uneven_clip(tmp_path / "clip.mp4")
    profile = make_profile(max_file_mb=None)
    _, plain = prepare(clip, profile, {})
    sizes = [visual.probe_video(s["path"])["size_mb"] for s in plain]
    assert sizes[1] > 10 * max(sizes[0], sizes[2])

    # The raw file fits this limit; its base64 payload does not.
    profile = make_profile(max_file_mb=sizes[1] * 1.1)
    runs.clear()
    _, segments = prepare(clip, profile, {"visual_compression": "auto"})
    assert len(segments) == 3
    assert [("30" in cmd) for cmd in runs if cmd[0] == "ffmpeg"] == [False, False, True, False]

    runs.clear()
    _, segments = prepare(clip, profile, {"visual_compression": "off"})
    assert len(segments) > 3
    assert segments[0]["end"] == 10 and segments[-1]["start"] == 20
    assert sum(frame_count(s["path"]) for s in segments) == frame_count(clip)

    runs.clear()
    _, segments = prepare(clip, {**profile, "visual_input_mode": "upload"}, {})
    assert len(segments) == 3
    assert count(runs, "ffmpeg") == 3


@needs_ffmpeg
def test_impossible_size_limit_stops_early_and_cleans_up(tmp_path, runs):
    clip = make_uneven_clip(tmp_path / "clip.mp4")
    with pytest.raises(VideoValidationError, match="base64 payload is estimated"):
        prepare(clip, make_profile(max_file_mb=0.05), {})
    assert not list((tmp_path / "out").iterdir())


@needs_ffmpeg
def test_invalid_video_leaves_no_partial_output(tmp_path, runs):
    broken = tmp_path / "clip.avi"
    broken.write_bytes(b"not a video")
    with pytest.raises(AudioProcessingError, match="Failed to remux video"):
        visual.normalize_video(str(broken), make_profile(), {})
    assert not list((tmp_path / "out").iterdir())


@needs_ffmpeg
def test_temporary_budget_aborts_split_and_removes_all_output(tmp_path, runs):
    clip = make_clip(tmp_path / "limit.mp4", seconds=3)
    profile = make_profile(max_duration_seconds=1)
    with pytest.raises(VideoValidationError, match="visual-max-temp-mb"):
        prepare(clip, profile, {"visual_max_temp_mb": 0.0001})
    assert not list((tmp_path / "out").iterdir())


def test_payload_check_follows_the_transport():
    size = 80 * 1024 * 1024
    config = {"visual_max_size_mb": 100}
    with pytest.raises(VideoValidationError, match="payload is estimated at 107.2 MB"):
        visual.check_payload_size(size, make_profile(), config)
    upload = make_profile(visual_input_mode="upload")
    visual.check_payload_size(size, upload, config)
    # OpenAI Files has a fixed ceiling whatever the configured limit.
    with pytest.raises(VideoValidationError, match="512 MB limit"):
        visual.check_payload_size(600 * 1024 * 1024, upload, {"visual_max_size_mb": 1000})


def test_auto_compression_uses_the_payload_size():
    probe = {"duration": 5.0, "size_mb": 80.0, "container": "mp4"}
    config = {"visual_compression": "auto"}
    with patch("summarizer.visual.probe_video", return_value=probe), \
         patch("subprocess.run") as run:
        assert visual.normalize_video("a.mp4", make_profile(), config) != "a.mp4"
        run.assert_called_once()
        upload = make_profile(visual_input_mode="upload")
        assert visual.normalize_video("a.mp4", upload, config) == "a.mp4"


@pytest.mark.parametrize("duration, chunk, overlap", [
    (3.5, 3, 2.5), (10.02, 10, 0), (10.02, 10, 9.9), (4.2, 1, 0.5), (0.5, 10, 0),
])
def test_planner_covers_the_video_for_awkward_tails(duration, chunk, overlap):
    probe = {"duration": duration, "fps": 30}
    config = {"visual_chunk_seconds": chunk, "visual_chunk_overlap_seconds": overlap}
    with patch("summarizer.visual.probe_video", return_value=probe):
        segments = visual.build_visual_segments("a.mp4", make_profile(), config)
    assert segments[0]["start"] == 0 and segments[-1]["end"] == duration
    for first, second in zip(segments, segments[1:]):
        assert first["start"] < second["start"] <= first["end"]
    assert all(0 < s["duration"] <= chunk + 1e-9 for s in segments)
