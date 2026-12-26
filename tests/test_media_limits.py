"""Peak disk usage while preparing real videos, including discarded encodes."""

import shutil
import subprocess
from pathlib import Path

import pytest
from test_visual_media import make_clip, make_profile, needs_ffmpeg, prepare

from summarizer import media_cache, visual
from summarizer.exceptions import VideoValidationError

pytestmark = needs_ffmpeg
MB = 1024 * 1024


@pytest.fixture(autouse=True, params=["resource", "pipe"])
def limit_method(request, monkeypatch):
    if request.param == "pipe":
        monkeypatch.setattr(visual, "resource", None)
    elif visual.resource is None:
        pytest.skip("resource module unavailable")


@pytest.fixture
def clip(tmp_path):
    # The middle segment takes about 2 MiB at first, but < 1 MiB compressed.
    return make_clip(
        tmp_path / "source.mp4", seconds=12, rate="4", size="1280x720", source="color",
        options=("-vf", "noise=alls=60:allf=t:enable='between(t,4,5)'"),
    )


@pytest.fixture
def discarded(monkeypatch):
    """Record all live bytes immediately before each rejected output is unlinked."""
    totals = []
    remove = visual._remove_file

    def record(path):
        totals.append(sum(p.stat().st_size for p in Path(path).parent.glob("visual_*.mp4")))
        remove(path)

    monkeypatch.setattr(visual, "_remove_file", record)
    return totals


def test_rejected_encode_is_bounded_before_compressed_retry(tmp_path, clip, discarded):
    profile = make_profile(max_duration_seconds=4, max_file_mb=1)
    config = {"visual_max_temp_mb": 1, "visual_compression": "auto", "_visual_work_dir": tmp_path}
    _, segments = prepare(clip, profile, config)
    assert len(discarded) == 1 and discarded[0] <= MB
    assert len(segments) == 3
    assert sum(Path(s["path"]).stat().st_size for s in segments) <= MB
    assert all(visual.probe_video(s["path"])["duration"] == pytest.approx(4) for s in segments)


def test_remux_and_previous_segments_count_against_live_limit(tmp_path, clip, discarded):
    mov = shutil.copy(clip, tmp_path / "source.mov")
    profile = make_profile(max_duration_seconds=4, supported_mime_types={"video/mp4"})
    with pytest.raises(VideoValidationError, match="visual-max-temp-mb"):
        media_cache._prepare(mov, profile, {"visual_max_temp_mb": 4})
    assert discarded and max(discarded) <= 4 * MB
    assert Path(mov).is_file()


def test_normalization_is_capped_even_if_encoder_reports_success(tmp_path, clip, monkeypatch, discarded):
    mov = shutil.copy(clip, tmp_path / "source.mov")
    profile = make_profile(supported_mime_types={"video/mp4"})
    run = subprocess.run

    def report_success(cmd, **kwargs):
        if "ffmpeg" in cmd:
            # Even a successful exit cannot establish completeness at the byte ceiling.
            kwargs["check"] = False
            run(cmd, **kwargs)
            return subprocess.CompletedProcess(cmd, 0)
        return run(cmd, **kwargs)

    monkeypatch.setattr(visual.subprocess, "run", report_success)
    with pytest.raises(VideoValidationError, match="visual-max-temp-mb"):
        visual.normalize_video(mov, profile, {"visual_max_temp_mb": 1, "_visual_work_dir": tmp_path})
    assert discarded and max(discarded) <= MB
    assert not list(tmp_path.glob("visual_*.mp4"))
