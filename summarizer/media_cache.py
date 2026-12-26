"""Media owned by the pipeline is kept private until eviction and the last reader."""

import hashlib
import shutil
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

from . import reuse, visual
from .config import DEFAULT_CONFIG
from .exceptions import VideoValidationError


class Media:
    def __init__(self):
        self.folder = None
        self.size = 0

    def take(self, path):
        if self.folder is None:
            self.folder = tempfile.TemporaryDirectory(prefix="summarize-media-")
        target = Path(self.folder.name) / Path(path).name
        shutil.move(path, target)
        self.size += target.stat().st_size
        return str(target)


def _download(config):
    download = Media()
    if resolver := config.get("_download_video"):
        path, owned = resolver(), True
    else:
        path, owned = visual.resolve_video_source(config)
    if not owned:
        download.path = path
        download.version = config["_reuse_run"]
        return download
    try:
        download.path = download.take(path)
    finally:
        Path(path).unlink(missing_ok=True)
    digest = hashlib.sha256()
    with open(download.path, "rb") as video:
        for block in iter(lambda: video.read(1024 * 1024), b""):
            digest.update(block)
    download.version = digest.hexdigest()
    return download


def _prepare(path, profile, config):
    prepared = Media()
    prepared.segments = []
    with ExitStack() as cleanup:
        workspace = cleanup.enter_context(tempfile.TemporaryDirectory(prefix="summarize-prepare-"))
        config = dict(config, _visual_work_dir=workspace)
        normalized = visual.normalize_video(path, profile, config)
        if normalized != path:
            cleanup.callback(Path(normalized).unlink, missing_ok=True)
            config["_normalized_mb"] = Path(normalized).stat().st_size / (1024 * 1024)
            limit = config.get("visual_max_temp_mb", DEFAULT_CONFIG["visual_max_temp_mb"])
            if config["_normalized_mb"] > limit:
                raise VideoValidationError(f"Normalized video exceeds visual-max-temp-mb ({limit} MB)")
        plan = visual.build_visual_segments(normalized, profile, config)
        if len(plan) > 1 and not profile.get("supports_chunking"):
            visual.validate_video_limits(normalized, profile, config)
        segments = visual.split_video_segments(normalized, plan, config)
        for segment in segments:
            if segment.get("should_delete"):
                cleanup.callback(Path(segment["path"]).unlink, missing_ok=True)
        for segment in segments:
            segment_path = segment["path"]
            visual.validate_video_limits(segment_path, profile, config)
            # Unmodified local uploads have a fresh temporary path on each run.
            stored = None if segment_path == path else prepared.take(segment_path)
            prepared.segments.append(dict(segment, path=stored, should_delete=False))
        prepared.size += len(segments) * 512
    return prepared


def preparation_key(config, profile):
    return (
        profile.get("visual_input_mode"),
        profile.get("max_duration_seconds"),
        profile.get("max_file_mb"),
        config.get("speed", 1.0),
        config.get("visual_compression"),
        config.get("visual_chunk_seconds"),
        config.get("visual_chunk_overlap_seconds"),
    )


@contextmanager
def segments(config, profile):
    if config.get("type_of_source") == "Local File" and not config.get("_download_video"):
        # Never pass another job's short-lived upload path to a concurrent reader.
        source = _download(config)
    else:
        source = reuse.media(config, "download", config.get("use_proxy", False), lambda: _download(config))
    identity = (source.version, preparation_key(config, profile))
    # Passthrough depends on the upload's suffix even when the bytes (and thus
    # the analysis identity) are the same as a previous upload.
    key = (identity, Path(source.path).suffix.lower())
    prepared = reuse.media(config, "prepared video", key, lambda: _prepare(source.path, profile, config))
    # Hold both owners while the job runs, even if a concurrent Clear evicts them.
    yield [dict(item, path=item["path"] or source.path, version=identity) for item in prepared.segments]
