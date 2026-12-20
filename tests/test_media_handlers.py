from unittest.mock import patch

import pytest

from summarizer.exceptions import ConfigurationError
from summarizer.handlers import audio_tempo_filter, process_audio_file
from summarizer.visual import normalize_video


@pytest.mark.parametrize("speed, expected", [
    (1, ""), (0.25, "atempo=0.5,atempo=0.5"), (3, "atempo=2,atempo=1.5"),
])
def test_audio_and_visual_use_the_same_tempo(speed, expected):
    probe = {"container": "mp4", "audio_codec": "aac"}
    with patch("subprocess.run") as run, patch("summarizer.visual.probe_video", return_value=probe):
        process_audio_file("video.mp4", "out.mp3", speed)
        normalize_video("video.mp4", {}, {"speed": speed})
    assert run.call_count == (2 if expected else 1)
    for call in run.call_args_list:
        cmd = call.args[0]
        if expected:
            assert cmd[cmd.index("-filter:a") + 1] == expected
        else:
            assert "-filter:a" not in cmd


@pytest.mark.parametrize("speed", [0, -1, "bad", "inf", "nan"])
def test_invalid_tempo_is_rejected_before_building_filter(speed):
    with pytest.raises(ConfigurationError, match="speed"):
        audio_tempo_filter(speed)
