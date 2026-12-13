"""Which voice reference a job uses: the founder's in the job's language, else review-only."""

import base64
from pathlib import Path

from render import video


def _fake_ffmpeg(cmd):
    Path(cmd[-1]).write_bytes(b"wav")


def test_english_job_uses_the_english_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "run", _fake_ffmpeg)
    for k, v in {"VOICE_REFERENCE_OPUS_B64": "ar", "VOICE_REFERENCE_TEXT": "نص",
                 "VOICE_REFERENCE_EN_OPUS_B64": "en", "VOICE_REFERENCE_EN_TEXT": "Hello there."}.items():
        monkeypatch.setenv(k, base64.b64encode(v.encode()).decode() if k.endswith("B64") else v)
    _, text, who, reason = video.reference(tmp_path, "en")
    assert (text, who, reason) == ("Hello there.", "founder", None)
    _, text, who, reason = video.reference(tmp_path, "ar")
    assert (text, who, reason) == ("نص", "founder", None)


def test_english_job_without_an_english_reference_is_review_only(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "run", _fake_ffmpeg)
    monkeypatch.setenv("VOICE_REFERENCE_OPUS_B64", base64.b64encode(b"ar").decode())
    monkeypatch.setenv("VOICE_REFERENCE_TEXT", "نص")
    monkeypatch.delenv("VOICE_REFERENCE_EN_OPUS_B64", raising=False)
    monkeypatch.delenv("VOICE_REFERENCE_EN_TEXT", raising=False)
    _, text, who, reason = video.reference(tmp_path, "en")
    assert text == "نص" and who == "founder (Arabic reference)" and "English voice sample" in reason
