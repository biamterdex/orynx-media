"""AI illustrations: the request, the image, errors without the key, and the on-screen label."""

import base64
import json

import httpx
import pytest

from render import imagegen, video


def test_generate(monkeypatch):
    monkeypatch.setenv("GEMINI_IMAGE_API_KEY", "SECRETKEY")
    seen = {}

    def handler(request):
        seen["body"], seen["key"], seen["url"] = json.loads(request.content), request.headers["x-goog-api-key"], str(request.url)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"inlineData": {"data": base64.b64encode(b"IMG").decode()}}]}}]})

    out = imagegen.generate("a robot", model="m", aspect_ratio="9:16", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert out == b"IMG" and seen["key"] == "SECRETKEY" and "SECRETKEY" not in seen["url"]
    assert seen["body"]["generationConfig"]["imageConfig"] == {"aspectRatio": "9:16"}


def test_errors_never_show_the_key(monkeypatch):
    monkeypatch.setenv("GEMINI_IMAGE_API_KEY", "SECRETKEY")
    c = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(403, text="SECRETKEY denied")))
    with pytest.raises(RuntimeError) as exc:
        imagegen.generate("x", model="m", aspect_ratio="9:16", client=c)
    assert "SECRETKEY" not in str(exc.value) and "403" in str(exc.value)


def test_ai_label_is_drawn_inside_the_safe_zone(tmp_path):
    problems = []
    beat = {"screen": "روبوت يرتب الصناديق", "source": "The Robot Report"}
    with_label = video.static_overlay(0, beat, True, "orynxrobotics.com", tmp_path, problems, ai_label="صورة توضيحية بالذكاء الاصطناعي")
    from PIL import Image
    img = Image.open(with_label)
    plain = Image.open(video.static_overlay(1, beat, True, "orynxrobotics.com", tmp_path, problems))
    assert not problems
    box = (0, 140, video.W, 190)
    assert img.crop(box).tobytes() != plain.crop(box).tobytes()  # the label is there
