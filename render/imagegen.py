"""AI illustrations (Nano Banana, Gemini API) behind a beat, from the job's image prompt.

The key is the secret GEMINI_IMAGE_API_KEY (a paid Google project kept apart from the engine's free one).
Prompts come encrypted in the job and are never printed; errors never include the key."""

import base64
import os

import httpx

API = "https://generativelanguage.googleapis.com/v1beta"


def available() -> bool:
    return bool(os.environ.get("GEMINI_IMAGE_API_KEY"))


def generate(prompt: str, *, model: str, aspect_ratio: str, client: httpx.Client | None = None) -> bytes:
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseModalities": ["IMAGE"], "imageConfig": {"aspectRatio": aspect_ratio}}}
    try:
        r = (client or httpx.Client()).post(f"{API}/models/{model}:generateContent", json=body, timeout=180,
                                            headers={"x-goog-api-key": os.environ["GEMINI_IMAGE_API_KEY"]})
    except httpx.HTTPError as exc:
        raise RuntimeError(f"image API: {type(exc).__name__}") from None
    if r.status_code >= 400:
        raise RuntimeError(f"image API: HTTP {r.status_code}")
    data = r.json()
    for cand in data.get("candidates", []):
        for part in cand.get("content", {}).get("parts", []):
            if inline := part.get("inlineData") or part.get("inline_data"):
                return base64.b64decode(inline["data"])
    reason = (data.get("candidates") or [{}])[0].get("finishReason") or data.get("promptFeedback", {}).get("blockReason")
    raise RuntimeError(f"image API: no image ({reason or 'no reason given'})")
