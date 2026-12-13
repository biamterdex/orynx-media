"""Job (JSON) → 1080×1920 MP4: speaking voice only (SILMA TTS), Pixabay clips or branded motion graphics,
Arabic text (on-screen lines and subtitles) drawn with Pillow + raqm outside the platform safe zones, ffmpeg
composition.

Job shape (written by orynx-content-engine, already approved-quality text; nothing here writes text):
{
  "job_id": "2026-12-02-news-v3",
  "voice": {"lang": "en", "engine": "chatterbox", "exaggeration": 0.5, "cfg_weight": 0.5},
  "stock": {"min_width": 1280, "min_height": 720, "min_duration_s": 4, "categories": [...],
            "preferred_tags": [...], "avoid_tags": [...]},
  "site": "orynxrobotics.com",
  "beats": [{"screen": "…", "subtitle": "…", "voice_script": "…",
             "keywords": ["robot arm"], "source": "The Robot Report", "end": false}, …]
}
The voice speaks `voice.lang` (since 13 Dec 2026 English: the voice script is the English line and the
subtitle its Arabic version; "ar" or no lang: the subtitle is spoken, from a fully vowel-marked voice script
made by the engine's tashkeel pipeline; SILMA's own diacritizer stays off, so it never sees partly marked text).
English is voiced by Chatterbox (engine "chatterbox"), Arabic by SILMA. The founder's voice is cloned from a reference in the secrets, one per language: VOICE_REFERENCE_OPUS_B64 +
VOICE_REFERENCE_TEXT (Arabic), VOICE_REFERENCE_EN_OPUS_B64 + VOICE_REFERENCE_EN_TEXT (English; cloning
English from the Arabic reference garbles it, so without the English one the render is review-only).
With "visuals": {"provider": "gemini", "model": …, "aspect_ratio": "9:16", "label": "…"} beats that carry an
"image_prompt" get an AI illustration (render/imagegen.py, secret GEMINI_IMAGE_API_KEY) with a slow zoom and the
on-screen label; if it fails, Pixabay stock, else motion graphics.
With "recording": {"asset_id": …} the founder's own voice note is used instead of SILMA (render/recording.py),
split into one piece per beat at the pauses; the voice scripts are then only used to place the cuts.
"""

import base64
import io
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw

from . import imagegen, stock
from .text import BRAND, PALETTE, Style, balanced, width, wrap

W, H, FPS = 1080, 1920, 30
SAFE_RIGHT, SAFE_BOTTOM = int(W * 0.85), int(H * 0.80)  # platform buttons: no text right or below
LEFT = 60
TEXT_CX = (LEFT + SAFE_RIGHT - 30) // 2
TEXT_W = SAFE_RIGHT - 30 - LEFT
PAD_S = 0.3
AR_BOLD, AR_REG, EN_BOLD = Style("ar", "bold"), Style("ar", "regular"), Style("en", "bold")
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
SILMA_SAMPLE_TEXT = "ويدقق النظر في القرآن الكريم وسائر الكتب السماوية ويتبع مسالك الرسل العظام عليهم الصلاة والسلام."


def run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"{Path(cmd[0]).name} failed: {proc.stderr[-600:]}")


# --- voice ---


REFERENCE_SECRETS = {"ar": ("VOICE_REFERENCE_OPUS_B64", "VOICE_REFERENCE_TEXT"),
                     "en": ("VOICE_REFERENCE_EN_OPUS_B64", "VOICE_REFERENCE_EN_TEXT")}


def reference(work: Path, lang: str = "ar") -> tuple[Path, str, str, str | None]:
    """The founder's voice for `lang` from its secrets. Returns (wav, transcript, who, review_reason): an
    English job without the English reference uses the Arabic one, review-only; without any, SILMA's sample
    voice, review-only."""
    for ref_lang in dict.fromkeys([lang, "ar"]):
        audio, text = REFERENCE_SECRETS.get(ref_lang, REFERENCE_SECRETS["ar"])
        if os.environ.get(audio) and os.environ.get(text):
            opus, wav = work / "ref.opus", work / "ref.wav"
            opus.write_bytes(base64.b64decode(os.environ[audio]))
            run([FFMPEG, "-y", "-loglevel", "error", "-i", str(opus), "-ar", "24000", "-ac", "1", str(wav)])
            opus.unlink()
            if ref_lang == lang:
                return wav, os.environ[text].strip(), "founder", None
            return wav, os.environ[text].strip(), "founder (Arabic reference)", (
                "English voice cloned from the Arabic reference (it garbles English): send an English voice sample "
                "once (secrets VOICE_REFERENCE_EN_OPUS_B64 + VOICE_REFERENCE_EN_TEXT), or reply with a voice note")
    import silma_tts

    return (Path(silma_tts.api.__file__).parent / "infer/ref_audio_samples/ar.ref.24k.wav", SILMA_SAMPLE_TEXT,
            "sample (review only)", None)


def synthesise_chatterbox(scripts: list[str], voice: dict, work: Path) -> tuple[list[Path], str, str | None]:
    """English with Chatterbox (Resemble AI, MIT; founder's choice, 13 Dec 2026): cloned from the reference
    audio alone, one sentence at a time (steadier and more natural than long text), sentences joined into
    one file per beat with a short breath between them."""
    import re

    import torch
    from chatterbox.tts import ChatterboxTTS

    ref, _, who, review_reason = reference(work, voice.get("lang", "en"))
    torch.manual_seed(7)
    model = ChatterboxTTS.from_pretrained(device="cpu")
    gap = np.zeros(int(voice.get("sentence_gap_s", 0.18) * model.sr), dtype="float32")
    paths = []
    for n, text in enumerate(scripts):
        pieces = []
        for sentence in [x for x in re.split(r"(?<=[.?!])\s+", text.strip()) if x]:
            wav = model.generate(sentence, audio_prompt_path=str(ref), exaggeration=voice.get("exaggeration", 0.5),
                                 cfg_weight=voice.get("cfg_weight", 0.5))
            pieces += [wav.squeeze(0).cpu().numpy().astype("float32"), gap]
        p = work / f"voice-{n}.wav"
        sf.write(p, np.concatenate(pieces[:-1]) if pieces else gap, model.sr)
        paths.append(p)
    if ref.parent == work:
        ref.unlink()  # the founder's voice never stays on disk longer than needed
    return paths, who, review_reason


def synthesise(scripts: list[str], voice: dict, work: Path) -> tuple[list[Path], str, str | None]:
    if voice.get("engine") == "chatterbox":
        return synthesise_chatterbox(scripts, voice, work)
    from silma_tts.api import SilmaTTS

    lang = voice.get("lang", "ar")
    ref, ref_text, who, review_reason = reference(work, lang)
    tts = SilmaTTS(device="cpu", force_tashkeel=False)
    paths = []
    for n, text in enumerate(scripts):
        p = work / f"voice-{n}.wav"
        tts.infer(ref_file=str(ref), ref_text=ref_text, gen_text=text, nfe_step=voice.get("nfe_step", 16), seed=7,
                  speed=voice.get("speed", 0.7), file_wave=str(p), normalize_numbers=lang == "en",
                  force_tashkeel=False, show_info=lambda *a: None)
        paths.append(p)
    if ref.parent == work:
        ref.unlink()  # the founder's voice never stays on disk longer than needed
    return paths, who, review_reason


# --- text images ---


def text_layer(lines, style, size, *, top, fill, stroke=None, leading=1.3):
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    font, y = style.font(size), top
    for line in lines:
        kw = {"stroke_width": max(3, size // 14), "stroke_fill": stroke} if stroke else {}
        d.text((TEXT_CX, y), line, font=font, fill=fill, anchor="ma", **style.kwargs(), **kw)
        y += int(size * leading)
    return layer, y


def fit_lines(text, style, size, max_lines):
    while size > 24:
        font = style.font(size)
        lines = balanced(text, font, style, TEXT_W)
        if len(lines) <= max_lines and all(width(ln, font, style) <= TEXT_W for ln in lines):
            return lines, size
        size -= 4
    return wrap(text, style.font(size), style, TEXT_W), size


def subtitle_chunks(text, size, max_chars=42):
    font, lines, cur = AR_BOLD.font(size), [], ""
    for w in text.split():
        cand = f"{cur} {w}".strip()
        if cur and (len(cand) > max_chars or width(cand, font, AR_BOLD) > TEXT_W - 2 * (size // 14)):
            lines.append(cur)
            cur = w
        else:
            cur = cand
    lines.append(cur)
    return [lines[i:i + 2] for i in range(0, len(lines), 2)]


def check_safe(layer, what):
    box = layer.getchannel("A").getbbox()
    return [f"{what}: text reaches {box[2]},{box[3]}"] if box and (box[2] > SAFE_RIGHT or box[3] > SAFE_BOTTOM) else []


def logo(size):
    return Image.open(BRAND / "logo.png").convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)


def _star(d, cx, cy, r, fill):
    import math
    for turn in (0, 45):
        pts = [(cx + r * math.cos(math.radians(a + turn)), cy + r * math.sin(math.radians(a + turn))) for a in (0, 90, 180, 270)]
        d.polygon(pts, outline=fill, width=max(1, round(r / 22)))


def card_background(work):
    p = work / "bg-card.png"
    img = Image.new("RGBA", (W, H), PALETTE["background"] + (255,))
    ImageDraw.Draw(img).rectangle((0, 0, W, 14), fill=PALETTE["accent"])
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for row in range(4):
        for col in range(4 - row):
            _star(od, 40 + col * 190, H - 380 - row * 190, 92, PALETTE["gold"] + (40,))
    img.alpha_composite(ov)
    img.convert("RGB").save(p)
    return p


def static_overlay(n, beat, on_stock, site, work, problems, ai_label=None):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if on_stock:
        shade = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(shade)
        for y in range(900):
            sd.line((0, y, W, y), fill=(0, 0, 0, int(150 * (1 - y / 900))))
        for y in range(1150, H):
            sd.line((0, y, W, y), fill=(0, 0, 0, int(170 * min(1, (y - 1150) / 300))))
        img.alpha_composite(shade)
    img.alpha_composite(logo(84), (48, 56))  # small watermark, top corner
    ink, outline = ((255, 255, 255, 255), (0, 0, 0, 200)) if on_stock else (PALETTE["text"] + (255,), None)
    parts = []
    if beat.get("end"):
        img.alpha_composite(logo(300), ((W - 300) // 2 - 60, 330))
        lines, size = fit_lines(beat["screen"], AR_BOLD, 76, 3)
        layer, y = text_layer(lines, AR_BOLD, size, top=760, fill=PALETTE["text"] + (255,))
        parts += [(layer, "end text"), (text_layer([site], EN_BOLD, 46, top=y + 60, fill=PALETTE["accent"] + (255,))[0], "end site")]
    else:
        lines, size = fit_lines(beat["screen"], AR_BOLD, 96 if n == 0 else 84, 2)
        parts.append((text_layer(lines, AR_BOLD, size, top=330, fill=ink, stroke=outline)[0], f"beat {n} line"))
        if beat.get("source"):
            parts.append((text_layer([f"المصدر: {beat['source']}"], AR_REG, 34, top=200, fill=ink, stroke=outline)[0], f"beat {n} source"))
    if ai_label:  # every AI image says so on screen
        parts.append((text_layer([ai_label], AR_REG, 28, top=150, fill=ink, stroke=outline)[0], f"beat {n} AI label"))
    for layer, what in parts:
        problems += check_safe(layer, what)
        img.alpha_composite(layer)
    p = work / f"overlay-{n}.png"
    img.save(p)
    return p


def subtitle_images(n, beat, duration, work, problems):
    size = 52
    chunks = subtitle_chunks(beat["subtitle"], size)
    total = sum(len(" ".join(c)) for c in chunks)
    t, out = 0.0, []
    for k, lines in enumerate(chunks):
        d = duration * len(" ".join(lines)) / total
        layer, _ = text_layer(lines, AR_BOLD, size, top=SAFE_BOTTOM - 40 - int(size * 1.3) * len(lines),
                              fill=(255, 255, 255, 255), stroke=(0, 0, 0, 255))
        problems += check_safe(layer, f"beat {n} subtitle {k}")
        p = work / f"sub-{n}-{k}.png"
        layer.save(p)
        out.append((p, t, t + d))
        t += d
    return out


# --- composition ---


def segment(n, bg, is_video, overlay, subs, duration, work):
    out = work / f"seg-{n}.mp4"
    frames = max(1, int(duration * FPS))
    loop = ["-stream_loop", "-1"] if is_video else ["-loop", "1"]
    inputs = [*loop, "-t", f"{duration:.3f}", "-i", str(bg), "-loop", "1", "-t", f"{duration:.3f}", "-i", str(overlay)]
    for p, _, _ in subs:
        inputs += ["-loop", "1", "-t", f"{duration:.3f}", "-i", str(p)]
    chain = [f"[0:v]fps={FPS},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
             f"zoompan=z='1+0.06*on/{frames}':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={W}x{H}:fps={FPS},setsar=1[bg]",
             "[bg][1:v]overlay=0:0[v0]"]
    last = "v0"
    for k, (_, a, b) in enumerate(subs):
        chain.append(f"[{last}][{k + 2}:v]overlay=0:0:enable='between(t,{a:.3f},{b:.3f})'[v{k + 1}]")
        last = f"v{k + 1}"
    run([FFMPEG, "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(chain), "-map", f"[{last}]",
         "-t", f"{duration:.3f}", "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "27",
         "-pix_fmt", "yuv420p", "-an", str(out)])
    return out


def render(job: dict, out_dir: Path, *, pixabay_key: str | None, cache: Path) -> dict:
    """Render the job into out_dir/video.mp4 and out_dir/manifest.json. Returns the manifest."""
    t0, timings = time.monotonic(), {}
    work = out_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    beats = job["beats"]
    t = time.monotonic()
    if job.get("recording"):
        from . import recording

        data, rec_sr = recording.fetch(job["recording"]["asset_id"], work, FFMPEG)
        voices, who, review_reason = [], "founder recording", None
        english = job.get("voice", {}).get("lang") == "en"
        for n, piece in enumerate(recording.split(data, rec_sr, [b["voice_script"] if english else b["subtitle"] for b in beats])):
            p = work / f"voice-{n}.wav"
            sf.write(p, piece, rec_sr)
            voices.append(p)
    else:
        voices, who, review_reason = synthesise([b["voice_script"] for b in beats], job.get("voice", {}), work)
    timings["voice"] = time.monotonic() - t

    audio, sr, durations = [], 24000, []
    for p in voices:
        data, sr = sf.read(p, dtype="float32")
        data = data if data.ndim == 1 else data.mean(axis=1)
        durations.append(len(data) / sr + PAD_S)
        audio += [data, np.zeros(int(PAD_S * sr), dtype="float32")]
    full = np.concatenate(audio)
    sf.write(work / "voice.wav", full, sr)

    t = time.monotonic()
    px = stock.Pixabay(pixabay_key, job["stock"], cache) if pixabay_key else None
    visuals = job.get("visuals") or {}
    card_bg = card_background(work)
    problems, segments, used, manifest_beats = [], [], set(), []
    for n, beat in enumerate(beats):
        clip, query, clip_path, stock_error = None, "", None, None
        image_path, image_error = None, None
        if visuals and beat.get("image_prompt") and not beat.get("end") and imagegen.available():
            try:
                img = imagegen.generate(beat["image_prompt"], model=visuals["model"], aspect_ratio=visuals.get("aspect_ratio", "9:16"))
                image_path = work / f"ai-{n}.png"
                Image.open(io.BytesIO(img)).convert("RGB").save(image_path)
            except (RuntimeError, OSError) as exc:  # no image: stock footage, else motion graphics
                image_path, image_error = None, str(exc)[:200]
        if image_path is None and px and beat.get("keywords") and not beat.get("end"):
            try:
                clip, query = px.choose(beat["keywords"], used)
                if clip:
                    used.add(clip.clip_id)
                    clip_path = px.download(clip, work / "clips")
            except (RuntimeError, OSError) as exc:  # no clip: this beat is motion graphics
                clip, clip_path, stock_error = None, None, str(exc)[:200]
        on_stock = clip_path is not None or image_path is not None
        overlay = static_overlay(n, beat, on_stock, job.get("site", "orynxrobotics.com"), work, problems,
                                 ai_label=visuals.get("label") if image_path else None)
        subs = [] if beat.get("end") else subtitle_images(n, beat, durations[n] - PAD_S, work, problems)
        segments.append(segment(n, image_path or clip_path or card_bg, clip_path is not None, overlay, subs, durations[n], work))
        manifest_beats.append({"beat": n, "duration_s": round(durations[n], 2), "subtitle_screens": len(subs),
                               "visual": ({"provider": "ai", "model": visuals["model"]} if image_path else
                                          {"provider": "pixabay", "clip_id": clip.clip_id, "page_url": clip.page_url,
                                           "file_url": clip.file_url, "author": clip.author, "licence": stock.LICENCE,
                                           "query": query} if clip else "motion_graphics")}
                              | ({"stock_error": stock_error} if stock_error else {})
                              | ({"image_error": image_error} if image_error else {}))
    timings["visuals"] = time.monotonic() - t

    listing = work / "segments.txt"
    listing.write_text("".join(f"file '{p.name}'\n" for p in segments))
    silent, final = work / "silent.mp4", out_dir / "video.mp4"
    run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(silent)])
    run([FFMPEG, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(work / "voice.wav"), "-map", "0:v", "-map", "1:a",
         "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-ar", "48000", "-shortest", "-movflags", "+faststart", str(final)])

    duration = len(full) / sr
    size_mb = final.stat().st_size / 1_000_000
    rms = float(np.sqrt(np.mean(full ** 2)))
    screens = sum(b.get("subtitle_screens", 0) for b in manifest_beats)
    checks = {"duration 25-50 s": [25 <= duration <= 50, f"{duration:.1f} s"],
              "size under 15 MB": [size_mb < 15, f"{size_mb:.1f} MB"],
              "audio not silent": [rms > 0.01, f"RMS {rms:.3f}"],
              "subtitles present": [screens > 0, f"{screens} screens"],
              "no text in safe zones": [not problems, "; ".join(problems) or "ok"]}
    timings["total"] = time.monotonic() - t0
    manifest = {"job_id": job.get("job_id"), "duration_s": round(duration, 1), "size_mb": round(size_mb, 2),
                "voice": "the founder's own recording" if who == "founder recording" else f"{'Chatterbox (MIT)' if job.get('voice', {}).get('engine') == 'chatterbox' else 'SILMA TTS (Apache-2.0)'}, reference: {who}",
                "voice_lang": job.get("voice", {}).get("lang", "ar"),
                "review_only": who not in ("founder", "founder recording"), "music": "none",
                **({"review_reason": review_reason} if review_reason else {}),
                "timings_s": {k: round(v, 1) for k, v in timings.items()},
                "checks": {k: {"ok": ok, "value": v} for k, (ok, v) in checks.items()}, "beats": manifest_beats}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    shutil.rmtree(work)
    return manifest
