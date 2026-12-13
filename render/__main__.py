"""python -m render JOB_FILE OUT_DIR

JOB_FILE holds the encrypted job (base64 text). Writes OUT_DIR/video.mp4.enc and OUT_DIR/manifest.json.enc
and prints a summary without any script text. Secrets used: MEDIA_ENCRYPTION_KEY, PIXABAY_API_KEY, GEMINI_IMAGE_API_KEY (AI illustrations),
VOICE_REFERENCE_OPUS_B64 + VOICE_REFERENCE_TEXT (the founder's voice, Arabic) and VOICE_REFERENCE_EN_OPUS_B64 +
VOICE_REFERENCE_EN_TEXT (English; without the job language's reference the render is marked review only); GITHUB_TOKEN when the job carries the founder's own recording (render/recording.py)."""

import base64
import json
import os
import sys
from pathlib import Path

from . import crypto
from .text import raqm_available
from .video import render


def main(argv: list[str]) -> int:
    job_file, out_dir = Path(argv[0]), Path(argv[1])
    if not raqm_available():
        print("render: Pillow has no libraqm; Arabic can't be shaped", file=sys.stderr)
        return 1
    job = json.loads(crypto.decrypt(base64.b64decode(job_file.read_text().strip())))
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = render(job, out_dir, pixabay_key=os.environ.get("PIXABAY_API_KEY"), cache=Path(".cache/pixabay.json"))
    for name in ("video.mp4", "manifest.json"):
        p = out_dir / name
        (out_dir / f"{name}.enc").write_bytes(crypto.encrypt(p.read_bytes()))
        p.unlink()
    summary = {k: manifest[k] for k in ("job_id", "duration_s", "size_mb", "review_only", "timings_s")}
    summary["checks"] = {k: v["ok"] for k, v in manifest["checks"].items()}
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if all(summary["checks"].values()) else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
