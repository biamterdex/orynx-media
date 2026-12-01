"""Stock clips from Pixabay for each beat (https://pixabay.com/api/docs/, checked 30 Nov 2026).

- Results are cached for 24 hours (a JSON file kept between runs by actions/cache), at most 100
  requests a minute; only the clips actually used are downloaded (no bulk downloading).
- Pixabay Content License: free commercial use and modification, no attribution required; no
  misleading use: never suggest a depicted person, brand or organisation endorses or is affiliated
  with Orynx. Clips whose tags point to recognisable people are skipped; robots, machines, hands and
  classrooms come first. Stock footage is never presented as Orynx, its students or its customers.
- No suitable clip: the beat is card-style motion graphics (the caller's fallback).
The API key is a query parameter (Pixabay's only option): never printed, scrubbed from errors.
"""

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

ENDPOINT = "https://pixabay.com/api/videos/"
LICENCE = "Pixabay Content License"


@dataclass
class Clip:
    clip_id: str
    page_url: str
    file_url: str
    width: int
    height: int
    duration_s: float
    tags: list[str]
    author: str


class Pixabay:
    def __init__(self, api_key: str, rules: dict, cache: Path, client: httpx.Client | None = None):
        self._key, self.rules, self.cache_path = api_key, rules, cache
        self.client = client or httpx.Client(timeout=30)
        self.cache = json.loads(cache.read_text()) if cache.exists() else {}

    def _search(self, query: str, category: str | None) -> list[Clip]:
        key = f"{query}|{category or ''}"
        hit = self.cache.get(key)
        if not hit or time.time() - hit["at"] > 24 * 3600:
            params = {"key": self._key, "q": query[:100], "video_type": "film", "safesearch": "true", "per_page": 20}
            if category:
                params["category"] = category
            try:
                r = self.client.get(ENDPOINT, params=params)
            except httpx.HTTPError as exc:
                raise RuntimeError(f"pixabay: {type(exc).__name__}") from None
            if r.status_code != 200:
                raise RuntimeError(f"pixabay: HTTP {r.status_code} {r.text[:100].replace(self._key, '<key>')}")
            hit = self.cache[key] = {"at": time.time(), "hits": r.json().get("hits", [])}
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache))
        return [c for c in (self._clip(h) for h in hit["hits"]) if c]

    @staticmethod
    def _clip(h: dict) -> Clip | None:
        v = next((h["videos"][k] for k in ("medium", "large", "small") if (h.get("videos", {}).get(k) or {}).get("url")), None)
        if not v:
            return None
        return Clip(str(h["id"]), h.get("pageURL", ""), v["url"], int(v.get("width") or 0), int(v.get("height") or 0),
                    float(h.get("duration") or 0), [t.strip().lower() for t in (h.get("tags") or "").split(",") if t.strip()],
                    h.get("user", ""))

    def _ok(self, c: Clip) -> bool:
        words = {w for t in c.tags for w in re.findall(r"[a-z]+", t)}
        r = self.rules
        return (c.width >= r["min_width"] and c.height >= r["min_height"] and c.duration_s >= r["min_duration_s"]
                and not words & set(r["avoid_tags"]))

    def choose(self, keywords: list[str], exclude: set[str]) -> tuple[Clip | None, str]:
        preferred = set(self.rules["preferred_tags"])
        queries = [" ".join(keywords)] + ([k for k in keywords] if len(keywords) > 1 else [])
        for q in queries:
            for category in self.rules["categories"] or [None]:
                ok = [c for c in self._search(q, category) if self._ok(c) and c.clip_id not in exclude]
                ok.sort(key=lambda c: -len({w for t in c.tags for w in re.findall(r"[a-z]+", t)} & preferred))
                if ok:
                    return ok[0], q
        return None, queries[0] if queries else ""

    def download(self, clip: Clip, folder: Path) -> Path:
        path = folder / f"pixabay-{clip.clip_id}.mp4"
        if not path.exists():
            folder.mkdir(parents=True, exist_ok=True)
            with self.client.stream("GET", clip.file_url, follow_redirects=True, timeout=120) as r:
                r.raise_for_status()
                with open(path, "wb") as fh:
                    for chunk in r.iter_bytes():
                        fh.write(chunk)
        return path
