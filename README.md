# orynx-media

Renders Orynx Robotics' short Arabic videos (TikTok, and Instagram via Facebook) for
[orynx-content-engine](https://github.com/biamterdex/orynx-content-engine), on GitHub Actions.

- **Public code, private content.** Each job is sent encrypted (AES-256-GCM) and the video and its
  manifest come back encrypted as a 7-day artifact. Nothing that the founder hasn't approved is
  readable here: not in the run inputs, the logs or the artifacts. Approved videos are attached to
  releases so Buffer can fetch them, and deleted after 30 days.
- **Voice:** SILMA TTS (weights Apache-2.0), reading a fully vowel-marked script; the reference voice
  is the founder's own, recorded with his consent and stored only as a repository secret. Speech
  only: no music, no sound effects.
- **Footage:** stock clips from [Pixabay](https://pixabay.com/) (Pixabay Content License), never shown
  as Orynx, its students or its customers; clips with recognisable people are skipped. Without a
  suitable clip a section is branded motion graphics.
- **Text:** Arabic rendered with Pillow + libraqm; fonts Inter and IBM Plex Sans Arabic (SIL Open Font
  License, in `render/brand/fonts/` with their licences).

Secrets: `MEDIA_ENCRYPTION_KEY`, `PIXABAY_API_KEY`, `VOICE_REFERENCE_OPUS_B64`, `VOICE_REFERENCE_TEXT`.
