# ViralPulse AI

A local-first Hindi video pipeline prototype. It brings together audio and narration, caption transcription, editing, and quality checks. This repository is a source snapshot, not a turnkey deployment.

| Folder | What it does |
| --- | --- |
| `ai_audio/` | Local audio and narration API |
| `subtitles/` | Faster Whisper transcription service |
| `ai_editor/`, `editor/` | Video processing and editorial tools |
| `ai_generation/` | Experimental local motion generation and resource guards |
| `ai_quality/` | Narration, visual, and engagement review |
| `visual_search/` | Visual search service |

Some components need Python packages, FFmpeg, model downloads, external services, or local paths configured for your machine. MLX components target Apple silicon. Keys, media, model weights, third-party checkouts, and runtime data are intentionally excluded. This source snapshot does not publish videos automatically.

The selected Python modules were syntax-checked; the full pipeline was not run from this cleaned export.
