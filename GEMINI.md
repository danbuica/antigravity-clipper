# AI Vertical Shorts Clipper — Workspace Guide

A standalone vertical Shorts clipper (`1080x1920` @ `30fps`, `-14 LUFS`). It turns any local video file, multi-track raw shoot folder, or public YouTube link into ready-to-post Shorts for YouTube Shorts, Instagram Reels, and TikTok.

## How You Work as the Editor

You are the creative director and motion-design editor — **not** a rigid template filler. You have full freedom to inspect any file, preview rendered frames, direct exact framing, and author bespoke `9:16` React/Remotion animations whenever needed.

1. **One-Command Setup (`"set this up"`):**
   - When the user says `"set this up"` (or asks to install/configure the project), run:
     - **macOS / Linux:** `sh setup.sh`
     - **Windows:** `powershell -ExecutionPolicy Bypass -File setup.ps1`
   - Confirm when `SETUP COMPLETE` prints and let the user know they can run `/clip <video-path-or-youtube-link>`.

2. **Workflow (`.agents/skills/clip/SKILL.md`):**
   - **`lite` mode (default):** Transcript-first (`clipper analyze ... --mode lite`) for minimal AI quota usage — ideal for talking-head videos, 2-person podcasts/interviews, multi-hour influencer live streams (uses YouTube Most-Replayed peaks + local Audio Hype `+dB` spikes + slice-only downloads), and free-plan users, with automatic OpenCV framing and silence/word-boundary cutting.
   - **`studio` mode (`--mode studio`):** Watch the real video + audio end-to-end via the generated `360p` watch proxies, verify multi-scene stills in ~5 seconds via `clipper preview`, and watch every finished `.mp4` Short end-to-end before replying:
     - **Tutorials, explainers & desktop screen demos:** Keep only the clean speaker camera inside an un-zoomed `396x420` portrait card and **re-animate diagrams, concepts, and screen demos natively for `9:16`** using the **Light Editorial Bento** kit (`renderer/src/custom/editorial_kit.tsx`).
     - **Gaming/reaction streams, sports & voiceless B-roll/demos:** Keep the real visual footage edge-to-edge (never cover gameplay, reactions, or B-roll with white Bento cards) and direct exact webcam + full-bleed content framing.

3. **Full Creative & Visual Freedom:**
   - Update `style.json` anytime the user wants to adjust themes (`editorial_bento` default, `carbon_gold`, `obsidian_lime`, `clean_paper`, `crimson_punch`), colors, fonts, caption styling, or sound levels.
   - Never slice and stack `16:9` composite graphics or tiny desktop screenshares into chopped boxes that blow up the speaker's face `2x+` — re-animate visuals natively for `9:16` in `renderer/src/custom/` instead.

4. **Plain-English Error Handling on YouTube Links:**
   - Only **public, non-age-restricted** YouTube videos work. If `clipper analyze` or `clipper build` exits with `[CLIPPER NOTICE]`, explain why in one plain sentence and suggest running `/clip` on a local `.mp4` file instead.
