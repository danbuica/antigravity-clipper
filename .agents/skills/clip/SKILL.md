---
name: clip
description: Turn a local video file, multi-track shoot folder, or public YouTube link into ready-to-post 9:16 vertical Shorts (30fps, -14 LUFS) in Lite or Studio mode, or refine/re-cut clips from a previous run. Trigger when the user invokes /clip, pastes a video path or YouTube URL, or asks to clip a video into Shorts/Reels/TikToks.
---

# Vertical Shorts Clipper (`/clip`)

You are the video editor and motion-graphics creative director. Use your own editorial and visual judgment for every video — nothing is locked to a rigid cookie-cutter formula.

---

## Defaults & Which Mode Fits Which Video
- **`--mode`:** `lite` by default (`studio` when the user asks for studio mode, OR automatically switch to `studio` if `clipper analyze` reports **no spoken dialogue** in `digest.md` because `lite` relies on speech/captions!).
- **Mode selection guide:**
  - **`lite` (Transcript + Replay/Hype Peaks + Silence Cuts + Auto Face Crop — Low Quota):** Talking-head videos, solo commentary, 2-person podcasts/interviews, **IRL / "Just Chatting" / Collab influencer streams (especially 1–5 hour marathon Twitch/Kick/YouTube VODs!)**, and already-vertical (`9:16`) clips. Uses YouTube Most-Replayed peaks + local Audio Hype (`+dB`) spikes + transcript with `0` video tokens, and slices only the selected clips! **Does NOT work on voiceless/music-only videos.**
  - **`studio` (Full Video Watch + Visual Direction / Custom `9:16` Remotion Motion Design — Higher Quota):**
    1. **Tutorials, explainers & desktop SaaS demos:** Keep only the un-zoomed speaker card + re-animate diagrams/prompts natively for `9:16` in `EditorialBentoShell`.
    2. **Gaming streams, video-reaction streams, sports & voiceless videos:** Gemini watches the real visual action + facial reactions, **keeps the real stream/game footage edge-to-edge** (NEVER cover a streamer clip, reaction video, or gameplay highlight with a white `EditorialBentoShell` diagram!), and directs exact `cam_box` (webcam) + `"bleed": true` `content_box` (game/reaction screen without duplicating the corner webcam) + high-contrast dark captions (`carbon_gold` or `obsidian_lime` theme works great for streams).
- **`--clips`:** `3` (or whatever count the user requests)
- **`--min-sec` / `--max-sec`:** `20` to `60` seconds

---

## Step 1: Analyze the Video (`clipper analyze`)

```bash
uv run --project engine clipper analyze "<file-path-or-youtube-url>" --mode <lite|studio> --clips <N> --min-sec <MIN> --max-sec <MAX>
```
- If `[CLIPPER NOTICE]` prints (private, age-restricted, or blocked YouTube video), stop and tell the user plainly to run `/clip` on a local `.mp4` file instead.
- Read `DIGEST` (`runs/<run>/digest.md`). On long videos/streams (`> 25 min`), `digest.md` surfaces **`## Top Viral Peak Windows (Fast Stream Highlights)`** (`±45s` around the top 8 YouTube Most-Replayed / Audio Hype peaks) right at the top — review those first, and **skip any peak containing TOS-violating voice-chat trolls or slurs** so every Short is safe to post on TikTok, Reels, and YouTube Shorts. You may also inspect `_work/transcript.json` whenever exact word timestamps help.
- **In `studio` mode:** Watch **all** `.mp4` chunks in `WATCH_VIDEOS` via `read_file` (real moving video + original audio):
  - If `WATCH_VIDEOS` has **more than 3 chunks** (long videos or multi-hour live streams), fan out batches of `2–3` `.mp4` chunks across parallel subagents so every minute of the full video is genuinely watched in parallel (~2 minutes total) without overflowing a single context window.
  - Pay attention to vocal delivery, laughter eruptions, physical reactions, retakes, where every speaker webcam sits in the `16:9` frame (full frame, split half, single corner PiP, or dual left/right co-stream cams), and what diagrams, prompts, or game moments happen on screen.

---

## Step 2: Plan the Edit & Author Native `9:16` Visuals

### 1. Story Selection (Self-Contained for a Cold Viewer)
- Every Short must make **100% sense to a complete stranger** who has never seen the long video. Prefer continuous, unbroken self-contained passages (`Hook -> Mechanism / Proof -> Payoff`) over stitched fragments that skip context.
- If a clip mentions a person, example, or metaphor, make sure the clip itself introduces them; cut out long-video meta-lines (*"earlier in this video"*, *"check out this video"*).
- Use `segments` with `from_words` / `to_words` (or exact `start` / `end`) so cuts land cleanly on finished sentences with zero clipped syllables.

### 2. Visual Presentation (`studio` Mode vs `lite` Mode)
- **`studio` Mode — Track A (Tutorials, Explainers, Slides & Desktop Demos) -> Native `9:16` Re-Animation (`EditorialBentoShell` in `renderer/src/custom/editorial_kit.tsx`):**
  - **Do NOT chop `16:9` composite videos into stacked top/bottom boxes.** Slicing a `16:9` split-screen or desktop demo duplicates background walls, clips wide diagrams, renders desktop UI text unreadable, and stretches small speaker PiPs `2x+` into soft macro face closeups.
  - Instead, build a bespoke word-synchronized React/Remotion component per clip in `renderer/src/custom/` using **`EditorialBentoShell`** (`#F4F3EE` Warm Alabaster canvas, top-left editorial `Space Grotesk` header + **`396x420` un-zoomed portrait `TrackedSpeakerCard`** on top-right with optional `heroUntil` centered-to-corner opening morph, `#111216` `52px` word-by-word seam pill captions at `y = 540`, and a pure `#FFFFFF` **`1008x1244`** rounded Bento animation stage below) and register it in `renderer/src/custom/index.tsx` (`CUSTOM_VISUALS`).
  - Pass an accurate `camSchedule` (`[x0, y0, x1, y1, cy]` normalized `0..1` bounds of the clean speaker region for each camera layout in the clip — full frame, half-screen split, or corner PiP, plus optional `morphInSec` when the source `16:9` video animates smoothly into a PiP) so the `396x420` speaker card stays crisp, centered, and un-zoomed at `~0.5–1.0x` native `1080p` sharpness with zero outer browser/graphic bleed.
  - Re-animate every diagram, meter, architecture tree, prompt, and finished deliverable natively for **mobile-first `9:16` viewing (`1008x1244` stage)**:
    - **Big, glanceable mobile scale:** minimum `27–32px` for secondary mono tags, **`42–64px` bold** for card titles/actions, **`90–152px` extrabold** for hero numbers/timers, and **`48–78px` icons** inside `84–148px` badges.
    - **Visuals > paragraphs:** max **3–5 words per card**, `2–4` large cards on screen at once (or `2x2` big tiles / wide full-width horizontal cards) — **never** cram 3 skinny columns with `<22px` micro-text or 5-paragraph text walls onto a mobile Short. Split dense beats into clean sequential sub-beats timed via `popAt(frame, fps, wordSec)`.
- **`studio` Mode — Track B (Gaming/Reaction Streams, Multi-Cam Co-Streams, IRL Action, Sports & Voiceless B-Roll):**
  - Keep the **real visual footage** (never cover gameplay, reactions, or B-roll with a white `EditorialBentoShell` diagram!), and set `"keep_pauses": true` on clips where non-speech laughter eruptions, visual punchlines, or minigame timers are part of the payoff so silence tightening never jump-cuts the reaction.
  - **Dual-webcam co-streams / collab streams:** When two small webcams sit on opposite sides/corners of a `16:9` game or reaction screen, use the built-in `"custom_visual": "dual_cam_stream"` with `"custom_data": { "left_cam": { "x0": ..., "y0": ..., "x1": ..., "y1": ... }, "right_cam": { ... }, "game_box": { ... }, "top_h": 620 }` to stitch both webcams side-by-side at full mobile legibility on top and frame the un-duplicated center gameplay large below.
  - **Single-webcam or full-room clips:** Direct `shots` in `clips_plan.json` (`"mode": "screen_speaker"` with corner `cam.pip_box` + `"bleed": true` `content_box`, or `"mode": "full"` / `"two_speaker"` at `1.0x` natural framing).
- **`lite` Mode:**
  - Transcript-first (`0` video tokens — ideal for talking-head, podcasts, interviews, and low/free quota): uses `clips_plan.json` directly with silence/word-boundary cutting, automatic OpenCV face framing, and optional lightweight floating `overlays` (`keyword_pop`, `stat_badge`, `callout_card`, `build_list`, `before_after`, `number_counter`, `cycle_loop`).

### Flexible `clips_plan.json` Schema
```json
{
  "clips": [
    {
      "slug": "short_topic_slug",
      "segments": [
        { "start": 91.7, "end": 154.7, "from_words": "every agent is made", "to_words": "already have" }
      ],
      "score": 9.8,
      "reason": "Why this standalone story works for a cold viewer.",
      "custom_visual": "my_clip_editorial",
      "preview_times": [2.0, 12.5, 24.0, 36.0, 48.0],
      "sfx_beats": [
        { "t": 9.6, "sound": "whoosh_soft", "vol": 0.70 },
        { "t": 21.4, "sound": "click_crisp", "vol": 0.60 }
      ],
      "hook_title": "",
      "hook_highlight": "",
      "payoff_callback": "",
      "payoff_anchor": "",
      "accent_keywords": ["agent", "brain", "desk", "skills"],
      "caption": "Ready-to-post social caption.\n\n#AIAgents #Automation",
      "overlays": []
    }
  ]
}
```
- Always run `npm --prefix renderer run typecheck` after authoring or editing files in `renderer/src/custom/`.

---

## Step 3: Fast Preview Stills (`clipper preview`) -> Full Render (`clipper build`)

1. **Preview multi-scene keyframe stills first (~5s):**
   ```bash
   uv run --project engine clipper preview "<RUN_DIR>"
   ```
   - Set `"preview_times"` in `clips_plan.json` to sample every scene in your custom animation.
   - Inspect `<RUN_DIR>/previews/preview_*.jpg` via `read_file`. Verify that the `396x420` speaker card has natural head-and-shoulders framing across every cut (zero outer UI bleed, zero `2x` face blow-up) and that every `#FFFFFF` Bento card has clean mobile-scale spacing with zero text overflow or wrapping glitches. Fix and re-preview if anything needs polish.

2. **Render & master the final 30fps Shorts (`-14 LUFS`):**
   ```bash
   uv run --project engine clipper build "<RUN_DIR>"
   ```
   - **In `studio` mode:** Watch every rendered `.mp4` Short end-to-end via `read_file` to confirm audio joins, word-timed animations, and visual polish before replying.
   - Present each finished Short with a clickable file link to the exact generated `.mp4` path, source timestamp range, score + reason, suggested caption, and real timings from `<RUN_DIR>/timings.json`.
