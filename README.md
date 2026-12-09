# AI Vertical Shorts Clipper

Turn any long video on your computer — or any public YouTube link — into ready-to-post vertical `9:16` Shorts (`1080x1920`, `30 fps`, broadcast `-14 LUFS` audio) for YouTube Shorts, Instagram Reels, and TikTok.

Works on **Mac** and **Windows** right inside **Google Antigravity**, with no coding and no external API keys required.

---

## 1. One-Line Setup (First Time Only)

Open this folder as a project in **Antigravity**, start a chat, and send:

```txt
set this up
```

Antigravity runs the automated installer (`setup.sh` on Mac / `setup.ps1` on Windows), which sets up Python, FFmpeg, Remotion, face tracking, and local speech recognition for your machine. *(If Node.js is not installed yet on your computer, grab the LTS installer from https://nodejs.org first.)*

---

## 2. How to Clip a Video (`/clip`)

Paste either a **file path on your computer** (Mac or Windows) or a **public YouTube link**:

```txt
/clip /Users/yourname/Videos/podcast_episode.mp4
```

```txt
/clip C:\Users\yourname\Videos\podcast_episode.mp4
```

or

```txt
/clip https://www.youtube.com/watch?v=YOUR_VIDEO_ID
```

### Optional Controls You Can Add in Plain English
- **Mode (`lite` vs `studio`):**
  - `/clip <video>` *(default: **Lite Mode** — transcript-first pipeline. Transcribes speech from the audio, picks moments from text + replay peaks, cuts on silence, and frames faces automatically with OpenCV — uses minimal AI quota so free-plan users can clip several videos a week).*
  - `/clip <video> in studio mode` *(**Studio Mode** — Gemini watches and listens to the full video via lightweight `360p` watch proxies, keeps your speaker camera crisp and un-zoomed, re-animates diagrams and screen demos natively for `9:16` in Remotion, previews multi-scene stills, and watches every finished `.mp4` Short end-to-end for QA. Uses more AI quota).*

| Video Type | Best Mode | Why |
| :--- | :--- | :--- |
| **Talking-head / solo commentary / vlogs** | `lite` | Clean speech transcript + OpenCV face tracking + captions is all you need, at minimal quota. |
| **2-person podcasts & video interviews** | `lite` | Auto-detects 2 speakers (`50/50` vertical stack) and cuts dead air from the transcript. |
| **IRL / "Just Chatting" / Collab influencer streams (1–5 hr VODs)** | `lite` | Pulls YouTube Most-Replayed peaks + local Audio Hype (`+dB`) spikes + transcript (`0` video tokens) and downloads only the 45s HD clips it picks. |
| **Gaming & video-reaction streams** *(corner webcam + game/video)* | `lite` *or* `studio` | `lite` for fast dialogue-driven reactions across multi-hour VODs; `studio` for visual gameplay clutches / silent reactions (stacks webcam + full-bleed game/video with zero duplicate facecam). |
| **Tutorials, coding & desktop screen demos** | `studio` | Avoids tiny chopped desktop text — keeps your face card un-zoomed and re-animates the demo/steps for mobile `9:16`. |
| **Explainers with slides, charts, or diagrams** | `studio` | Wide `16:9` diagrams get cut off if cropped; `studio` rebuilds them as bold `9:16` motion graphics. |
| **Silent screen recordings / no-voice product demos** | `studio` | **No voice = no transcript for `lite` to read.** `studio` watches the actual screen action and adds bold visual step callouts. |
| **No-speech B-roll, visual montages, sports/gameplay, ASMR** | `studio` | Must be watched visually to spot the best action/highlights (drop a track into `music/` if the source is silent). |
- **Number of clips & length:**
  - `/clip <video> 5 clips under 35 seconds`
- **Follow-up steering:**
  - `"Give me 2 more clips like clip 2"` or `"Re-cut clip 1 to under 25 seconds"`

Every run creates its own clean folder inside `runs/` containing:
- Finished `.mp4` Shorts ready to upload anywhere
- `SUMMARY.md` with original timestamps, score (`1-10`), why each clip was picked, suggested social post captions, and real build times

> **Important Note on YouTube Links & Permissions:**
> Only **public, non-age-restricted** YouTube videos work (not private, unlisted, or members-only videos). If YouTube blocks a download, download the `.mp4` to your computer and run `/clip` on that local file. **Only clip videos you own or have explicit permission to use.**

---

## 3. How to Change the Visual Style

Everything visual lives in [`style.json`](style.json). You don't need to edit JSON yourself — just ask Antigravity in plain English:

- `"Switch the style to the clean paper light theme"`
- `"Make the active caption word bright yellow with bold black stroke and no background box"`
- `"Set motion intensity to energetic and add a stronger punch-in"`

Every run from then on automatically uses your updated style. Built-in themes included out of the box:
- `editorial_bento` *(default: Light Editorial Bento + Cobalt)*
- `carbon_gold` *(Studio Carbon + Signal Gold)*
- `obsidian_lime` *(Obsidian + Electric Lime)*
- `clean_paper` *(Warm Paper + Burnt Orange)*
- `crimson_punch` *(Midnight + Signal Coral)*

---

## 4. Customizing Sounds & Background Music

- **Sound Effects (`sounds/`):** Comes with 10 normalized **CC0 (Public Domain)** pops, clicks, ticks, and synthesized whooshes (documented in [`LICENSES.txt`](LICENSES.txt)). To swap any sound, drop your own `.wav` file into `sounds/` (either overwriting a file like `pop_soft.wav` or asking Antigravity to map your new sound in `style.json`).
- **Background Music (`music/`):** Music is **off by default**. If you want a light background music bed automatically ducked under the speaker's voice, drop any `.mp3` or `.wav` track into the `music/` folder. Delete it from `music/` anytime to turn music back off.
