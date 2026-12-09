"""Local file & public YouTube ingestion (fast metadata/captions/heatmap + partial `--download-sections` slicing)."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from . import ClipperUserError
from .hw import ffmpeg_bin, ffprobe_bin

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
AUDIO_EXTS = {".wav", ".m4a", ".mp3", ".flac", ".aac"}


def is_youtube_url(src: str) -> bool:
    try:
        u = urlparse(src.strip())
        if u.scheme not in ("http", "https"):
            return False
        host = (u.netloc or "").lower()
        return any(h in host for h in ("youtube.com", "youtu.be", "youtube-nocookie.com"))
    except Exception:
        return False


def slugify(text: str, max_len: int = 36) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return (s[:max_len].rstrip("_") or "video")


def _ffprobe_detail(path: Path) -> dict:
    fp = ffprobe_bin()
    res = subprocess.run(
        [
            fp, "-v", "error",
            "-show_entries", "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,start_time,sample_rate",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        raise ClipperUserError(f"Could not read media file `{path.name}`.")
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    dur = float(data.get("format", {}).get("duration") or 0.0)
    return {
        "path": path,
        "duration": dur,
        "video": {
            "width": int(v.get("width", 1920)),
            "height": int(v.get("height", 1080)),
            "start": float(v.get("start_time") or 0.0),
            "dur": float(v.get("duration") or dur),
            "r_fps": str(v.get("r_frame_rate") or "30/1"),
            "avg_fps": str(v.get("avg_frame_rate") or "30/1"),
        } if v else None,
        "audio": {
            "start": float(a.get("start_time") or 0.0),
            "dur": float(a.get("duration") or dur),
        } if a else None,
    }


def _face_presence_score(video_path: Path, duration: float, width: int, height: int) -> float:
    from .vision import ensure_yunet_model
    ff = ffmpeg_bin()
    out_w = 320
    out_h = max(64, int(round((height / max(1, width)) * out_w / 2) * 2))
    det = cv2.FaceDetectorYN.create(str(ensure_yunet_model()), "", (out_w, out_h), 0.58, 0.3, 5000)
    best_area = 0.0
    for frac in (0.22, 0.50, 0.78):
        ts = max(0.0, duration * frac)
        res = subprocess.run(
            [
                ff, "-v", "error", "-ss", f"{ts:.2f}", "-i", str(video_path),
                "-frames:v", "1", "-vf", f"scale={out_w}:{out_h}",
                "-pix_fmt", "bgr24", "-f", "rawvideo", "-",
            ],
            capture_output=True,
        )
        nbytes = out_w * out_h * 3
        if res.returncode == 0 and len(res.stdout) >= nbytes:
            fr = np.frombuffer(res.stdout[:nbytes], dtype=np.uint8).reshape((out_h, out_w, 3)).copy()
            _, raw = det.detect(fr)
            if raw is not None and len(raw) > 0:
                for row in raw:
                    area = (float(row[2]) / out_w) * (float(row[3]) / out_h)
                    best_area = max(best_area, area)
    # Slight tie-breaker toward landscape camera over tall vertical phone screen capture
    ar_bonus = 1.2 if width >= height else 0.75
    return best_area * ar_bonus


def _decode_mono_f32(path: Path, sr: int = 16000, start_pad: float = 0.0) -> np.ndarray:
    ff = ffmpeg_bin()
    cmd = [ff, "-v", "error"]
    if start_pad < -0.0005:
        cmd += ["-ss", f"{-start_pad:.4f}"]
    cmd += ["-i", str(path), "-vn", "-ac", "1", "-ar", str(sr)]
    if start_pad > 0.0005:
        ms = int(round(start_pad * 1000))
        cmd += ["-af", f"adelay={ms}|{ms}"]
    cmd += ["-f", "f32le", "-"]
    res = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(res.stdout, dtype=np.float32).copy()


def _env100(x: np.ndarray, sr: int) -> np.ndarray:
    hop = sr // 100
    n = len(x) // hop
    if n <= 1:
        return np.zeros(2, dtype=np.float32)
    e = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1))
    e = np.log(e + 1e-5)
    return (e - e.mean()).astype(np.float32)


def _find_audio_offset(master: np.ndarray, other: np.ndarray, sr: int = 16000, audio_has_gaps: bool = False) -> dict:
    """Finds where `other` starts on `master` clock (`master[t] == other[t - start]`) + clock drift slope.

    When `audio_has_gaps=True` (e.g. iOS ReplayKit dropping AAC packets during voice dictation so audio_dur < video_dur),
    we search early slices of `other` independently and anchor `start` to the earliest confirmed window BEFORE any
    dictation packet drops accumulate, while setting `slope=0.0` because ReplayKit VIDEO PTS stays on wall-clock time!
    """
    em, eo = _env100(master, sr), _env100(other, sr)
    c = fftconvolve(em, eo[::-1], mode="full")
    k = int(np.argmax(c)) - (len(eo) - 1)
    strength = float(c.max() / (np.linalg.norm(em) * np.linalg.norm(eo) + 1e-9))
    start = k / 100.0
    fine = []
    usable = min(len(master) / sr, len(other) / sr + start)
    lo = max(20.0, start + 20.0)
    hi = usable - 30.0
    search_pad = 25 * sr if audio_has_gaps else sr
    if hi > lo + 15.0:
        for at in np.linspace(lo, hi, 10):
            w = 20 * sr
            a = int(at * sr)
            b = int((at - start) * sr)
            if b < 0 or b + w > len(other) or a - search_pad < 0 or a + w + search_pad > len(master):
                continue
            y = other[b: b + w]
            if float(np.max(np.abs(y))) < 1e-4:
                continue
            x_win = master[a - search_pad: a + w + search_pad]
            cc = fftconvolve(x_win, y[::-1], mode="valid")
            j = int(np.argmax(np.abs(cc)))
            m_match = (a - search_pad + j) / sr
            s_other = b / sr
            s = float(np.abs(cc[j]) / (np.linalg.norm(y) * np.linalg.norm(x_win[j: j + w]) + 1e-9))
            fine.append({"at": round(float(m_match), 1), "start": round(float(m_match - s_other), 4), "strength": round(s, 3)})

    good = [f for f in fine if f["strength"] >= 0.20]
    slope = 0.0
    ref_at = 0.0
    drift_ms = 0.0
    if good:
        if audio_has_gaps:
            # Anchor strictly to the earliest high-confidence window (before ReplayKit dictation gaps accumulate!)
            earliest = good[:2]
            start = float(np.min([f["start"] for f in earliest]))
            ref_at = float(earliest[0]["at"])
            slope = 0.0
            drift_ms = 0.0
        else:
            starts_arr = np.array([f["start"] for f in good])
            ats_arr = np.array([f["at"] for f in good])
            start = float(np.median(starts_arr))
            ref_at = float(np.median(ats_arr))
            if len(good) > 2 and (ats_arr.max() - ats_arr.min()) > 30.0:
                slope = float(np.polyfit(ats_arr, starts_arr, 1)[0])
                drift_ms = float(slope * (ats_arr.max() - ats_arr.min()) * 1000.0)
    return {
        "start": round(start, 4),
        "slope": round(slope, 8),
        "ref_at": round(ref_at, 2),
        "drift_ms": round(drift_ms, 1),
        "strength": round(max([strength] + [f["strength"] for f in good]), 3),
        "audio_has_gaps": audio_has_gaps,
        "confirmed": bool(good),
    }


def _probe_multitrack_folder(folder: Path, videos: list[dict], audios: list[dict], work_dir: Path | None) -> dict:
    # 1. Identify talking-head camera vs screen/phone recording
    if len(videos) == 1:
        talking = videos[0]
        screen = None
    else:
        scored = sorted(
            videos,
            key=lambda d: (
                -_face_presence_score(d["path"], d["duration"], d["video"]["width"], d["video"]["height"]),
                -d["duration"],
            ),
        )
        talking = scored[0]
        screen = scored[1]

    audio_ext = sorted(audios, key=lambda d: -d["duration"])[0] if audios else None
    master_name = "audio" if audio_ext else "talking"
    master_info = audio_ext if audio_ext else talking
    if not master_info["audio"]:
        raise ClipperUserError(f"`{master_info['path'].name}` has no audio track to sync/transcribe.")

    sr = 16000
    m_pad = 0.0 if audio_ext else (talking["audio"]["start"] - talking["video"]["start"])
    print(f"  -> Multi-track raw folder detected: camera=`{talking['path'].name}`"
          + (f", screen=`{screen['path'].name}`" if screen else "")
          + (f", mic=`{audio_ext['path'].name}`" if audio_ext else ""), flush=True)
    print("  -> Syncing raw tracks by FFT audio cross-correlation...", flush=True)
    master16 = _decode_mono_f32(master_info["path"], sr=sr, start_pad=m_pad)

    starts = {master_name: 0.0}
    slopes = {master_name: 0.0}
    refs = {master_name: 0.0}
    sync_meta = {}

    if master_name != "talking":
        if not talking["audio"]:
            raise ClipperUserError(f"Camera `{talking['path'].name}` has no scratch audio track to sync with `{audio_ext['path'].name}`.")
        t_pad = talking["audio"]["start"] - talking["video"]["start"]
        talk16 = _decode_mono_f32(talking["path"], sr=sr, start_pad=t_pad)
        res_t = _find_audio_offset(master16, talk16, sr=sr)
        starts["talking"] = res_t["start"]
        slopes["talking"] = res_t["slope"]
        refs["talking"] = res_t["ref_at"]
        sync_meta["talking"] = res_t

    manual_sync = json.loads((folder / "sync.json").read_text(encoding="utf-8")) if (folder / "sync.json").exists() else {}
    if screen is not None:
        if "screen_start" in manual_sync:
            starts["screen"] = float(manual_sync["screen_start"])
            slopes["screen"] = 0.0
            refs["screen"] = 0.0
            sync_meta["screen"] = {"start": starts["screen"], "source": "sync.json"}
        elif screen["audio"]:
            s_pad = screen["audio"]["start"] - screen["video"]["start"]
            scr16 = _decode_mono_f32(screen["path"], sr=sr, start_pad=s_pad)
            if float(np.sqrt(np.mean(scr16 ** 2))) < 1e-4:
                starts["screen"] = starts["talking"]
                slopes["screen"] = 0.0
                refs["screen"] = 0.0
                sync_meta["screen"] = {"start": starts["screen"], "source": "silent_audio_stream_fallback"}
            else:
                has_gaps = abs(float(screen["duration"]) - (len(scr16) / sr)) > 1.5
                res_s = _find_audio_offset(master16, scr16, sr=sr, audio_has_gaps=has_gaps)
                starts["screen"] = res_s["start"]
                slopes["screen"] = res_s["slope"]
                refs["screen"] = res_s["ref_at"]
                sync_meta["screen"] = res_s
        else:
            starts["screen"] = starts["talking"]
            slopes["screen"] = 0.0
            refs["screen"] = 0.0
            sync_meta["screen"] = {"start": starts["screen"], "source": "assumed_simultaneous"}

    core = [k for k in starts if k != "screen"]
    info_map = {"talking": talking}
    if audio_ext:
        info_map["audio"] = audio_ext
    if screen:
        info_map["screen"] = screen

    t0 = max(starts[k] for k in core)
    t1 = min(starts[k] + info_map[k]["duration"] for k in core)
    duration = max(1.0, t1 - t0)
    seek = {k: round(t0 - starts[k], 4) for k in starts}

    if screen is not None:
        s0 = max(starts["screen"] - t0, 0.0)
        s1 = min(starts["screen"] + screen["duration"] - t0, duration)
        screen_covers = [round(s0, 3), round(max(s0, s1), 3)]
    else:
        screen_covers = [0.0, 0.0]

    asr_wav_path = ""
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        asr_dst = work_dir / "asr16k.wav"
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(len(master16), int(round((t0 + duration) * sr)))
        sf.write(str(asr_dst), master16[i0:i1], sr, subtype="PCM_16")
        asr_wav_path = str(asr_dst.resolve())

    return {
        "kind": "multitrack",
        "source": str(folder.resolve()),
        "title": folder.name,
        "slug": slugify(folder.name),
        "duration": round(duration, 3),
        "width": talking["video"]["width"],
        "height": talking["video"]["height"],
        "talking_path": str(talking["path"].resolve()),
        "screen_path": str(screen["path"].resolve()) if screen else "",
        "screen_width": screen["video"]["width"] if screen else 0,
        "screen_height": screen["video"]["height"] if screen else 0,
        "screen_duration": round(screen["duration"], 3) if screen else 0.0,
        "master_audio_path": str(master_info["path"].resolve()),
        "master_audio_pad": round(m_pad, 4),
        "window_t0": round(t0, 4),
        "seek": seek,
        "slopes": slopes,
        "slope_refs": refs,
        "screen_covers": screen_covers,
        "sync": sync_meta,
        "asr_wav": asr_wav_path,
        "chapters": [],
        "heatmap_peaks": [],
    }


def probe_local_video(path: Path, work_dir: Path | None = None) -> dict:
    if not path.exists():
        raise ClipperUserError(f"Video file or folder not found: {path}")
    if path.is_dir():
        # Prefer RAW recordings directly inside `path` (ignoring `export/` unless `path` has zero raw media!)
        raw_files = [
            p for p in sorted(path.iterdir())
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in (VIDEO_EXTS | AUDIO_EXTS)
        ]
        if not raw_files and (path / "export").is_dir():
            raw_files = [
                p for p in sorted((path / "export").iterdir())
                if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in VIDEO_EXTS
            ]
        if not raw_files:
            raise ClipperUserError(f"No video/audio recordings found inside folder: {path}")

        probed = [_ffprobe_detail(p) for p in raw_files]
        videos = [d for d in probed if d["video"] is not None]
        audios = [d for d in probed if d["video"] is None and d["audio"] is not None]
        if not videos:
            raise ClipperUserError(f"Folder `{path}` has audio files but no video camera recording.")
        if len(videos) >= 2 or len(audios) >= 1:
            return _probe_multitrack_folder(path, videos, audios, work_dir)
        path = videos[0]["path"]

    d = _ffprobe_detail(path)
    if not d["video"]:
        raise ClipperUserError(f"`{path.name}` has no video stream.")
    if not d["audio"]:
        raise ClipperUserError(f"`{path.name}` has no audio track to transcribe.")
    return {
        "kind": "local",
        "source": str(path.resolve()),
        "title": path.stem,
        "slug": slugify(path.stem),
        "duration": round(d["duration"], 3),
        "width": d["video"]["width"],
        "height": d["video"]["height"],
        "chapters": [],
        "heatmap_peaks": [],
    }


def _yt_dlp_cmd(*args: str) -> list[str]:
    ff_dir = str(Path(ffmpeg_bin()).parent)
    return [sys.executable, "-m", "yt_dlp", "--no-playlist", "--no-warnings", "--ffmpeg-location", ff_dir, *args]


def _explain_yt_error(stderr: str) -> str:
    low = stderr.lower()
    if "private video" in low:
        return "This YouTube video is private. Only public YouTube videos work — try a public video or download the file to your computer first."
    if "sign in to confirm your age" in low or "age-restricted" in low or "inappropriate" in low:
        return "This YouTube video is age-restricted and cannot be downloaded without signing in. Please use a local video file instead."
    if "members-only" in low or "join this channel" in low:
        return "This YouTube video is members-only. Please use a public video or a local file on your computer."
    if "sign in to confirm you" in low or "bot" in low or "403" in low or "unavailable" in low:
        return (
            "YouTube blocked or restricted downloading this link right now. "
            "Only public, non-restricted videos are supported — download the video as a local `.mp4` file and run `/clip` on that file instead."
        )
    return (
        f"Could not access this YouTube link ({stderr.strip().splitlines()[-1] if stderr.strip() else 'network/access error'}). "
        "Please check that the video is public, or use a local video file on your computer."
    )


def normalize_youtube_url(src: str) -> str:
    """Normalizes watch/short/youtu.be URLs and strips `&t=` / `&list=` params so yt-dlp stays clean."""
    u = urlparse(src.strip())
    host = (u.netloc or "").lower()
    if "youtu.be" in host:
        vid = u.path.strip("/").split("/")[0]
        if vid:
            return f"https://www.youtube.com/watch?v={vid}"
    qs = parse_qs(u.query)
    if "v" in qs and qs["v"]:
        return f"https://www.youtube.com/watch?v={qs['v'][0]}"
    return src.strip()


def probe_youtube(url: str, work_dir: Path) -> dict:
    url = normalize_youtube_url(url)
    res = subprocess.run(
        _yt_dlp_cmd("--dump-single-json", "--skip-download", url),
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        raise ClipperUserError(_explain_yt_error(res.stderr))

    info = json.loads(res.stdout)
    avail = (info.get("availability") or "public").lower()
    if avail not in ("public", ""):
        raise ClipperUserError(
            f"This YouTube video has availability `{avail}` (only `public` YouTube videos are supported). "
            "Please use a public link or a local video file on your computer."
        )
    if int(info.get("age_limit") or 0) >= 18:
        raise ClipperUserError("This YouTube video is age-restricted. Only public, non-age-restricted videos work — please use a local file instead.")
    if info.get("is_live"):
        raise ClipperUserError("Active live streams cannot be clipped until the stream has finished. Please use a finished public video or local file.")

    dur = float(info.get("duration") or 0.0)
    if dur <= 5:
        raise ClipperUserError("Video is too short to extract Shorts (< 5 seconds).")

    # Extract top "Most Replayed" heatmap local maxima (relative to median so 1 mega-spike on a 4h stream doesn't hide peaks #2-#8!)
    heatmap = info.get("heatmap") or []
    peaks: list[dict] = []
    if len(heatmap) >= 3:
        vals = [float(h.get("value", 0)) for h in heatmap]
        med_val = float(np.median(vals))
        min_peak = max(0.06, med_val * 1.35)
        for i in range(len(heatmap)):
            val = vals[i]
            prev_v = vals[i - 1] if i > 0 else -1.0
            next_v = vals[i + 1] if i + 1 < len(vals) else -1.0
            if val >= min_peak and val >= prev_v and val >= next_v and (val > prev_v or val > next_v):
                peaks.append({
                    "s": round(float(heatmap[i]["start_time"]), 1),
                    "e": round(float(heatmap[i]["end_time"]), 1),
                    "score": round(val, 3),
                })
    peaks = sorted(peaks, key=lambda x: -x["score"])[:8]

    chapters = [
        {"s": round(float(c.get("start_time", 0)), 1), "e": round(float(c.get("end_time", 0)), 1), "title": c.get("title", "")}
        for c in (info.get("chapters") or [])
    ]

    meta = {
        "kind": "youtube",
        "source": url,
        "video_id": info.get("id", ""),
        "title": info.get("title") or "youtube_video",
        "slug": slugify(info.get("title") or info.get("id") or "youtube"),
        "duration": round(dur, 3),
        "width": int(info.get("width") or 1920),
        "height": int(info.get("height") or 1080),
        "chapters": chapters,
        "heatmap_peaks": peaks,
        "has_subtitles": bool(info.get("subtitles") or info.get("automatic_captions")),
    }
    (work_dir / "yt_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def fetch_youtube_transcript_fast(url: str, work_dir: Path) -> dict | None:
    """Downloads YouTube's timed json3 subtitles in ~1.5s without downloading video."""
    url = normalize_youtube_url(url)
    sub_prefix = work_dir / "yt_sub"
    subprocess.run(
        _yt_dlp_cmd(
            "--skip-download",
            "--write-subs",
            "--write-auto-subs",
            "--sub-langs", "en.*,en",
            "--sub-format", "json3",
            "-o", str(sub_prefix),
            url,
        ),
        capture_output=True, text=True,
    )
    jfiles = sorted(work_dir.glob("yt_sub*.json3"))
    if not jfiles:
        # Try any language auto-sub if video is non-English
        subprocess.run(
            _yt_dlp_cmd("--skip-download", "--write-subs", "--write-auto-subs", "--sub-format", "json3", "-o", str(sub_prefix), url),
            capture_output=True, text=True,
        )
        jfiles = sorted(work_dir.glob("yt_sub*.json3"))
    if not jfiles:
        return None

    data = json.loads(jfiles[0].read_text(encoding="utf-8"))
    words: list[dict] = []
    segments: list[dict] = []
    idx = 0
    for ev in data.get("events") or []:
        segs = ev.get("segs")
        if not segs:
            continue
        t0_ms = int(ev.get("tStartMs", 0))
        dur_ms = int(ev.get("dDurationMs", 2000))
        seg_words: list[dict] = []
        for sg in segs:
            raw = re.sub(r"\[[^\]]*\]", " ", (sg.get("utf8") or "")).replace("\n", " ").strip()
            if not raw:
                continue
            off_ms = int(sg.get("tOffsetMs", 0))
            ws_s = (t0_ms + off_ms) / 1000.0
            for tok in raw.split():
                clean_t = tok.strip(">♪♫ ")
                if not clean_t or clean_t in {"[", "]", "__"}:
                    continue
                w_entry = {"i": idx, "w": clean_t, "s": round(ws_s, 3), "e": round(ws_s + 0.24, 3)}
                words.append(w_entry)
                seg_words.append(w_entry)
                idx += 1
        if seg_words:
            # Close word end times cleanly within event window
            for j in range(len(seg_words) - 1):
                seg_words[j]["e"] = round(max(seg_words[j]["s"] + 0.06, min(seg_words[j + 1]["s"], seg_words[j]["s"] + 0.45)), 3)
            seg_words[-1]["e"] = round(max(seg_words[-1]["s"] + 0.12, min((t0_ms + dur_ms) / 1000.0, seg_words[-1]["s"] + 0.55)), 3)
            segments.append({
                "s": seg_words[0]["s"],
                "e": seg_words[-1]["e"],
                "text": " ".join(x["w"] for x in seg_words),
            })

    if len(words) < 15:
        return None
    out = {"language": "en", "words": words, "segments": segments, "source": "youtube_json3"}
    (work_dir / "transcript.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


YT_ORIG_AUDIO = "ba[format_id*=orig][ext=m4a]/ba[format_id*=orig]/ba[format_note*=original]/ba[language^=en][ext=m4a]/ba[ext=m4a]/ba"


def download_youtube_audio_only(url: str, dst_audio: Path) -> Path:
    url = normalize_youtube_url(url)
    res = subprocess.run(
        _yt_dlp_cmd("-f", f"{YT_ORIG_AUDIO}/worst", "-o", str(dst_audio), url),
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        raise ClipperUserError(_explain_yt_error(res.stderr))
    matches = sorted(dst_audio.parent.glob(f"{dst_audio.stem}*"))
    if not matches:
        raise ClipperUserError("Failed to download audio stream from YouTube. Please try a local video file instead.")
    return matches[0]


def download_youtube_watch_video(url: str, dst_mp4: Path) -> Path:
    """Downloads lightweight <=360p video + original-language audio (~1MB/min) so Quality mode actually watches & hears the real video."""
    url = normalize_youtube_url(url)
    if dst_mp4.exists() and dst_mp4.stat().st_size > 25_000:
        return dst_mp4
    fmt = (
        "bv*[height<=360][ext=mp4]+ba[format_id*=orig][ext=m4a]/"
        "bv*[height<=360][ext=mp4]+ba[format_id*=orig]/"
        "bv*[height<=360][ext=mp4]+ba[format_note*=original]/"
        "bv*[height<=360][ext=mp4]+ba[language^=en][ext=m4a]/"
        "bv*[height<=480][ext=mp4]+ba[format_id*=orig][ext=m4a]/"
        "bv*[height<=360][ext=mp4]+ba[ext=m4a]/"
        "b[height<=360][ext=mp4]/b[height<=480][ext=mp4]/b[height<=480]"
    )
    res = subprocess.run(
        _yt_dlp_cmd("-f", fmt, "--merge-output-format", "mp4", "-o", str(dst_mp4), url),
        capture_output=True, text=True,
    )
    if res.returncode != 0 or not dst_mp4.exists():
        raise ClipperUserError(_explain_yt_error(res.stderr))
    return dst_mp4


def download_youtube_lowres_preview(url: str, dst_mp4: Path) -> Path:
    """Backwards-compatible alias to `download_youtube_watch_video` (includes original audio)."""
    return download_youtube_watch_video(url, dst_mp4)


def download_youtube_slice(
    url: str,
    start_s: float,
    end_s: float,
    dst_mp4: Path,
    total_duration: float = 0.0,
) -> tuple[Path, float]:
    """Downloads the needed [start_s - pad, end_s + pad] HD window from YouTube (`--download-sections`, or 1 cached HD download for <=20m videos)."""
    url = normalize_youtube_url(url)
    pad_before = 3.0
    pad_after = 3.0
    req_s = max(0.0, start_s - pad_before)
    req_e = end_s + pad_after

    if dst_mp4.exists() and dst_mp4.stat().st_size > 10_000:
        return dst_mp4, req_s

    full_cache = dst_mp4.parent / "yt_full_1080p.mp4"

    def _slice_from_full() -> tuple[Path, float]:
        # Keyframe-safe stream-copy or fast cut from cached 1080p source (`offset = 0.0` if we return full_cache directly!)
        return full_cache, 0.0

    if full_cache.exists() and full_cache.stat().st_size > 50_000:
        return _slice_from_full()

    # For <= 20-minute videos, downloading `yt_full_1080p.mp4` ONCE via yt-dlp's native HTTP client is faster
    # than 3 separate ffmpeg HTTP-range sessions and avoids DASH sub-range 403s + keyframe offset drift.
    if 0.0 < total_duration <= 1200.0:
        res_full = subprocess.run(
            _yt_dlp_cmd(
                "-f", f"bv*[height<=1080][ext=mp4]+({YT_ORIG_AUDIO})/b[height<=1080][ext=mp4]/b[height<=1080]/b",
                "--merge-output-format", "mp4",
                "-o", str(full_cache),
                url,
            ),
            capture_output=True, text=True,
        )
        if res_full.returncode == 0 and full_cache.exists() and full_cache.stat().st_size > 50_000:
            return _slice_from_full()
        low = res_full.stderr.lower()
        if "sign in" in low or "bot" in low or "private" in low or "age-restricted" in low or "members-only" in low:
            raise ClipperUserError(_explain_yt_error(res_full.stderr))

    section = f"*{req_s:.2f}-{req_e:.2f}"
    res = subprocess.run(
        _yt_dlp_cmd(
            "--download-sections", section,
            "-f", f"bv*[height<=1080][ext=mp4]+({YT_ORIG_AUDIO})/b[height<=1080][ext=mp4]/b[height<=1080]/b",
            "--merge-output-format", "mp4",
            "-o", str(dst_mp4),
            url,
        ),
        capture_output=True, text=True,
    )
    if res.returncode != 0 or not dst_mp4.exists():
        raise ClipperUserError(_explain_yt_error(res.stderr))
    return dst_mp4, req_s
