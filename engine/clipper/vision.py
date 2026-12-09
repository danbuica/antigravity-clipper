"""YuNet ONNX face detection, layout classification, damped tripod reframing, screen-ROI zoom, and Quality contact sheets."""
from __future__ import annotations

import json
import subprocess
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .hw import ROOT, ffmpeg_bin

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
YUNET_PATH = ROOT / "engine" / "models" / "face_detection_yunet_2023mar.onnx"


def ensure_yunet_model() -> Path:
    YUNET_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not YUNET_PATH.exists() or YUNET_PATH.stat().st_size < 100_000:
        req = urllib.request.Request(YUNET_URL, headers={"User-Agent": "Mozilla/5.0"})
        YUNET_PATH.write_bytes(urllib.request.urlopen(req, timeout=30).read())
    return YUNET_PATH


def _make_detector(w: int, h: int):
    model = ensure_yunet_model()
    return cv2.FaceDetectorYN.create(str(model), "", (w, h), 0.62, 0.3, 5000)


def _decode_sampled_frames(
    video_path: Path,
    sample_fps: float,
    out_w: int = 640,
    out_h: int = 360,
    keyframes_only: bool = False,
) -> list[np.ndarray]:
    ff = ffmpeg_bin()
    pre = ["-skip_frame", "nokey"] if keyframes_only else []
    res = subprocess.run(
        [
            ff, "-v", "error", *pre, "-i", str(video_path),
            "-vf", f"fps={sample_fps:.4f},scale={out_w}:{out_h}:force_original_aspect_ratio=decrease,"
                   f"pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2",
            "-pix_fmt", "bgr24", "-f", "rawvideo", "-",
        ],
        capture_output=True, check=True,
    )
    frame_bytes = out_w * out_h * 3
    n = len(res.stdout) // frame_bytes
    if n == 0:
        return []
    buf = np.frombuffer(res.stdout[: n * frame_bytes], dtype=np.uint8).reshape((n, out_h, out_w, 3))
    return [buf[i].copy() for i in range(n)]


def _detect_faces_norm(det, frame: np.ndarray) -> list[dict]:
    h, w = frame.shape[:2]
    _, raw = det.detect(frame)
    if raw is None or len(raw) == 0:
        return []
    out = []
    for row in raw:
        x, y, fw, fh = float(row[0]) / w, float(row[1]) / h, float(row[2]) / w, float(row[3]) / h
        score = float(row[-1])
        if fw < 0.035 or fh < 0.05:
            continue
        out.append({
            "cx": round(x + fw / 2, 4),
            "cy": round(y + fh / 2, 4),
            "w": round(fw, 4),
            "h": round(fh, 4),
            "score": round(score, 3),
        })
    return sorted(out, key=lambda d: -d["w"] * d["h"])


def _ui_edge_density(gray: np.ndarray, mask_box: dict | None = None) -> float:
    g = gray.copy()
    h, w = g.shape[:2]
    if mask_box:
        x0 = max(0, int((mask_box["cx"] - mask_box["w"] * 0.85) * w))
        x1 = min(w, int((mask_box["cx"] + mask_box["w"] * 0.85) * w))
        y0 = max(0, int((mask_box["cy"] - mask_box["h"] * 0.95) * h))
        y1 = min(h, int((mask_box["cy"] + mask_box["h"] * 0.95) * h))
        g[y0:y1, x0:x1] = 0
    gx = cv2.Sobel(g, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_16S, 0, 1, ksize=3)
    mag = np.abs(gx) + np.abs(gy)
    return float(np.mean(mag > 75))


def scan_video_overview(video_path: Path, duration: float, cache_json: Path | None = None) -> dict:
    """Fast coarse visual scan (~1 frame every 3s, exact timestamps) for layout tags & visual energy peaks."""
    if cache_json and cache_json.exists():
        return json.loads(cache_json.read_text(encoding="utf-8"))

    step_s = max(2.0, min(4.5, duration / 180.0))
    frames = _decode_sampled_frames(video_path, 1.0 / step_s, 640, 360, keyframes_only=False)
    det = _make_detector(640, 360)

    timeline: list[dict] = []
    prev_gray = None
    for idx, fr in enumerate(frames):
        t = round(idx * step_s, 2)
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        motion = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32)))) if prev_gray is not None else 0.0
        prev_gray = gray
        faces = _detect_faces_norm(det, fr)
        mode = "broll"
        if len(faces) >= 2 and faces[1]["w"] >= 0.07 and abs(faces[0]["cx"] - faces[1]["cx"]) >= 0.25:
            mode = "two_speaker"
        elif len(faces) >= 1:
            f0 = faces[0]
            in_corner = (f0["cx"] < 0.36 or f0["cx"] > 0.64 or f0["cy"] > 0.56)
            off_center = (f0["cx"] < 0.40 or f0["cx"] > 0.60)
            ui_dens = _ui_edge_density(gray, f0)
            if (f0["w"] < 0.22 and in_corner and ui_dens > 0.025) or (off_center and ui_dens > 0.032):
                mode = "screen_speaker"
            else:
                mode = "full"
        elif _ui_edge_density(gray, None) > 0.035:
            mode = "screen_only"

        timeline.append({"t": t, "mode": mode, "motion": round(motion, 2), "faces": len(faces)})

    res = {"step_s": round(step_s, 2), "timeline": timeline}
    if cache_json:
        cache_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def build_storyboard_sheets(video_path: Path, duration: float, out_dir: Path, max_sheets: int = 7) -> list[Path]:
    """Builds sharp 4x4 1920x1080 timestamped contact sheets (`480x270` tiles, exact PTS) so Quality Mode reads UI text."""
    out_dir.mkdir(parents=True, exist_ok=True)
    total_tiles = min(max_sheets * 16, max(16, int(round(duration / 3.5))))
    step_s = max(1.5, duration / total_tiles)
    frames = _decode_sampled_frames(video_path, 1.0 / step_s, 480, 270, keyframes_only=False)
    if not frames:
        return []

    det = _make_detector(480, 270)
    tiles: list[np.ndarray] = []
    prev_g = None
    for i, fr in enumerate(frames[: max_sheets * 16]):
        t = i * step_s
        mm, ss = divmod(int(round(t)), 60)
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        mot = float(np.mean(np.abs(g.astype(np.float32) - prev_g.astype(np.float32)))) if prev_g is not None else 0.0
        prev_g = g
        faces = _detect_faces_norm(det, fr)
        if len(faces) >= 2:
            tag = "2-SPK"
        elif len(faces) == 1:
            f0 = faces[0]
            ui_d = _ui_edge_density(g, f0)
            if f0["w"] < 0.21 and (f0["cx"] > 0.64 or f0["cx"] < 0.36 or f0["cy"] > 0.56):
                tag = "SCR+PIP"
            elif (f0["cx"] > 0.60 or f0["cx"] < 0.40) and ui_d > 0.030:
                tag = "SPLIT-GFX"
            elif ui_d > 0.032:
                tag = "CAM+GFX"
            else:
                tag = "CLEAN-CAM"
        else:
            tag = "SCR-ONLY"

        tile = fr.copy()
        cv2.rectangle(tile, (0, 0), (242, 34), (12, 13, 16), -1)
        cv2.putText(tile, f"{mm:02d}:{ss:02d} [{tag}]", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (250, 204, 21), 2, cv2.LINE_AA)
        bar_w = min(110, int(mot * 5.0))
        if bar_w > 4:
            cv2.rectangle(tile, (470 - bar_w, 10), (470, 22), (80, 220, 100), -1)
        tiles.append(tile)

    sheets: list[Path] = []
    for s_idx in range(0, len(tiles), 16):
        batch = tiles[s_idx: s_idx + 16]
        while len(batch) < 16:
            batch.append(np.full_like(batch[0], 14))
        rows = [np.hstack(batch[r: r + 4]) for r in range(0, 16, 4)]
        sheet = np.vstack(rows)
        dst = out_dir / f"storyboard_{len(sheets) + 1:02d}.jpg"
        cv2.imwrite(str(dst), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        sheets.append(dst)
    return sheets


def _fmt_tag_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}m{s % 60:02d}s"


def build_watch_proxies(
    meta: dict,
    work_dir: Path,
    src_watch_mp4: Path | None = None,
    chunk_sec: float = 720.0,
) -> list[dict]:
    """Builds lightweight <=360p video+audio `.mp4` watch chunks (<=12m each) so Gemini natively watches the ENTIRE video."""
    import shutil

    ff = ffmpeg_bin()
    watch_dir = work_dir / "watch"
    watch_dir.mkdir(parents=True, exist_ok=True)
    dur = float(meta["duration"])
    n_chunks = max(1, int(np.ceil((dur - 15.0) / chunk_sec)))
    chunks_out: list[dict] = []

    if meta["kind"] == "youtube" and src_watch_mp4 is not None and src_watch_mp4.exists():
        if n_chunks == 1 and src_watch_mp4.stat().st_size <= 16 * 1024 * 1024:
            dst = watch_dir / f"watch_01_00m00s_{_fmt_tag_mmss(dur)}.mp4"
            if not dst.exists():
                shutil.copy2(src_watch_mp4, dst)
            return [{"path": dst, "offset_s": 0.0, "end_s": round(dur, 2)}]

        from concurrent.futures import ThreadPoolExecutor

        def _make_yt_chunk(idx: int) -> dict:
            c_s = round(idx * chunk_sec, 2)
            c_e = round(min(dur, (idx + 1) * chunk_sec), 2)
            dst = watch_dir / f"watch_{idx + 1:02d}_{_fmt_tag_mmss(c_s)}_{_fmt_tag_mmss(c_e)}.mp4"
            if not dst.exists():
                subprocess.run(
                    [
                        ff, "-v", "error", "-y",
                        "-ss", f"{c_s:.2f}", "-to", f"{c_e:.2f}", "-i", str(src_watch_mp4),
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30",
                        "-maxrate", "165k", "-bufsize", "330k", "-r", "3",
                        "-vf", "scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,format=yuv420p",
                        "-c:a", "aac", "-ac", "1", "-ar", "24000", "-b:a", "32k",
                        "-movflags", "+faststart",
                        str(dst),
                    ],
                    check=True,
                )
            return {"path": dst, "offset_s": c_s, "end_s": c_e}

        with ThreadPoolExecutor(max_workers=4) as pool:
            chunks_out = list(pool.map(_make_yt_chunk, range(n_chunks)))
        return chunks_out

    if meta["kind"] == "multitrack":
        talk_p = Path(meta["talking_path"])
        scr_p = Path(meta["screen_path"]) if meta.get("screen_path") else None
        aud_p = Path(meta["asr_wav"]) if meta.get("asr_wav") and Path(meta["asr_wav"]).exists() else Path(meta["master_audio_path"])
        seek_t = float(meta.get("seek", {}).get("talking", 0.0))
        seek_s = float(meta.get("seek", {}).get("screen", 0.0))
        aud_seek = 0.0 if (meta.get("asr_wav") and Path(meta["asr_wav"]).exists()) else float(meta.get("seek", {}).get("audio", seek_t))

        for idx in range(n_chunks):
            c_s = round(idx * chunk_sec, 2)
            c_e = round(min(dur, (idx + 1) * chunk_sec), 2)
            seg_len = max(0.5, c_e - c_s)
            dst = watch_dir / f"watch_{idx + 1:02d}_{_fmt_tag_mmss(c_s)}_{_fmt_tag_mmss(c_e)}.mp4"
            if not dst.exists():
                if scr_p and scr_p.exists():
                    # Composite synced screen (640x360) + corner talking-head PiP (176x100) + synced master audio!
                    subprocess.run(
                        [
                            ff, "-v", "error", "-y",
                            "-ss", f"{max(0.0, seek_s + c_s):.3f}", "-t", f"{seg_len:.3f}", "-i", str(scr_p),
                            "-ss", f"{max(0.0, seek_t + c_s):.3f}", "-t", f"{seg_len:.3f}", "-i", str(talk_p),
                            "-ss", f"{max(0.0, aud_seek + c_s):.3f}", "-t", f"{seg_len:.3f}", "-i", str(aud_p),
                            "-filter_complex",
                            "[0:v]fps=4,scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2[bg];"
                            "[1:v]fps=4,scale=176:100:force_original_aspect_ratio=increase,crop=176:100[pip];"
                            "[bg][pip]overlay=W-w-10:H-h-10,format=yuv420p[vout]",
                            "-map", "[vout]", "-map", "2:a:0",
                            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
                            "-c:a", "aac", "-ac", "1", "-ar", "24000", "-b:a", "40k",
                            "-shortest", "-movflags", "+faststart",
                            str(dst),
                        ],
                        check=True,
                    )
                else:
                    subprocess.run(
                        [
                            ff, "-v", "error", "-y",
                            "-ss", f"{max(0.0, seek_t + c_s):.3f}", "-t", f"{seg_len:.3f}", "-i", str(talk_p),
                            "-ss", f"{max(0.0, aud_seek + c_s):.3f}", "-t", f"{seg_len:.3f}", "-i", str(aud_p),
                            "-vf", "fps=4,scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,format=yuv420p",
                            "-map", "0:v:0", "-map", "1:a:0",
                            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
                            "-c:a", "aac", "-ac", "1", "-ar", "24000", "-b:a", "40k",
                            "-shortest", "-movflags", "+faststart",
                            str(dst),
                        ],
                        check=True,
                    )
            chunks_out.append({"path": dst, "offset_s": c_s, "end_s": c_e})
        return chunks_out

    # Single local video file
    src_local = Path(meta["source"])
    if n_chunks == 1 and src_local.stat().st_size <= 16 * 1024 * 1024:
        dst = watch_dir / f"watch_01_00m00s_{_fmt_tag_mmss(dur)}.mp4"
        if not dst.exists():
            shutil.copy2(src_local, dst)
        return [{"path": dst, "offset_s": 0.0, "end_s": round(dur, 2)}]

    for idx in range(n_chunks):
        c_s = round(idx * chunk_sec, 2)
        c_e = round(min(dur, (idx + 1) * chunk_sec), 2)
        dst = watch_dir / f"watch_{idx + 1:02d}_{_fmt_tag_mmss(c_s)}_{_fmt_tag_mmss(c_e)}.mp4"
        if not dst.exists():
            subprocess.run(
                [
                    ff, "-v", "error", "-y",
                    "-ss", f"{c_s:.2f}", "-to", f"{c_e:.2f}", "-i", str(src_local),
                    "-vf", "fps=4,scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,format=yuv420p",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
                    "-c:a", "aac", "-ac", "1", "-ar", "24000", "-b:a", "40k",
                    "-movflags", "+faststart",
                    str(dst),
                ],
                check=True,
            )
        chunks_out.append({"path": dst, "offset_s": c_s, "end_s": c_e})
    return chunks_out


def _build_regime_track(samples: list[tuple[float, dict]], jump_thresh: float = 0.09) -> list[dict]:
    """Groups face detections into rock-steady regimes that snap cleanly whenever a PiP/camera card jumps."""
    if not samples:
        return []
    regimes: list[list[tuple[float, dict]]] = [[samples[0]]]
    for idx in range(1, len(samples)):
        t, f = samples[idx]
        cur_fs = [x[1] for x in regimes[-1]]
        med_cx = float(np.median([x["cx"] for x in cur_fs]))
        med_cy = float(np.median([x["cy"] for x in cur_fs]))
        if abs(f["cx"] - med_cx) > jump_thresh or abs(f["cy"] - med_cy) > jump_thresh:
            # Confirm jump holds for next sample too (if available) so 1-frame outliers don't split
            if idx + 1 < len(samples):
                f_next = samples[idx + 1][1]
                if abs(f_next["cx"] - f["cx"]) <= jump_thresh and abs(f_next["cy"] - f["cy"]) <= jump_thresh:
                    regimes.append([(t, f)])
                    continue
            else:
                regimes.append([(t, f)])
                continue
        regimes[-1].append((t, f))

    track: list[dict] = []
    for r_idx, reg in enumerate(regimes):
        fs = [x[1] for x in reg]
        cx = round(float(np.median([x["cx"] for x in fs])), 4)
        cy = round(float(np.median([x["cy"] for x in fs])), 4)
        fw = float(np.median([x["w"] for x in fs]))
        cw = round(min(0.42, max(0.155, fw * 1.90)), 4)
        t_start = 0.0 if r_idx == 0 else round(reg[0][0], 3)
        if r_idx > 0 and track:
            track.append({**track[-1], "t": round(max(track[-1]["t"], t_start - 0.02), 3)})
        track.append({"t": t_start, "cx": cx, "cy": cy, "w": cw, "fw": round(fw, 4)})
    return track


def _lookup_track(track: list[dict], t: float, default: dict) -> dict:
    if not track:
        return default
    cur = track[0]
    for item in track:
        if item["t"] <= t:
            cur = item
        else:
            break
    return cur


def _detect_pip_bounds(grays: list[np.ndarray], face: dict) -> dict:
    """Finds the exact outer rectangle `{x0, y0, x1, y1}` of an embedded PiP / camera card via averaged Sobel borders."""
    cx, cy, fw, fh = float(face["cx"]), float(face["cy"]), float(face["w"]), float(face["h"])
    if not grays:
        return {
            "x0": round(max(0.0, cx - fw * 1.3), 4),
            "y0": round(max(0.0, cy - fh * 1.15), 4),
            "x1": round(min(1.0, cx + fw * 1.3), 4),
            "y1": round(min(1.0, cy + fh * 1.35), 4),
        }
    h, w = grays[0].shape[:2]
    sample_gs = grays[:: max(1, len(grays) // 5)][:5]
    acc_gx = np.zeros((h, w), dtype=np.float32)
    acc_gy = np.zeros((h, w), dtype=np.float32)
    for g in sample_gs:
        acc_gx += np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
        acc_gy += np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    acc_gx /= max(1, len(sample_gs))
    acc_gy /= max(1, len(sample_gs))

    fy0 = max(0, int((cy - fh * 0.55) * h))
    fy1 = min(h, max(fy0 + 4, int((cy + fh * 0.75) * h)))
    reach_inner = 1.82 if fw < 0.095 else 1.62
    reach_outer = 2.15
    reach_l = reach_inner if cx >= 0.5 else reach_outer
    reach_r = reach_outer if cx >= 0.5 else reach_inner

    lx_lo = max(1, int((cx - fw * reach_l) * w))
    lx_hi = max(lx_lo + 2, int((cx - fw * 0.60) * w))
    col_l = np.mean(acc_gx[fy0:fy1, lx_lo:lx_hi], axis=0)
    px0 = (lx_lo + int(np.argmax(col_l))) / w if float(np.max(col_l)) > 16.0 else max(0.0, cx - fw * 1.30)

    rx_lo = min(w - 3, int((cx + fw * 0.60) * w))
    rx_hi = min(w - 1, max(rx_lo + 2, int((cx + fw * reach_r) * w)))
    col_r = np.mean(acc_gx[fy0:fy1, rx_lo:rx_hi], axis=0)
    px1 = (rx_lo + int(np.argmax(col_r))) / w if float(np.max(col_r)) > 16.0 else min(1.0, cx + fw * 1.30)

    bx0 = max(0, int((px0 + 0.02) * w))
    bx1 = min(w, max(bx0 + 8, int((px1 - 0.02) * w)))

    ty_lo = max(1, int((cy - fh * 1.65) * h))
    ty_hi = max(ty_lo + 2, int((cy - fh * 0.52) * h))
    row_t = np.mean(acc_gy[ty_lo:ty_hi, bx0:bx1], axis=1)
    py0 = (ty_lo + int(np.argmax(row_t))) / h if float(np.max(row_t)) > 16.0 else max(0.0, cy - fh * 1.15)

    by_lo = min(h - 3, int((cy + fh * 0.50) * h))
    by_hi = min(h - 1, max(by_lo + 2, int((cy + fh * 2.20) * h)))
    row_b = np.mean(acc_gy[by_lo:by_hi, bx0:bx1], axis=1)
    py1 = (by_lo + int(np.argmax(row_b))) / h if float(np.max(row_b)) > 16.0 else min(1.0, cy + fh * 1.35)

    if px0 < 0.075 or cx < 0.21:
        px0 = 0.0
        px1 = max(px1, min(0.35, max(0.265, cx + fw * 1.45)))
    elif px1 > 0.925 or cx > 0.79:
        px1 = 1.0
        px0 = min(px0, max(0.65, min(0.735, cx - fw * 1.45)))

    if py0 < 0.075 or cy < 0.22:
        py0 = 0.0
        py1 = max(py1, min(0.42, max(0.28, cy + fh * 1.35)))
    elif py1 > 0.925 or cy > 0.78:
        py1 = 1.0
        py0 = min(py0, max(0.58, min(0.72, cy - fh * 1.35)))

    return {
        "x0": round(float(px0), 4),
        "y0": round(float(py0), 4),
        "x1": round(float(px1), 4),
        "y1": round(float(py1), 4),
    }


def _compute_scene_content_box(grays: list[np.ndarray], cam: dict | None) -> dict:
    """Finds the symmetric readable UI/graphic bounding box `[x, y, w, h]` strictly excluding the speaker PiP/card."""
    if not grays:
        return {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0, "light": False}
    h, w = grays[0].shape[:2]

    x_min_bound, x_max_bound = 0.0, 1.0
    if cam is not None:
        cx, cw = float(cam["cx"]), float(cam["w"])
        pip = cam.get("pip_box")
        is_split = bool(cam.get("is_split"))
        fw = float(cam.get("fw") or (cw / 2.15))
        if is_split:
            if cx >= 0.50:
                x_max_bound = max(0.38, min(0.49, float(pip["x0"]) - 0.015 if isinstance(pip, dict) else cx - fw * 1.15))
            else:
                x_min_bound = min(0.62, max(0.51, float(pip["x1"]) + 0.015 if isinstance(pip, dict) else cx + fw * 1.15))
        elif isinstance(pip, dict):
            if cx >= 0.55:
                x_max_bound = max(0.42, min(0.76, float(pip["x0"]) - 0.010))
            elif cx <= 0.45:
                x_min_bound = min(0.58, max(0.24, float(pip["x1"]) + 0.010))
        elif cx >= 0.58:
            x_max_bound = max(0.46, min(0.57, cx - fw * 0.60)) if is_split else max(0.45, min(0.74, cx - cw * 0.70))
        elif cx <= 0.42:
            x_min_bound = min(0.54, max(0.43, cx + fw * 0.60)) if is_split else min(0.55, max(0.26, cx + cw * 0.70))

    # Use Canny edges (never ambient background glow!) so dark-mode diagrams center symmetrically on actual cards/text
    ix0 = max(0, int(round(x_min_bound * w)))
    ix1 = min(w, max(ix0 + 32, int(round(x_max_bound * w))))
    acc_edges = np.zeros((h, ix1 - ix0), dtype=np.float32)
    luma_samples: list[float] = []
    sample_gs = grays[:: max(1, len(grays) // 5)][:5]
    for g in sample_gs:
        roi = g[:, ix0:ix1]
        acc_edges += (cv2.Canny(roi, 45, 130) > 0).astype(np.float32)
        luma_samples.append(float(np.median(roi)))
    acc_edges /= max(1, len(sample_gs))
    is_light = bool(np.median(luma_samples) > 150.0) if luma_samples else False

    col_act = np.mean(acc_edges > 0.18, axis=0)
    row_act = np.mean(acc_edges > 0.18, axis=1)
    cs = np.where(col_act > 0.012)[0]
    rs = np.where(row_act > 0.012)[0]
    if len(cs) >= 8 and len(rs) >= 8:
        rx0 = max(x_min_bound, (ix0 + int(cs[0])) / w - 0.018)
        rx1 = min(x_max_bound, (ix0 + int(cs[-1])) / w + 0.018)
        ry0 = max(0.0, int(rs[0]) / h - 0.025)
        ry1 = min(1.0, int(rs[-1]) / h + 0.025)
        if rx1 - rx0 >= 0.30 and ry1 - ry0 >= 0.30:
            return {
                "x": round(rx0, 4),
                "y": round(ry0, 4),
                "w": round(rx1 - rx0, 4),
                "h": round(ry1 - ry0, 4),
                "light": is_light,
                "bleed": bool(cam is not None and not cam.get("is_split") and not is_light),
            }

    return {
        "x": round(x_min_bound, 4),
        "y": 0.0,
        "w": round(max(0.36, x_max_bound - x_min_bound), 4),
        "h": 1.0,
        "light": is_light,
        "bleed": bool(cam is not None and not cam.get("is_split") and not is_light),
    }


def track_clip_framing(clip_mp4: Path, clip_duration: float, src_w: int, src_h: int) -> dict:
    """Scene-cut-exact single-stream framing: snaps cleanly at camera cuts & preserves 100% readable screen width."""
    sample_fps = 10.0
    frames = _decode_sampled_frames(clip_mp4, sample_fps, 640, 360)
    det = _make_detector(640, 360)
    src_ar = src_w / max(1, src_h)

    if src_ar < 0.75:
        return {
            "layout": "vertical_native",
            "src_ar": round(src_ar, 4),
            "shots": [{"start": 0.0, "end": round(clip_duration + 1.0, 2), "mode": "vertical_native", "allow_stage": False}],
            "face_track": [{"t": 0.0, "cx": 0.5, "cy": 0.36, "zoom": 1.0}],
            "face_box_9x16": {"x": 300, "y": 260, "w": 480, "h": 540},
        }

    records = []
    prev_gray = None
    for idx, fr in enumerate(frames):
        t = round(idx / sample_fps, 3)
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        diff = np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32)) if prev_gray is not None else np.zeros_like(gray, dtype=np.float32)
        prev_gray = gray
        faces = _detect_faces_norm(det, fr)
        records.append((t, gray, diff, faces))

    if not records:
        return {
            "layout": "full",
            "src_ar": round(src_ar, 4),
            "shots": [{"start": 0.0, "end": round(clip_duration + 1.0, 2), "mode": "full", "allow_stage": True}],
            "face_track": [{"t": 0.0, "cx": 0.5, "cy": 0.40, "zoom": 1.0}],
            "face_box_9x16": {"x": 260, "y": 340, "w": 560, "h": 580},
        }

    # Check 2-speaker podcast split first
    n_tot = len(records)
    two_pairs = []
    for _, _, _, faces in records:
        if len(faces) >= 2 and faces[1]["w"] >= 0.065 and abs(faces[0]["cx"] - faces[1]["cx"]) >= 0.25:
            left_f, right_f = sorted(faces[:2], key=lambda d: d["cx"])
            two_pairs.append((left_f, right_f))
    if len(two_pairs) >= max(6, int(0.38 * n_tot)):
        l_cx = float(np.median([p[0]["cx"] for p in two_pairs]))
        l_cy = float(np.median([p[0]["cy"] for p in two_pairs]))
        r_cx = float(np.median([p[1]["cx"] for p in two_pairs]))
        r_cy = float(np.median([p[1]["cy"] for p in two_pairs]))
        return {
            "layout": "two_speaker",
            "src_ar": round(src_ar, 4),
            "shots": [{"start": 0.0, "end": round(clip_duration + 1.0, 2), "mode": "two_speaker", "allow_stage": False}],
            "speaker_top": {"cx": round(l_cx, 4), "cy": round(l_cy, 4), "w": 0.46},
            "speaker_bottom": {"cx": round(r_cx, 4), "cy": round(r_cy, 4), "w": 0.46},
            "face_box_9x16": {"x": 280, "y": 150, "w": 520, "h": 1500},
        }

    # 1. Partition clip at EXACT hard scene cuts so layout switches never lag across a camera/screen cut!
    cut_pts = [0]
    for i in range(1, n_tot):
        mean_d = float(np.mean(records[i][2]))
        f_prev = records[i - 1][3][0] if records[i - 1][3] else None
        f_cur = records[i][3][0] if records[i][3] else None
        face_jump = bool(
            f_prev and f_cur and (abs(f_cur["cx"] - f_prev["cx"]) > 0.14 or abs(f_cur["w"] - f_prev["w"]) > 0.065)
        )
        face_toggle = (f_prev is None) != (f_cur is None) and mean_d > 8.5
        if (mean_d > 13.5 or (face_jump and mean_d > 8.5) or face_toggle) and (i - cut_pts[-1] >= 4):
            cut_pts.append(i)
    cut_pts.append(n_tot)

    # Refine 10fps coarse cut indices to exact 30fps frame timestamps (~15ms total)
    cut_time_map: dict[int, float] = {}
    if len(cut_pts) > 2:
        cap_ref = cv2.VideoCapture(str(clip_mp4))
        if cap_ref.isOpened():
            native_fps = float(cap_ref.get(cv2.CAP_PROP_FPS) or 30.0)
            for c_idx in cut_pts[1:-1]:
                t_c = float(records[c_idx][0])
                f_lo = max(0, int(round((t_c - 0.14) * native_fps)))
                f_hi = int(round((t_c + 0.04) * native_fps))
                cap_ref.set(cv2.CAP_PROP_POS_FRAMES, f_lo)
                prev_small = None
                best_delta = -1.0
                best_f = int(round(t_c * native_fps))
                for f_cur_idx in range(f_lo, f_hi + 1):
                    ok_f, fr_f = cap_ref.read()
                    if not ok_f or fr_f is None:
                        break
                    sm = cv2.cvtColor(cv2.resize(fr_f, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
                    if prev_small is not None:
                        d_val = float(np.mean(np.abs(sm - prev_small)))
                        if d_val > best_delta:
                            best_delta = d_val
                            best_f = f_cur_idx
                    prev_small = sm
                if best_delta > 6.0:
                    cut_time_map[c_idx] = round(best_f / native_fps, 4)
            cap_ref.release()

    # 2. Classify each contiguous scene segment cleanly & compute its exact `cam` + `content_box`
    shots: list[dict] = []
    cam_track: list[dict] = []
    face_track: list[dict] = []
    full_face_list: list[dict] = []

    for s_idx in range(len(cut_pts) - 1):
        i0, i1 = cut_pts[s_idx], cut_pts[s_idx + 1]
        seg_recs = records[i0:i1]
        t0 = 0.0 if s_idx == 0 else cut_time_map.get(i0, round(seg_recs[0][0], 3))
        t1 = round(clip_duration + 1.0, 2) if s_idx == len(cut_pts) - 2 else cut_time_map.get(i1, round(records[i1][0], 3))
        grays = [r[1] for r in seg_recs]
        seg_faces = [r[3][0] for r in seg_recs if r[3]]

        if len(seg_faces) <= max(1, int((i1 - i0) * 0.15)):
            # Full-screen visual / diagram / B-roll scene with no speaker on camera!
            cbox = _compute_scene_content_box(grays, None)
            shots.append({
                "start": t0,
                "end": t1,
                "mode": "screen_only",
                "allow_stage": False,
                "content_box": cbox,
            })
            continue

        med_cx = float(np.median([f["cx"] for f in seg_faces]))
        med_cy = float(np.median([f["cy"] for f in seg_faces]))
        med_fw = float(np.median([f["w"] for f in seg_faces]))
        med_fh = float(np.median([f["h"] for f in seg_faces]))
        rep_face = {"cx": med_cx, "cy": med_cy, "w": med_fw, "h": med_fh}

        # Distinguish true PiP / Portrait Card (`med_fh <= 0.33`) or bright embedded UI card vs full-height studio camera!
        ui_vals = [_ui_edge_density(g, rep_face) for g in grays[:: max(1, len(grays) // 4)][:4]]
        med_ui = float(np.median(ui_vals)) if ui_vals else 0.0

        # Microscopic faces (<10.5% of frame height) inside a busy game/UI canvas are either 3D game characters
        # (e.g., Mario/Luigi) or tiny postage-stamp stream overlays that look blurry/chopped if blown up 6x.
        if med_fh < 0.105 and med_ui > 0.016:
            cbox = _compute_scene_content_box(grays, None)
            shots.append({
                "start": t0,
                "end": t1,
                "mode": "screen_only",
                "allow_stage": False,
                "content_box": cbox,
            })
            continue

        h_g, w_g = grays[0].shape[:2]
        opp_luma_hi = 0.0
        opp_canny = 0.0
        opp_sharp = 0.0
        sample_opp_gs = grays[:: max(1, len(grays) // 4)][:4]
        if med_cx >= 0.60:
            ox1 = max(24, int((med_cx - med_fw * 0.92) * w_g))
            opp_rois = [g[:, :ox1] for g in sample_opp_gs]
        elif med_cx <= 0.40:
            ox0 = min(w_g - 24, int((med_cx + med_fw * 0.92) * w_g))
            opp_rois = [g[:, ox0:] for g in sample_opp_gs]
        else:
            opp_rois = []

        if opp_rois:
            opp_luma_hi = float(np.mean([np.mean(r > 195) for r in opp_rois]))
            opp_canny = float(np.mean([np.mean(cv2.Canny(r, 60, 150) > 0) for r in opp_rois]))
            opp_sharp = float(np.mean([
                np.mean((r[:, 1:] > 165) & (np.abs(r[:, 1:].astype(np.int16) - r[:, :-1].astype(np.int16)) > 30))
                for r in opp_rois
            ]))

        cx_std = float(np.std([f["cx"] for f in seg_faces])) if len(seg_faces) >= 3 else 0.0
        is_pip_card = (med_fh <= 0.31) and (med_cx < 0.35 or med_cx > 0.65 or med_cy > 0.56 or med_cy < 0.33) and (med_ui > 0.016)
        is_split_gfx = (
            (med_fh > 0.31)
            and (med_cx >= 0.63 or med_cx <= 0.37)
            and (cx_std <= 0.055)
            and (opp_luma_hi > 0.16 or (opp_canny > 0.024 and opp_sharp > 0.0022))
        )
        is_scr_spk = is_pip_card or is_split_gfx

        if is_scr_spk:
            is_borderless_split = bool(is_split_gfx and not is_pip_card)
            if is_borderless_split:
                if med_cx >= 0.5:
                    bx0 = round(min(0.54, max(0.495, med_cx - 0.23)), 4)
                    bx1 = round(min(1.0, bx0 + 0.465), 4)
                else:
                    bx1 = round(max(0.46, min(0.505, med_cx + 0.23)), 4)
                    bx0 = round(max(0.0, bx1 - 0.465), 4)
                pip_box = {"x0": bx0, "y0": 0.02, "x1": bx1, "y1": 0.98, "borderless": True}
            else:
                pip_box = _detect_pip_bounds(grays, rep_face)
            pip_cx = round(0.5 * (pip_box["x0"] + pip_box["x1"]), 4)
            cw = round(min(0.50, max(0.165, pip_box["x1"] - pip_box["x0"])), 4)
            cam_obj = {
                "cx": pip_cx,
                "cy": round(med_cy, 4),
                "w": cw,
                "fh": round(med_fh, 4),
                "pip_box": pip_box,
            }
            cbox = _compute_scene_content_box(
                grays,
                {**cam_obj, "is_split": is_borderless_split, "fw": round(med_fw, 4)},
            )
            shots.append({
                "start": t0,
                "end": t1,
                "mode": "screen_speaker",
                "allow_stage": False,
                "cam": cam_obj,
                "content_box": cbox,
            })
            if cam_track:
                cam_track.append({**cam_track[-1], "t": round(max(cam_track[-1]["t"], t0 - 0.01), 3)})
            cam_track.append({"t": t0, **cam_obj, "fw": round(med_fw, 4)})
        else:
            # Centered talking head: disable `stage` morph if baked-in text/graphics already exist in this shot!
            has_baked_gfx = med_ui > 0.025
            shots.append({
                "start": t0,
                "end": t1,
                "mode": "full",
                "allow_stage": not has_baked_gfx,
            })
            full_face_list.extend(seg_faces)
            if face_track:
                face_track.append({**face_track[-1], "t": round(max(face_track[-1]["t"], t0 - 0.01), 3)})
            face_track.append({"t": t0, "cx": round(med_cx, 4), "cy": round(med_cy, 4), "zoom": 1.0})

    # Room-camera dominance filter: on IRL/room streams (>=55% `full`), absorb short (<7.5s) false `screen_speaker`
    # blips caused by a background person on a couch or donation popup when the foreground streamer turns their head!
    full_dur = sum(max(0.0, min(clip_duration, s["end"]) - s["start"]) for s in shots if s["mode"] == "full")
    if full_dur >= clip_duration * 0.55 and full_face_list:
        cleaned_shots: list[dict] = []
        for s in shots:
            s_len = min(clip_duration, s["end"]) - s["start"]
            if s["mode"] == "screen_speaker" and s_len < 7.5:
                s = {"start": s["start"], "end": s["end"], "mode": "full", "allow_stage": False}
            if cleaned_shots and cleaned_shots[-1]["mode"] == s["mode"]:
                cleaned_shots[-1]["end"] = s["end"]
            else:
                cleaned_shots.append(s)
        shots = cleaned_shots

    # Coalesce consecutive full-frame `screen_only` sub-shots so subtle board brightness shifts don't split one game shot
    merged_shots: list[dict] = []
    for s in shots:
        if (
            merged_shots
            and merged_shots[-1]["mode"] == "screen_only"
            and s["mode"] == "screen_only"
            and (merged_shots[-1].get("content_box") or {}).get("w", 1.0) >= 0.98
            and (s.get("content_box") or {}).get("w", 1.0) >= 0.98
        ):
            merged_shots[-1]["end"] = s["end"]
        else:
            merged_shots.append(s)
    shots = merged_shots

    if not face_track:
        all_f = [r[3][0] for r in records if r[3]]
        if all_f:
            face_track = [{"t": 0.0, "cx": round(float(np.median([f["cx"] for f in all_f])), 4), "cy": round(float(np.median([f["cy"] for f in all_f])), 4), "zoom": 1.0}]
        else:
            face_track = [{"t": 0.0, "cx": 0.5, "cy": 0.40, "zoom": 1.0}]

    if full_face_list:
        med_fh = float(np.median([f["h"] for f in full_face_list]))
        med_cy = float(np.median([f["cy"] for f in full_face_list]))
        face_y_px = int(np.clip(med_cy * 1920 - med_fh * 1920 * 0.55, 140, 1050))
        face_h_px = int(np.clip(med_fh * 1920 * 1.35, 320, 780))
        face_box_9x16 = {"x": 260, "y": face_y_px, "w": 560, "h": face_h_px}
    else:
        face_box_9x16 = {"x": 240, "y": 150, "w": 600, "h": 460}

    default_cam = cam_track[0] if cam_track else {"cx": 0.82, "cy": 0.48, "w": 0.24}
    cam_crop_out = {k: default_cam[k] for k in ("cx", "cy", "w") if k in default_cam}
    if "fh" in default_cam:
        cam_crop_out["fh"] = default_cam["fh"]
    if "pip_box" in default_cam:
        cam_crop_out["pip_box"] = default_cam["pip_box"]
    scr_dur = sum(s["end"] - s["start"] for s in shots if s["mode"] in ("screen_speaker", "screen_only"))
    dom_layout = "screen_speaker" if scr_dur >= clip_duration * 0.35 else "full"

    return {
        "layout": dom_layout,
        "src_ar": round(src_ar, 4),
        "shots": shots,
        "cam_crop": cam_crop_out,
        "cam_track": cam_track,
        "screen_stops": [{"t": 0.0, "cx": 0.5, "cy": 0.5, "zoom": 1.0}],
        "face_track": face_track,
        "face_box_9x16": face_box_9x16,
    }


def scan_multitrack_overview(meta: dict, cache_json: Path | None = None) -> dict:
    """Fast keyframe scan of `screen_path` on a raw multi-track shoot to tag `[SCR+CAM]` vs `[FACE]`."""
    if cache_json and cache_json.exists():
        return json.loads(cache_json.read_text(encoding="utf-8"))

    duration = float(meta["duration"])
    step_s = max(3.0, min(6.0, duration / 300.0))
    scr_str = meta.get("screen_path") or ""
    sc_cov = meta.get("screen_covers") or [0.0, 0.0]

    if not scr_str or sc_cov[1] <= sc_cov[0]:
        n = max(1, int(duration // step_s))
        res = {"step_s": round(step_s, 2), "timeline": [{"t": round(i * step_s, 2), "mode": "full", "motion": 0.0, "faces": 1} for i in range(n)]}
        if cache_json:
            cache_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return res

    scr_p = Path(scr_str)
    scr_dur = float(meta.get("screen_duration") or duration)
    sw, sh = int(meta.get("screen_width", 1080)), int(meta.get("screen_height", 1920))
    ow, oh = (180, 320) if sw < sh else (320, 180)
    s_frames = _decode_sampled_frames(scr_p, 1.0 / step_s, ow, oh, keyframes_only=(scr_dur > 180.0))

    s_motions: list[float] = []
    prev_g = None
    for fr in s_frames:
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mot = float(np.mean(np.abs(g - prev_g))) if prev_g is not None else 0.0
        prev_g = g
        s_motions.append(mot)

    seek_scr = float(meta.get("seek", {}).get("screen", 0.0))
    timeline: list[dict] = []
    n_tot = max(1, int(duration // step_s) + 1)
    for idx in range(n_tot):
        tau = round(idx * step_s, 2)
        if tau < sc_cov[0] or tau > sc_cov[1]:
            timeline.append({"t": tau, "mode": "full", "motion": 0.0, "faces": 1})
            continue
        s_t = seek_scr + tau
        s_idx = min(max(0, int(round(s_t / step_s))), max(0, len(s_motions) - 1))
        win = s_motions[max(0, s_idx - 1): min(len(s_motions), s_idx + 2)]
        act = max(win) if win else 0.0
        mode = "screen_speaker" if act > 0.25 else "full"
        timeline.append({"t": tau, "mode": mode, "motion": round(act, 2), "faces": 1})

    res = {"step_s": round(step_s, 2), "timeline": timeline}
    if cache_json:
        cache_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def track_multitrack_framing(
    talking_mp4: Path,
    screen_mp4: Path | None,
    clip_duration: float,
    talk_w: int,
    talk_h: int,
    scr_w: int = 0,
    scr_h: int = 0,
    force_layout: str = "auto",
) -> dict:
    """Natural `1.0x` studio camera + dedicated clean screen stage framing for raw multi-track shoots."""
    sample_fps = 4.0
    talk_ar = talk_w / max(1, talk_h)
    t_frames = _decode_sampled_frames(talking_mp4, sample_fps, 640, 360)
    det = _make_detector(640, 360)

    face_samples: list[tuple[float, dict]] = []
    for idx, fr in enumerate(t_frames):
        t = round(idx / sample_fps, 3)
        faces = _detect_faces_norm(det, fr)
        if faces:
            face_samples.append((t, faces[0]))

    if not face_samples:
        face_track = [{"t": 0.0, "cx": 0.5, "cy": 0.38, "zoom": 1.0}]
        face_box_9x16 = {"x": 280, "y": 320, "w": 520, "h": 580}
    else:
        # Reject false-positive hand/background detections by filtering around the speaker's median face size & X
        all_h = np.array([f["h"] for _, f in face_samples])
        med_fh0 = float(np.median(all_h))
        valid_size = [(t, f) for t, f in face_samples if f["h"] >= med_fh0 * 0.65 and f["score"] >= 0.72] or face_samples
        med_cx0 = float(np.median([f["cx"] for _, f in valid_size]))
        clean_samples = [(t, f) for t, f in valid_size if abs(f["cx"] - med_cx0) <= 0.14] or valid_size

        # 5-point rolling median on `cx` and `cy` so brief head nods or hand gestures never yank the tripod frame
        cxs = [f["cx"] for _, f in clean_samples]
        cys = [f["cy"] for _, f in clean_samples]
        sm_samples: list[tuple[float, float, float]] = []
        for i, (t, _) in enumerate(clean_samples):
            w_cx = cxs[max(0, i - 2): min(len(cxs), i + 3)]
            w_cy = cys[max(0, i - 2): min(len(cys), i + 3)]
            sm_samples.append((t, float(np.median(w_cx)), float(np.median(w_cy))))

        cur_cx, cur_cy = sm_samples[0][1], sm_samples[0][2]
        face_track = [{"t": 0.0, "cx": round(cur_cx, 4), "cy": round(cur_cy, 4), "zoom": 1.0}]
        for t, scx, scy in sm_samples[1:]:
            if abs(scx - cur_cx) > 0.045 or abs(scy - cur_cy) > 0.055:
                cur_cx = 0.55 * cur_cx + 0.45 * scx
                cur_cy = 0.55 * cur_cy + 0.45 * scy
                if t - face_track[-1]["t"] >= 1.0:
                    face_track.append({"t": round(t, 3), "cx": round(cur_cx, 4), "cy": round(cur_cy, 4), "zoom": 1.0})
        med_fh = float(np.median([f["h"] for _, f in clean_samples]))
        med_cy = float(np.median([f["cy"] for _, f in clean_samples]))
        face_y_px = int(np.clip(med_cy * 1920 - med_fh * 1920 * 0.55, 140, 980))
        face_h_px = int(np.clip(med_fh * 1920 * 1.30, 300, 740))
        face_box_9x16 = {"x": 260, "y": face_y_px, "w": 560, "h": face_h_px}

    if force_layout == "full" or screen_mp4 is None or not screen_mp4.exists():
        return {
            "layout": "full",
            "multitrack": True,
            "src_ar": round(talk_ar, 4),
            "shots": [{"start": 0.0, "end": round(clip_duration + 1.0, 2), "mode": "full"}],
            "face_track": face_track,
            "face_box_9x16": face_box_9x16,
        }

    scr_ar = scr_w / max(1, scr_h) if (scr_w and scr_h) else (9.0 / 19.5)
    ow, oh = (270, 480) if scr_ar < 0.85 else (480, 270)
    s_frames = _decode_sampled_frames(screen_mp4, sample_fps, ow, oh)

    s_records: list[tuple[float, bool, np.ndarray, float]] = []
    prev_g = None
    for idx, fr in enumerate(s_frames):
        t = round(idx / sample_fps, 3)
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        non_black = float(np.mean(g)) > 6.5
        diff = np.abs(g - prev_g) if prev_g is not None else np.zeros_like(g)
        prev_g = g
        mot = float(np.mean(diff))
        s_records.append((t, non_black, diff, mot))

    active_frames = sum(1 for _, nb, _, mot in s_records if nb and mot > 0.18)
    if force_layout != "screen_speaker" and active_frames < max(2, int(len(s_records) * 0.06)):
        return {
            "layout": "full",
            "multitrack": True,
            "src_ar": round(talk_ar, 4),
            "shots": [{"start": 0.0, "end": round(clip_duration + 1.0, 2), "mode": "full"}],
            "face_track": face_track,
            "face_box_9x16": face_box_9x16,
        }

    # Switch to full-screen 4K camera whenever screen is black OR sits motionless for >= 4.0s!
    raw_modes = ["screen_speaker" if nb else "full" for _, nb, _, _ in s_records]
    if force_layout == "auto" and len(s_records) >= 12:
        # Mark 2.0s windows where screen is completely static (`max_mot < 0.30`); any >=4.0s static run becomes `full`
        win_n = max(1, int(2.0 * sample_fps))
        static_mask = [False] * len(s_records)
        for i0 in range(0, len(s_records), win_n):
            i1 = min(len(s_records), i0 + win_n)
            # Ignore index 0 diff (always 0)
            sub_mots = [s_records[k][3] for k in range(max(1, i0), i1)]
            if sub_mots and max(sub_mots) < 0.30:
                for k in range(i0, i1):
                    static_mask[k] = True
        run_s = None
        for idx_m, is_st in enumerate(static_mask + [False]):
            if is_st and run_s is None:
                run_s = idx_m
            elif not is_st and run_s is not None:
                if (idx_m - run_s) / sample_fps >= 4.0:
                    for k in range(run_s, idx_m):
                        raw_modes[k] = "full"
                run_s = None

    shots: list[dict] = []
    for idx, m in enumerate(raw_modes):
        t0 = 0.0 if not shots else round(s_records[idx][0], 3)
        t1 = round(s_records[idx][0] + (1.0 / sample_fps), 3)
        if shots and shots[-1]["mode"] == m:
            shots[-1]["end"] = t1
        else:
            shots.append({"start": t0, "end": t1, "mode": m})
    if shots:
        shots[-1]["end"] = round(max(shots[-1]["end"], clip_duration + 1.0), 2)
    else:
        shots = [{"start": 0.0, "end": round(clip_duration + 1.0, 2), "mode": "screen_speaker"}]

    screen_stops: list[dict] = []
    win = max(1, int(2.2 * sample_fps))
    for start in range(0, len(s_records), win):
        chunk = s_records[start: start + win]
        t_mid = chunk[len(chunk) // 2][0]
        acc_diff = np.mean([c[2] for c in chunk], axis=0)
        blurred = cv2.GaussianBlur(acc_diff, (31, 31), 0)
        max_val = float(np.max(blurred))
        h, w = blurred.shape[:2]
        if max_val > 2.2:
            iy, ix = np.unravel_index(int(np.argmax(blurred)), blurred.shape)
            scx = float(np.clip(ix / w, 0.25, 0.75))
            scy = float(np.clip(iy / h, 0.18, 0.82))
            szoom = (1.26 if max_val > 5.0 else 1.16) if scr_ar < 0.85 else (1.32 if max_val > 5.0 else 1.18)
        else:
            scx, scy, szoom = 0.50, 0.50, 1.00
        screen_stops.append({"t": round(t_mid, 2), "cx": round(scx, 4), "cy": round(scy, 4), "zoom": round(szoom, 3)})

    scr_dur_tot = sum(s["end"] - s["start"] for s in shots if s["mode"] == "screen_speaker")
    dom_layout = "screen_speaker" if scr_dur_tot >= clip_duration * 0.35 else "full"

    return {
        "layout": dom_layout,
        "multitrack": True,
        "src_ar": round(talk_ar, 4),
        "screen_ar": round(scr_ar, 4),
        "shots": shots,
        "screen_stops": screen_stops or [{"t": 0.0, "cx": 0.50, "cy": 0.50, "zoom": 1.0}],
        "face_track": face_track,
        "face_box_9x16": {"x": 310, "y": 110, "w": 460, "h": 460} if dom_layout == "screen_speaker" else face_box_9x16,
    }
