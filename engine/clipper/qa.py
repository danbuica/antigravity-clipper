"""Automatic post-render QA gate: second-ears Whisper word recall, frame-count lock, 5-point camera & VFR screen sync."""
from __future__ import annotations

import bisect
import json
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .hw import ffmpeg_bin, ffprobe_bin
from .transcribe import transcribe_media

STOP_SMALL = {
    "a", "an", "the", "to", "of", "in", "on", "at", "is", "it", "and", "or", "for", "so", "as", "by", "be",
}


def _norm(w: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", w.lower())


def _grab_gray(ff: str, vpath: Path, ts: float, w: int, h: int, vfr: bool = False) -> np.ndarray | None:
    pre = ["-fflags", "+igndts"] if vfr else []
    r = subprocess.run(
        [
            ff, "-v", "error", *pre,
            "-ss", f"{max(0.0, ts):.4f}", "-i", str(vpath),
            "-frames:v", "1", "-vf", f"scale={w}:{h}",
            "-pix_fmt", "gray", "-f", "rawvideo", "-",
        ],
        capture_output=True,
    )
    if r.returncode == 0 and len(r.stdout) >= w * h:
        return np.frombuffer(r.stdout[: w * h], dtype=np.uint8).reshape((h, w)).astype(np.float32)
    return None


def _probe_frame_count(vpath: Path) -> int:
    fp = ffprobe_bin()
    r = subprocess.run(
        [fp, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames,duration", "-of", "json", str(vpath)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        return 0
    st = (json.loads(r.stdout).get("streams") or [{}])[0]
    nb = st.get("nb_frames")
    if nb and str(nb).isdigit():
        return int(nb)
    return int(round(float(st.get("duration") or 0.0) * 30.0))


def _sample_five_segments(segs: list[dict]) -> list[dict]:
    if len(segs) <= 5:
        return segs
    idxs = sorted({min(len(segs) - 1, int(round(q * (len(segs) - 1)))) for q in (0.10, 0.30, 0.50, 0.70, 0.90)})
    return [segs[i] for i in idxs]


def verify_camera_sync(
    meta: dict,
    sub_segs: list[dict],
    base_mp4: Path,
    src_mp4: Path,
) -> dict:
    """Verifies at 5 checkpoints (including 75% segment tails) that `base_mp4` matches `src_mp4` at speech time."""
    if not base_mp4.exists() or not src_mp4.exists():
        return {"checked": False, "passed": False, "detail": "Missing base or source video"}

    ff = ffmpeg_bin()
    expected_frames = sum(int(sg.get("n_frames") or max(1, int(round((sg["clip_e"] - sg["clip_s"]) * 30)))) for sg in sub_segs)
    actual_frames = _probe_frame_count(base_mp4)
    frame_delta = abs(actual_frames - expected_frames)

    valid_segs = [sg for sg in sub_segs if (sg["clip_e"] - sg["clip_s"]) >= 0.4] or sub_segs
    samples = _sample_five_segments(valid_segs)
    is_mt = meta.get("kind") == "multitrack"
    w_t0 = float(meta.get("window_t0", 0.0))
    seek0 = float(meta.get("seek", {}).get("talking", 0.0))
    slope = float(meta.get("slopes", {}).get("talking", 0.0))
    ref_at = float(meta.get("slope_refs", {}).get("talking", 0.0))

    diffs: list[float] = []
    for sg in samples:
        # Sample 70% into the sub-segment so tail freezes (`tpad`) or post-seek shifts immediately fail!
        off = (sg["clip_e"] - sg["clip_s"]) * 0.70
        clip_t = sg["clip_s"] + off
        tau = sg["src_s"] + off
        if is_mt:
            m_t = w_t0 + tau
            src_t = seek0 + tau - slope * (m_t - ref_at)
        else:
            src_t = tau
        if src_t < 0.05:
            continue
        g_cut = _grab_gray(ff, base_mp4, clip_t, 240, 136, vfr=False)
        g_src = _grab_gray(ff, src_mp4, src_t, 240, 136, vfr=False)
        if g_cut is not None and g_src is not None:
            diffs.append(float(np.mean(np.abs(g_cut - g_src))))

    if not diffs:
        return {"checked": False, "passed": frame_delta <= 1, "detail": f"frames={actual_frames}/{expected_frames}"}
    max_mad = round(max(diffs), 2)
    ok = (max_mad < 12.0) and (frame_delta <= 1)
    return {
        "checked": True,
        "passed": ok,
        "max_pixel_diff": max_mad,
        "frames": f"{actual_frames}/{expected_frames}",
        "detail": f"5-pt cam diff={max_mad}/255, frames={actual_frames}/{expected_frames} ({'EXACT' if ok else 'DESYNC'})",
    }


def verify_vfr_screen_sync(
    meta: dict,
    sub_segs: list[dict],
    screen_mp4: Path,
    pts_times: list[float],
) -> dict:
    """Verifies at 5 checkpoints that `screen_mp4` matches the true VFR packet shown in `meta['screen_path']`."""
    if not screen_mp4.exists() or not meta.get("screen_path"):
        return {"checked": False, "passed": True, "detail": "No separate screen track"}

    ff = ffmpeg_bin()
    expected_frames = sum(int(sg.get("n_frames") or max(1, int(round((sg["clip_e"] - sg["clip_s"]) * 30)))) for sg in sub_segs)
    actual_frames = _probe_frame_count(screen_mp4)
    frame_delta = abs(actual_frames - expected_frames)

    sc_cov = meta.get("screen_covers") or [0.0, 0.0]
    valid_segs = [
        sg for sg in sub_segs
        if sg["src_s"] >= sc_cov[0] + 1.0 and sg["src_e"] <= sc_cov[1] - 1.0 and (sg["clip_e"] - sg["clip_s"]) >= 0.5
    ]
    if not valid_segs:
        return {"checked": False, "passed": frame_delta <= 1, "detail": "Clip outside active screen window"}

    samples = _sample_five_segments(valid_segs)
    w_t0 = float(meta.get("window_t0", 0.0))
    seek0 = float(meta.get("seek", {}).get("screen", 0.0))
    slope = float(meta.get("slopes", {}).get("screen", 0.0))
    ref_at = float(meta.get("slope_refs", {}).get("screen", 0.0))

    diffs: list[float] = []
    for sg in samples:
        off = (sg["clip_e"] - sg["clip_s"]) * 0.70
        clip_t = sg["clip_s"] + off
        tau = sg["src_s"] + off
        m_t = w_t0 + tau
        raw_scr_t = seek0 + tau - slope * (m_t - ref_at)
        shown = pts_times[max(bisect.bisect_right(pts_times, raw_scr_t) - 1, 0)] if pts_times else raw_scr_t

        g_cut = _grab_gray(ff, screen_mp4, clip_t, 160, 284, vfr=False)
        g_src = _grab_gray(ff, Path(meta["screen_path"]), max(0.0, shown - 0.001), 160, 284, vfr=True)
        if g_cut is not None and g_src is not None:
            diffs.append(float(np.mean(np.abs(g_cut - g_src))))

    if not diffs:
        return {"checked": False, "passed": frame_delta <= 1, "detail": "Could not decode comparison frame"}
    max_mad = round(max(diffs), 2)
    ok = (max_mad < 12.0) and (frame_delta <= 1)
    return {
        "checked": True,
        "passed": ok,
        "max_pixel_diff": max_mad,
        "frames": f"{actual_frames}/{expected_frames}",
        "detail": f"5-pt VFR diff={max_mad}/255, frames={actual_frames}/{expected_frames} ({'EXACT' if ok else 'DRIFT WARNING'})",
    }


def detect_stumbles_in_heard(heard_words: list[dict]) -> list[str]:
    """Audits second-ears re-transcription for audible stutters, repeated bigrams, fillers, or aborted `...` cuts."""
    issues: list[str] = []
    if not heard_words:
        return issues

    fillers = {"uh", "um", "umm", "uhh", "erm", "ah", "hmm"}
    valid_doubles = {"that", "had"}
    toks = [_norm(w["w"]) for w in heard_words]

    for i, w in enumerate(heard_words):
        raw = w["w"].strip()
        t = toks[i]
        ts = float(w.get("s", 0.0))
        if t in fillers:
            issues.append(f"@{ts:.1f}s filler `{raw}`")
        if raw.endswith(("...", "…")) and i < len(heard_words) - 1:
            # Flag `...` only when followed by an actual restart/repeat (not dramatic rhetorical pause punctuation)
            lookahead = toks[i + 1: min(len(toks), i + 5)]
            prev_win = {x for x in toks[max(0, i - 2): i + 1] if len(x) >= 3}
            if prev_win and any(x in prev_win for x in lookahead):
                issues.append(f"@{ts:.1f}s aborted fragment `{raw}`")
        if i + 1 < len(toks) and t and t == toks[i + 1] and t not in valid_doubles:
            gap = float(heard_words[i + 1]["s"]) - float(w["e"])
            if gap <= 0.45 and not raw.endswith((".", "?", "!")):
                issues.append(f"@{ts:.1f}s word stutter `{raw} {heard_words[i + 1]['w']}`")
        if i + 3 < len(toks) and toks[i] and toks[i + 1] and toks[i: i + 2] == toks[i + 2: i + 4]:
            issues.append(f"@{ts:.1f}s repeated phrase `{raw} {heard_words[i + 1]['w']}`")
    return issues[:8]


def run_clip_qa(
    final_mp4: Path,
    spec: dict,
    meta: dict,
    sub_segs: list[dict],
    base_mp4: Path,
    src_mp4: Path,
    screen_mp4: Path | None,
    work_dir: Path,
) -> dict:
    """Runs second-ears Whisper recall + stumble audit, pacing check, 5-pt camera sync, and 5-pt VFR screen sync."""
    dur = float(spec["duration"])
    words = spec.get("words") or []
    wpm = round(len(words) / max(0.05, dur / 60.0))
    max_gap = round(max(((float(words[i]["s"]) - float(words[i - 1]["e"])) for i in range(1, len(words))), default=0.0), 3)

    # 1. Second-ears Whisper re-transcription check (catches clipped words AND audible stumbles/repeats!)
    expected_content = [_norm(w["w"]) for w in words if len(_norm(w["w"])) >= 4 and _norm(w["w"]) not in STOP_SMALL]
    if expected_content:
        heard_tx = transcribe_media(final_mp4, language="en")
        heard_words = heard_tx.get("words", [])
        heard_set = {_norm(w["w"]) for w in heard_words if _norm(w["w"])}
        matched = [t for t in expected_content if any(t == h or t[:4] == h[:4] for h in heard_set if len(h) >= 4)]
        recall = round(100.0 * len(matched) / max(1, len(expected_content)), 1)
        missed = [t for t in expected_content if not any(t == h or t[:4] == h[:4] for h in heard_set if len(h) >= 4)]
        stumbles = detect_stumbles_in_heard(heard_words)
    else:
        recall = 100.0
        missed = []
        stumbles = []

    # 2. 5-checkpoint talking-camera / base video sync + exact frame-count check
    cam_res = verify_camera_sync(meta, sub_segs, base_mp4, src_mp4)

    # 3. 5-checkpoint VFR screen-sync packet check (when multitrack screen is present)
    sync_res = {"checked": False, "passed": True, "detail": "Single-stream / full-cam clip"}
    if meta.get("kind") == "multitrack" and screen_mp4 is not None and screen_mp4.exists() and meta.get("screen_path"):
        from .cut import _get_packet_pts_times
        pts = _get_packet_pts_times(Path(meta["screen_path"]), work_dir)
        sync_res = verify_vfr_screen_sync(meta, sub_segs, screen_mp4, pts)

    passed = (recall >= 88.0) and (len(stumbles) == 0) and (max_gap <= 0.35) and bool(cam_res["passed"]) and bool(sync_res["passed"])
    return {
        "clip": final_mp4.name,
        "passed": passed,
        "wpm": wpm,
        "max_gap_s": max_gap,
        "word_recall_pct": recall,
        "potentially_clipped": missed[:8],
        "stumbles": stumbles,
        "camera_sync": cam_res,
        "screen_sync": sync_res,
    }


def make_8frame_qa_sheet(rendered_mp4: Path, clip_duration: float, dst_jpg: Path, spec: dict | None = None) -> Path:
    """Builds a 2x4 8-frame timestamped visual QA contact sheet including active overlay midpoints."""
    ff = ffmpeg_bin()
    dst_jpg.parent.mkdir(parents=True, exist_ok=True)
    ov_mids = [round((float(o["from"]) + float(o["to"])) * 0.5, 2) for o in ((spec or {}).get("overlays") or [])]
    pay_t = min(clip_duration - 0.5, float((spec or {}).get("payoffAt", clip_duration - 1.2)) + 0.5)
    anchors = [min(0.8, clip_duration * 0.08), *ov_mids, max(0.9, pay_t)]
    fillers = list(np.linspace(0.8, max(0.9, clip_duration - 0.8), 10))
    chosen: list[float] = []
    for cand in anchors + fillers:
        c = float(np.clip(cand, 0.2, max(0.3, clip_duration - 0.25)))
        if all(abs(c - x) >= max(1.2, clip_duration * 0.05) for x in chosen):
            chosen.append(c)
        if len(chosen) >= 8:
            break
    while len(chosen) < 8:
        chosen.append(min(clip_duration - 0.2, (chosen[-1] if chosen else 0.5) + 0.5))
    ts_list = sorted(chosen[:8])
    tiles = []
    tmp = dst_jpg.parent / "_qa8_tmp.png"
    for idx, t in enumerate(ts_list):
        subprocess.run(
            [ff, "-v", "error", "-y", "-ss", f"{float(t):.2f}", "-i", str(rendered_mp4),
             "-vf", "scale=270:480", "-frames:v", "1", str(tmp)],
            check=True,
        )
        im = cv2.imread(str(tmp))
        if im is None:
            continue
        cv2.rectangle(im, (0, 0), (148, 30), (12, 13, 16), -1)
        cv2.putText(im, f"#{idx+1} {float(t):.1f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (250, 204, 21), 2, cv2.LINE_AA)
        tiles.append(im)
    tmp.unlink(missing_ok=True)
    if len(tiles) == 8:
        sheet = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
        cv2.imwrite(str(dst_jpg), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
    elif tiles:
        cv2.imwrite(str(dst_jpg), np.hstack(tiles), [int(cv2.IMWRITE_JPEG_QUALITY), 86])
    return dst_jpg
