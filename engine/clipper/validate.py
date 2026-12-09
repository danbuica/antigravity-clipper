"""Automatic safe-zone, face-occlusion, single-focus pacing & readability validator + 4-frame QA strip builder."""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from .hw import ffmpeg_bin

MODE_ALIASES = {
    "split": "screen_speaker",
    "screen_speaker": "screen_speaker",
    "face": "full",
    "full": "full",
    "full_visual": "screen_only",
    "screen_only": "screen_only",
    "two_speaker": "two_speaker",
    "vertical_native": "vertical_native",
    "stage": "stage",
}


_NUM_MAP = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
    "twelve": "12", "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "hundred": "100",
}


def _norm_tok(s: str) -> str:
    t = s.lower().strip(".,!?;:\"'$%()[]")
    t = t.replace(",", "")
    return _NUM_MAP.get(t, t)


def _tok_match(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    if len(a) >= 4 and len(b) >= 4 and (a.startswith(b[:4]) or b.startswith(a[:4])):
        return True
    return False


def _find_word_time(words: list[dict], anchor_text: str | None, fallback_t: float, from_end: bool = False) -> float:
    if not anchor_text or not words:
        return fallback_t
    needle = [_norm_tok(t) for t in anchor_text.split() if _norm_tok(t)]
    if not needle:
        return fallback_t
    norm_words = [_norm_tok(w["w"]) for w in words]

    indices = range(len(words) - 1, -1, -1) if from_end else range(len(words))
    # Exact / stem multi-word match first (never matching 1-2 char words as substrings of longer words!)
    for idx in indices:
        w0 = norm_words[idx]
        if not _tok_match(w0, needle[0]):
            continue
        if len(needle) == 1:
            return float(words[idx]["s"])
        matched = 1
        span = min(len(needle) + 1, len(words) - idx)
        used_k = 1
        for off in range(1, span):
            if used_k < len(needle) and _tok_match(norm_words[idx + off], needle[used_k]):
                matched += 1
                used_k += 1
        if matched >= max(2, len(needle) - 1) if len(needle) >= 2 else matched >= 1:
            return float(words[idx]["s"])

    # Secondary single distinctive token match (only tokens >= 4 chars!)
    distinctive = [t for t in needle if len(t) >= 4]
    if distinctive:
        longest = max(distinctive, key=len)
        for idx in indices:
            if _tok_match(norm_words[idx], longest):
                return float(words[idx]["s"])

    return fallback_t


def _src_to_clip_time(src_t: float, sub_segs: list[dict], clip_duration: float, src_offset: float = 0.0) -> float:
    """Maps a source-video timestamp `src_t` monotonically onto the pause-tightened clip timeline `0 .. clip_duration`."""
    if not sub_segs:
        return max(0.0, min(clip_duration, src_t))
    loc_t = src_t - src_offset
    body_segs = [sg for sg in sub_segs if not sg.get("is_cold_open")] or sub_segs
    if loc_t <= float(body_segs[0]["src_s"]):
        return float(body_segs[0]["clip_s"])
    for sg in body_segs:
        s0, s1 = float(sg["src_s"]), float(sg["src_e"])
        c0, c1 = float(sg["clip_s"]), float(sg["clip_e"])
        if loc_t <= s0:
            return c0
        if loc_t <= s1:
            return round(min(c1, c0 + (loc_t - s0)), 3)
    return round(clip_duration, 3)


def _apply_ai_directed_shots(
    raw_shots: list[dict],
    framing: dict,
    clip_words: list[dict],
    sub_segs: list[dict],
    clip_duration: float,
    src_offset: float = 0.0,
) -> dict:
    """Overrides auto-framing with AI-directed `shots` (from watching the real video in Quality mode)."""
    valid_modes = {"full", "vertical_native", "screen_speaker", "screen_only", "two_speaker"}
    auto_shots = framing.get("shots") or []
    default_cam = framing.get("cam_crop") or {"cx": 0.80, "cy": 0.45, "w": 0.24}
    auto_cuts = sorted(
        {
            round(float(s.get("start", 0.0)), 4)
            for s in auto_shots
            if 0.35 < float(s.get("start", 0.0)) < clip_duration - 0.35
        }
    )

    def _snap_to_auto_cut(t_val: float) -> float:
        if not auto_cuts or t_val <= 0.35 or t_val >= clip_duration - 0.35:
            return t_val
        nearest = min(auto_cuts, key=lambda ac: abs(ac - t_val))
        return nearest if abs(nearest - t_val) <= 0.70 else t_val

    def _best_overlap_auto(c_s: float, c_e: float, key: str) -> dict | None:
        best_item = None
        best_ov = 0.05
        hi = min(clip_duration, c_e)
        for ash in auto_shots:
            if not ash.get(key):
                continue
            ov = min(hi, float(ash.get("end", 0.0))) - max(c_s, float(ash.get("start", 0.0)))
            if ov > best_ov:
                best_ov = ov
                best_item = dict(ash[key])
        return best_item

    def _auto_cam_at(mid_t: float) -> dict:
        for ash in auto_shots:
            if float(ash.get("start", 0)) <= mid_t <= float(ash.get("end", 0)) and ash.get("cam"):
                return dict(ash["cam"])
        ft = framing.get("face_track") or []
        if ft:
            best_f = min(ft, key=lambda x: abs(float(x.get("t", 0)) - mid_t))
            return {"cx": float(best_f.get("cx", 0.72)), "cy": float(best_f.get("cy", 0.42)), "w": 0.28}
        return dict(default_cam)

    def _auto_cbox_at(mid_t: float) -> dict:
        for ash in auto_shots:
            if float(ash.get("start", 0)) <= mid_t <= float(ash.get("end", 0)) and ash.get("content_box"):
                return dict(ash["content_box"])
        return {"x": 0.0, "y": 0.0, "w": 0.72, "h": 1.0}

    compiled: list[dict] = []
    for idx, rs in enumerate(raw_shots):
        raw_mode = str(rs.get("mode", "full")).strip().lower()
        mode = MODE_ALIASES.get(raw_mode)
        if not mode:
            continue
        use_snap = bool(rs.get("snap_to_cut", True))
        if "src_start" in rs or "src_end" in rs:
            c_s = _src_to_clip_time(float(rs.get("src_start", 0.0)), sub_segs, clip_duration, src_offset)
            c_e = _src_to_clip_time(float(rs.get("src_end", 99999.0)), sub_segs, clip_duration, src_offset)
        else:
            c_s = float(rs.get("start", 0.0))
            c_e = float(rs.get("end", clip_duration))
        if rs.get("from_words"):
            c_s = _find_word_time(clip_words, str(rs["from_words"]), c_s)
        elif idx > 0 and use_snap:
            c_s = _snap_to_auto_cut(c_s)
        if rs.get("to_words"):
            c_e = _find_word_time(clip_words, str(rs["to_words"]), c_e) + 0.35
        elif idx < len(raw_shots) - 1 and use_snap:
            c_e = _snap_to_auto_cut(c_e)

        c_s = round(max(0.0, min(clip_duration, c_s)), 4)
        c_e = round(max(c_s, min(clip_duration + 1.0, c_e)), 4)
        if idx == 0 and c_s <= 0.35:
            c_s = 0.0
        if idx == len(raw_shots) - 1 and c_e >= clip_duration - 0.35:
            c_e = round(clip_duration + 1.0, 2)
        if c_e - c_s < 0.15:
            continue

        mid = 0.5 * (c_s + min(clip_duration, c_e))
        allow_st = bool(rs.get("allow_stage", mode in ("full", "stage")))
        shot_out: dict = {
            "start": c_s,
            "end": c_e,
            "mode": mode,
            "allow_stage": allow_st,
        }
        if rs.get("face_cx") is not None:
            shot_out["face_cx"] = round(float(np.clip(float(rs["face_cx"]), 0.05, 0.95)), 4)
        if rs.get("face_cy") is not None:
            shot_out["face_cy"] = round(float(np.clip(float(rs["face_cy"]), 0.05, 0.95)), 4)
        if rs.get("face_zoom") is not None:
            shot_out["face_zoom"] = round(float(np.clip(float(rs["face_zoom"]), 0.85, 2.5)), 4)
        if rs.get("split_y") is not None:
            shot_out["split_y"] = int(np.clip(int(rs["split_y"]), 360, 1520))
        if rs.get("speaker_pos") in ("top", "bottom"):
            shot_out["speaker_pos"] = str(rs["speaker_pos"])
        if rs.get("caption_y") is not None:
            shot_out["caption_y"] = int(np.clip(int(rs["caption_y"]), 160, 1800))

        if mode in ("screen_speaker", "screen_only"):
            auto_cam_ov = _best_overlap_auto(c_s, c_e, "cam")
            auto_cb_ov = _best_overlap_auto(c_s, c_e, "content_box")
            if mode == "screen_speaker":
                if isinstance(rs.get("cam_box"), dict):
                    cbx = rs["cam_box"]
                    x0 = float(np.clip(float(cbx.get("x", 0.5)), 0.0, 0.95))
                    y0 = float(np.clip(float(cbx.get("y", 0.0)), 0.0, 0.95))
                    w0 = float(np.clip(float(cbx.get("w", 0.45)), 0.08, 1.0 - x0))
                    h0 = float(np.clip(float(cbx.get("h", 0.72)), 0.10, 1.0 - y0))
                    shot_out["cam"] = {
                        "cx": round(x0 + w0 * 0.5, 4),
                        "cy": round(y0 + h0 * 0.45, 4),
                        "w": round(w0, 4),
                        "pip_box": {
                            "x0": round(x0, 4),
                            "y0": round(y0, 4),
                            "x1": round(x0 + w0, 4),
                            "y1": round(y0 + h0, 4),
                            "exact": True,
                        },
                    }
                elif isinstance(rs.get("cam"), dict):
                    rc = rs["cam"]
                    shot_out["cam"] = {
                        "cx": round(float(np.clip(float(rc.get("cx", 0.78)), 0.05, 0.95)), 4),
                        "cy": round(float(np.clip(float(rc.get("cy", 0.48)), 0.05, 0.95)), 4),
                        "w": round(float(np.clip(float(rc.get("w", 0.25)), 0.10, 0.65)), 4),
                    }
                elif auto_cam_ov is None:
                    shot_out["cam"] = _auto_cam_at(mid)
            if isinstance(rs.get("content_box"), dict):
                cb = rs["content_box"]
                bx = float(np.clip(float(cb.get("x", 0.0)), 0.0, 0.92))
                by = float(np.clip(float(cb.get("y", 0.0)), 0.0, 0.92))
                bw = float(np.clip(float(cb.get("w", 0.72)), 0.12, 1.0 - bx))
                bh = float(np.clip(float(cb.get("h", 0.85)), 0.12, 1.0 - by))
                pip_b = (auto_cam_ov or {}).get("pip_box")
                if isinstance(pip_b, dict) and not pip_b.get("borderless") and not cb.get("allow_pip_overlap"):
                    px0, py0 = float(pip_b.get("x0", 1.0)), float(pip_b.get("y0", 1.0))
                    px1, py1 = float(pip_b.get("x1", 1.0)), float(pip_b.get("y1", 1.0))
                    if min(by + bh, py1) - max(by, py0) > 0.03:
                        if 0.5 * (px0 + px1) >= 0.5 and bx + bw > px0 - 0.008:
                            bw = max(0.12, (px0 - 0.008) - bx)
                        elif 0.5 * (px0 + px1) < 0.5 and bx < px1 + 0.008:
                            new_bx = px1 + 0.008
                            bw = max(0.12, (bx + bw) - new_bx)
                            bx = new_bx
                is_lt = bool(cb.get("light", (auto_cb_ov or {}).get("light", False)))
                shot_out["content_box"] = {
                    "x": round(bx, 4),
                    "y": round(by, 4),
                    "w": round(bw, 4),
                    "h": round(bh, 4),
                    "light": is_lt,
                    "bleed": bool(cb.get("bleed", False)),
                }
            else:
                shot_out["content_box"] = auto_cb_ov or _auto_cbox_at(mid)
        compiled.append(shot_out)

    if not compiled:
        return framing

    # Ensure contiguous timeline coverage from `0.0` to `clip_duration + 1.0`
    compiled.sort(key=lambda x: x["start"])
    compiled[0]["start"] = 0.0
    for k in range(len(compiled) - 1):
        compiled[k]["end"] = compiled[k + 1]["start"]
    compiled[-1]["end"] = round(clip_duration + 1.0, 2)
    compiled = [s for s in compiled if s["end"] - s["start"] >= 0.15]
    if not compiled:
        return framing
    compiled[0]["start"] = 0.0
    for k in range(len(compiled) - 1):
        compiled[k]["end"] = compiled[k + 1]["start"]
    compiled[-1]["end"] = round(clip_duration + 1.0, 2)

    out_framing = dict(framing)
    out_framing["shots"] = compiled
    scr_dur = sum(min(clip_duration, s["end"]) - s["start"] for s in compiled if s["mode"] in ("screen_speaker", "screen_only"))
    out_framing["layout"] = "screen_speaker" if scr_dur >= clip_duration * 0.45 else "full"
    return out_framing


def validate_and_compile_clip_spec(
    raw_clip: dict,
    clip_words: list[dict],
    sub_segs: list[dict],
    framing: dict,
    style: dict,
    clip_duration: float,
    video_rel_path: str,
    screen_rel_path: str | None = None,
    src_offset: float = 0.0,
) -> tuple[dict, list[str]]:
    """Validates and auto-fixes safe zones, face overlap, single-graphic-at-a-time pacing, and word anchors."""
    fixes_applied: list[str] = []
    if isinstance(raw_clip.get("shots"), list) and raw_clip["shots"]:
        framing = _apply_ai_directed_shots(raw_clip["shots"], framing, clip_words, sub_segs, clip_duration, src_offset)
        fixes_applied.append(f"Applied {len(framing.get('shots') or [])} AI-directed shot(s).")
    safe = style.get("safe_zones", {"top_px": 84, "bottom_px": 280, "left_px": 64, "right_px": 64})
    layout = framing.get("layout", "full")
    is_mt = bool(framing.get("multitrack"))
    face_box = framing.get("face_box_9x16", {"x": 280, "y": 360, "w": 520, "h": 540})

    # 1. Caption Y placement: compute both full-screen and split-screen safe Y coordinates
    cap_cfg = dict(style.get("captions", {}))
    max_safe_y = 1920 - int(safe.get("bottom_px", 280)) - 60
    cap_y_split = int(cap_cfg.get("y_split", 880))
    cap_y_full = min(max_safe_y, int(cap_cfg.get("y_full", 1510)))
    face_bottom = int(face_box["y"] + face_box["h"])
    if face_box["y"] <= cap_y_full <= face_bottom and face_bottom + 90 <= max_safe_y:
        cap_y_full = face_bottom + 90
        fixes_applied.append(f"Shifted full captions below speaker face to y={cap_y_full}.")

    if layout == "two_speaker":
        cap_y = 960
    elif layout == "screen_speaker":
        cap_y = cap_y_split
    else:
        cap_y = cap_y_full

    # 2. Safe vertical slots (`card_y` / `card_y_split` / `card_y_full`) so graphics NEVER cover face OR center screen UI!
    card_y_split = min(max_safe_y - 60, 1480)
    face_center_y = face_box["y"] + face_box["h"] * 0.5
    if face_center_y < 920:
        card_y_full = min(cap_y_full - 205, max(1280, int(face_box["y"] + face_box["h"] + 110)))
    else:
        card_y_full = max(int(safe["top_px"]) + 180, 360)

    if layout == "two_speaker":
        card_y = 440
    elif layout == "screen_speaker":
        card_y = card_y_split
    else:
        card_y = card_y_full

    # 3. Compile & word-anchor graphics, enforcing 1 visual overlay at a time & payoff breathing room
    raw_overlays = raw_clip.get("overlays") or []
    compiled_overlays: list[dict] = []
    zoom_beats: list[dict] = []
    sfx_events: list[dict] = []
    sound_map = style.get("sound_map", {})

    if style.get("show_hook_bar", True) and raw_clip.get("hook_title"):
        sfx_events.append({"t": 0.08, "sound": sound_map.get("hook_bar", "whoosh_soft"), "vol": 0.85})

    n_ov = max(1, len(raw_overlays))
    for ov_idx, ov in enumerate(raw_overlays):
        kind = str(ov.get("type", "")).strip().lower()
        if not kind:
            continue
        if "from" in ov and "to" in ov:
            t_start = max(0.0, min(clip_duration, float(ov["from"])))
            t_end = max(t_start, min(clip_duration, float(ov["to"])))
        else:
            default_slot = round(1.5 + (ov_idx / n_ov) * max(2.0, clip_duration - 5.0), 2)
            raw_at = float(ov["at"]) if "at" in ov and ov["at"] is not None else default_slot
            clip_start_orig = float(clip_words[0]["orig_s"]) if clip_words and "orig_s" in clip_words[0] else 0.0
            if raw_at > clip_duration and raw_at >= clip_start_orig:
                raw_at = max(0.2, raw_at - clip_start_orig)
            t_start = _find_word_time(clip_words, ov.get("anchor_words"), raw_at)
            t_start = max(0.05, min(clip_duration - 0.4, t_start))
            dur_default = 4.0 if kind in {"build_list", "cycle_loop", "architecture_grid", "parallel_flow", "step_pipeline"} else 2.8
            dur = max(0.3, float(ov.get("duration", dur_default)))
            t_end = min(clip_duration, t_start + dur)
        if t_end - t_start < 0.25:
            continue

        entry = {
            **ov,
            "type": kind,
            "from": round(t_start, 3),
            "to": round(t_end, 3),
        }
        if kind == "emphasis_zoom":
            zoom_beats.append(entry)
            sfx_events.append({"t": t_start, "sound": sound_map.get("emphasis_zoom", "whoosh_soft"), "vol": 0.7})
        else:
            compiled_overlays.append(entry)

    compiled_overlays.sort(key=lambda x: x["from"])
    decollided: list[dict] = []
    for ov in compiled_overlays:
        if (
            decollided
            and not ov.get("allow_overlap")
            and ov.get("type") != "custom"
            and decollided[-1].get("type") != "custom"
            and ov["from"] < decollided[-1]["to"] + 0.12
        ):
            trimmed_end = round(ov["from"] - 0.12, 3)
            if trimmed_end - decollided[-1]["from"] >= 0.8:
                decollided[-1]["to"] = trimmed_end
            else:
                continue
        decollided.append(ov)

    for ov in decollided:
        if ov.get("mute_sfx"):
            continue
        k = ov["type"]
        if k in {"build_list", "cycle_loop", "architecture_grid", "step_pipeline"}:
            items = ov.get("items") or []
            span = max(0.8, ov["to"] - ov["from"] - 0.5)
            step_snd = sound_map.get("cycle_loop_step" if k == "cycle_loop" else "build_list_item", "click_crisp")
            for idx in range(len(items)):
                it_t = ov["from"] + (idx * span / max(1, len(items)))
                sfx_events.append({"t": round(it_t, 3), "sound": step_snd, "vol": 0.82})
        elif k == "parallel_flow":
            sfx_events.append({"t": ov["from"], "sound": sound_map.get("parallel_flow", "whoosh_fast"), "vol": 0.88})
            sfx_events.append({"t": round(ov["from"] + 0.35, 3), "sound": sound_map.get("stat_badge", "glass_ping"), "vol": 0.78})
        elif k in sound_map:
            sfx_events.append({"t": ov["from"], "sound": sound_map.get(k, "pop_soft"), "vol": 0.85})

    payoff_at = round(max(1.5, clip_duration - 3.0), 3)
    if raw_clip.get("payoff_callback"):
        payoff_at = round(_find_word_time(clip_words, raw_clip.get("payoff_anchor"), payoff_at, from_end=True), 3)
        payoff_at = max(1.5, min(clip_duration - 1.2, payoff_at))
        sfx_events.append({"t": payoff_at, "sound": sound_map.get("payoff_callback", "payoff_hit"), "vol": 0.95})

    if raw_clip.get("caption_y") is not None:
        cap_y = int(raw_clip["caption_y"])
        cap_y_full = cap_y
        cap_y_split = cap_y

    raw_sfx_beats = raw_clip.get("sfx_beats") or []
    compiled_sfx_beats: list[dict] = []
    for sb in raw_sfx_beats:
        if not isinstance(sb, dict) or "t" not in sb:
            continue
        sb_t = max(0.0, min(clip_duration, float(sb["t"])))
        sb_snd = str(sb.get("sound", "pop_soft")).strip() or "pop_soft"
        sb_vol = max(0.05, min(1.2, float(sb.get("vol", 0.72))))
        entry_sb = {"t": round(sb_t, 3), "sound": sb_snd, "vol": round(sb_vol, 3)}
        compiled_sfx_beats.append(entry_sb)
        sfx_events.append(entry_sb)

    raw_prev_times = [
        round(max(0.05, min(clip_duration - 0.1, float(pt))), 2)
        for pt in (raw_clip.get("preview_times") or [])
        if isinstance(pt, (int, float))
    ]

    accent_Set = {w.lower().strip(".,!?;:\"'") for w in (raw_clip.get("accent_keywords") or []) if w.strip()}

    spec = {
        "videoSrc": video_rel_path,
        "screenSrc": screen_rel_path or "",
        "duration": round(clip_duration, 4),
        "fps": 30,
        "hookTitle": str(raw_clip.get("hook_title", "")).strip(),
        "hookHighlight": str(raw_clip.get("hook_highlight", "")).strip(),
        "payoffCallback": str(raw_clip.get("payoff_callback", "")).strip(),
        "payoffAt": payoff_at,
        "customVisual": str(raw_clip.get("custom_visual", "")).strip(),
        "customData": raw_clip.get("custom_data") if isinstance(raw_clip.get("custom_data"), dict) else {},
        "sfxBeats": compiled_sfx_beats,
        "previewTimes": raw_prev_times,
        "accentKeywords": sorted(accent_Set),
        "words": clip_words,
        "subSegs": sub_segs,
        "framing": framing,
        "captionY": cap_y,
        "captionYFull": cap_y_full,
        "captionYSplit": cap_y_split,
        "cardY": card_y,
        "cardYFull": card_y_full,
        "cardYSplit": card_y_split,
        "overlays": decollided,
        "zooms": zoom_beats,
        "style": style,
    }
    return spec, fixes_applied + [f"sfx_count={len(sfx_events)}"]


def extract_sfx_events_from_spec(spec: dict, style: dict) -> list[dict]:
    sound_map = style.get("sound_map", {})
    evs: list[dict] = []
    if style.get("show_hook_bar", True) and spec.get("hookTitle"):
        evs.append({"t": 0.08, "sound": sound_map.get("hook_bar", "whoosh_soft"), "vol": 0.85})
    for z in spec.get("zooms", []):
        evs.append({"t": float(z["from"]), "sound": sound_map.get("emphasis_zoom", "whoosh_soft"), "vol": 0.72})
    for ov in spec.get("overlays", []):
        k = ov["type"]
        if k in {"build_list", "cycle_loop", "architecture_grid", "step_pipeline"}:
            items = ov.get("items") or []
            span = max(0.8, float(ov["to"]) - float(ov["from"]) - 0.5)
            step_snd = sound_map.get("cycle_loop_step" if k == "cycle_loop" else "build_list_item", "click_crisp")
            for idx in range(len(items)):
                evs.append({
                    "t": round(float(ov["from"]) + idx * span / max(1, len(items)), 3),
                    "sound": step_snd,
                    "vol": 0.82,
                })
        elif k == "parallel_flow":
            evs.append({"t": float(ov["from"]), "sound": sound_map.get("parallel_flow", "whoosh_fast"), "vol": 0.88})
            evs.append({"t": round(float(ov["from"]) + 0.35, 3), "sound": sound_map.get("stat_badge", "glass_ping"), "vol": 0.78})
        else:
            evs.append({"t": float(ov["from"]), "sound": sound_map.get(k, "pop_soft"), "vol": 0.9})
    if spec.get("payoffCallback"):
        evs.append({"t": float(spec["payoffAt"]), "sound": sound_map.get("payoff_callback", "payoff_hit"), "vol": 0.95})
    for sb in spec.get("sfxBeats") or []:
        evs.append({
            "t": float(sb["t"]),
            "sound": str(sb.get("sound", "pop_soft")),
            "vol": float(sb.get("vol", 0.72)),
        })
    evs.sort(key=lambda x: x["t"])
    return evs


def make_clip_qa_strip(rendered_mp4: Path, clip_duration: float, dst_jpg: Path, spec: dict | None = None) -> Path:
    """Extracts 4 key frames (hook, active graphic 1, active graphic 2, payoff) into a single horizontal QA strip."""
    ff = ffmpeg_bin()
    dst_jpg.parent.mkdir(parents=True, exist_ok=True)
    pts = (spec or {}).get("previewTimes") or []
    if len(pts) >= 4:
        idxs = [0, len(pts) // 3, (2 * len(pts)) // 3, len(pts) - 1]
        sample_ts = [min(clip_duration - 0.25, max(0.2, float(pts[i]))) for i in idxs]
    else:
        ovs = (spec or {}).get("overlays") or []
        t_b1 = (float(ovs[0]["from"]) + float(ovs[0]["to"])) * 0.5 if len(ovs) >= 1 else clip_duration * 0.36
        t_b2 = (float(ovs[1]["from"]) + float(ovs[1]["to"])) * 0.5 if len(ovs) >= 2 else clip_duration * 0.68
        t_pay = min(clip_duration - 0.5, float((spec or {}).get("payoffAt", clip_duration - 1.2)) + 0.55)
        sample_ts = [
            min(0.9, clip_duration * 0.15),
            min(clip_duration - 0.5, max(0.5, t_b1)),
            min(clip_duration - 0.5, max(0.5, t_b2)),
            max(0.4, t_pay),
        ]
    tiles = []
    tmp = dst_jpg.parent / "_qa_tmp.png"
    for label, t in zip(["HOOK", "BEAT 1", "BEAT 2", "PAYOFF"], sample_ts):
        subprocess.run(
            [ff, "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(rendered_mp4),
             "-vf", "scale=360:640", "-frames:v", "1", str(tmp)],
            check=True,
        )
        im = cv2.imread(str(tmp))
        if im is None:
            continue
        cv2.putText(im, f"{label} ({t:.1f}s)", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (250, 204, 21), 2, cv2.LINE_AA)
        tiles.append(im)
    tmp.unlink(missing_ok=True)
    if tiles:
        cv2.imwrite(str(dst_jpg), np.hstack(tiles), [int(cv2.IMWRITE_JPEG_QUALITY), 86])
    return dst_jpg
