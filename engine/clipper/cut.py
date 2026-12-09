"""Word-accurate clip cutting, optional cold-open teaser splicing, silence/filler tightening, and alternating punch-ins."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from .hw import ffmpeg_bin, get_hardware

from difflib import SequenceMatcher

FILLER_TOKENS = {"uh", "um", "umm", "uhh", "erm", "er", "ah", "hmm", "uhm"}
STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "so", "to", "of", "in", "on", "at", "for", "with", "is", "it", "this",
    "that", "these", "those", "some", "more", "most", "much", "many", "any", "i", "you", "we", "they", "my", "your",
    "our", "be", "are", "was", "were", "do", "if", "as", "by", "from", "just", "like", "okay", "ok", "now", "then",
    "here", "there", "what", "when", "where", "who", "which", "how", "can", "will", "it's", "i'm", "you're", "we're",
    "that's", "let's", "gonna",
}
STUTTER_OK = {"the", "a", "an", "i", "to", "and", "so", "we", "it", "is", "this", "in", "of", "you", "my", "but", "for", "it's", "i'm"}
CONJUNCTION_GUARD = {"and", "or", "but", "while", "whereas", "yet"}
META_PATTERNS = [
    re.compile(r"(?:^|\bhey |\bokay |\bnow )editor\b"),
    re.compile(r"\beditor (?:i |you |don't |when |here |blur |please |go |need )"),
    re.compile(r"\bblur (?:my|what|anything|whatever|things)\b"),
    re.compile(r"\bdon't (?:say|put) (?:that|this)\b"),
    re.compile(r"\bstart (?:this|that) (?:again|over)\b"),
    re.compile(r"\bscratch that\b"),
    re.compile(r"\bgot it completely wrong\b"),
]


def _clean_tok(w: str) -> str:
    return re.sub(r"[^a-z0-9']+", "", w.lower())


def _ends_ellipsis(w: str) -> bool:
    s = w.rstrip("\"')]}”’")
    return s.endswith("...") or s.endswith("…")


def _ends_sentence(w: str) -> bool:
    if _ends_ellipsis(w):
        return False
    return w.rstrip("\"')]}”’").endswith((".", "?", "!"))


def auto_strip_retakes_and_stutters(
    words: list[dict],
    restart_window_s: float = 25.0,
    strip_phrase_retakes: bool = True,
) -> list[dict]:
    """Automatically strips retakes (last take wins!), aborted `...` starts, backtracks, stutters, fillers & meta-notes."""
    if len(words) < 3:
        return words

    toks = [_clean_tok(w["w"]) for w in words]
    n_words = len(words)
    cut_idx: set[int] = set()

    # 1. Build natural phrases (`gap >= 0.32s`, sentence punctuation, or aborted `...` trailing token)
    phrases: list[tuple[int, int, float, float, list[str], str]] = []
    p_start = 0
    for k in range(n_words):
        last = k == n_words - 1
        gap = 0.0 if last else float(words[k + 1]["s"]) - float(words[k]["e"])
        if last or gap >= 0.32 or _ends_sentence(words[k]["w"]) or _ends_ellipsis(words[k]["w"]):
            p_toks = [t for t in toks[p_start: k + 1] if t and t not in FILLER_TOKENS]
            p_txt = " ".join(toks[p_start: k + 1])
            phrases.append((p_start, k, float(words[p_start]["s"]), float(words[k]["e"]), p_toks, p_txt))
            p_start = k + 1

    if strip_phrase_retakes:
        # 2. Cut spoken editor meta-notes AND short (`<=7` word) aborted `...` false-start clauses
        for pi, (w0, w1, _, e_a, p_toks, p_txt) in enumerate(phrases):
            if any(pat.search(p_txt) for pat in META_PATTERNS):
                for k in range(w0, w1 + 1):
                    cut_idx.add(k)
                continue
            if _ends_ellipsis(words[w1]["w"]) and len(p_toks) <= 7 and pi + 1 < len(phrases):
                next_s = phrases[pi + 1][2]
                if next_s - e_a <= 12.0:
                    for k in range(w0, w1 + 1):
                        cut_idx.add(k)

        # 3. Phrase-level retakes ("last complete take wins" — NEVER deleting across intervening real sentences!)
        for pi in range(len(phrases)):
            w0_a, w1_a, s_a, e_a, a, _ = phrases[pi]
            if w0_a in cut_idx or len(a) < 2:
                continue
            for qi in range(pi + 1, min(len(phrases), pi + 6)):
                w0_b, w1_b, s_b, _, b, _ = phrases[qi]
                if s_b - e_a > restart_window_s:
                    break
                if w0_b in cut_idx or len(b) < 2:
                    continue
                # Never treat bookends around >6 intervening words as a retake!
                intervening = sum(1 for k in range(w1_a + 1, w0_b) if k not in cut_idx)
                if intervening > 6:
                    break
                m = 0
                for x, y in zip(a, b):
                    if x == y or (len(x) > 4 and SequenceMatcher(None, x, y).ratio() >= 0.85):
                        m += 1
                    else:
                        break
                has_content = any(t not in STOP_WORDS for t in a[:m])
                a_finished = _ends_sentence(words[w1_a]["w"]) and len(a) >= 5
                sim_prefix = SequenceMatcher(None, " ".join(a), " ".join(b[: len(a) + 2])).ratio()
                trunc_copy = len(a) <= len(b) and m >= 2 and m >= len(a) - 1 and not _ends_sentence(words[w1_a]["w"])
                prefix_hit = ((m >= 3 and has_content) or (m >= 4)) and (not a_finished or sim_prefix >= 0.72)
                whole_hit = len(a) >= 4 and SequenceMatcher(None, " ".join(a), " ".join(b)).ratio() >= 0.80
                if prefix_hit or trunc_copy and has_content or whole_hit:
                    if s_b - s_a <= 28.0:
                        for k in range(w0_a, w0_b):
                            cut_idx.add(k)
                        break

    # 4. Intra-phrase word backtracks & stutters (guarding sentence boundaries & parallel contrast grammar!)
    j = 1
    while j < n_words:
        if j in cut_idx:
            j += 1
            continue
        best = None
        for i in range(max(0, j - 22), j):
            if i in cut_idx:
                continue
            n = 0
            while (
                j + n < n_words
                and i + n < j
                and toks[i + n]
                and (
                    toks[i + n] == toks[j + n]
                    or (len(toks[i + n]) > 4 and SequenceMatcher(None, toks[i + n], toks[j + n]).ratio() >= 0.85)
                )
            ):
                n += 1
            if n == 0:
                continue
            if best is None or n > best[1] or (n == best[1] and i > best[0]):
                best = (i, n)
        if best:
            i, n = best
            loose = j - (i + n)
            stop_only = all(t in STOP_WORDS for t in toks[j: j + n])
            crossed_sent = any(_ends_sentence(words[k]["w"]) for k in range(i, j))
            parallel_conj = loose >= 2 and (toks[j - 1] in CONJUNCTION_GUARD)
            max_loose = 0 if not strip_phrase_retakes else 5
            should_cut = False
            if n >= 3 and loose <= max_loose and not crossed_sent and (not stop_only or loose == 0):
                should_cut = True
            elif n == 2 and loose <= min(4, max_loose) and not crossed_sent and not parallel_conj and (not stop_only or loose == 0):
                should_cut = True
            elif n == 1 and loose == 0 and toks[i] == toks[j] and toks[j] not in {"that", "had"} and not crossed_sent and (float(words[j]["s"]) - float(words[i]["e"]) <= 0.45):
                should_cut = True
            if should_cut:
                for k in range(i, j):
                    cut_idx.add(k)
                j += n
                continue
        j += 1

    # 5. Isolated filler tokens ("uh", "um", "hmm")
    for k, t in enumerate(toks):
        if t in FILLER_TOKENS:
            gb = float(words[k]["s"]) - float(words[k - 1]["e"]) if k > 0 else 1.0
            ga = float(words[k + 1]["s"]) - float(words[k]["e"]) if k + 1 < n_words else 1.0
            if gb >= 0.06 or ga >= 0.06:
                cut_idx.add(k)

    kept = [w for idx, w in enumerate(words) if idx not in cut_idx]
    return kept or words


def _resolve_segment_bounds(words: list[dict], seg: dict) -> tuple[float, float]:
    """Snaps segment `start`/`end` to exact word timestamps via optional `from_words`/`to_words` (last take wins!)."""
    s_a, s_b = float(seg["start"]), float(seg["end"])
    pad_w = 6.5 if (seg.get("from_words") or seg.get("to_words")) else 1.5
    win = [w for w in words if float(w["e"]) >= s_a - pad_w and float(w["s"]) <= s_b + pad_w]
    if not win:
        return s_a, s_b

    def _match_backwards(cand: list[dict], needle: list[str], min_s: float = -1e9) -> tuple[float, float] | None:
        norm_c = [_clean_tok(w["w"]) for w in cand]
        for idx in range(len(cand) - len(needle), -1, -1):
            if float(cand[idx]["s"]) < min_s:
                continue
            if all(
                norm_c[idx + k] == needle[k] or (len(needle[k]) >= 4 and needle[k] in norm_c[idx + k])
                for k in range(len(needle))
            ):
                return float(cand[idx]["s"]), float(cand[idx + len(needle) - 1]["e"])
        return None

    fw = seg.get("from_words")
    if fw:
        needle = [_clean_tok(t) for t in str(fw).split() if _clean_tok(t)]
        if needle:
            near_start = [w for w in win if float(w["s"]) <= s_a + 12.0]
            hit = _match_backwards(near_start, needle) or _match_backwards(win, needle)
            if hit is not None:
                s_a = hit[0]

    tw = seg.get("to_words")
    if tw:
        needle = [_clean_tok(t) for t in str(tw).split() if _clean_tok(t)]
        if needle:
            near_end = [w for w in win if float(w["e"]) >= max(s_a - 0.05, s_b - 12.0)]
            hit = _match_backwards(near_end, needle, min_s=s_a - 0.05) or _match_backwards(win, needle, min_s=s_a - 0.05)
            if hit is not None:
                s_b = hit[1]

    return s_a, max(s_a + 0.25, s_b)


def tighten_words_and_build_cuts(
    words: list[dict],
    start_s: float,
    end_s: float,
    cold_open: dict | None = None,
    segments: list[dict] | None = None,
    max_silence_s: float = 0.20,
    kept_breath_s: float = 0.09,
    punch_scale: float = 1.038,
    is_edited_source: bool = False,
    keep_pauses: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Builds ultra-snappy, consonant-safe sub-segments (auto-cutting retakes, fillers & pauses > 0.20s).

    Returns:
      - `sub_segs`: `[{"src_s": float, "src_e": float, "clip_s": float, "clip_e": float, "punch": float, "is_cold_open": bool}]`
      - `clip_words`: `[{"w": str, "s": float, "e": float, "orig_s": float}]`
    """
    ranges: list[tuple[float, float, bool]] = []
    if cold_open and float(cold_open.get("end", 0)) - float(cold_open.get("start", 0)) >= 0.8:
        co_s, co_e = _resolve_segment_bounds(words, cold_open)
        ranges.append((co_s, co_e, True))
    if segments:
        for seg in segments:
            s_a, s_b = _resolve_segment_bounds(words, seg)
            if s_b - s_a >= 0.30:
                ranges.append((s_a, s_b, False))
    else:
        ranges.append((start_s, end_s, False))

    sub_segs: list[dict] = []
    clip_words: list[dict] = []
    out_cursor = 0.0
    punch_toggle = 0

    for r_s, r_e, is_co in ranges:
        w_in = [w for w in words if float(w["e"]) > r_s + 0.02 and float(w["s"]) < r_e - 0.02]
        if not w_in or keep_pauses:
            n_frames = max(15, int(round(max(0.5, r_e - r_s) * 30.0)))
            dur = n_frames / 30.0
            sub_segs.append({
                "src_s": round(r_s, 4),
                "src_e": round(r_s + dur, 4),
                "clip_s": round(out_cursor, 4),
                "clip_e": round(out_cursor + dur, 4),
                "n_frames": n_frames,
                "punch": 1.0 if punch_toggle % 2 == 0 else punch_scale,
                "is_cold_open": is_co,
            })
            shift = out_cursor - r_s
            for w in w_in:
                ws = max(out_cursor, float(w["s"]) + shift)
                we = min(out_cursor + dur, float(w["e"]) + shift)
                if we > ws + 0.01:
                    clip_words.append({
                        "w": w["w"],
                        "s": round(ws, 3),
                        "e": round(we, 3),
                        "orig_s": round(float(w["s"]), 3),
                    })
            out_cursor += dur
            punch_toggle += 1
            continue

        # Automatically strip intra-segment retakes, stutters, fillers, and editor meta-notes!
        kept_w = auto_strip_retakes_and_stutters(
            w_in, restart_window_s=25.0, strip_phrase_retakes=not is_edited_source
        )
        if not kept_w:
            kept_w = w_in

        # Group contiguous words where gap <= max_silence_s (0.20s); never cut across active foreground speech in a gap!
        groups: list[list[dict]] = [[kept_w[0]]]
        for w in kept_w[1:]:
            prev_w = groups[-1][-1]
            gap = float(w["s"]) - float(prev_w["e"])
            adjacent_unstripped = ("i" in w and "i" in prev_w and int(w["i"]) == int(prev_w["i"]) + 1)
            if gap > max_silence_s and not (adjacent_unstripped and gap <= 0.95 and prev_w.get("speech_in_gap")):
                groups.append([w])
            else:
                groups[-1].append(w)

        for gi, grp in enumerate(groups):
            ends_sent = _ends_sentence(grp[-1]["w"])
            ends_comma = grp[-1]["w"].rstrip("\"')]}”’").endswith((",", ";", ":"))
            prev_ends_punct = True if gi == 0 else (
                _ends_sentence(groups[gi - 1][-1]["w"])
                or groups[gi - 1][-1]["w"].rstrip("\"')]}”’").endswith((",", ";", ":"))
            )
            # Tight syllable glide across mid-clause hesitations so "into | one page" never sounds like a hiccup!
            pad_in = 0.065 if gi == 0 else (0.052 if prev_ends_punct else 0.032)
            if gi == len(groups) - 1:
                pad_out = 0.14 if is_co else 0.18
            else:
                pad_out = 0.110 if ends_sent else (0.068 if ends_comma else 0.038)
            s0 = max(0.0, float(grp[0]["s"]) - pad_in)
            e0 = float(grp[-1]["e"]) + pad_out
            # Snap duration to exact 30fps frame multiple so audio & video never drift by sub-frames
            n_frames = max(5, int(round((e0 - s0) * 30.0)))
            seg_dur = n_frames / 30.0
            e0 = s0 + seg_dur

            punch = 1.0 if punch_toggle % 2 == 0 else punch_scale
            if is_co:
                punch = punch_scale  # Punch in slightly on cold-open teaser so cut to body feels intentional!
            sub_segs.append({
                "src_s": round(s0, 4),
                "src_e": round(e0, 4),
                "clip_s": round(out_cursor, 4),
                "clip_e": round(out_cursor + seg_dur, 4),
                "n_frames": n_frames,
                "punch": round(punch, 4),
                "is_cold_open": is_co,
            })
            shift = out_cursor - s0
            grp_start_idx = len(clip_words)
            for w in grp:
                ws = max(out_cursor, float(w["s"]) + shift)
                we = min(out_cursor + seg_dur, float(w["e"]) + shift)
                clip_words.append({
                    "w": w["w"],
                    "s": round(ws, 3),
                    "e": round(max(ws + 0.05, we), 3),
                    "orig_s": round(float(w["s"]), 3),
                    "cold_open": is_co,
                })
            # Smoothly bridge any intra-group caption gap >0.24s across continuous uncut speech
            for k_cw in range(grp_start_idx, len(clip_words) - 1):
                if clip_words[k_cw + 1]["s"] - clip_words[k_cw]["e"] > 0.24:
                    clip_words[k_cw]["e"] = round(clip_words[k_cw + 1]["s"] - 0.08, 3)
            out_cursor += seg_dur
            orig_gap_next = (float(groups[gi + 1][0]["s"]) - float(grp[-1]["e"])) if gi + 1 < len(groups) else 9.9
            if ends_sent or orig_gap_next >= 0.65:
                punch_toggle += 1

    return sub_segs, clip_words


def render_stitched_base_clip(
    src_video: Path,
    sub_segs: list[dict],
    dst_video_mp4: Path,
    dst_voice_wav: Path,
) -> float:
    """Cuts & stitches `sub_segs` into a lightweight 30fps CFR base MP4 + sample-exact 48kHz voice WAV."""
    from concurrent.futures import ThreadPoolExecutor

    ff = ffmpeg_bin()
    SR = 48000
    SAMPLES_PER_FRAME = SR // 30  # Exact 1600 samples per 30fps frame -> zero cumulative A/V drift

    # 1. Sample-accurate voice extraction with 8ms raised-cosine de-click crossfades
    min_s = max(0.0, min(sg["src_s"] for sg in sub_segs) - 0.5)
    max_e = max(sg["src_e"] for sg in sub_segs) + 0.5
    res = subprocess.run(
        [ff, "-v", "error", "-ss", f"{min_s:.4f}", "-to", f"{max_e:.4f}", "-i", str(src_video),
         "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True, check=False,
    )
    if res.returncode == 0 and len(res.stdout) >= 8:
        raw_pcm = np.frombuffer(res.stdout, dtype=np.float32)
        if len(raw_pcm) % 2 == 1:
            raw_pcm = raw_pcm[:-1]
        raw_pcm = raw_pcm.reshape(-1, 2)
    else:
        raw_pcm = np.zeros((0, 2), dtype=np.float32)

    pieces_audio: list[np.ndarray] = []
    fade_n = int(0.008 * SR)
    for sg in sub_segs:
        n_frames = int(sg.get("n_frames") or max(1, int(round((sg["clip_e"] - sg["clip_s"]) * 30))))
        n_target = n_frames * SAMPLES_PER_FRAME
        i0 = max(0, int(round((sg["src_s"] - min_s) * SR)))
        chunk = raw_pcm[i0: i0 + n_target].copy()
        if len(chunk) < n_target:
            pad = np.zeros((n_target - len(chunk), 2), dtype=np.float32)
            chunk = np.vstack([chunk, pad]) if len(chunk) else pad
        fn = min(fade_n, len(chunk) // 4)
        if fn > 1:
            chunk[:fn] *= np.linspace(0.0, 1.0, fn, dtype=np.float32)[:, None]
            chunk[-fn:] *= np.linspace(1.0, 0.0, fn, dtype=np.float32)[:, None]
        pieces_audio.append(chunk)

    full_audio = np.vstack(pieces_audio) if pieces_audio else np.zeros((SR, 2), dtype=np.float32)
    sf.write(str(dst_voice_wav), full_audio, SR, subtype="PCM_16")

    # 2. Cut each video sub-segment cleanly at 30fps <=1080p with `-bf 0` (zero B-frame concat drift)
    tmp_dir = dst_video_mp4.parent / f"_parts_{dst_video_mp4.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    part_files = [tmp_dir / f"p_{idx:03d}.mp4" for idx in range(len(sub_segs))]
    try:
        def _cut_one(item: tuple[int, dict]) -> None:
            idx, sg = item
            n_frames = int(sg.get("n_frames") or max(1, int(round((sg["clip_e"] - sg["clip_s"]) * 30))))
            part_mp4 = part_files[idx]
            pre_seek = max(0.0, sg["src_s"] - 1.5)
            post_seek = sg["src_s"] - pre_seek
            subprocess.run(
                [
                    ff, "-v", "error", "-y",
                    "-ss", f"{pre_seek:.4f}", "-i", str(src_video),
                    "-ss", f"{post_seek:.4f}",
                    "-an",
                    "-vf", "fps=30:round=near,tpad=stop_mode=clone:stop_duration=3.0,scale='min(1920,iw)':-2,format=yuv420p",
                    "-frames:v", str(n_frames),
                    "-c:v", "libx264", "-preset", "superfast", "-crf", "18", "-bf", "0", "-threads", "2",
                    "-g", "30", "-r", "30",
                    "-video_track_timescale", "15360",
                    str(part_mp4),
                ],
                check=True,
            )

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_cut_one, enumerate(sub_segs)))

        if len(part_files) == 1:
            part_files[0].replace(dst_video_mp4)
        else:
            lst = tmp_dir / "concat.txt"
            lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in part_files), encoding="utf-8")
            subprocess.run(
                [ff, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(dst_video_mp4)],
                check=True,
            )
    finally:
        for f in tmp_dir.glob("*"):
            f.unlink(missing_ok=True)
        if tmp_dir.exists():
            tmp_dir.rmdir()

    return round(len(full_audio) / SR, 4)


def _track_time(meta: dict, track: str, tau: float) -> float:
    w_t0 = float(meta.get("window_t0", 0.0))
    m_t = w_t0 + tau
    seek0 = float(meta.get("seek", {}).get(track, 0.0))
    slope = float(meta.get("slopes", {}).get(track, 0.0))
    ref_at = float(meta.get("slope_refs", {}).get(track, 0.0))
    return seek0 + tau - slope * (m_t - ref_at)


def _get_packet_pts_times(src_video: Path, cache_dir: Path) -> list[float]:
    """Reads & caches true video packet `pts_time` list so VFR iOS/OBS screen recordings seek to the exact frame shown."""
    import json
    from .hw import ffprobe_bin

    cache_file = cache_dir / f"{src_video.stem}_vpts.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    fp = ffprobe_bin()
    res = subprocess.run(
        [fp, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(src_video)],
        capture_output=True, text=True, check=True,
    )
    pts = sorted(float(x.split(",")[0]) for x in res.stdout.split() if x.strip(","))
    cache_file.write_text(json.dumps(pts), encoding="utf-8")
    return pts


def _cut_video_track_segments(
    src_video: Path,
    track_seeks: list[tuple[float, int]],
    dst_mp4: Path,
    src_w: int,
    src_h: int,
    src_dur: float,
    vfr_packet_exact: bool = False,
) -> None:
    """Cuts each `(t_seek, n_frames)` sub-segment directly and frame-accurately (`-bf 0` zero-drift concat)."""
    import bisect
    from concurrent.futures import ThreadPoolExecutor

    ff = ffmpeg_bin()
    if src_w >= src_h:
        out_w = min(1920, src_w - (src_w % 2))
        out_h = max(2, int(round(out_w * (src_h / max(1, src_w)) / 2) * 2))
    else:
        out_h = min(1920, src_h - (src_h % 2))
        out_w = max(2, int(round(out_h * (src_w / max(1, src_h)) / 2) * 2))

    frame_times = _get_packet_pts_times(src_video, dst_mp4.parent) if vfr_packet_exact else []
    common_enc = [
        "-c:v", "libx264", "-preset", "superfast", "-crf", "18", "-bf", "0", "-threads", "2",
        "-g", "30", "-r", "30", "-video_track_timescale", "15360",
    ]

    tmp_dir = dst_mp4.parent / f"_parts_{dst_mp4.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    part_files = [tmp_dir / f"p_{idx:03d}.mp4" for idx in range(len(track_seeks))]
    try:
        def _cut_one(item: tuple[int, tuple[float, int]]) -> None:
            idx, (t_seek, n_frames) = item
            part_mp4 = part_files[idx]
            if t_seek < -0.05 or t_seek >= src_dur - 0.05:
                subprocess.run(
                    [
                        ff, "-v", "error", "-y",
                        "-f", "lavfi", "-i", f"color=c=black:s={out_w}x{out_h}:r=30",
                        "-frames:v", str(n_frames),
                        "-pix_fmt", "yuv420p",
                        *common_enc,
                        str(part_mp4),
                    ],
                    check=True,
                )
                return

            clamped_t = max(0.0, min(src_dur - 0.05, t_seek))
            if vfr_packet_exact and frame_times:
                # Exact VFR ReplayKit/OBS packet active at `clamped_t` — no input `-t` so long HEVC GOPs never truncate!
                shown = frame_times[max(bisect.bisect_right(frame_times, clamped_t) - 1, 0)]
                vf = (
                    f"setpts=PTS-STARTPTS+({shown - clamped_t:.6f})/TB,"
                    f"fps=30:round=near:start_time=0,tpad=stop_mode=clone:stop_duration=5.0,"
                    f"scale={out_w}:{out_h},format=yuv420p"
                )
                subprocess.run(
                    [
                        ff, "-v", "error", "-y",
                        "-fflags", "+igndts",
                        "-ss", f"{max(0.0, shown - 0.001):.4f}",
                        "-i", str(src_video),
                        "-an",
                        "-vf", vf,
                        "-frames:v", str(n_frames),
                        *common_enc,
                        str(part_mp4),
                    ],
                    check=True,
                )
            else:
                # Standard CFR camera seek: fast input pre-seek + exact output post-seek (no `select` filter shift!)
                pre_seek = max(0.0, clamped_t - 1.5)
                post_seek = clamped_t - pre_seek
                vf = f"fps=30:round=near,tpad=stop_mode=clone:stop_duration=3.0,scale={out_w}:{out_h},format=yuv420p"
                subprocess.run(
                    [
                        ff, "-v", "error", "-y",
                        "-ss", f"{pre_seek:.4f}", "-i", str(src_video),
                        "-ss", f"{post_seek:.4f}",
                        "-an",
                        "-vf", vf,
                        "-frames:v", str(n_frames),
                        *common_enc,
                        str(part_mp4),
                    ],
                    check=True,
                )

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_cut_one, enumerate(track_seeks)))

        if len(part_files) == 1:
            part_files[0].replace(dst_mp4)
        else:
            lst = tmp_dir / "concat.txt"
            lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in part_files), encoding="utf-8")
            subprocess.run(
                [ff, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(dst_mp4)],
                check=True,
            )
    finally:
        for f in tmp_dir.glob("*"):
            f.unlink(missing_ok=True)
        if tmp_dir.exists():
            tmp_dir.rmdir()


def render_stitched_multitrack_clip(
    meta: dict,
    sub_segs: list[dict],
    dst_talking_mp4: Path,
    dst_screen_mp4: Path | None,
    dst_voice_wav: Path,
) -> tuple[float, bool]:
    """Cuts synced `talking`, optional `screen`, and studio `master` audio for raw multi-track shoots."""
    ff = ffmpeg_bin()
    SR = 48000
    SAMPLES_PER_FRAME = SR // 30  # 1600 exact samples per 30fps frame
    master_path = Path(meta["master_audio_path"])
    m_key = "audio" if "audio" in meta.get("seek", {}) else "talking"
    m_pad = float(meta.get("master_audio_pad", 0.0))

    # 1. Cut sample-exact master audio in tight clusters (avoids decoding 55 min of PCM when stitching hook + ending!)
    m_seeks = [_track_time(meta, m_key, sg["src_s"]) - m_pad for sg in sub_segs]
    pieces_audio: list[np.ndarray] = []
    fade_n = int(0.008 * SR)

    # Group adjacent seeks within 20s into single fast FFmpeg reads
    clusters: list[list[tuple[float, dict]]] = []
    for ms, sg in zip(m_seeks, sub_segs):
        if clusters and abs(ms - (clusters[-1][-1][0] + (clusters[-1][-1][1]["clip_e"] - clusters[-1][-1][1]["clip_s"]))) <= 20.0 and ms >= clusters[-1][0][0]:
            clusters[-1].append((ms, sg))
        else:
            clusters.append([(ms, sg)])

    for cl in clusters:
        c_min = max(0.0, min(x[0] for x in cl) - 0.25)
        c_max = max(x[0] + (x[1]["clip_e"] - x[1]["clip_s"]) for x in cl) + 0.25
        res = subprocess.run(
            [ff, "-v", "error", "-ss", f"{c_min:.4f}", "-to", f"{c_max:.4f}", "-i", str(master_path),
             "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"],
            capture_output=True, check=True,
        )
        raw_pcm = np.frombuffer(res.stdout, dtype=np.float32)
        if len(raw_pcm) % 2 == 1:
            raw_pcm = raw_pcm[:-1]
        raw_pcm = raw_pcm.reshape(-1, 2)

        for ms, sg in cl:
            n_frames = int(sg.get("n_frames") or max(1, int(round((sg["clip_e"] - sg["clip_s"]) * 30))))
            n_target = n_frames * SAMPLES_PER_FRAME
            i0 = max(0, int(round((ms - c_min) * SR)))
            chunk = raw_pcm[i0: i0 + n_target].copy()
            if len(chunk) < n_target:
                pad = np.zeros((n_target - len(chunk), 2), dtype=np.float32)
                chunk = np.vstack([chunk, pad]) if len(chunk) else pad
            fn = min(fade_n, len(chunk) // 4)
            if fn > 1:
                chunk[:fn] *= np.linspace(0.0, 1.0, fn, dtype=np.float32)[:, None]
                chunk[-fn:] *= np.linspace(1.0, 0.0, fn, dtype=np.float32)[:, None]
            pieces_audio.append(chunk)

    full_audio = np.vstack(pieces_audio) if pieces_audio else np.zeros((SR, 2), dtype=np.float32)
    sf.write(str(dst_voice_wav), full_audio, SR, subtype="PCM_16")

    # 2. Cut synced talking-head camera
    talk_path = Path(meta["talking_path"])
    talk_seeks = [
        (
            _track_time(meta, "talking", sg["src_s"]),
            int(sg.get("n_frames") or max(1, int(round((sg["clip_e"] - sg["clip_s"]) * 30)))),
        )
        for sg in sub_segs
    ]
    _cut_video_track_segments(
        talk_path,
        talk_seeks,
        dst_talking_mp4,
        int(meta["width"]),
        int(meta["height"]),
        float(meta["duration"]) + abs(float(meta.get("seek", {}).get("talking", 0.0))) + 30.0,
    )

    # 3. Cut synced screen/phone recording if active during this clip
    has_screen = False
    scr_str = meta.get("screen_path") or ""
    sc_cov = meta.get("screen_covers") or [0.0, 0.0]
    if dst_screen_mp4 is not None and scr_str and sc_cov[1] > sc_cov[0]:
        overlaps = any(sg["src_e"] > sc_cov[0] + 0.2 and sg["src_s"] < sc_cov[1] - 0.2 for sg in sub_segs)
        if overlaps:
            scr_seeks = [
                (
                    _track_time(meta, "screen", sg["src_s"]),
                    int(sg.get("n_frames") or max(1, int(round((sg["clip_e"] - sg["clip_s"]) * 30)))),
                )
                for sg in sub_segs
            ]
            _cut_video_track_segments(
                Path(scr_str),
                scr_seeks,
                dst_screen_mp4,
                int(meta["screen_width"]),
                int(meta["screen_height"]),
                float(meta["screen_duration"]),
                vfr_packet_exact=True,
            )
            has_screen = True

    return round(len(full_audio) / SR, 4), has_screen
