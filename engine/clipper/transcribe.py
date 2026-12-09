"""Fast cross-platform word-level transcription (mlx-whisper on Apple Silicon, faster-whisper on Windows/Linux)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from .hw import ffmpeg_bin, get_hardware

ENV_HOP = 0.005
ENV_WIN = 0.010


def _envelope_db(mono: np.ndarray, sr: int) -> np.ndarray:
    hop = max(1, int(sr * ENV_HOP))
    win = max(2, int(sr * ENV_WIN))
    pad = np.concatenate([np.zeros(win // 2, np.float32), mono, np.zeros(win, np.float32)])
    n = len(mono) // hop + 1
    sq = np.cumsum(np.concatenate([[0.0], pad.astype(np.float64) ** 2]))
    idx = np.arange(n) * hop
    energy = (sq[idx + win] - sq[idx]) / win
    return (10.0 * np.log10(energy + 1e-12)).astype(np.float32)


def refine_words_with_acoustic_envelope(words: list[dict], wav_path: Path) -> list[dict]:
    """Trims Whisper's stretched leading silences (>0.28s) and stretched trailing pause-boxes (>0.65s) against room floor.

    Uses conservative room-floor thresholds + 130ms trailing consonant release margin so quiet unvoiced endings
    ('ClickUp', 'clean', 'iteration', 'mobile') stay 100% intact while multi-second mid-sentence freezes get exposed!
    """
    if not words or not wav_path.exists():
        return words
    mono, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    db = _envelope_db(mono, sr)
    voiced = db[db > -88.0]
    floor = float(np.percentile(voiced, 10)) if len(voiced) else -75.0
    peak = float(np.percentile(voiced, 98)) if len(voiced) else -12.0
    # Strict room-floor threshold (+11 dB above room tone) preserves soft consonant onsets ('s', 'f', 'cl', 'm')
    onset_thr = min(floor + 11.5, peak - 28.0)
    # Ultra-gentle room-floor tail threshold (+8 dB above room tone) only trims dead silence glued onto >0.65s boxes
    tail_thr = min(floor + 8.0, peak - 32.0)

    n_env = len(db)
    max_bridge_in = 20   # 100ms bridges onset stop-consonant closures
    max_bridge_out = 28  # 140ms bridges trailing stop-consonant closures ('-p', '-t', '-k')
    refined: list[dict] = []

    for w in words:
        s0, e0 = float(w["s"]), float(w["e"])
        dur = e0 - s0
        if dur > 0.28:
            i0 = int(np.clip(round(s0 / ENV_HOP), 0, n_env - 1))
            i1 = int(np.clip(round(e0 / ENV_HOP), i0 + 1, n_env))
            seg_db = db[i0:i1]
            if len(seg_db) >= 6:
                p_rel = int(np.argmax(seg_db))
                if float(seg_db[p_rel]) > onset_thr + 4.0:
                    # 1. Walk left from vowel peak until >100ms of room-floor silence (exposes leading dead air)
                    left = p_rel
                    quiet_run = 0
                    for k in range(p_rel - 1, -1, -1):
                        if seg_db[k] >= onset_thr:
                            left = k
                            quiet_run = 0
                        else:
                            quiet_run += 1
                            if quiet_run > max_bridge_in:
                                break
                    true_s = max(s0, (i0 + left) * ENV_HOP - 0.065)
                    if e0 - true_s >= 0.09:
                        s0 = true_s

                    # 2. If word is still stretched >0.65s, walk right to strip dead room-floor pause glued to tail
                    if e0 - s0 > 0.65:
                        right = p_rel
                        quiet_run = 0
                        for k in range(p_rel + 1, len(seg_db)):
                            if seg_db[k] >= tail_thr:
                                right = k
                                quiet_run = 0
                            else:
                                quiet_run += 1
                                if quiet_run > max_bridge_out:
                                    break
                        true_e = min(e0, (i0 + right) * ENV_HOP + 0.130)
                        if (e0 - true_e >= 0.22) and (true_e - s0 >= 0.14):
                            e0 = true_e

        if refined and s0 < refined[-1]["e"]:
            s0 = refined[-1]["e"]
        if e0 < s0 + 0.06:
            e0 = max(float(w["e"]), s0 + 0.06)
        refined.append({**w, "s": round(s0, 3), "e": round(e0, 3)})

    # Flag any inter-word gap that still contains loud foreground speech (guards against cutting an omitted unstressed word!)
    fg_speech_thr = max(floor + 16.0, peak - 19.0)
    for k in range(len(refined) - 1):
        ga = float(refined[k]["e"]) + 0.04
        gb = float(refined[k + 1]["s"]) - 0.04
        if gb - ga >= 0.08:
            ia = int(np.clip(round(ga / ENV_HOP), 0, n_env - 1))
            ib = int(np.clip(round(gb / ENV_HOP), ia + 1, n_env))
            if float(np.percentile(db[ia:ib], 75)) >= fg_speech_thr:
                refined[k]["speech_in_gap"] = True
            else:
                refined[k].pop("speech_in_gap", None)
        else:
            refined[k].pop("speech_in_gap", None)
    return refined


def extract_16k_wav(src: Path, dst_wav: Path) -> bool:
    """Extracts 16kHz mono WAV. Returns False (and writes silent placeholder) if `src` has no audio stream."""
    ff = ffmpeg_bin()
    res = subprocess.run(
        [ff, "-v", "error", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst_wav)],
        check=False,
        capture_output=True,
    )
    if res.returncode != 0 or not dst_wav.exists():
        sf.write(str(dst_wav), np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")
        return False
    return True


def warmup_asr() -> dict:
    hw = get_hardware()
    backend = hw["asr_backend"]
    model_name = hw["asr_model"]
    if backend == "mlx_whisper":
        import numpy as np
        import mlx_whisper
        silence = np.zeros(16000, dtype=np.float32)
        mlx_whisper.transcribe(silence, path_or_hf_repo=model_name, word_timestamps=True)
    else:
        from faster_whisper import WhisperModel
        device = "cuda" if backend == "faster_whisper_cuda" else "cpu"
        compute = "float16" if device == "cuda" else "int8"
        WhisperModel(model_name, device=device, compute_type=compute)
    return {"backend": backend, "model": model_name}


DISFLUENT_PROMPT = "Um, uh, uhh, erm, ah, like, repeating words, false starts, verbatim transcript."


def transcribe_media(
    media_path: Path,
    cache_json: Path | None = None,
    language: str | None = None,
    prompt_hint: str | None = None,
    expand_retakes: bool = True,
) -> dict:
    if cache_json and cache_json.exists():
        return json.loads(cache_json.read_text(encoding="utf-8"))

    hw = get_hardware()
    backend = hw["asr_backend"]
    model_name = hw["asr_model"]
    pre_extracted = media_path.suffix.lower() == ".wav" and media_path.name == "asr16k.wav" and media_path.exists()
    has_audio = True
    if pre_extracted:
        tmp_wav = media_path
    else:
        tmp_wav = (cache_json.parent if cache_json else media_path.parent) / f"{media_path.stem}_16k.wav"
        has_audio = extract_16k_wav(media_path, tmp_wav)

    words: list[dict] = []
    segments_out: list[dict] = []
    detected_lang = language or "en"
    if not has_audio:
        tmp_wav.unlink(missing_ok=True)
        out = {"language": detected_lang, "segments": [], "words": []}
        if cache_json:
            cache_json.parent.mkdir(parents=True, exist_ok=True)
            cache_json.write_text(json.dumps(out) + "\n", encoding="utf-8")
        return out

    try:
        if backend == "mlx_whisper":
            import mlx_whisper
            kwargs = {
                "path_or_hf_repo": model_name,
                "word_timestamps": True,
            }
            if language:
                kwargs["language"] = language
            if prompt_hint:
                kwargs["initial_prompt"] = prompt_hint[:240]
            res = mlx_whisper.transcribe(str(tmp_wav), **kwargs)
            detected_lang = res.get("language", detected_lang)
            idx = 0
            for seg in res.get("segments", []):
                s_txt = (seg.get("text") or "").strip()
                if not s_txt:
                    continue
                segments_out.append({
                    "s": round(float(seg["start"]), 3),
                    "e": round(float(seg["end"]), 3),
                    "text": s_txt,
                })
                for w in seg.get("words") or []:
                    w_txt = (w.get("word") or "").strip()
                    if not w_txt:
                        continue
                    words.append({
                        "i": idx,
                        "w": w_txt,
                        "s": round(float(w["start"]), 3),
                        "e": round(float(w["end"]), 3),
                    })
                    idx += 1
        else:
            from faster_whisper import WhisperModel
            device = "cuda" if backend == "faster_whisper_cuda" else "cpu"
            compute = "float16" if device == "cuda" else "int8"
            model = WhisperModel(model_name, device=device, compute_type=compute)
            segs, info = model.transcribe(
                str(tmp_wav),
                language=language,
                initial_prompt=prompt_hint[:240] if prompt_hint else None,
                word_timestamps=True,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 350},
            )
            detected_lang = info.language or detected_lang
            idx = 0
            for seg in segs:
                s_txt = (seg.text or "").strip()
                if not s_txt:
                    continue
                segments_out.append({
                    "s": round(float(seg.start), 3),
                    "e": round(float(seg.end), 3),
                    "text": s_txt,
                })
                for w in seg.words or []:
                    w_txt = (w.word or "").strip()
                    if not w_txt:
                        continue
                    words.append({
                        "i": idx,
                        "w": w_txt,
                        "s": round(float(w.start), 3),
                        "e": round(float(w.end), 3),
                    })
                    idx += 1
        words = _strip_zero_dur_hallucinations(words)
        words = refine_words_with_acoustic_envelope(words, tmp_wav)
        # Surgically expand any >1.05s stretched word boxes where Whisper collapsed a repeated phrase into 1 token!
        if expand_retakes:
            stretched = [(float(w["s"]), float(w["e"])) for w in words if float(w["e"]) - float(w["s"]) > 1.05]
            if stretched:
                words = realign_clip_windows_verbatim(
                    words, tmp_wav, stretched, language=detected_lang, pad_s=3.5, prompt_hint=prompt_hint
                )
    finally:
        if not pre_extracted:
            tmp_wav.unlink(missing_ok=True)

    result = {
        "language": detected_lang,
        "words": words,
        "segments": segments_out,
        "_disfluent_v1": True,
        "_envelope_v2": True,
    }
    if cache_json:
        cache_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def realign_clip_windows_verbatim(
    base_words: list[dict],
    wav_16k: Path,
    windows: list[tuple[float, float]],
    language: str = "en",
    pad_s: float = 3.2,
    prompt_hint: str | None = None,
) -> list[dict]:
    """Surgical disfluent micro-pass ONLY over >0.95s stretched word boxes so healthy context spelling stays 100% intact."""
    if not wav_16k.exists() or not windows:
        return base_words

    # Filter strictly to windows containing stretched >0.95s words (or explicit short slices <= 14s)
    hot_spans: list[tuple[float, float]] = []
    for a, b in windows:
        if b - a <= 14.0:
            hot_spans.append((a, b))
        else:
            for w in base_words:
                ws, we = float(w["s"]), float(w["e"])
                if a - 0.5 <= ws <= b + 0.5 and (we - ws) > 0.55:
                    hot_spans.append((ws, we))

    if not hot_spans:
        return refine_words_with_acoustic_envelope(base_words, wav_16k)

    merged: list[list[float]] = []
    for a, b in sorted(hot_spans):
        lo, hi = max(0.0, float(a) - pad_s), float(b) + pad_s
        if merged and lo <= merged[-1][1] + 2.0:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])

    mono, sr = sf.read(str(wav_16k), dtype="float32", always_2d=False)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    max_t = len(mono) / sr
    hw = get_hardware()
    backend = hw["asr_backend"]
    model_name = hw["asr_model"]

    fw_model = None
    if backend != "mlx_whisper":
        from faster_whisper import WhisperModel
        device = "cuda" if backend == "faster_whisper_cuda" else "cpu"
        fw_model = WhisperModel(model_name, device=device, compute_type="float16" if device == "cuda" else "int8")

    splice_ranges: list[tuple[float, float, float, float]] = []
    for raw_lo, raw_hi in merged:
        lo = max(0.0, raw_lo)
        hi = min(max_t, raw_hi)
        if hi - lo < 1.0:
            continue
        sp_lo = (lo + 0.65) if lo > 0.05 else 0.0
        sp_hi = (hi - 0.65) if hi < max_t - 0.05 else max_t
        if sp_hi - sp_lo >= 0.25:
            splice_ranges.append((lo, hi, sp_lo, sp_hi))

    if not splice_ranges:
        return refine_words_with_acoustic_envelope(base_words, wav_16k)

    out_words = [
        w for w in base_words
        if not any(sp_lo <= 0.5 * (float(w["s"]) + float(w["e"])) <= sp_hi for _, _, sp_lo, sp_hi in splice_ranges)
    ]
    for lo, hi, sp_lo, sp_hi in splice_ranges:
        chunk = mono[int(lo * sr): int(hi * sr)]
        win_words: list[dict] = []
        if backend == "mlx_whisper":
            import mlx_whisper
            res = mlx_whisper.transcribe(
                chunk,
                path_or_hf_repo=model_name,
                word_timestamps=True,
                condition_on_previous_text=False,
                initial_prompt=prompt_hint[:240] if prompt_hint else None,
                language=language,
            )
            for seg in res.get("segments", []):
                for w in seg.get("words") or []:
                    wt = (w.get("word") or "").strip()
                    ws, we = lo + float(w["start"]), lo + float(w["end"])
                    w_mid = 0.5 * (ws + we)
                    if wt and sp_lo <= w_mid <= sp_hi:
                        win_words.append({"w": wt, "s": round(ws, 3), "e": round(we, 3)})
        else:
            segs, _ = fw_model.transcribe(
                chunk,
                language=language,
                word_timestamps=True,
                condition_on_previous_text=False,
                initial_prompt=prompt_hint[:240] if prompt_hint else None,
            )
            for seg in segs:
                for w in seg.words or []:
                    wt = (w.word or "").strip()
                    ws, we = lo + float(w.start), lo + float(w.end)
                    w_mid = 0.5 * (ws + we)
                    if wt and sp_lo <= w_mid <= sp_hi:
                        win_words.append({"w": wt, "s": round(ws, 3), "e": round(we, 3)})
        out_words.extend(win_words)

    out_words.sort(key=lambda x: float(x["s"]))
    # Deduplicate any overlapping identical word at window seam boundaries
    deduped: list[dict] = []
    for w in out_words:
        if deduped and w["w"].lower().strip(".,!?") == deduped[-1]["w"].lower().strip(".,!?") and float(w["s"]) < float(deduped[-1]["e"]) + 0.12:
            continue
        deduped.append(w)
    for idx, w in enumerate(deduped):
        w["i"] = idx
    return refine_words_with_acoustic_envelope(deduped, wav_16k)


def _strip_zero_dur_hallucinations(words: list[dict]) -> list[dict]:
    """Removes Whisper Mel-boundary hallucination bursts where >=2 consecutive words have ~0ms raw duration."""
    if len(words) < 3:
        return words
    drop: set[int] = set()
    k = 0
    while k < len(words):
        if float(words[k]["e"]) - float(words[k]["s"]) <= 0.025:
            r = k
            while r < len(words) and float(words[r]["e"]) - float(words[r]["s"]) <= 0.025:
                r += 1
            if r - k >= 2:
                for m in range(k, r):
                    drop.add(m)
            k = r
        else:
            k += 1
    out = [w for idx, w in enumerate(words) if idx not in drop]
    for idx, w in enumerate(out):
        w["i"] = idx
    return out


def reconcile_asr_with_reference_transcript(asr_words: list[dict], ref_words: list[dict]) -> list[dict]:
    """Combines Whisper's exact acoustic timestamps with YouTube's clean caption text (fixing names & dropping hallucinations)."""
    import re
    from difflib import SequenceMatcher

    if not asr_words or not ref_words:
        return asr_words

    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", s.lower())

    # 1. Strip any post-envelope compressed hallucination bursts (>=3 tokens squeezed into <=0.065s each)
    cleaned_asr: list[dict] = []
    k = 0
    while k < len(asr_words):
        if float(asr_words[k]["e"]) - float(asr_words[k]["s"]) <= 0.065:
            r = k
            while r < len(asr_words) and float(asr_words[r]["e"]) - float(asr_words[r]["s"]) <= 0.065:
                r += 1
            if r - k >= 4:
                k = r
                continue
        cleaned_asr.append(dict(asr_words[k]))
        k += 1

    cleaned_ref = [
        w for w in ref_words
        if _norm(str(w.get("w", ""))) and "[" not in str(w.get("w", "")) and "]" not in str(w.get("w", "")) and ">>" not in str(w.get("w", ""))
    ]
    if not cleaned_ref:
        return cleaned_asr
    ref_words = cleaned_ref

    a_norm = [_norm(w["w"]) for w in cleaned_asr]
    r_norm = [_norm(w["w"]) for w in ref_words]
    sm = SequenceMatcher(None, a_norm, r_norm, autojunk=False)

    reconciled: list[dict] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for ai, ri in zip(range(i1, i2), range(j1, j2)):
                aw = dict(cleaned_asr[ai])
                rw_txt = str(ref_words[ri]["w"]).strip()
                if rw_txt:
                    aw["w"] = rw_txt
                reconciled.append(aw)
        elif tag == "replace":
            len_a, len_r = i2 - i1, j2 - j1
            s0 = float(cleaned_asr[i1]["s"])
            e1 = float(cleaned_asr[i2 - 1]["e"])
            rs0 = float(ref_words[j1]["s"])
            if 1 <= len_a <= 6 and 1 <= len_r <= 6 and abs(s0 - rs0) <= 3.5:
                span = max(0.06 * len_r, e1 - s0)
                step = span / len_r
                sig = cleaned_asr[i2 - 1].get("speech_in_gap")
                for idx_r in range(len_r):
                    rw_txt = str(ref_words[j1 + idx_r]["w"]).strip()
                    ws = round(s0 + idx_r * step, 3)
                    we = round(s0 + (idx_r + 1) * step, 3)
                    item = {"w": rw_txt, "s": ws, "e": max(round(ws + 0.06, 3), we)}
                    if idx_r == len_r - 1 and sig:
                        item["speech_in_gap"] = True
                    reconciled.append(item)
            else:
                for ai in range(i1, i2):
                    reconciled.append(dict(cleaned_asr[ai]))
        elif tag == "insert":
            # Reference has a word that Whisper skipped inside an active `speech_in_gap` span -> restore its caption!
            len_r = j2 - j1
            if 1 <= len_r <= 3 and reconciled and i1 < len(cleaned_asr):
                prev_w = reconciled[-1]
                next_s = float(cleaned_asr[i1]["s"])
                gap = next_s - float(prev_w["e"])
                if gap >= 0.14:
                    s0 = float(prev_w["e"]) + 0.01
                    span = max(0.06 * len_r, gap - 0.02)
                    step = span / len_r
                    prev_w.pop("speech_in_gap", None)
                    for idx_r in range(len_r):
                        rw_txt = str(ref_words[j1 + idx_r]["w"]).strip()
                        ws = round(s0 + idx_r * step, 3)
                        we = round(min(next_s, s0 + (idx_r + 1) * step), 3)
                        reconciled.append({"w": rw_txt, "s": ws, "e": max(round(ws + 0.05, 3), we)})
        elif tag == "delete":
            # Whisper emitted words not in reference -> drop if compressed hallucination (<0.11s/word), else keep
            len_a = i2 - i1
            dur_a = float(cleaned_asr[i2 - 1]["e"]) - float(cleaned_asr[i1]["s"])
            if len_a >= 2 and (dur_a / len_a) < 0.11:
                continue
            for ai in range(i1, i2):
                reconciled.append(dict(cleaned_asr[ai]))

    for idx, w in enumerate(reconciled):
        w["i"] = idx
    return reconciled
