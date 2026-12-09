"""Main CLI for `clipper-template`: `doctor`, `analyze`, and `build` with real step & per-clip timers."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import ClipperUserError
from .cut import auto_strip_retakes_and_stutters, render_stitched_base_clip, render_stitched_multitrack_clip, tighten_words_and_build_cuts
from .hw import ROOT, get_hardware, node_bin
from .ingest import (
    download_youtube_audio_only,
    download_youtube_slice,
    download_youtube_watch_video,
    fetch_youtube_transcript_fast,
    is_youtube_url,
    probe_local_video,
    probe_youtube,
    slugify,
)
from .qa import make_8frame_qa_sheet, run_clip_qa
from .sounds import index_sounds, mix_and_master_clip_audio
from .transcribe import reconcile_asr_with_reference_transcript, transcribe_media, warmup_asr
from .validate import extract_sfx_events_from_spec, make_clip_qa_strip, validate_and_compile_clip_spec
from .vision import build_watch_proxies, scan_multitrack_overview, scan_video_overview, track_clip_framing, track_multitrack_framing


def load_style() -> dict:
    sp = ROOT / "style.json"
    return json.loads(sp.read_text(encoding="utf-8"))


def fmt_mmss(sec: float) -> str:
    m, s = divmod(int(round(sec)), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def cmd_doctor(args: argparse.Namespace) -> None:
    t0 = time.time()
    hw = get_hardware(refresh=True)
    lib = index_sounds()
    print(f"[doctor] OS={hw['os']} ({hw['arch']}), CPUs={hw['cpus']}, VideoEncoder={hw['video_encoder']}")
    print(f"[doctor] FFmpeg={hw['ffmpeg']}")
    print(f"[doctor] ASR={hw['asr_backend']} ({hw['asr_model']}), RemotionConcurrency={hw['remotion_concurrency']}")
    print(f"[doctor] Indexed {len(lib)} CC0 sounds in sounds/library.json")
    if args.warmup:
        print("[doctor] Warming up local speech recognition model (one-time download if not cached)...", flush=True)
        w = warmup_asr()
        print(f"[doctor] ASR ready: {w} ({time.time() - t0:.1f}s)")


def _detect_audio_hype_peaks(work_dir: Path, top_k: int = 8) -> list[dict]:
    """Scans 16kHz audio (if extracted locally) in ~0.1s for sudden +dB laughter/screaming/reaction hype spikes on stream VODs."""
    wav_candidates = [work_dir / "asr16k.wav", *sorted(work_dir.glob("*_16k.wav"))]
    wav_p = next((p for p in wav_candidates if p.exists() and p.stat().st_size > 64_000), None)
    if wav_p is None:
        return []
    try:
        import numpy as np
        import soundfile as sf
        mono, sr = sf.read(str(wav_p), dtype="float32", always_2d=False)
        if mono.ndim > 1:
            mono = mono.mean(axis=1)
        win = max(1, int(sr * 2.0))
        n = len(mono) // win
        if n < 8:
            return []
        blocks = mono[: n * win].reshape(n, win)
        rms_db = 10.0 * np.log10(np.mean(blocks * blocks, axis=1) + 1e-10)
        voiced = rms_db[rms_db > -65.0]
        if len(voiced) < 5:
            return []
        med = float(np.median(voiced))
        gains = rms_db - med
        order = np.argsort(-gains)
        chosen: list[dict] = []
        for idx in order:
            g = float(gains[int(idx)])
            if g < 3.5:
                break
            t_s = round(int(idx) * 2.0, 1)
            if all(abs(t_s - c["s"]) >= 25.0 for c in chosen):
                chosen.append({"s": t_s, "e": round(t_s + 12.0, 1), "gain_db": round(g, 1)})
            if len(chosen) >= top_k:
                break
        return sorted(chosen, key=lambda x: x["s"])
    except Exception:
        return []


def _build_compact_digest(
    run_dir: Path,
    meta: dict,
    tx: dict,
    vis: dict | None,
    watch_chunks: list[dict],
    mode: str,
    n_clips: int,
    min_s: int,
    max_s: int,
) -> Path:
    """Writes a compact, token-light markdown digest (< 12 KB) so Gemini picks moments cleanly."""
    lines = [
        f"# Clipping Digest: {meta['title']}",
        f"- **Source:** `{meta['source']}` ({meta['kind']})",
        f"- **Duration:** `{meta['duration']:.1f}s` (`{fmt_mmss(meta['duration'])}`)",
        f"- **Mode:** `{mode}` | **Target Clips:** `{n_clips}` | **Clip Length Range:** `{min_s}s - {max_s}s`",
    ]
    if meta.get("chapters"):
        ch_str = ", ".join(f"`{fmt_mmss(c['s'])}` {c['title']}" for c in meta["chapters"][:15])
        lines.append(f"- **Chapters:** {ch_str}")
    if meta.get("heatmap_peaks"):
        hp_str = ", ".join(f"`{fmt_mmss(p['s'])}-{fmt_mmss(p['e'])}` (replay={p['score']})" for p in meta["heatmap_peaks"])
        lines.append(f"- **YouTube Most-Replayed Peaks:** {hp_str}")
    hype_peaks = _detect_audio_hype_peaks(run_dir / "_work")
    if hype_peaks:
        hy_str = ", ".join(f"`{fmt_mmss(p['s'])}-{fmt_mmss(p['e'])}` (+{p['gain_db']}dB)" for p in hype_peaks)
        lines.append(f"- **Audio Hype / Loudness Spikes (laughter, shouting, reactions):** {hy_str}")
    if watch_chunks:
        lines.append("- **Studio Mode Watch Videos (MUST watch ALL chunks via `read_file` before writing `clips_plan.json`):**")
        for wc in watch_chunks:
            lines.append(
                f"  - `{wc['path'].resolve()}` (covers `{fmt_mmss(wc['offset_s'])} - {fmt_mmss(wc['end_s'])}`, add `+{wc['offset_s']:.1f}s` to video timestamps)"
            )

    lines.append("\n## Timed Transcript (`[start-end] [LAYOUT] text`)")

    # Map coarse visual layout tags onto transcript segments
    vis_tl = (vis or {}).get("timeline") or []

    def mode_at(t: float) -> str:
        if not vis_tl:
            return "AUTO"
        best = min(vis_tl, key=lambda x: abs(float(x["t"]) - t))
        m = best["mode"]
        return {"screen_speaker": "SCR+CAM", "two_speaker": "2-SPK", "full": "FACE", "screen_only": "SCR"}.get(m, "AUTO")

    # Build retake-cleaned phrase blocks directly from words so failed takes, stutters & editor notes are pre-stripped!
    raw_words = tx.get("words") or []
    is_edited = meta.get("kind") == "youtube"
    clean_words = (
        auto_strip_retakes_and_stutters(raw_words, restart_window_s=25.0, strip_phrase_retakes=not is_edited)
        if raw_words else []
    )
    blocks: list[dict] = []
    if clean_words:
        for w in clean_words:
            ws, we = float(w["s"]), float(w["e"])
            gap = (ws - blocks[-1]["e"]) if blocks else 0.0
            prev_sent = blocks and blocks[-1]["text"].rstrip().endswith((".", "?", "!"))
            if blocks and (we - blocks[-1]["s"] <= 8.0) and (gap <= 0.45) and not (prev_sent and we - blocks[-1]["s"] >= 4.0):
                blocks[-1]["e"] = we
                blocks[-1]["text"] += " " + w["w"]
            elif blocks and not prev_sent and (0.45 < gap <= 1.8) and (we - blocks[-1]["s"] <= 7.5):
                # Explicitly surface mid-sentence hesitation pauses (`⏸`) so the AI avoids choppy/halting lines!
                blocks[-1]["e"] = we
                blocks[-1]["text"] += f" ⏸({gap:.1f}s) " + w["w"]
            else:
                blocks.append({"s": ws, "e": we, "text": w["w"]})
    else:
        for sg in (tx.get("segments") or []):
            blocks.append({"s": sg["s"], "e": sg["e"], "text": sg["text"]})

    if blocks:
        # On long videos/streams (>25m) with replay or audio hype peaks, surface +-75s transcript windows around top peaks FIRST
        # so even a single 800-line read_file sees all top viral candidate moments without paging through 3,000+ lines!
        combined_peaks: list[tuple[float, float, str]] = []
        for p in (meta.get("heatmap_peaks") or [])[:8]:
            combined_peaks.append((float(p["s"]), float(p["e"]), f"YouTube Replay={p['score']}"))
        for hp in hype_peaks[:6]:
            if all(abs(float(hp["s"]) - cp[0]) > 60.0 for cp in combined_peaks):
                combined_peaks.append((float(hp["s"]), float(hp["e"]), f"Audio +{hp['gain_db']}dB"))
        if float(meta.get("duration") or 0) > 1500.0 and combined_peaks:
            lines.insert(len(lines) - 1, "\n## Top Viral Peak Windows (Fast Stream Highlights)")
            out_peak_lines: list[str] = []
            for p_idx, (ps, pe, plbl) in enumerate(combined_peaks[:8], 1):
                w0, w1 = max(0.0, ps - 45.0), pe + 45.0
                p_blks = [b for b in blocks if b["e"] >= w0 and b["s"] <= w1]
                if not p_blks:
                    continue
                out_peak_lines.append(f"\n### Peak #{p_idx}: `{fmt_mmss(ps)} - {fmt_mmss(pe)}` ({plbl}) [sec `{ps:.0f}..{pe:.0f}`]")
                for b in p_blks[:45]:
                    out_peak_lines.append(f"[{b['s']:6.1f}-{b['e']:6.1f}] [{mode_at((b['s']+b['e'])/2):7s}] {b['text']}")
            # Insert right before `## Timed Transcript`
            hdr_idx = lines.index("\n## Timed Transcript (`[start-end] [LAYOUT] text`)")
            lines[hdr_idx:hdr_idx] = out_peak_lines

        for b in blocks:
            lines.append(f"[{b['s']:6.1f}-{b['e']:6.1f}] [{mode_at((b['s']+b['e'])/2):7s}] {b['text']}")
    else:
        lines.append(
            "_No spoken dialogue detected (silent, music-only, or visual-only video). "
            "If run in `lite` mode, re-run `clipper analyze ... --mode studio` so you can watch the video directly to pick visual moments._"
        )

    digest_path = run_dir / "digest.md"
    digest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return digest_path


def _normalize_mode(raw_mode: str) -> str:
    m = (raw_mode or "lite").strip().lower()
    if m in {"studio", "quality", "pro", "full", "max", "expensive", "animated"}:
        return "studio"
    return "lite"


def cmd_analyze(args: argparse.Namespace) -> None:
    t_total = time.time()
    timings: dict[str, float] = {}
    src = args.source.strip()
    args.mode = _normalize_mode(args.mode)

    ts_tag = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    provisional_dir = Path(args.out_run) if args.out_run else (ROOT / "runs" / f"{ts_tag}_pending")
    work = provisional_dir / "_work"
    work.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[1/3] Inspecting source `{src}` (mode={args.mode})...", flush=True)
    if is_youtube_url(src):
        meta = probe_youtube(src, work)
    else:
        meta = probe_local_video(Path(src).expanduser().resolve(), work_dir=work)
    timings["probe_s"] = round(time.time() - t0, 2)

    if not args.out_run:
        final_run_dir = ROOT / "runs" / f"{ts_tag}_{meta['slug']}"
        provisional_dir.rename(final_run_dir)
        run_dir = final_run_dir
        work = run_dir / "_work"
        if meta.get("asr_wav"):
            meta["asr_wav"] = str((work / "asr16k.wav").resolve())
    else:
        run_dir = provisional_dir

    (work / "source_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Step 2: Transcript (YouTube fast subtitles OR local Whisper)
    t0 = time.time()
    print(f"[2/3] Extracting timed transcript for `{meta['title']}` ({fmt_mmss(meta['duration'])})...", flush=True)
    if meta["kind"] == "youtube":
        tx = fetch_youtube_transcript_fast(src, work)
        if tx is None:
            print("  -> No YouTube captions available; downloading lightweight audio for local Whisper...", flush=True)
            aud = download_youtube_audio_only(src, work / "yt_audio")
            tx = transcribe_media(aud, work / "transcript.json")
    elif meta["kind"] == "multitrack":
        asr_in = Path(meta["asr_wav"]) if meta.get("asr_wav") and Path(meta["asr_wav"]).exists() else Path(meta["master_audio_path"])
        tx = transcribe_media(asr_in, work / "transcript.json")
    else:
        tx = transcribe_media(Path(meta["source"]), work / "transcript.json")
    timings["transcribe_s"] = round(time.time() - t0, 2)

    # Step 3: Visual overview & Studio-mode full watch-proxy video(s)
    t0 = time.time()
    vis = None
    watch_chunks: list[dict] = []
    if meta["kind"] == "multitrack":
        print("[3/3] Scanning synced screen & camera activity...", flush=True)
        vis = scan_multitrack_overview(meta, work / "vision_overview.json")
        if args.mode == "studio":
            print("  -> Building Studio-mode synced camera+screen watch video(s)...", flush=True)
            watch_chunks = build_watch_proxies(meta, work)
    elif meta["kind"] == "local":
        print("[3/3] Scanning speaker framing & visual layout...", flush=True)
        vis = scan_video_overview(Path(meta["source"]), meta["duration"], work / "vision_overview.json")
        if args.mode == "studio":
            print("  -> Building Studio-mode lightweight 360p watch video(s)...", flush=True)
            watch_chunks = build_watch_proxies(meta, work)
    elif args.mode == "studio":
        print("[3/3] Studio mode on YouTube: downloading lightweight 360p video+audio so AI watches the full video...", flush=True)
        watch_mp4 = download_youtube_watch_video(src, work / "yt_watch_360p.mp4")
        vis = scan_video_overview(watch_mp4, meta["duration"], work / "vision_overview.json")
        watch_chunks = build_watch_proxies(meta, work, src_watch_mp4=watch_mp4)
    else:
        print("[3/3] Lite mode on YouTube: skipping full-video download (will slice only selected clips).", flush=True)
    timings["vision_s"] = round(time.time() - t0, 2)
    timings["analyze_total_s"] = round(time.time() - t_total, 2)

    digest = _build_compact_digest(run_dir, meta, tx, vis, watch_chunks, args.mode, args.clips, args.min_sec, args.max_sec)
    (work / "analyze_timings.json").write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")

    print(f"\n[analyze] DONE in {timings['analyze_total_s']:.1f}s!")
    print(f"RUN_DIR={run_dir}")
    print(f"DIGEST={digest}")
    if watch_chunks:
        print("WATCH_VIDEOS=" + ",".join(str(w["path"]) for w in watch_chunks))


def _prepare_clip_jobs(run_dir: Path, only_idx: int = 0) -> tuple[dict, dict, dict, dict, list[dict]]:
    work = run_dir / "_work"
    plan_path = run_dir / "clips_plan.json"
    if not plan_path.exists():
        raise ClipperUserError(f"Missing `{plan_path}`. Write `clips_plan.json` first.")

    meta = json.loads((work / "source_meta.json").read_text(encoding="utf-8"))
    full_tx = json.loads((work / "transcript.json").read_text(encoding="utf-8"))
    analyze_timings = json.loads((work / "analyze_timings.json").read_text(encoding="utf-8")) if (work / "analyze_timings.json").exists() else {}
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    style = load_style()
    clips_in = plan.get("clips") or []
    if not clips_in:
        raise ClipperUserError("`clips_plan.json` contains zero clips.")

    if not full_tx.get("_disfluent_v1") and (work / "asr16k.wav").exists() and full_tx.get("words"):
        from .transcribe import realign_clip_windows_verbatim
        clip_wins: list[tuple[float, float]] = []
        for c in clips_in:
            if c.get("segments"):
                for s in c["segments"]:
                    clip_wins.append((float(s["start"]), float(s["end"])))
            else:
                clip_wins.append((float(c["start"]), float(c["end"])))
            if c.get("cold_open"):
                clip_wins.append((float(c["cold_open"]["start"]), float(c["cold_open"]["end"])))
        full_tx["words"] = realign_clip_windows_verbatim(
            full_tx["words"], work / "asr16k.wav", clip_wins, language=full_tx.get("language", "en")
        )
        full_tx["_disfluent_v1"] = True
        full_tx["_envelope_v2"] = True
        (work / "transcript.json").write_text(json.dumps(full_tx, ensure_ascii=False) + "\n", encoding="utf-8")

    prep_jobs: list[dict] = []
    print(f"\n[prep] Preparing {len(clips_in)} vertical Short(s) (theme={style['active_theme']}, 30fps)...", flush=True)

    for idx, c in enumerate(clips_in, start=1):
        if only_idx and idx != only_idx:
            continue
        tc0 = time.time()
        c_slug = slugify(c.get("slug") or c.get("hook_title") or f"clip_{idx:02d}", 28)
        cid = f"clip_{idx:02d}_{c_slug}"
        raw_segs = c.get("segments")
        if raw_segs and len(raw_segs) >= 1:
            start_s = float(raw_segs[0]["start"])
            end_s = float(raw_segs[-1]["end"])
        else:
            start_s = float(c["start"])
            end_s = float(c["end"])
        cold_open = c.get("cold_open")

        print(f"  [{idx}/{len(clips_in)}] Cutting & framing `{cid}` ({fmt_mmss(start_s)} -> {fmt_mmss(end_s)})...", flush=True)
        step_tm: dict[str, float] = {}

        # A. Obtain HD source video & exact word timestamps for this clip window
        t0 = time.time()
        local_segs = raw_segs
        cur_slice_offset = 0.0
        if meta["kind"] == "youtube":
            dl_s = min(start_s, float(cold_open["start"])) if cold_open else start_s
            dl_e = max(end_s, float(cold_open["end"])) if cold_open else end_s
            slice_mp4, slice_offset = download_youtube_slice(
                meta["source"],
                dl_s,
                dl_e,
                work / f"{cid}_yt_src.mp4",
                total_duration=float(meta.get("duration") or 0.0),
            )
            cur_slice_offset = slice_offset
            slice_info = probe_local_video(slice_mp4)
            all_kws: list[str] = []
            for cc in clips_in:
                for kw in (cc.get("accent_keywords") or []):
                    if kw not in all_kws:
                        all_kws.append(str(kw))
            proper_nouns: list[str] = []
            for tw in full_tx.get("words") or []:
                tok = str(tw.get("w") or "").strip(".,!?;:\"'()[]{}")
                if len(tok) >= 3 and tok[0].isupper() and not tok.isupper() and tok not in proper_nouns:
                    proper_nouns.append(tok)
                if len(proper_nouns) >= 24:
                    break
            vocab_hint = f"{meta.get('title', '')}. " + ", ".join(all_kws + proper_nouns[:18])
            tx_cache_path = (work / "yt_full_tx.json") if slice_mp4.name == "yt_full_1080p.mp4" else (work / f"{cid}_tx.json")
            slice_tx = transcribe_media(
                slice_mp4,
                tx_cache_path,
                language=full_tx.get("language"),
                prompt_hint=vocab_hint,
                expand_retakes=False,
            )
            local_start = max(0.0, start_s - slice_offset)
            local_end = min(slice_info["duration"], end_s - slice_offset)
            local_co = (
                {
                    **cold_open,
                    "start": max(0.0, float(cold_open["start"]) - slice_offset),
                    "end": min(slice_info["duration"], float(cold_open["end"]) - slice_offset),
                }
                if cold_open else None
            )
            if raw_segs:
                local_segs = [
                    {
                        **s,
                        "start": max(0.0, float(s["start"]) - slice_offset),
                        "end": min(slice_info["duration"], float(s["end"]) - slice_offset),
                    }
                    for s in raw_segs
                ]
            src_mp4 = slice_mp4
            src_w, src_h = slice_info["width"], slice_info["height"]
            words_src = reconcile_asr_with_reference_transcript(slice_tx["words"], full_tx.get("words") or [])
        else:
            src_mp4 = Path(meta.get("talking_path") or meta["source"])
            src_w, src_h = meta["width"], meta["height"]
            local_start, local_end, local_co = start_s, end_s, cold_open
            words_src = full_tx["words"]
        step_tm["slice_and_align_s"] = round(time.time() - t0, 2)

        # B. Tighten retakes/silences/fillers & stitch 30fps base MP4(s) + clean voice WAV (cached across preview/build!)
        t0 = time.time()
        punch_sc = float(style.get("punch_in_scale", 1.038))
        sub_segs, clip_words = tighten_words_and_build_cuts(
            words_src,
            local_start,
            local_end,
            cold_open=local_co,
            segments=local_segs,
            punch_scale=punch_sc,
            is_edited_source=(meta.get("kind") == "youtube"),
            keep_pauses=bool(c.get("keep_pauses", False)),
        )
        pub_dir = work / "_public"
        pub_dir.mkdir(parents=True, exist_ok=True)
        base_mp4 = pub_dir / f"{cid}_base.mp4"
        screen_mp4 = pub_dir / f"{cid}_screen.mp4"
        voice_wav = work / f"{cid}_voice.wav"
        cut_cache_json = work / f"{cid}_cut_cache.json"
        cut_sig = json.dumps(sub_segs, sort_keys=True)
        has_screen_clip = False
        reused_cut = False
        if cut_cache_json.exists() and base_mp4.exists() and voice_wav.exists():
            cached_cut = json.loads(cut_cache_json.read_text(encoding="utf-8"))
            if cached_cut.get("sig") == cut_sig and (not cached_cut.get("has_screen") or screen_mp4.exists()):
                clip_dur = float(cached_cut["clip_dur"])
                has_screen_clip = bool(cached_cut.get("has_screen"))
                reused_cut = True
        if not reused_cut:
            if meta["kind"] == "multitrack":
                clip_dur, has_screen_clip = render_stitched_multitrack_clip(meta, sub_segs, base_mp4, screen_mp4, voice_wav)
            else:
                clip_dur = render_stitched_base_clip(src_mp4, sub_segs, base_mp4, voice_wav)
            cut_cache_json.write_text(
                json.dumps({"sig": cut_sig, "clip_dur": clip_dur, "has_screen": has_screen_clip}) + "\n",
                encoding="utf-8",
            )
        step_tm["cut_stitch_s"] = round(time.time() - t0, 2)

        # C. Track speaker face & screen ROI on the trimmed clip (cached when cut_sig matches!)
        t0 = time.time()
        framing_cache_json = work / f"{cid}_framing_cache.json"
        force_lay = str(c.get("layout", "auto"))
        framing = None
        if reused_cut and framing_cache_json.exists():
            cf = json.loads(framing_cache_json.read_text(encoding="utf-8"))
            if cf.get("sig") == f"{cut_sig}:{force_lay}":
                framing = cf["framing"]
        if framing is None:
            if meta["kind"] == "multitrack":
                framing = track_multitrack_framing(
                    base_mp4,
                    screen_mp4 if has_screen_clip else None,
                    clip_dur,
                    src_w,
                    src_h,
                    int(meta.get("screen_width", 0)),
                    int(meta.get("screen_height", 0)),
                    force_layout=force_lay,
                )
            else:
                framing = track_clip_framing(base_mp4, clip_dur, src_w, src_h)
            framing_cache_json.write_text(
                json.dumps({"sig": f"{cut_sig}:{force_lay}", "framing": framing}) + "\n",
                encoding="utf-8",
            )
        step_tm["vision_track_s"] = round(time.time() - t0, 2)

        # D. Compile Remotion spec (paths relative to isolated `_work/_public` so Windows bundler never scans root!)
        rel_video = base_mp4.name
        rel_screen = screen_mp4.name if has_screen_clip else None
        spec, val_notes = validate_and_compile_clip_spec(
            c, clip_words, sub_segs, framing, style, clip_dur, rel_video,
            screen_rel_path=rel_screen,
            src_offset=cur_slice_offset,
        )
        spec_path = work / f"{cid}_spec.json"
        spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        prep_jobs.append({
            "idx": idx,
            "cid": cid,
            "raw_clip": c,
            "orig_range": f"{fmt_mmss(start_s)} - {fmt_mmss(end_s)}",
            "clip_dur": clip_dur,
            "src_offset": cur_slice_offset,
            "framing_layout": spec["framing"]["layout"],
            "sub_segs": sub_segs,
            "base_mp4": base_mp4,
            "src_mp4": src_mp4,
            "screen_mp4": screen_mp4 if has_screen_clip else None,
            "spec": spec,
            "spec_path": str(spec_path),
            "silent_mp4": str(work / f"{cid}_silent.mp4"),
            "voice_wav": voice_wav,
            "final_mp4": run_dir / f"{cid}.mp4",
            "val_notes": val_notes,
            "step_tm": step_tm,
            "prep_elapsed": round(time.time() - tc0, 2),
        })

    return meta, style, analyze_timings, work, prep_jobs


def _clip_to_src_time(clip_t: float, sub_segs: list[dict], src_offset: float = 0.0) -> float:
    for sg in sub_segs:
        c0, c1 = float(sg["clip_s"]), float(sg["clip_e"])
        if c0 <= clip_t <= c1 + 0.02:
            return round(src_offset + float(sg["src_s"]) + (clip_t - c0), 1)
    return round(src_offset + clip_t, 1)


def cmd_preview(args: argparse.Namespace) -> None:
    import cv2
    import numpy as np

    t0 = time.time()
    run_dir = Path(args.run_dir).resolve()
    _, _, _, work, prep_jobs = _prepare_clip_jobs(run_dir, only_idx=int(getattr(args, "only", 0) or 0))
    prev_dir = run_dir / "previews"
    prev_dir.mkdir(parents=True, exist_ok=True)

    manifest_jobs = []
    sheet_specs = []
    for j in prep_jobs:
        dur = float(j["clip_dur"])
        pts = j["spec"].get("previewTimes") or []
        sample_items: list[tuple[float, str]] = []
        if pts:
            for p_idx, pt in enumerate(pts[:8]):
                sample_items.append((round(max(0.05, min(dur - 0.1, float(pt))), 2), f"scene_{p_idx + 1}"))
        else:
            shots = j["spec"]["framing"].get("shots") or [{"start": 0.0, "end": dur, "mode": j["framing_layout"]}]
            ovs = j["spec"].get("overlays") or []
            for sh in shots:
                s0 = max(0.0, float(sh["start"]))
                s1 = min(dur, float(sh["end"]))
                if s1 - s0 < 0.2:
                    continue
                mid = round(0.5 * (s0 + s1), 2)
                sample_items.append((mid, str(sh.get("mode", "full"))))
            for ov in ovs:
                omid = round(0.5 * (float(ov["from"]) + float(ov["to"])), 2)
                if all(abs(omid - x[0]) > 0.8 for x in sample_items):
                    sample_items.append((omid, f"ov:{ov['type']}"))
            if j["spec"].get("customVisual") and len(sample_items) < 6:
                for frac_i, frac in enumerate([0.06, 0.22, 0.40, 0.58, 0.76, 0.92]):
                    ft = round(max(0.1, min(dur - 0.15, dur * frac)), 2)
                    if all(abs(ft - x[0]) > 1.2 for x in sample_items):
                        sample_items.append((ft, f"beat_{frac_i + 1}"))
            sample_items.sort(key=lambda x: x[0])
            if len(sample_items) > 8:
                step = len(sample_items) / 8.0
                sample_items = [sample_items[int(i * step)] for i in range(8)]

        frames_req = []
        for k, (ct, tag) in enumerate(sample_items):
            out_p = work / f"_prev_{j['cid']}_{k:02d}.jpg"
            frames_req.append({
                "frame": max(0, min(int(round(dur * 30)) - 1, int(round(ct * 30)))),
                "clip_t": ct,
                "src_t": _clip_to_src_time(ct, j["sub_segs"], float(j["src_offset"])),
                "tag": tag,
                "outPath": str(out_p),
            })
        manifest_jobs.append({"id": j["cid"], "specPath": j["spec_path"], "frames": frames_req})
        sheet_specs.append((j["cid"], frames_req))

    manifest_path = work / "preview_manifest.json"
    manifest_path.write_text(
        json.dumps({"publicDir": str(work / "_public"), "jobs": manifest_jobs}, indent=2) + "\n",
        encoding="utf-8",
    )

    res = subprocess.run(
        [node_bin(), str(ROOT / "renderer" / "render_stills.mjs"), str(manifest_path)],
        cwd=ROOT / "renderer",
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        if res.stdout:
            print(res.stdout, flush=True)
        if res.stderr:
            print(res.stderr, file=sys.stderr, flush=True)
        raise subprocess.CalledProcessError(res.returncode, res.args)

    sheet_paths: list[Path] = []
    for cid, frames_req in sheet_specs:
        tiles = []
        for fr_info in frames_req:
            im = cv2.imread(fr_info["outPath"])
            if im is None:
                continue
            hdr = np.full((44, im.shape[1], 3), (18, 20, 26), dtype=np.uint8)
            lbl = f"t={fr_info['clip_t']:.1f}s (src {fr_info['src_t']:.1f}s) [{fr_info['tag']}]"
            cv2.putText(hdr, lbl, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (250, 204, 21), 2, cv2.LINE_AA)
            tiles.append(np.vstack([hdr, im]))
            Path(fr_info["outPath"]).unlink(missing_ok=True)
        if tiles:
            cols = min(4, len(tiles))
            rows = []
            for r0 in range(0, len(tiles), cols):
                chunk = tiles[r0:r0 + cols]
                while len(chunk) < cols:
                    chunk.append(np.full_like(tiles[0], 12))
                rows.append(np.hstack(chunk))
            sheet = np.vstack(rows)
            sp = prev_dir / f"preview_{cid}.jpg"
            cv2.imwrite(str(sp), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            sheet_paths.append(sp)

    print(f"[preview] Rendered {len(sheet_paths)} contact sheet(s) in {time.time() - t0:.1f}s!")
    print("PREVIEW_SHEETS=" + ",".join(str(p) for p in sheet_paths))


def cmd_build(args: argparse.Namespace) -> None:
    t_build_start = time.time()
    run_dir = Path(args.run_dir).resolve()
    only_idx = int(getattr(args, "only", 0) or 0)
    meta, style, analyze_timings, work, prep_jobs = _prepare_clip_jobs(run_dir, only_idx=only_idx)
    hw = get_hardware()
    per_clip_timings: list[dict] = []

    # E. Single-bundle Remotion batch video render across all prepared clips!
    batch_manifest = work / "remotion_batch.json"
    batch_manifest.write_text(
        json.dumps(
            {
                "publicDir": str(work / "_public"),
                "concurrency": hw["remotion_concurrency"],
                "jobs": [
                    {"id": j["cid"], "specPath": j["spec_path"], "outPath": j["silent_mp4"]}
                    for j in prep_jobs
                ],
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    print(f"\n[build] Rendering {len(prep_jobs)} clip(s) at 1080x1920 @ 30fps (GPU ANGLE, concurrency={hw['remotion_concurrency']})...", flush=True)
    res_rem = subprocess.run(
        [node_bin(), str(ROOT / "renderer" / "render_batch.mjs"), str(batch_manifest)],
        cwd=ROOT / "renderer",
        capture_output=True,
        text=True,
    )
    if res_rem.returncode != 0:
        if res_rem.stdout:
            print(res_rem.stdout, flush=True)
        if res_rem.stderr:
            print(res_rem.stderr, file=sys.stderr, flush=True)
        raise subprocess.CalledProcessError(res_rem.returncode, res_rem.args)
    rem_timings = {}
    for line in res_rem.stdout.splitlines():
        print(" ", line, flush=True)
        if line.startswith("REMOTION_TIMING="):
            rem_timings = json.loads(line.split("=", 1)[1])

    # F. Mix CC0 SFX + optional user music, master to -14 LUFS, mux lossless video, and generate QA strips
    ff = hw["ffmpeg"]
    qa_dir = run_dir / "qa_strips"
    summary_lines = [
        f"# Clips Summary: {meta['title']}",
        "",
        f"- **Source:** `{meta['source']}`",
        f"- **Style Theme:** `{style['active_theme']}` (`motion_intensity`: `{style['motion_intensity']}`)",
        "",
    ]

    qa_results: list[dict] = []
    for j in prep_jobs:
        t_mix0 = time.time()
        cid = j["cid"]
        # Auto-bump `_v2`, `_v3`, ... when rebuilding in an existing run_dir so IDE `<video>` players never serve a cached URL!
        existing_revs = sorted(run_dir.glob(f"{cid}*.mp4"))
        if existing_revs:
            max_v = 1
            for ep in existing_revs:
                stem = ep.stem
                if stem.startswith(f"{cid}_v") and stem[len(f"{cid}_v"):].isdigit():
                    max_v = max(max_v, int(stem[len(f"{cid}_v"):]))
                ep.unlink(missing_ok=True)
            j["final_mp4"] = run_dir / f"{cid}_v{max_v + 1}.mp4"
        master_wav = work / f"{cid}_master.wav"
        sfx_evs = extract_sfx_events_from_spec(j["spec"], style)
        mix_info = mix_and_master_clip_audio(j["voice_wav"], sfx_evs, j["spec"]["words"], style, master_wav)

        subprocess.run(
            [
                ff, "-v", "error", "-y",
                "-i", j["silent_mp4"], "-i", str(master_wav),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "320k",
                "-movflags", "+faststart",
                str(j["final_mp4"]),
            ],
            check=True,
        )
        qa_jpg = make_8frame_qa_sheet(j["final_mp4"], j["clip_dur"], qa_dir / f"qa_{cid}.jpg", spec=j["spec"])
        qa_res = run_clip_qa(
            j["final_mp4"], j["spec"], meta, j["sub_segs"], j["base_mp4"], j["src_mp4"], j["screen_mp4"], work
        )
        qa_results.append(qa_res)
        status_tag = "PASS" if qa_res["passed"] else "WARN"
        print(
            f"  [QA:{status_tag}] {j['final_mp4'].name}: recall={qa_res['word_recall_pct']}%, "
            f"stumbles={len(qa_res.get('stumbles', []))}, pace={qa_res['wpm']} WPM, "
            f"cam={qa_res['camera_sync']['detail']}, scr={qa_res['screen_sync']['detail']}",
            flush=True,
        )

        mix_s = round(time.time() - t_mix0, 2)
        rem_s = float(rem_timings.get(cid, 0.0))
        total_clip_s = round(j["prep_elapsed"] + rem_s + mix_s, 2)

        c_raw = j["raw_clip"]
        per_clip_timings.append({
            "clip": j["final_mp4"].name,
            "duration_s": round(j["clip_dur"], 2),
            "layout": j["framing_layout"],
            **j["step_tm"],
            "render_s": rem_s,
            "audio_and_qa_s": mix_s,
            "total_clip_s": total_clip_s,
            "qa_passed": qa_res["passed"],
            "word_recall_pct": qa_res["word_recall_pct"],
            "wpm": qa_res["wpm"],
        })

        summary_lines.extend([
            f"## {j['idx']}. `{j['final_mp4'].name}` ({j['clip_dur']:.1f}s | Score: {c_raw.get('score', 9)}/10 | QA: {status_tag})",
            f"- **Original Timestamps:** `{j['orig_range']}` | **Pace:** `{qa_res['wpm']} WPM` | **Word Recall:** `{qa_res['word_recall_pct']}%` | **Build Time:** `{total_clip_s:.1f}s`",
            f"- **Camera Sync Check:** {qa_res['camera_sync']['detail']}",
            f"- **Screen Sync Check:** {qa_res['screen_sync']['detail']}",
            f"- **Hook Bar:** {c_raw.get('hook_title', '')}",
            f"- **Why It Was Picked:** {c_raw.get('reason', '')}",
            f"- **Suggested Post Caption:** {c_raw.get('caption', '')}",
            f"- **QA Strip:** `{qa_jpg.name}`",
            "",
        ])

    if only_idx and (run_dir / "qa_report.json").exists():
        prev_qa = json.loads((run_dir / "qa_report.json").read_text(encoding="utf-8"))
        by_clip = {item.get("clip"): item for item in prev_qa if isinstance(item, dict)}
        for item in qa_results:
            by_clip[item.get("clip")] = item
        merged_qa = sorted(by_clip.values(), key=lambda x: str(x.get("clip", "")))
        (run_dir / "qa_report.json").write_text(json.dumps(merged_qa, indent=2) + "\n", encoding="utf-8")
    else:
        (run_dir / "qa_report.json").write_text(json.dumps(qa_results, indent=2) + "\n", encoding="utf-8")

    if not only_idx:
        # Clean heavy intermediate video files inside `_work/` after a full build while keeping JSON logs & cached `asr16k.wav`
        for tmp_f in work.glob("*.mp4"):
            tmp_f.unlink(missing_ok=True)
        if (work / "_public").exists():
            for tmp_f in (work / "_public").glob("*.mp4"):
                tmp_f.unlink(missing_ok=True)
        for tmp_f in work.glob("*.wav"):
            if tmp_f.name != "asr16k.wav":
                tmp_f.unlink(missing_ok=True)

    if only_idx and (run_dir / "timings.json").exists():
        prev_tm = json.loads((run_dir / "timings.json").read_text(encoding="utf-8"))
        by_tm = {item.get("clip"): item for item in (prev_tm.get("clips") or []) if isinstance(item, dict)}
        for item in per_clip_timings:
            by_tm[item.get("clip")] = item
        per_clip_timings = sorted(by_tm.values(), key=lambda x: str(x.get("clip", "")))
        build_total_s = round(sum(float(x.get("total_clip_s", 0.0)) for x in per_clip_timings) + float(prev_tm.get("remotion_bundle_s", 1.0)), 2)
    else:
        build_total_s = round(time.time() - t_build_start, 2)
    grand_total_s = round(float(analyze_timings.get("analyze_total_s", 0.0)) + build_total_s, 2)
    avg_per_clip_s = round(grand_total_s / max(1, len(per_clip_timings)), 2)

    all_timings = {
        "analyze": analyze_timings,
        "remotion_bundle_s": rem_timings.get("_bundle_s", 0.0),
        "clips": per_clip_timings,
        "build_total_s": build_total_s,
        "end_to_end_total_s": grand_total_s,
        "avg_seconds_per_clip": avg_per_clip_s,
        "avg_minutes_per_clip": round(avg_per_clip_s / 60.0, 2),
    }
    (run_dir / "timings.json").write_text(json.dumps(all_timings, indent=2) + "\n", encoding="utf-8")

    summary_lines.extend([
        "## Timing Report",
        f"- **Analyze Stage:** `{analyze_timings.get('analyze_total_s', 0.0):.1f}s` (probe `{analyze_timings.get('probe_s', 0.0):.1f}s`, transcribe `{analyze_timings.get('transcribe_s', 0.0):.1f}s`, vision `{analyze_timings.get('vision_s', 0.0):.1f}s`)",
        f"- **Build & Render Stage:** `{build_total_s:.1f}s`",
        f"- **End-to-End Total:** `{grand_total_s:.1f}s` (**`{avg_per_clip_s:.1f}s` / `{avg_per_clip_s/60:.2f} min` per clip**)",
    ])
    (run_dir / "SUMMARY.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(f"\n[build] COMPLETE! {len(prep_jobs)} clip(s) saved to: {run_dir}")
    print(f"[build] End-to-End: {grand_total_s:.1f}s total ({avg_per_clip_s:.1f}s = {avg_per_clip_s/60:.2f} min per clip)")


def main() -> None:
    ap = argparse.ArgumentParser(prog="clipper", description="Standalone AI Vertical Shorts Clipper Engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Verify hardware, FFmpeg, CC0 sounds, and ASR models")
    p_doc.add_argument("--warmup", action="store_true", help="Pre-download/warm local Whisper model")

    p_an = sub.add_parser("analyze", help="Ingest local video or YouTube URL and generate compact AI digest")
    p_an.add_argument("source", help="Local video file path or public YouTube URL")
    p_an.add_argument(
        "--mode",
        choices=["lite", "studio", "fast", "quality", "saver", "pro", "cheap", "expensive"],
        default="lite",
        help="lite (default: transcript-only, minimal AI quota) or studio (watches full video + custom 9:16 animations)",
    )
    p_an.add_argument("--clips", type=int, default=3)
    p_an.add_argument("--min-sec", type=int, default=20)
    p_an.add_argument("--max-sec", type=int, default=60)
    p_an.add_argument("--out-run", default="")

    p_pv = sub.add_parser("preview", help="Render fast keyframe preview contact sheets before full 30fps build")
    p_pv.add_argument("run_dir", help="Run folder produced by `clipper analyze` containing `clips_plan.json`")
    p_pv.add_argument("--only", type=int, default=0, help="Preview only clip index N (1-based)")

    p_bd = sub.add_parser("build", help="Cut, reframe, validate, render 30fps templates, and master -14 LUFS clips")
    p_bd.add_argument("run_dir", help="Run folder produced by `clipper analyze` containing `clips_plan.json`")
    p_bd.add_argument("--only", type=int, default=0, help="Build only clip index N (1-based)")

    p_snd = sub.add_parser("index-sounds", help="Re-index `sounds/` folder after adding custom CC0/user WAVs")

    args = ap.parse_args()
    try:
        if args.cmd == "doctor":
            cmd_doctor(args)
        elif args.cmd == "analyze":
            cmd_analyze(args)
        elif args.cmd == "preview":
            cmd_preview(args)
        elif args.cmd == "build":
            cmd_build(args)
        elif args.cmd == "index-sounds":
            lib = index_sounds()
            print(f"Indexed {len(lib)} sound(s) in sounds/library.json")
    except ClipperUserError as exc:
        print(f"\n[CLIPPER NOTICE] {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
