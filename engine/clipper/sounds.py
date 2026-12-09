"""CC0 sound library indexer & sample-accurate voice + SFX + ducked music mixer (-14 LUFS)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from .hw import ROOT, ffmpeg_bin

SR = 48000


def index_sounds(sounds_dir: Path | None = None) -> dict:
    sdir = sounds_dir or (ROOT / "sounds")
    sdir.mkdir(parents=True, exist_ok=True)
    lib: dict[str, dict] = {}
    for f in sorted(sdir.iterdir()):
        if f.suffix.lower() not in (".wav", ".ogg", ".mp3", ".flac"):
            continue
        try:
            data, sr = sf.read(str(f), always_2d=True)
        except Exception:
            continue
        env = np.max(np.abs(data), axis=1)
        peak = float(np.max(env)) if len(env) else 0.0
        peak_idx = int(np.argmax(env)) if len(env) else 0
        # Normalize hot custom user replacement files gently toward -13 dBFS peak
        peak_db = 20.0 * np.log10(max(peak, 1e-6))
        trim_db = round(min(6.0, -13.0 - peak_db), 2) if peak_db > -11.0 else 0.0
        lib[f.stem] = {
            "file": f.name,
            "duration": round(len(data) / sr, 4),
            "peak_at": round(peak_idx / sr, 4),
            "trim_db": trim_db,
        }
    (sdir / "library.json").write_text(json.dumps(lib, indent=2) + "\n", encoding="utf-8")
    return lib


def _read_48k_stereo(path: Path) -> np.ndarray:
    ff = ffmpeg_bin()
    res = subprocess.run(
        [ff, "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True, check=True,
    )
    arr = np.frombuffer(res.stdout, dtype=np.float32)
    if len(arr) % 2 == 1:
        arr = arr[:-1]
    return arr.reshape(-1, 2).copy()


def find_user_music() -> Path | None:
    mdir = ROOT / "music"
    if not mdir.exists():
        return None
    for f in sorted(mdir.iterdir()):
        if f.suffix.lower() in (".mp3", ".wav", ".m4a", ".ogg", ".flac") and not f.name.startswith("."):
            return f
    return None


def mix_and_master_clip_audio(
    voice_wav: Path,
    sfx_events: list[dict],
    words_clip: list[dict],
    style: dict,
    dst_aac_or_wav: Path,
) -> dict:
    """Mixes pre-cut voice + mapped CC0 SFX + optional speech-ducked music bed, then masters to -14 LUFS."""
    voice = _read_48k_stereo(voice_wav)
    n_samples = len(voice)
    mix = voice.copy()

    # 1. Layer CC0 SFX events mapped in style.json
    sdir = ROOT / "sounds"
    lib_path = sdir / "library.json"
    lib = json.loads(lib_path.read_text(encoding="utf-8")) if lib_path.exists() else index_sounds(sdir)
    master_vol = float(style.get("sfx_master_volume", 0.22))
    intensity = style.get("motion_intensity", "standard")
    int_mult = 0.65 if intensity == "calm" else (1.25 if intensity == "energetic" else 1.0)

    sfx_cache: dict[str, np.ndarray] = {}
    for ev in sfx_events:
        sname = ev.get("sound")
        if not sname or sname not in lib:
            continue
        meta = lib[sname]
        fpath = sdir / meta["file"]
        if not fpath.exists():
            continue
        if sname not in sfx_cache:
            sfx_cache[sname] = _read_48k_stereo(fpath)
        clip_sfx = sfx_cache[sname]
        t_at = float(ev.get("t", 0.0)) - float(meta.get("peak_at", 0.0)) * (1.0 if ev.get("hit") else 0.3)
        idx0 = max(0, int(round(t_at * SR)))
        if idx0 >= n_samples:
            continue
        gain = master_vol * int_mult * float(ev.get("vol", 1.0)) * (10.0 ** (float(meta.get("trim_db", 0.0)) / 20.0))
        take = min(len(clip_sfx), n_samples - idx0)
        mix[idx0:idx0 + take] += clip_sfx[:take] * gain

    # 2. Optional user music track from `music/` (off by default unless user drops a file there!)
    music_file = find_user_music()
    if music_file is not None and n_samples > 0:
        mus = _read_48k_stereo(music_file)
        if len(mus) > 0:
            if len(mus) < n_samples:
                reps = (n_samples // len(mus)) + 1
                mus = np.tile(mus, (reps, 1))
            mus = mus[:n_samples].copy()
            # Normalize music RMS to -18 dBFS first, then apply smooth speech-ducking envelope
            rms = float(np.sqrt(np.mean(mus ** 2)) + 1e-9)
            mus *= (10.0 ** (-18.0 / 20.0)) / rms

            duck_db = float(style.get("music_duck_db", -21.0))
            idle_db = float(style.get("music_idle_db", -15.5))
            step = SR // 50  # 20ms envelope grid
            n_grid = (n_samples + step - 1) // step
            speaking = np.zeros(n_grid, dtype=np.float32)
            for w in words_clip:
                g0 = max(0, int((float(w["s"]) - 0.12) * 50))
                g1 = min(n_grid, int((float(w["e"]) + 0.25) * 50) + 1)
                speaking[g0:g1] = 1.0
            # Smooth 280ms attack/release filter
            win = signal.windows.hann(15)
            win /= np.sum(win)
            smooth_sp = np.convolve(speaking, win, mode="same")
            db_curve = idle_db + (duck_db - idle_db) * smooth_sp
            gain_grid = 10.0 ** (db_curve / 20.0)
            gain_full = np.interp(np.arange(n_samples), np.arange(n_grid) * step, gain_grid).astype(np.float32)
            # 0.4s fade-in and 0.9s fade-out
            fi = min(int(0.4 * SR), n_samples // 4)
            fo = min(int(0.9 * SR), n_samples // 3)
            if fi > 1:
                gain_full[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
            if fo > 1:
                gain_full[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)
            mix += mus * gain_full[:, None]

    # Write intermediate float WAV & run 2-pass linear EBU R128 -14 LUFS mastering
    tmp_wav = dst_aac_or_wav.with_suffix(".premaster.wav")
    peak = float(np.max(np.abs(mix)))
    if peak > 0.98:
        mix *= 0.98 / peak
    sf.write(str(tmp_wav), mix, SR, subtype="PCM_16")

    ff = ffmpeg_bin()
    res = subprocess.run(
        [ff, "-hide_banner", "-nostats", "-i", str(tmp_wav),
         "-af", "loudnorm=I=-14:TP=-1.0:LRA=11:print_format=json", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    af = "loudnorm=I=-14:TP=-1.0:LRA=11"
    in_lufs = -18.0
    try:
        blob = res.stderr[res.stderr.rindex("{"):res.stderr.rindex("}") + 1]
        m = json.loads(blob)
        in_lufs = float(m["input_i"])
        af = (f"loudnorm=I=-14:TP=-1.0:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
              f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    except Exception:
        pass

    subprocess.run(
        [ff, "-v", "error", "-y", "-i", str(tmp_wav), "-af", af, "-ar", str(SR), "-ac", "2",
         "-c:a", "pcm_s16le", str(dst_aac_or_wav)],
        check=True,
    )
    tmp_wav.unlink(missing_ok=True)
    return {"input_lufs": in_lufs, "target_lufs": -14.0, "music_used": music_file.name if music_file else None}
